# Reference data for the model comparison (sam_3d_body env: torch 2.6, detectron2, SAM2).
# The "reference people" are the SAM2 tracks (~/WHAM/WHAM/tracks/<name>.npz). For every (frame, track):
#   - mask:  SAM2.1-L image predictor prompted with the track box -> person silhouette (stored at 1/4 resolution)
#   - kp2d:  COCO-17 keypoints from Keypoint R-CNN (X101-FPN), matched to the track box by IoU >= 0.5.
#            None of the six models uses Keypoint R-CNN as input (WHAM / GVHMR / PromptHMR use ViTPose),
#            so it is an independent 2D reference. NaN if no detection matched.
# Output: reference/<name>.npz
import argparse
import os
import os.path as osp

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm

MASK_DS = 4  # masks stored at 1/4 resolution


def box_iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None] - inter + 1e-9)


def main(args):
    from detectron2 import model_zoo
    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-Keypoints/keypoint_rcnn_X_101_32x8d_FPN_3x.yaml"))
    cfg.MODEL.WEIGHTS = args.krcnn_weights
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.3
    krcnn = DefaultPredictor(cfg)
    sam = SAM2ImagePredictor(build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", args.sam2_ckpt))

    os.makedirs(args.output_folder, exist_ok=True)
    for video in args.videos:
        name = osp.splitext(osp.basename(video))[0]
        tr = np.load(osp.join(args.tracks_dir, f"{name}.npz"))
        cap = cv2.VideoCapture(video)
        T = int(tr["num_frames"])
        H, W = int(tr["height"]), int(tr["width"])
        masks = np.zeros((len(tr["frame"]), H // MASK_DS, W // MASK_DS), bool)
        kp2d = np.full((len(tr["frame"]), 17, 3), np.nan, np.float32)
        for t in tqdm(range(T), desc=name):
            ok, frame = cap.read()
            if not ok:
                break
            rows = np.where(tr["frame"] == t)[0]
            if len(rows) == 0:
                continue
            boxes = tr["bbox"][rows]
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                sam.set_image(frame[..., ::-1].copy())
                m, _, _ = sam.predict(box=boxes, multimask_output=False)
            m = m.reshape(len(rows), H, W) > 0
            masks[rows] = m[:, ::MASK_DS, ::MASK_DS][:, :H // MASK_DS, :W // MASK_DS]

            inst = krcnn(frame)["instances"].to("cpu")
            kb, kk = inst.pred_boxes.tensor.numpy(), inst.pred_keypoints.numpy()  # (M, 17, 3): x, y, score
            iou = box_iou(boxes, kb)
            if iou.size:
                r, c = linear_sum_assignment(-iou)
                for i, j in zip(r, c):
                    if iou[i, j] >= 0.5:
                        kp2d[rows[i]] = kk[j]
        cap.release()
        np.savez_compressed(osp.join(args.output_folder, f"{name}.npz"), frame=tr["frame"], track_id=tr["track_id"],
                            bbox=tr["bbox"], mask=np.packbits(masks, axis=-1), mask_shape=np.array(masks.shape[1:]),
                            mask_ds=MASK_DS, kp2d=kp2d, num_frames=T, width=W, height=H)
        matched = np.isfinite(kp2d[:, 0, 0]).mean()
        print(f"{name}: {len(rows)} rows/last frame, {len(tr['frame'])} (frame, track) pairs, Keypoint R-CNN matched {matched:.0%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--tracks_dir", default=osp.expanduser("~/WHAM/WHAM/tracks"))
    parser.add_argument("--output_folder", default=osp.expanduser("~/ModelEval/reference"))
    parser.add_argument("--sam2_ckpt", default=osp.expanduser("~/WHAM/WHAM/checkpoints/sam2/sam2.1_hiera_large.pt"))
    parser.add_argument("--krcnn_weights", default=osp.expanduser("~/PromptHMR/data/pretrain/sam2_ckpts/keypoint_rcnn_5ad38f.pkl"))
    main(parser.parse_args())
