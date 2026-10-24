# NLF (Neural Localizer Fields, nlf_l_multi 0.3.2 TorchScript) on a video, frame by frame (nlf env).
# Like the SAM 3D Body --tracks_dir run, the people come from the SAM2 tracks (~/WHAM/WHAM/tracks/<name>.npz):
# NLF's estimate_smpl_batched gets their boxes, so the IDs are the same as for WHAM / GVHMR / SAM 3D Body.
# NLF's own detector (detect_smpl_batched) is not used. No temporal smoothing (NLF is a per-image model).
# Camera: calib/<name>.txt (MoGe-2 focal from the SAM 3D Body run); NLF's default would be a 55 deg FOV.
# Output: <out>/work/<name>_nlf.npz (one row per (frame, track): parametric SMPL params + mesh in metres);
# render_video.py (wham env) then writes _vis.mp4 / _overlay.mp4 / _results.pkl like the other pipelines.
import argparse
import os
import os.path as osp
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision  # noqa: F401  (needed for the TorchScript model to load)
from tqdm import tqdm

sys.path.insert(0, osp.expanduser("~/ModelEval/bench"))
from stagetimer import bench  # no-op unless run by ~/ModelEval/bench/bench_run.py


def read_K(calib_file, width, height):
    if osp.exists(calib_file):
        fx, fy, cx, cy = map(float, open(calib_file).read().split()[:4])
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float32), calib_file
    f = (width / 2) / np.tan(np.radians(55) / 2)  # NLF default: 55 deg (on the larger side)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], np.float32), "NLF default (55 deg FOV)"


def main(args):
    with bench.stage("load"):
        model = torch.jit.load(args.model).cuda().eval()
    os.makedirs(osp.join(args.output_folder, "work"), exist_ok=True)
    for video in args.videos:
        name = Path(video).stem
        boxes_by_frame = defaultdict(list)
        if not args.own_detector:
            d = np.load(osp.join(args.tracks_dir, f"{name}.npz"))
            for f, i, b in zip(d["frame"], d["track_id"], d["bbox"]):
                boxes_by_frame[int(f)].append((int(i), b))

        cap = cv2.VideoCapture(video)
        length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if args.max_frames > 0:
            length = min(length, args.max_frames)
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        K, calib_source = read_K(osp.join(args.calib_dir, f"{name}.txt"), W, H)
        K_t = torch.from_numpy(K).cuda()[None]
        print(f"{name}: {length} frames, {W}x{H}, focal {K[0, 0]:.1f}px ({calib_source})")

        rows = {k: [] for k in ["frame", "track_id", "vertices", "pose", "trans", "betas"]}
        t0 = time.time()
        for t in tqdm(range(length), desc=f"{name} NLF"):
            with bench.stage("decode"):
                ok, frame = cap.read()
            if not ok:
                break
            if args.own_detector:  # NLF's built-in detector, per frame, no tracking (IDs = index in the frame)
                with bench.frame(t), bench.stage("detect+model"):
                    img = torch.from_numpy(frame[..., ::-1].copy()).permute(2, 0, 1)[None].cuda()
                    with torch.inference_mode(), torch.device("cuda"):
                        p = model.detect_smpl_batched(img, intrinsic_matrix=K_t, model_name="smpl")
                items = [(i, None) for i in range(len(p["boxes"][0]))]
                if bench.frames:  # people count known only afterwards
                    bench.frames[-1] = (t, len(items), bench.frames[-1][2])
                if not items:
                    continue
            else:
                items = boxes_by_frame.get(t, [])
                if not items:
                    continue
                with bench.frame(t, n_people=len(items)), bench.stage("model"):
                    b = np.stack([box for _, box in items])
                    xywh = torch.from_numpy(np.c_[b[:, :2], b[:, 2:] - b[:, :2]]).float().cuda()
                    img = torch.from_numpy(frame[..., ::-1].copy()).permute(2, 0, 1)[None].cuda()
                    with torch.inference_mode(), torch.device("cuda"):
                        p = model.estimate_smpl_batched(img, [xywh], intrinsic_matrix=K_t, model_name="smpl")
            rows["frame"].append(np.full(len(items), t))
            rows["track_id"].append(np.array([i for i, _ in items]))
            rows["vertices"].append(p["vertices3d"][0].cpu().numpy() / 1000.0)  # mm -> m
            for k in ["pose", "trans", "betas"]:
                rows[k].append(p[k][0].cpu().numpy())
        infer_s = time.time() - t0
        cap.release()

        out = {k: np.concatenate(v).astype(np.int32 if k in ("frame", "track_id") else np.float32) for k, v in rows.items()}
        np.savez(osp.join(args.output_folder, "work", f"{name}_nlf.npz"), **out, K=K, calib_source=calib_source,
                 num_frames=length, infer_s=infer_s)
        per_frame = np.bincount(out["frame"], minlength=length)
        bench.meta(num_frames=length, video=name, width=W, height=H,
                   people_per_frame_mean=float(per_frame.mean()), people_total=int(per_frame.sum()))
        print(f"  persons/frame min {per_frame.min()} mean {per_frame.mean():.1f} max {per_frame.max()}; "
              f"inference {infer_s:.0f}s ({infer_s / length:.2f} s/frame)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--tracks_dir", default=osp.expanduser("~/WHAM/WHAM/tracks"))
    parser.add_argument("--output_folder", default="./output/videos")
    parser.add_argument("--calib_dir", default="./calib")
    parser.add_argument("--model", default="models/nlf_l_multi_0.3.2.torchscript")
    parser.add_argument("--max_frames", default=0, type=int, help="0 = all frames")
    parser.add_argument("--own_detector", action="store_true",
                        help="NLF's built-in detector (detect_smpl_batched) instead of the SAM2 track boxes")
    main(parser.parse_args())
