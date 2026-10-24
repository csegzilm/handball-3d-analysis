# CoMotion on a video (comotion env): online multi-person detection + tracking + SMPL in one model.
# Same camera as the other pipelines: calib/<name>.txt ("fx fy cx cy", the MoGe-2 focal from the SAM 3D Body
# run); without it CoMotion's own default is used (focal = 2 * max(W, H), i.e. a ~28 deg FOV at 1920 px).
# Output: <out>/work/<name>_comotion.npz (one row per (frame, track): SMPL pose/trans/betas + mesh, numpy only)
# and <out>/<name>_mot.txt; render_video.py (wham env) then writes _vis.mp4 / _overlay.mp4 / _results.pkl.
import argparse
import copy
import itertools
import os
import os.path as osp
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scenedetect.detectors import ContentDetector
from tqdm import tqdm

from comotion_demo.models import comotion
from comotion_demo.utils import dataloading
from comotion_demo.utils import track as track_utils
from comotion_demo.utils.smpl_kinematics import smpl_model_path

sys.path.insert(0, osp.expanduser("~/ModelEval/bench"))
from stagetimer import bench  # no-op unless run by ~/ModelEval/bench/bench_run.py


def read_K(calib_file, width, height):
    if osp.exists(calib_file):
        fx, fy, cx, cy = map(float, open(calib_file).read().split()[:4])
        source = calib_file
    else:
        fx = fy = 2.0 * max(width, height)
        cx, cy = width / 2, height / 2
        source = "CoMotion default (2 * max(W, H))"
    return torch.tensor([[fx, 0, cx], [0, fy, cy]], dtype=torch.float32), source


def run(model, video, args):
    name = Path(video).stem
    work_dir = osp.join(args.output_folder, "work")
    os.makedirs(work_dir, exist_ok=True)

    # fresh tracker and shot-change detector for every video
    model.shot_detector = ContentDetector(threshold=50.0, min_scene_len=3)
    model.frame_count = 0

    num_frames = args.max_frames if args.max_frames > 0 else 1_000_000_000
    detections, tracks, K = [], [], None
    t0 = time.time()
    frames_iter = iter(dataloading.yield_image(Path(video), 0, num_frames))
    for t in tqdm(itertools.count(), desc=f"{name} CoMotion"):
        with bench.stage("decode"):
            frame = next(frames_iter, None)
        if frame is None:
            break
        image = dataloading.convert_image_to_tensor(frame)
        if K is None:
            res = image.shape[-2:]
            K, source = read_K(osp.join(args.calib_dir, f"{name}.txt"), res[1], res[0])
            print(f"{name}: {res[1]}x{res[0]}, focal {K[0, 0]:.1f}px ({source})")
            model.init_tracks(res)
        with bench.frame(t), bench.stage("model"):  # detection + tracking + SMPL, all in one
            detection, track = model(image, K)
            detections.append({k: v.cpu() for k, v in detection.items()})
            tracks.append(track.cpu())
    infer_s = time.time() - t0
    t_post = bench.stage("postprocess")
    t_post.__enter__()

    # same post-processing as demo.py (drop tracks never matched to a detection)
    decoder = copy.deepcopy(model.smpl_decoder).cpu()
    detections = {k: [d[k] for d in detections] for k in detections[0]}
    tracks = torch.stack(tracks, 1)
    tracks = {k: getattr(tracks, k) for k in ["id", "pose", "trans", "betas"]}
    track_ref = track_utils.cleanup_tracks({"detections": detections, "tracks": tracks}, K, decoder,
                                           min_matched_frames=1)
    if not track_ref:
        print("  no tracks")
        return
    frame_idxs, track_idxs = track_utils.convert_to_idxs(track_ref, tracks["id"][0].squeeze(-1).long())
    preds = {k: v[0, frame_idxs, track_idxs] for k, v in tracks.items()}
    preds["id"] = preds["id"].squeeze(-1).long()

    with torch.no_grad():
        verts = torch.cat([decoder(preds["betas"][i:i + 256], preds["pose"][i:i + 256], preds["trans"][i:i + 256],
                                   output_format="mesh") for i in range(0, len(frame_idxs), 256)])
        bboxes = track_utils.bboxes_from_smpl(decoder, {k: preds[k] for k in ["betas", "pose", "trans"]}, res, K)
    with open(osp.join(args.output_folder, f"{name}_mot.txt"), "w") as f:
        f.write(track_utils.convert_to_mot(preds["id"], frame_idxs, bboxes))

    with open(smpl_model_path, "rb") as f:
        faces = pickle.load(f, encoding="latin1")["f"].astype(np.int32)
    np.savez(osp.join(work_dir, f"{name}_comotion.npz"),
             frame=frame_idxs.numpy().astype(np.int32), track_id=preds["id"].numpy().astype(np.int32),
             pose=preds["pose"].numpy().astype(np.float32),      # (N, 72) axis-angle, root first, camera frame
             trans=preds["trans"].numpy().astype(np.float32),    # (N, 3) metres, camera frame
             betas=preds["betas"].numpy().astype(np.float32),    # (N, 10)
             vertices=verts.numpy().astype(np.float32),          # (N, 6890, 3) camera frame
             faces=faces, K=np.vstack([K.numpy(), [0, 0, 1]]).astype(np.float32), calib_source=source,
             num_frames=len(tracks["id"][0]), infer_s=infer_s)

    t_post.__exit__(None, None, None)
    ids, lengths = np.unique(preds["id"].numpy(), return_counts=True)
    per_frame = np.bincount(frame_idxs.numpy(), minlength=len(tracks["id"][0]))
    bench.meta(num_frames=len(per_frame), video=name, width=int(res[1]), height=int(res[0]),
               people_per_frame_mean=float(per_frame.mean()), people_total=int(per_frame.sum()))
    if bench.frames:  # people count per frame is only known after the track cleanup
        bench.frames = [(t, int(per_frame[t]) if t < len(per_frame) else None, s) for t, _, s in bench.frames]
    print(f"  {len(ids)} tracks, persons/frame min {per_frame.min()} mean {per_frame.mean():.1f} max {per_frame.max()}, "
          f"inference {infer_s:.0f}s ({infer_s / len(per_frame):.2f} s/frame)")


def main(args):
    with bench.stage("load"):
        model = comotion.CoMotion().to("cuda").eval()
    os.makedirs(args.output_folder, exist_ok=True)
    for video in args.videos:
        run(model, video, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--output_folder", default="./output/videos")
    parser.add_argument("--calib_dir", default="./calib", help="<name>.txt with 'fx fy cx cy'; missing -> CoMotion default")
    parser.add_argument("--max_frames", default=0, type=int, help="0 = all frames")
    main(parser.parse_args())
