# Multi-person GVHMR on a video (gvhmr env). The GVHMR demo follows only the main person; here GVHMR runs once
# per SAM2 track (~/WHAM/WHAM/tracks/<name>.npz from sam2_track.sh), i.e. on the same people and IDs as the
# WHAM and SAM 3D Body runs.
#   - camera: calib/<name>.txt (MoGe-2 focal from the SAM 3D Body run) for GVHMR and for SimpleVO
#     (the demo's default camera-rotation estimator; demo default focal would be the image diagonal)
#   - boxes: SAM2 boxes, gaps <= --max_gap interpolated (longer gaps split the track), smoothed like the demo's
#     tracker (2x moving average, window 5), enlarged 1.2x; ViTPose + HMR2 features as in the demo
#   - tracks shorter than --min_track_frames are skipped (30, same as WHAM, so both get the same people)
# Output: <out>/work/<name>_gvhmr.npz (one row per (frame, track): SMPL mesh converted from GVHMR's SMPL-X with
# its smplx2smpl matrix, SMPL-X params in camera and world frame); render_video.py (wham env) then writes
# _vis.mp4 / _overlay.mp4 / _results.pkl like the other pipelines.
import argparse
import os
import os.path as osp
import sys
import time
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_module
import hydra

from hmr4d.configs import register_store_gvhmr
from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL
from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy
from hmr4d.utils.geo_transform import compute_cam_angvel
from hmr4d.utils.net_utils import detach_to_cpu, moving_average_smooth
from hmr4d.utils.preproc import Extractor, SimpleVO, VitPoseExtractor
from hmr4d.utils.preproc.vitfeat_extractor import get_batch
from hmr4d.utils.smplx_utils import make_smplx
from hmr4d.utils.video_io_utils import get_video_lwh, read_video_np

sys.path.insert(0, osp.expanduser("~/ModelEval/bench"))
from stagetimer import bench  # no-op unless run by ~/ModelEval/bench/bench_run.py


def read_K(calib_file, width, height):
    if osp.exists(calib_file):
        fx, fy, cx, cy = map(float, open(calib_file).read().split()[:4])
        return torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32), calib_file
    f = (width ** 2 + height ** 2) ** 0.5
    return torch.tensor([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], dtype=torch.float32), "GVHMR default (image diagonal)"


def yolo_tracks(tracker, video):
    """GVHMR's own tracker (YOLOv8x + ultralytics tracking, as in the demo), all tracks instead of the demo's
    largest one, in the sam2_track.py npz layout."""
    rows = [(t, det["id"], det["bbx_xyxy"]) for t, dets in enumerate(tracker.track(video)) for det in dets]
    return {"frame": np.array([r[0] for r in rows], np.int32), "track_id": np.array([r[1] for r in rows], np.int32),
            "bbox": np.array([r[2] for r in rows], np.float32).reshape(-1, 4)}


def load_track_segments(d, length, max_gap, min_frames):
    """tracks (sam2_track.py npz layout) -> {key: (track_id, frames, xyxy)}, contiguous frames (same rules as
    WHAM's ExternalTracks)."""
    segments = {}
    for tid in np.unique(d["track_id"]):
        sel = (d["track_id"] == tid) & (d["frame"] < length)
        if not sel.any():
            continue
        frames, boxes = d["frame"][sel], d["bbox"][sel]
        breaks = np.where(np.diff(frames) > max_gap + 1)[0] + 1
        for seg, (fs, bs) in enumerate(zip(np.split(frames, breaks), np.split(boxes, breaks))):
            full = np.arange(fs[0], fs[-1] + 1)
            if len(full) < min_frames:
                continue
            segments[int(tid) + 10000 * seg] = (int(tid), full, np.stack([np.interp(full, fs, bs[:, k]) for k in range(4)], 1))
    return segments


def main(args):
    with bench.stage("load"):
        with initialize_config_module(version_base="1.3", config_module="hmr4d.configs"):
            register_store_gvhmr()
            cfg = compose(config_name="demo", overrides=["video_name=multi"])
        model: DemoPL = hydra.utils.instantiate(cfg.model, _recursive_=False)
        model.load_pretrained_model(cfg.ckpt_path)
        model = model.eval().cuda()
        vitpose, extractor = VitPoseExtractor(tqdm_leave=False), Extractor(tqdm_leave=False)
        smplx = make_smplx("supermotion").cuda()
        smplx2smpl = torch.load("hmr4d/utils/body_model/smplx2smpl_sparse.pt").cuda()
        faces = make_smplx("smpl").faces.astype(np.int32)
        if args.tracker == "yolo":
            from hmr4d.utils.preproc import Tracker
            tracker = Tracker()

    os.makedirs(osp.join(args.output_folder, "work"), exist_ok=True)
    for video in args.videos:
        name = Path(video).stem
        length, W, H = get_video_lwh(video)
        if args.max_frames > 0:
            length = min(length, args.max_frames)
        K, calib_source = read_K(osp.join(args.calib_dir, f"{name}.txt"), W, H)
        print(f"{name}: {length} frames, {W}x{H}, focal {K[0, 0]:.1f}px ({calib_source})")
        timing = {}

        # camera rotation (SimpleVO, as the demo); f_mm = full-frame equivalent of our focal
        t0 = time.time()
        f_mm = float(K[0, 0]) * (24 ** 2 + 36 ** 2) ** 0.5 / (W ** 2 + H ** 2) ** 0.5
        with bench.stage("camera_simplevo"):
            T_w2c = SimpleVO(video, scale=0.5, step=8, method="sift", f_mm=f_mm).compute()[:length]
        R_w2c = torch.from_numpy(T_w2c[:, :3, :3]).float()
        timing["simplevo_s"] = time.time() - t0

        with bench.stage("read_frames"):
            frames_half = read_video_np(video, scale=0.5)[:length]  # the demo also crops from 0.5x frames
        if args.tracker == "yolo":
            with bench.stage("detect+track_yolo"):
                tracks = yolo_tracks(tracker, video)
        else:
            tracks = np.load(osp.join(args.tracks_dir, f"{name}.npz"))
        segments = load_track_segments(tracks, length, args.max_gap, args.min_track_frames)
        print(f"  {len(segments)} track segments >= {args.min_track_frames} frames")

        rows = {k: [] for k in ["frame", "track_id", "segment_key", "vertices", "pose", "trans", "betas", "pose_world", "trans_world"]}
        t0 = time.time()
        for key, (tid, fids, xyxy) in segments.items():
            xyxy = torch.from_numpy(xyxy).float()
            xyxy = moving_average_smooth(moving_average_smooth(xyxy, window_size=5, dim=0), window_size=5, dim=0)
            bbx_xys = get_bbx_xys_from_xyxy(xyxy, base_enlarge=1.2).float()
            with bench.stage("crop"):
                imgs, bbx_half = get_batch(frames_half[fids], bbx_xys * 0.5, img_ds=1.0, path_type="np")
            bbx_full = bbx_half * 2.0
            with torch.no_grad():
                with bench.stage("vitpose"):
                    kp2d = vitpose.extract(imgs, bbx_full)
                with bench.stage("features_hmr2"):
                    feats = extractor.extract_video_features(imgs, bbx_full)
                data = {"length": torch.tensor(len(fids)), "bbx_xys": bbx_full, "kp2d": kp2d,
                        "K_fullimg": K.repeat(len(fids), 1, 1), "cam_angvel": compute_cam_angvel(R_w2c[fids]),
                        "f_imgseq": feats}
                with bench.stage("gvhmr"):
                    pred = detach_to_cpu(model.predict(data, static_cam=False))
                p_c, p_w = pred["smpl_params_incam"], pred["smpl_params_global"]
                with bench.stage("smplx_mesh"):
                    verts = torch.stack([smplx2smpl @ v for v in smplx(**{k: v.cuda() for k, v in p_c.items()}).vertices]).cpu()
            rows["frame"].append(fids)
            rows["track_id"].append(np.full(len(fids), tid))
            rows["segment_key"].append(np.full(len(fids), key))
            rows["vertices"].append(verts.numpy())
            rows["pose"].append(torch.cat([p_c["global_orient"], p_c["body_pose"]], 1).numpy())
            rows["trans"].append(p_c["transl"].numpy())
            rows["betas"].append(p_c["betas"].numpy())
            rows["pose_world"].append(torch.cat([p_w["global_orient"], p_w["body_pose"]], 1).numpy())
            rows["trans_world"].append(p_w["transl"].numpy())
        timing["gvhmr_s"] = time.time() - t0  # ViTPose + HMR2 features + GVHMR, all tracks

        out = {k: np.concatenate(v).astype(np.float32 if k not in ("frame", "track_id", "segment_key") else np.int32)
               for k, v in rows.items()}
        np.savez(osp.join(args.output_folder, "work", f"{name}_gvhmr.npz"), **out, faces=faces, K=K.numpy(),
                 calib_source=calib_source, num_frames=length, infer_s=timing["simplevo_s"] + timing["gvhmr_s"],
                 simplevo_s=timing["simplevo_s"], gvhmr_s=timing["gvhmr_s"])
        per_frame = np.bincount(out["frame"], minlength=length)
        bench.meta(num_frames=length, video=name, width=W, height=H, num_segments=len(segments),
                   people_per_frame_mean=float(per_frame.mean()), people_total=int(per_frame.sum()))
        print(f"  persons/frame min {per_frame.min()} mean {per_frame.mean():.1f} max {per_frame.max()}; "
              f"SimpleVO {timing['simplevo_s']:.0f}s, ViTPose+HMR2+GVHMR {timing['gvhmr_s']:.0f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--tracker", default="sam2", choices=["sam2", "yolo"],
                        help="sam2: <tracks_dir>/<name>.npz; yolo: GVHMR's own YOLOv8 tracker (all tracks)")
    parser.add_argument("--tracks_dir", default=osp.expanduser("~/WHAM/WHAM/tracks"))
    parser.add_argument("--output_folder", default="./output/videos")
    parser.add_argument("--calib_dir", default="./calib")
    parser.add_argument("--max_gap", default=10, type=int)
    parser.add_argument("--min_track_frames", default=30, type=int)
    parser.add_argument("--max_frames", default=0, type=int, help="0 = all frames")
    main(parser.parse_args())
