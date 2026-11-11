# Frame-by-frame SAM 3D Body inference on a video.
# Outputs: <out>/<name>_vis.mp4 (image | 2D keypoints | mesh overlay | side view),
#          <out>/<name>_overlay.mp4 (mesh overlay only, original resolution),
#          <out>/<name>_results.pkl (per-frame list of per-person predictions).
# With --tracks_dir, the boxes come from ~/WHAM/WHAM/sam2_track.sh (<tracks_dir>/<name>.npz, the same files
# WHAM uses) instead of the detector: every person gets a "track_id", and meshes/skeletons are coloured by it.
# Long videos: --stream decodes the frames on the fly instead of holding the whole video in RAM (1080p: ~6 MB/frame);
# --drop_vertices leaves the 18439x3 mesh (~220 KB per person and frame, ~95% of the pkl) out of _results.pkl -
# keypoints, camera and MHR parameters stay; only the mesh renders (team_overlay, court_mesh_render) need it.
import argparse
import os
import pickle
import sys
from collections import defaultdict

os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")  # EGL does not work on this vGPU

import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__, indicator=[".git", "pyproject.toml", ".sl"], pythonpath=True
)

import cv2
import numpy as np
import torch
from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
from sam_3d_body.metadata.mhr70 import pose_info as mhr70_pose_info
from sam_3d_body.visualization.renderer import Renderer
from tools.id_colors import id_color_bgr, id_color_rgb
from tools.vis_utils import LIGHT_BLUE, visualize_sample_together
from tqdm import tqdm

sys.path.insert(0, os.path.expanduser("~/ModelEval/bench"))
from stagetimer import bench  # no-op unless run by ~/ModelEval/bench/bench_run.py

_MHR_ID = {v["name"]: k for k, v in mhr70_pose_info["keypoint_info"].items()}
MHR_LINKS = [(_MHR_ID[a], _MHR_ID[b]) for a, b in (v["link"] for v in mhr70_pose_info["skeleton_info"].values())]


def read_frames(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames, fps


class VideoFrames:
    """Lazy, sequential stand-in for the frame list (--stream): len(), frames[i] (seeks; only used for a handful of
    FOV samples) and iteration front to back."""

    def __init__(self, path, max_frames=0):
        self.path = path
        cap = cv2.VideoCapture(path)
        self.fps = cap.get(cv2.CAP_PROP_FPS)
        n = 0
        while cap.grab() and (max_frames <= 0 or n < max_frames):  # exact count (CAP_PROP_FRAME_COUNT can be off)
            n += 1
        cap.release()
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        cap = cv2.VideoCapture(self.path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise IndexError(i)
        return frame

    def __iter__(self):
        cap = cv2.VideoCapture(self.path)
        for _ in range(self.n):
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
        cap.release()


def load_tracks(path):
    """frame -> [(track_id, xyxy box)] from a sam2_track.py npz."""
    d = np.load(path)
    by_frame = defaultdict(list)
    for f, i, b in zip(d["frame"], d["track_id"], d["bbox"]):
        by_frame[int(f)].append((int(i), b))
    return by_frame


def visualize_tracked(img_cv2, outputs, faces):
    """Same four panels as tools.vis_utils.visualize_sample_together, but skeletons and meshes are
    coloured by track_id (one render pass, per-vertex colours)."""
    depths = np.array([o["pred_cam_t"][2] for o in outputs])
    outputs = [outputs[i] for i in np.argsort(-depths)]  # far -> near

    img_kp = img_cv2.copy()
    for o in outputs:
        kp, c = o["pred_keypoints_2d"], id_color_bgr(o["track_id"])
        for a, b in MHR_LINKS:
            cv2.line(img_kp, tuple(np.round(kp[a]).astype(int)), tuple(np.round(kp[b]).astype(int)), c, 2, cv2.LINE_AA)
        for x, y in kp:
            cv2.circle(img_kp, (int(round(x)), int(round(y))), 3, c, -1, cv2.LINE_AA)
        x1, y1 = int(o["bbox"][0]), int(o["bbox"][1])
        cv2.putText(img_kp, str(o["track_id"]), (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img_kp, str(o["track_id"]), (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, c, 2, cv2.LINE_AA)

    n_v = len(outputs[0]["pred_vertices"])
    verts = np.concatenate([o["pred_vertices"] + o["pred_cam_t"] for o in outputs])
    all_faces = np.concatenate([faces + n_v * i for i in range(len(outputs))])
    colors = np.concatenate([np.tile(id_color_rgb(o["track_id"]), (n_v, 1)) for o in outputs])
    # rotation centre for the side view: the two people closest to the camera (as in vis_utils)
    center = (verts[-2 * n_v:].max(0) + verts[-2 * n_v:].min(0)) / 2
    renderer = Renderer(focal_length=outputs[0]["focal_length"], faces=all_faces)
    kw = dict(mesh_base_color=LIGHT_BLUE, scene_bg_color=(1, 1, 1), vertex_colors=colors)
    img_mesh = renderer(verts - center, center, img_cv2.copy(), **kw) * 255
    img_side = renderer(verts - center, center, np.ones_like(img_cv2) * 255, side_view=True, **kw) * 255
    return np.concatenate([img_cv2, img_kp, img_mesh, img_side], axis=1)


def main(args):
    device = torch.device("cuda")
    with bench.stage("load"):
        model, model_cfg = load_sam_3d_body(args.checkpoint_path, device=device, mhr_path=args.mhr_path)

        from tools.build_detector import HumanDetector
        from tools.build_fov_estimator import FOVEstimator

        human_detector = HumanDetector(name="vitdet", device=device, path="")
        fov_estimator = FOVEstimator(name="moge2", device=device)
    estimator = SAM3DBodyEstimator(
        sam_3d_body_model=model,
        model_cfg=model_cfg,
        human_detector=human_detector,
        human_segmentor=None,
        fov_estimator=fov_estimator,
    )

    os.makedirs(args.output_folder, exist_ok=True)
    for video in args.videos:
        name = os.path.splitext(os.path.basename(video))[0]
        with bench.stage("read_frames"):
            if args.stream:
                frames = VideoFrames(video, args.max_frames)
                fps = frames.fps
            else:
                frames, fps = read_frames(video)
        if args.max_frames > 0 and not args.stream:
            frames = frames[: args.max_frames]
        H, W = frames[0].shape[:2]
        print(f"{name}: {len(frames)} frames, {W}x{H} @ {fps:.2f} fps")

        # One intrinsics estimate for the whole video (median over a few frames),
        # so focal length does not jitter frame to frame.
        sample_ids = np.linspace(0, len(frames) - 1, num=min(5, len(frames))).astype(int)
        with bench.stage("fov_moge2"):
            Ks = [fov_estimator.get_cam_intrinsics(frames[i][..., ::-1].copy())[0].numpy() for i in sample_ids]
        K = np.median(np.stack(Ks), axis=0)
        print(f"  estimated focal length: {K[0, 0]:.1f}px")
        cam_int = torch.tensor(K[None], dtype=torch.float32)

        vis_size = (W * 4 // 2, H // 2)
        if not args.no_render:
            vis_writer = cv2.VideoWriter(
                os.path.join(args.output_folder, f"{name}_vis.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, vis_size
            )
            overlay_writer = cv2.VideoWriter(
                os.path.join(args.output_folder, f"{name}_overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H)
            )

        tracks = None
        if args.tracks_dir:
            tracks = load_tracks(os.path.join(args.tracks_dir, f"{name}.npz"))
            print(f"  using SAM2 tracks from {args.tracks_dir}/{name}.npz")

        results = []
        for t, frame in enumerate(tqdm(frames, desc=name, total=len(frames))):
            # process_one_image expects RGB for array input
            with bench.frame(t, n_people=None if tracks is None else len(tracks[t])), \
                    bench.stage("detect+model" if tracks is None else "model"):
                if tracks is None:
                    outputs = estimator.process_one_image(
                        frame[..., ::-1].copy(), cam_int=cam_int, bbox_thr=args.bbox_thresh
                    )
                elif tracks[t]:
                    outputs = estimator.process_one_image(
                        frame[..., ::-1].copy(), bboxes=np.stack([b for _, b in tracks[t]]), cam_int=cam_int
                    )
                    for out, (track_id, _) in zip(outputs, tracks[t]):  # one output per box, same order
                        out["track_id"] = track_id
                else:
                    outputs = []
            if tracks is None and bench.frames:  # detector mode: people count known only afterwards
                bench.frames[-1] = (t, len(outputs), bench.frames[-1][2])
            if not args.no_render:
                with bench.stage("render"):
                    render_frame(frame, outputs, tracks, args, estimator, W, vis_size, overlay_writer, vis_writer)
            if args.drop_vertices:
                for out in outputs:
                    out.pop("pred_vertices", None)
            results.append(outputs)

        if not args.no_render:
            vis_writer.release()
            overlay_writer.release()
        with open(os.path.join(args.output_folder, f"{name}_results.pkl"), "wb") as f:
            pickle.dump({"fps": fps, "cam_int": K, "frames": results,
                         "tracker": "sam2" if tracks is not None else "none",
                         **({"vertices_dropped": True} if args.drop_vertices else {})}, f)
        n_people = [len(r) for r in results]
        bench.meta(num_frames=len(frames), video=name, width=W, height=H, fps=fps,
                   people_per_frame_mean=float(np.mean(n_people)), people_total=int(np.sum(n_people)))
        print(f"  persons per frame: min {min(n_people)}, mean {np.mean(n_people):.1f}, max {max(n_people)}")


def render_frame(frame, outputs, tracks, args, estimator, W, vis_size, overlay_writer, vis_writer):
    if len(outputs) == 0:
        vis = np.concatenate([frame] * 4, axis=1)
    elif tracks is not None and args.mesh_color == "id":
        vis = visualize_tracked(frame, outputs, estimator.faces)
    else:
        vis = visualize_sample_together(frame, outputs, estimator.faces)
    vis = np.clip(vis, 0, 255).astype(np.uint8)
    overlay_writer.write(vis[:, 2 * W : 3 * W])
    vis_writer.write(cv2.resize(vis, vis_size, interpolation=cv2.INTER_AREA))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--output_folder", default="./output/videos")
    parser.add_argument("--checkpoint_path", default="./checkpoints/sam-3d-body-dinov3/model.ckpt")
    parser.add_argument("--mhr_path", default="./checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt")
    parser.add_argument("--bbox_thresh", default=0.5, type=float)
    parser.add_argument("--max_frames", default=0, type=int, help="0 = all frames")
    parser.add_argument("--tracks_dir", default=None, help="SAM2 tracks (<name>.npz from ~/WHAM/WHAM/sam2_track.sh); default: per-frame detector")
    parser.add_argument("--mesh_color", default="id", choices=["id", "blue"], help="with tracks: colour meshes by track ID or light blue")
    parser.add_argument("--no_render", action="store_true", help="only the _results.pkl (timing runs)")
    parser.add_argument("--stream", action="store_true", help="long videos: decode frames on the fly, not all into RAM")
    parser.add_argument("--drop_vertices", action="store_true",
                        help="long videos: leave pred_vertices out of _results.pkl (no mesh renders from it)")
    main(parser.parse_args())
