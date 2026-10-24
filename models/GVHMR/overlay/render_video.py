# Renders GVHMR output (run_video.py) with exactly the WHAM pipeline's visualisation and pkl format, so the
# models can be compared side by side. Runs in the wham env (pytorch3d CUDA rasterizer; OpenGL/aitviewer does
# not work on this vGPU) and reuses ~/WHAM/WHAM/run_video.py's renderer, side view and keypoint drawing.
#   <out>/<name>_vis.mp4      (image | 2D keypoints | mesh overlay | side view), 2x downscaled
#   <out>/<name>_overlay.mp4  (mesh overlay only, original resolution)
#   <out>/<name>_results.pkl  (per-frame list of per-person predictions, same keys as the WHAM pkl)
import argparse
import os
import os.path as osp
import pickle
import sys
import time

import cv2
import numpy as np
from tqdm import tqdm

WHAM_DIR = osp.expanduser("~/WHAM/WHAM")
sys.path.insert(0, WHAM_DIR)
from id_colors import id_color_rgb  # noqa: E402
from run_video import SceneRenderer, draw_keypoints, side_view  # noqa: E402


def collect_frames(d, J_coco):
    """Per-frame lists of people, with the same keys as the WHAM results pkl."""
    K = d["K"]
    frames = [[] for _ in range(int(d["num_frames"]))]
    for i in range(len(d["frame"])):
        verts = d["vertices"][i]
        kp3d = J_coco @ verts
        kp2d = (kp3d @ K.T)[:, :2] / kp3d[:, 2:3]
        v2d = (verts @ K.T)[:, :2] / verts[:, 2:3]
        frames[int(d["frame"][i])].append({
            "track_id": int(d["track_id"][i]),
            "bbox": np.concatenate([v2d.min(0), v2d.max(0)]).astype(np.float32),  # projected mesh extent
            "pred_vertices": verts,                  # (6890, 3) camera coords, metres
            "pred_keypoints_3d": kp3d,               # (17, 3) COCO joints from the mesh (same regressor as WHAM)
            "pred_keypoints_2d": kp2d,               # (17, 2)
            "global_orient": d["pose"][i, :3],
            "body_pose": d["pose"][i, 3:],
            "transl": d["trans"][i],
            "betas": d["betas"][i],
            "focal_length": float(K[0, 0]),
            "segment_key": int(d["segment_key"][i]),       # track_id + 10000 * segment (split at long gaps)
            "global_orient_world": d["pose_world"][i, :3],  # GVHMR world frame (per track, gravity-aligned)
            "transl_world": d["trans_world"][i],
        })
    return frames


def main(args):
    J_coco = np.load(osp.join(WHAM_DIR, "dataset/body_models/J_regressor_coco.npy")).astype(np.float32)
    for video in args.videos:
        name = osp.splitext(osp.basename(video))[0]
        with np.load(osp.join(args.output_folder, "work", f"{name}_gvhmr.npz")) as npz:
            d = {k: npz[k] for k in npz.files}  # NpzFile re-reads an array on every access
        frames_out = collect_frames(d, J_coco)

        cap = cv2.VideoCapture(video)
        fps = cap.get(cv2.CAP_PROP_FPS)
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        t0 = time.time()
        renderer = SceneRenderer(W, H, d["K"], d["faces"], "cuda")
        vis_size = (W * 4 // 2, H // 2)
        vis_writer = cv2.VideoWriter(osp.join(args.output_folder, f"{name}_vis.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), fps, vis_size)
        overlay_writer = cv2.VideoWriter(osp.join(args.output_folder, f"{name}_overlay.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        white = np.full((H, W, 3), 255, np.uint8)
        for people in tqdm(frames_out, desc=f"{name} rendering"):
            ok, frame = cap.read()
            if not ok:
                break
            verts = [p["pred_vertices"] for p in people]
            colors = [id_color_rgb(p["track_id"]) for p in people] if args.mesh_color == "id" else None
            img_mesh = renderer(verts, frame, colors)
            img_side = renderer(side_view(verts, [v[:, 2].mean() for v in verts]), white, colors) if verts else white
            overlay_writer.write(img_mesh)
            vis = np.concatenate([frame, draw_keypoints(frame, people), img_mesh, img_side], axis=1)
            vis_writer.write(cv2.resize(vis, vis_size, interpolation=cv2.INTER_AREA))
        cap.release()
        vis_writer.release()
        overlay_writer.release()
        render_s = time.time() - t0

        with open(osp.join(args.output_folder, f"{name}_results.pkl"), "wb") as f:
            pickle.dump({"fps": fps, "cam_int": d["K"], "calib_source": str(d["calib_source"]), "tracker": "sam2",
                         "timing": {"simplevo_s": float(d["simplevo_s"]), "gvhmr_s": float(d["gvhmr_s"]), "render_s": render_s},
                         "frames": frames_out}, f)
        n = [len(p) for p in frames_out]
        print(f"{name}: persons per frame min {min(n)}, mean {np.mean(n):.1f}, max {max(n)}; render {render_s:.0f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--output_folder", default="./output/videos")
    parser.add_argument("--mesh_color", default="id", choices=["id", "blue"])
    main(parser.parse_args())
