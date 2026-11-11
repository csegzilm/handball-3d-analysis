# Projects SAM 3D Body people onto the handball court (metres) with the line-based field registration of
# ~/handball_field_registration (homography_method=lines: per-court-line U-Net + line/curve fit, wrapped in
# its HomographyStabilizer). Runs in the `handball` conda env, not sam_3d_body - see court_projection.sh.
#
# Step 1 (slow, ~3 s/frame, cached): <out>/<name>_court_H.npz - per-frame image->court homography.
# Step 1b: temporal smoothing of the homographies (court_smoothing.py: fusion through the measured floor motion
#   -> <out>/<name>_court_motion.npy, then 4 control points) + camera pose with
#   run_video.py's intrinsics -> <out>/<name>_court_cam.npz: K, raw and smoothed H, R/C per frame
#   (read by court_mesh_render.py)
# Step 2: reads <name>_results.pkl from run_video.py and writes
#   <out>/<name>_court_positions.csv  frame, person, track_id, court x/y (m), on_court, homography_stale
#   <out>/<name>_court.mp4            camera frame with the projected court lines | top-down court diagram
# Court frame: origin at a court corner, x along the 40 m sideline, y along the 20 m goal line.
import argparse
import csv
import os
import pickle

import cv2
import numpy as np
import torch
from tqdm import tqdm

from handball.field_registration.court_diagram import draw_court_background, world_to_canvas_px
from handball.field_registration.court_lines import LINE_CLASSES, _world_to_image_matrix, project_polyline
from handball.field_registration.homography import HomographyResult, project_points
from handball.field_registration.line_registration import LineRegisterFrame
from handball.field_registration.models.keypoint.eval_utils import load_checkpoint_for_eval
from handball.field_registration.models.segmentation.unet import UnetCourtSegmenter
from handball.field_registration.registrar import HomographyStabilizer

from court_smoothing import floor_motion, smooth_homographies
from court_track_smoothing import sole_point
from tools.id_colors import id_color_bgr

# MHR70 foot keypoints on the floor: big toe, small toe, heel of each foot (sam_3d_body/metadata/mhr70.py).
FOOT_KEYPOINTS = [15, 16, 17, 18, 19, 20]
COURT_LENGTH_M, COURT_WIDTH_M = 40.0, 20.0
TEXTURE_PPM = 50  # floor texture resolution for court_mesh_render.py


def compute_homographies(video, line_ckpt, min_inlier_ratio, max_hold_frames):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 12 = background + court_lines.LINE_CLASSES, as configs/model/segmentation/unet_lines.yaml
    line_model = load_checkpoint_for_eval(
        UnetCourtSegmenter(backbone="resnet34", encoder_weights=None, num_classes=12), line_ckpt, device
    )
    registrar = HomographyStabilizer(
        LineRegisterFrame(line_model, line_img_size=(512, 512), device=device),
        min_inlier_ratio=min_inlier_ratio,
        max_hold_frames=max_hold_frames,
    )

    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    Hs, stale, inlier_ratio = [], [], []
    for _ in tqdm(range(n), desc="court homography"):
        ok, frame = cap.read()
        if not ok:
            break
        res: HomographyResult = registrar.register(frame[..., ::-1].copy())
        Hs.append(res.matrix if res.ok else np.full((3, 3), np.nan))
        stale.append(res.stale)
        inlier_ratio.append(res.inlier_ratio)
    cap.release()
    return {"H": np.stack(Hs), "stale": np.array(stale), "inlier_ratio": np.array(inlier_ratio)}


def foot_point(person):
    return sole_point(person["pred_keypoints_2d"][FOOT_KEYPOINTS])


def project_people(results, court, on_court_margin_m):
    rows = []
    for t, people in enumerate(results["frames"]):
        H = court["H"][t] if t < len(court["H"]) else None
        if H is None or not np.all(np.isfinite(H)) or not people:
            continue
        xy = project_points(H, np.stack([foot_point(p) for p in people]))
        for i, (p, (x, y)) in enumerate(zip(people, xy)):
            on_court = (-on_court_margin_m <= x <= COURT_LENGTH_M + on_court_margin_m) and (
                -on_court_margin_m <= y <= COURT_WIDTH_M + on_court_margin_m
            )
            rows.append(dict(frame=t, person=i, track_id=p.get("track_id", -1), x_m=float(x), y_m=float(y),
                             on_court=int(on_court), homography_stale=int(court["stale"][t])))
    return rows


def draw_court_lines(frame, H, color):
    world_to_image = _world_to_image_matrix(H)
    for line_class in LINE_CLASSES:
        for polyline in line_class.polylines:
            for pts, _ in project_polyline(world_to_image, polyline, frame.shape[:2]):
                cv2.polylines(frame, [np.round(pts).astype(np.int32)], False, color, 2, cv2.LINE_AA)


def render(video, court, rows, out_path, ppm, margin_m):
    by_frame = {}
    for r in rows:
        by_frame.setdefault(r["frame"], []).append(r)
    background = draw_court_background(ppm=ppm, margin_m=margin_m)
    bh, bw = background.shape[:2]

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, Hh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cam_w = round(W * bh / Hh)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (cam_w + bw, bh))
    t = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        H = court["H"][t] if t < len(court["H"]) else np.full((3, 3), np.nan)
        stale = bool(court["stale"][t]) if t < len(court["stale"]) else False
        topdown = background.copy()
        if np.all(np.isfinite(H)):
            draw_court_lines(frame, H, (0, 165, 255) if stale else (0, 255, 255))
        for r in by_frame.get(t, []):
            tid = r["track_id"]
            color = id_color_bgr(tid) if tid >= 0 else (60, 170, 235)
            px, py = world_to_canvas_px((r["x_m"], r["y_m"]), ppm, margin_m)
            if 0 <= px < bw and 0 <= py < bh:
                cv2.circle(topdown, (px, py), 7, color, -1, cv2.LINE_AA)
                cv2.circle(topdown, (px, py), 7, (20, 20, 20), 1, cv2.LINE_AA)
                if tid >= 0:
                    cv2.putText(topdown, str(tid), (px + 8, py - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                                (255, 255, 255), 1, cv2.LINE_AA)
        label = "no homography" if not np.all(np.isfinite(H)) else ("STALE H" if stale else "")
        if label:
            cv2.putText(topdown, label, (10, bh - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 235), 2, cv2.LINE_AA)
        writer.write(np.concatenate([cv2.resize(frame, (cam_w, bh), interpolation=cv2.INTER_AREA), topdown], axis=1))
        t += 1
    cap.release()
    writer.release()


def main(args):
    os.makedirs(args.output_folder, exist_ok=True)
    for video in args.videos:
        name = os.path.splitext(os.path.basename(video))[0]
        h_path = os.path.join(args.output_folder, f"{name}_court_H.npz")
        if os.path.exists(h_path) and not args.recompute:
            court = dict(np.load(h_path))
            print(f"{name}: cached homographies from {h_path}")
        else:
            court = compute_homographies(video, args.line_checkpoint, args.min_inlier_ratio, args.max_hold_frames)
            np.savez(h_path, **court)
        fitted = np.all(np.isfinite(court["H"]), axis=(1, 2))
        print(f"  homography: {fitted.mean():.1%} of frames, stale {court['stale'].mean():.1%}")
        if args.homography_only:
            continue

        results_path = os.path.join(args.results_folder, f"{name}_results.pkl")
        with open(results_path, "rb") as f:
            results = pickle.load(f)

        # Step 1b: smooth; camera pose with the same intrinsics run_video.py gave SAM 3D Body.
        cap = cv2.VideoCapture(video)
        image_size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        cap.release()
        K = np.asarray(results["cam_int"], dtype=np.float64)
        motion = None
        if args.window_sigma > 0:
            motion_path = os.path.join(args.output_folder, f"{name}_court_motion.npy")
            if os.path.exists(motion_path) and not args.recompute:
                motion = np.load(motion_path)
            else:
                boxes = {t: [p["bbox"] for p in people] for t, people in enumerate(results["frames"])}
                motion = floor_motion(video, court["H"], boxes)
                np.save(motion_path, motion)
            print(f"  floor motion measured on {np.isfinite(motion[:, 0, 0]).mean():.1%} of frame pairs")
        cam = smooth_homographies(court["H"], image_size, sigma=args.smooth_sigma, K=K, motion=motion,
                                  window_sigma=args.window_sigma, motion_sigma_px=args.motion_sigma_px)
        # The court diagram goes along as the floor texture of court_mesh_render.py (sam_3d_body env, no handball).
        texture = draw_court_background(ppm=TEXTURE_PPM, margin_m=args.margin_m)
        np.savez(os.path.join(args.output_folder, f"{name}_court_cam.npz"), K=K, H_raw=court["H"],
                 court_texture=texture[..., ::-1], texture_margin_m=args.margin_m, **cam)
        print(f"  homography smoothing (sigma {args.smooth_sigma} frames): {cam['outlier'].sum()} outlier frames, "
              f"{cam['valid'].mean():.1%} frames with a pose, camera at {np.round(np.nanmedian(cam['C'], 0), 2)} m")
        if not args.raw_homography:
            court = dict(court, H=cam["H"])
        rows = project_people(results, court, args.on_court_margin_m)
        csv_path = os.path.join(args.output_folder, f"{name}_court_positions.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["frame"])
            writer.writeheader()
            writer.writerows(rows)
        n_on = sum(r["on_court"] for r in rows)
        print(f"  {len(rows)} person-frames projected, {n_on} on court -> {csv_path}")

        if not args.no_render:
            out_path = os.path.join(args.output_folder, f"{name}_court.mp4")
            render(video, court, rows, out_path, args.ppm, args.margin_m)
            print(f"  -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--results_folder", default="./output/videos_sam2", help="where run_video.py wrote <name>_results.pkl")
    parser.add_argument("--output_folder", default="./output/court")
    parser.add_argument("--line_checkpoint",
                        default="/data/models/segmentation_unet_lines/resnet34_court_lines_v1/best.pth")
    parser.add_argument("--min_inlier_ratio", default=0.3, type=float, help="HomographyStabilizer trust gate")
    parser.add_argument("--max_hold_frames", default=15, type=int, help="frames to hold the last trusted homography")
    parser.add_argument("--on_court_margin_m", default=1.0, type=float, help="on_court tolerance outside the 40x20 m lines")
    parser.add_argument("--ppm", default=20, type=int, help="top-down diagram pixels per metre")
    parser.add_argument("--margin_m", default=5.0, type=float, help="top-down diagram margin around the court")
    parser.add_argument("--recompute", action="store_true", help="ignore cached <name>_court_H.npz")
    parser.add_argument("--no_render", action="store_true")
    parser.add_argument("--homography_only", action="store_true", help="only step 1 (no results pkl needed)")
    parser.add_argument("--window_sigma", default=80.0, type=float,
                        help="frames: fuse each frame's homography from the fits around it through the measured floor "
                             "motion (removes slow wander); 0 = off")
    parser.add_argument("--motion_sigma_px", default=20.0, type=float,
                        help="fusion weight falls off with the image motion between two frames (px): long window for a "
                             "still camera, a few frames during a fast pan")
    parser.add_argument("--smooth_sigma", default=4.0, type=float,
                        help="Gaussian sigma (frames) of the homography smoothing; 0 = outlier rejection only")
    parser.add_argument("--raw_homography", action="store_true",
                        help="project with the raw per-frame homographies instead of the smoothed ones")
    main(parser.parse_args())
