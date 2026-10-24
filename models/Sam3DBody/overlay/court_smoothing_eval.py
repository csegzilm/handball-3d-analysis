# Validates court_smoothing.py on a video with ground truth (tatabanya_teszt of ~/handball_field_registration):
# raw line homographies vs. smoothed with several sigmas. Ground-truth boxes are used as the detections, so the
# position error is the homography's alone (foot point = box bottom centre, as handball.eval.pipeline_metrics).
# Runs in the `handball` env:
#   ./court_projection.sh --videos <video> --output_folder <dir> --homography_only   # raw H, ~20 min
#   PYTHONPATH=. ~/miniconda3/envs/handball/bin/python court_smoothing_eval.py --homographies <dir>/test_video_court_H.npz
import argparse
import json

import cv2
import numpy as np
import supervision as sv

import os

from court_smoothing import _project, control_points, floor_motion, smooth_homographies
from handball.eval.pipeline_metrics import FrameGroundTruth, evaluate_homography_smoothness, evaluate_pipeline_positions
from handball.field_registration.homography import HomographyResult
from handball.pipeline.export import load_mot_txt


def jitter_cm(Hs, image_size):
    """Mean |second difference| (cm) of the four control points' court positions - frame-to-frame shake that a
    smooth camera motion doesn't produce."""
    P = np.stack([_project(H, control_points(image_size))[0] for H in Hs])
    acc = np.linalg.norm(P[2:] - 2 * P[1:-1] + P[:-2], axis=2).mean(axis=1)
    return float(np.nanmean(acc) * 100)


def main(args):
    raw = dict(np.load(args.homographies))["H"]
    cap = cv2.VideoCapture(args.video)
    image_size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()

    gt_frames = load_mot_txt(args.gt_mot)
    with open(args.ground_truth) as f:
        ground_truth = [FrameGroundTruth(frame_idx=int(g["frame_idx"]),
                                         world_positions={int(k): tuple(v) for k, v in g["world_positions"].items()})
                        for g in json.load(f)]
    # Ground-truth boxes as detections ([x, y, w, h] -> xyxy), tracker ids = GT ids.
    detections = {}
    for t, boxes in gt_frames.items():
        xyxy = np.array([[x, y, x + w, y + h] for _, (x, y, w, h) in boxes], dtype=np.float32)
        detections[t] = sv.Detections(xyxy=xyxy, tracker_id=np.array([tid for tid, _ in boxes]))

    variants = [("raw", raw)]
    for sigma in args.sigmas:
        variants.append((f"smoothed sigma={sigma:g}", smooth_homographies(raw, image_size, sigma=sigma)["H"]))
    motion_path = args.homographies.replace("_court_H.npz", "_court_motion.npy")
    if os.path.exists(motion_path):
        motion = np.load(motion_path)
    else:
        boxes = {t: [[x, y, x + w, y + h] for _, (x, y, w, h) in b] for t, b in gt_frames.items()}
        motion = floor_motion(args.video, raw, boxes)
        np.save(motion_path, motion)
    for ws in args.window_sigmas:
        variants.append((f"motion-fused window={ws:g}, sigma=4",
                         smooth_homographies(raw, image_size, sigma=4.0, motion=motion, window_sigma=ws)["H"]))

    rows = []
    for name, Hs in variants:
        homographies = {t: HomographyResult(matrix=H if np.all(np.isfinite(H)) else None) for t, H in enumerate(Hs)}
        pos = evaluate_pipeline_positions(detections, homographies, ground_truth, gt_frames)
        smooth = evaluate_homography_smoothness(homographies, *image_size)
        dev = np.linalg.norm(np.stack([_project(H, control_points(image_size))[0] for H in Hs])
                             - np.stack([_project(H, control_points(image_size))[0] for H in raw]), axis=2)
        rows.append(dict(variant=name, match_rate=pos["match_rate"], median_m=pos["median_position_error_m"],
                         mean_m=pos["mean_position_error_m"], p95_m=pos["p95_position_error_m"],
                         corner_jitter_m=smooth["mean_jitter_m"], control_point_jitter_cm=jitter_cm(Hs, image_size),
                         dev_from_raw_cm=float(np.nanmean(dev) * 100)))
    keys = list(rows[0])
    print("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys))
    for r in rows:
        print("| " + " | ".join(f"{r[k]:.3f}" if isinstance(r[k], float) else str(r[k]) for k in keys) + " |")


if __name__ == "__main__":
    tb = "/data/hungarian_vids/tatabanya_teszt"
    parser = argparse.ArgumentParser()
    parser.add_argument("--homographies", required=True, help="<name>_court_H.npz from court_projection.py")
    parser.add_argument("--video", default=f"{tb}/test_video.mp4")
    parser.add_argument("--gt_mot", default=f"{tb}/pipeline_eval/gt_mot.txt")
    parser.add_argument("--ground_truth", default=f"{tb}/pipeline_eval/ground_truth.json")
    parser.add_argument("--sigmas", nargs="+", type=float, default=[0, 2, 4, 8])
    parser.add_argument("--window_sigmas", nargs="+", type=float, default=[10, 20, 40, 80],
                        help="motion-fused variants (floor_motion is cached next to --homographies)")
    main(parser.parse_args())
