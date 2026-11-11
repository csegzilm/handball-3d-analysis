# Drops the SAM2 track boxes of people off the court (bench, table, staff) before SAM 3D Body, so run_video.py
# does not spend time on them (~30% of the boxes on tatabanya). Runs in the `handball` env, see
# track_court_filter.sh. Needs the per-frame homography (court_projection.sh --homography_only, cached in
# <court>/<name>_court_H.npz; it is needed by court_projection.py later anyway).
#
# Position: bottom centre of the SAM2 box through the frame's homography (the 3DB foot point does not exist yet).
# Off the court: more than --sideline_margin_m beyond a sideline or --goalline_margin_m beyond a goal line,
# decided per frame as the moving majority over 1 s of the track (as team_classify.py), so a substitute who walks
# off is dropped only from then on. The margins are wider than team_classify.py's 0.1 m / 1 m because the box
# bottom is coarser than the 3DB foot: on the tatabanya GT the farthest annotated player box reaches 0.59 m beyond
# a sideline (0.6 m drops none, 0.8 m leaves a safety step); the bench sits ~1 m behind the line, so above ~0.9 m
# almost nothing is dropped. team_classify.py still applies its own 0.1 m / 1 m rule to what is left.
#
# Output: <output_folder>/<name>.npz, the same fields as sam2_track.py's (rows filtered), read by
# run_video.py --tracks_dir and every later step (team_classify.py --tracks_dir, pipeline_eval.py --tracks_dir).
import argparse
import os
from collections import defaultdict

import cv2
import numpy as np

COURT_LENGTH_M, COURT_WIDTH_M = 40.0, 20.0


def on_court_mask(frames, track_ids, boxes, H, fps, sideline_margin, goalline_margin, window_s):
    foot = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], axis=1)
    xy = np.full_like(foot, np.nan, dtype=np.float64)
    for t in np.unique(frames):
        rows = np.where(frames == t)[0]
        xy[rows] = cv2.perspectiveTransform(foot[rows].astype(np.float64).reshape(-1, 1, 2), H[t]).reshape(-1, 2)
    on = ((xy[:, 0] >= -goalline_margin) & (xy[:, 0] <= COURT_LENGTH_M + goalline_margin)
          & (xy[:, 1] >= -sideline_margin) & (xy[:, 1] <= COURT_WIDTH_M + sideline_margin)).astype(float)
    keep = np.zeros(len(frames), bool)
    half = int(round(window_s * fps)) // 2
    per_track = defaultdict(list)
    for r, i in enumerate(track_ids):
        per_track[i].append(r)
    for rows in per_track.values():
        rows = sorted(rows, key=lambda r: frames[r])
        vals = on[rows]
        for j, r in enumerate(rows):
            keep[r] = vals[max(0, j - half): j + half + 1].mean() >= 0.5
    return keep


def main(args):
    os.makedirs(args.output_folder, exist_ok=True)
    for video in args.videos:
        name = os.path.splitext(os.path.basename(video))[0]
        d = dict(np.load(os.path.join(args.tracks_dir, f"{name}.npz")))
        H = np.load(os.path.join(args.court_folder, f"{name}_court_H.npz"))["H"]
        keep = on_court_mask(d["frame"], d["track_id"], d["bbox"], H, float(d["fps"]),
                             args.sideline_margin_m, args.goalline_margin_m, args.court_window_s)
        n = len(keep)
        for k in ("frame", "track_id", "bbox", "det_score", "area"):
            d[k] = d[k][keep]
        np.savez(os.path.join(args.output_folder, f"{name}.npz"), **d)
        gone = len(set(np.unique(np.load(os.path.join(args.tracks_dir, f"{name}.npz"))["track_id"])) - set(np.unique(d["track_id"])))
        print(f"{name}: kept {keep.sum()}/{n} boxes, dropped {n - keep.sum()} ({(n - keep.sum()) / n:.0%}) off the court; "
              f"{gone} tracks never on the court removed -> {args.output_folder}/{name}.npz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--tracks_dir", default="./tracks", help="sam2_track.py output")
    parser.add_argument("--court_folder", default="./output/court", help="<name>_court_H.npz from court_projection.sh --homography_only")
    parser.add_argument("--output_folder", default="./tracks_on_court")
    parser.add_argument("--sideline_margin_m", default=0.8, type=float, help="beyond a sideline by more than this: dropped")
    parser.add_argument("--goalline_margin_m", default=1.5, type=float, help="beyond a goal line by more than this: dropped")
    parser.add_argument("--court_window_s", default=1.0, type=float, help="moving majority over this long a window of the track")
    main(parser.parse_args())
