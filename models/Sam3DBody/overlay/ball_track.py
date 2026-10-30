"""One ball trajectory from the SAM 3 video-mode objects (ball_sam3.py --video).

1. Off-court candidates are dropped (centre projected with the court homography, --margin_m).
2. A dynamic program picks at most one candidate per frame: it rewards detections (by score),
   penalises missing frames, and forbids jumps faster than --vmax (image px per frame, relative to
   the frame height) over the frames between them. ID changes cost a little, so it prefers
   staying on one SAM 3 object.
3. Gaps up to --max_interp frames are filled linearly; longer gaps stay empty.

Writes output/ball/<video>_ball_track.csv, _ball_track.mp4 (with a short trail) and _ball_track_stats.json.
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np

COURT_LENGTH_M, COURT_WIDTH_M = 40.0, 20.0


def to_court(H, x, y):
    return cv2.perspectiveTransform(np.array([[[x, y]]], dtype=np.float64), H)[0, 0]


def best_path(cands, n_frames, img_h, args):
    """cands: list of (frame, x, y, score, obj_id). Returns the chosen candidate indices in frame order."""
    order = sorted(range(len(cands)), key=lambda k: cands[k][0])
    vmax = args.vmax * img_h
    slack = args.slack * img_h
    cost = np.full(len(cands), np.inf)
    prev = np.full(len(cands), -1)
    by_frame = {}
    for k in order:
        by_frame.setdefault(cands[k][0], []).append(k)
    for k in order:
        t, x, y, s, i = cands[k]
        node = -args.det_reward * s
        cost[k] = node + args.gap_cost * t  # start of the path: the frames before it count as missing
        for dt in range(1, t + 1):
            for j in by_frame.get(t - dt, []):
                _, xj, yj, _, ij = cands[j]
                dist = np.hypot(x - xj, y - yj)
                if dt <= args.max_gap and dist <= vmax * dt + slack:
                    c = cost[j] + node + args.gap_cost * (dt - 1) + args.motion_cost * dist / (vmax * dt) \
                        + (args.id_switch_cost if i != ij else 0.0)
                elif dt >= args.reacquire_gap:  # ball unseen long enough to be anywhere: pick it up again
                    c = cost[j] + node + args.gap_cost * (dt - 1) + args.reacquire_cost
                else:
                    continue
                if c < cost[k]:
                    cost[k], prev[k] = c, j
    if not len(cands):
        return []
    end_cost = np.array([cost[k] + args.gap_cost * (n_frames - 1 - cands[k][0]) for k in range(len(cands))])
    k = int(np.argmin(end_cost))
    path = []
    while k >= 0:
        path.append(k)
        k = prev[k]
    return path[::-1]


def main(args):
    for video in args.videos:
        name = os.path.splitext(os.path.basename(video))[0]
        d = np.load(os.path.join(args.ball_folder, f"{name}_sam3_{args.prompt}_video.npz"))
        rows, frame_ids = d["rows"], d["frame_ids"]  # frame, obj_id, x1, y1, x2, y2, score, cx, cy, area
        Hs = np.load(os.path.join(args.court_folder, f"{name}_court_H.npz"))["H"]
        cap = cv2.VideoCapture(video)
        fps = cap.get(cv2.CAP_PROP_FPS)
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Per-frame evidence: the video-mode score is constant per object, so a tracker stuck on a white shoe
        # keeps its score. The frame-mode run (ball_sam3.py without --video) scores every frame on its own.
        fpath = os.path.join(args.ball_folder, f"{name}_sam3_{args.prompt}.npz")
        frame_rows = np.load(fpath)["rows"] if os.path.exists(fpath) else None
        if frame_rows is None:
            print(f"  no {fpath}: using the per-object video score only")

        def frame_score(t, x, y):
            c = frame_rows[frame_rows[:, 0] == t]
            near = np.hypot(c[:, 6] - x, c[:, 7] - y) < args.match_px
            return float(c[near, 5].max()) if near.any() else 0.0

        fs = np.array([frame_score(int(r[0]), r[7], r[8]) for r in rows]) if frame_rows is not None else None

        def confirmed(k):
            """A video object stuck on something else (e.g. a white shoe) gets no frame-mode support for long."""
            if fs is None:
                return True
            same = (rows[:, 1] == rows[k, 1]) & (np.abs(rows[:, 0] - rows[k, 0]) <= args.evidence_window)
            return (fs[same] > args.evidence_score).sum() >= args.evidence_min

        cands, off, ghost = [], 0, 0
        m = args.margin_m
        for k, r in enumerate(rows):
            t = int(r[0])
            cx, cy = to_court(Hs[t], r[7], r[8])
            if not (-m <= cx <= COURT_LENGTH_M + m and -m <= cy <= COURT_WIDTH_M + m):
                off += 1
                continue
            if not confirmed(k):
                ghost += 1
                continue
            s = float(r[6]) if fs is None else fs[k] + args.obj_score_weight * float(r[6])
            cands.append((t, float(r[7]), float(r[8]), s, int(r[1])))
        path = best_path(cands, n_frames, H, args)

        track = {}  # frame -> (x, y, source, obj_id, score)
        for k in path:
            t, x, y, s, i = cands[k]
            track[t] = (x, y, "det", i, s)
        chosen = sorted(track)
        for a, b in zip(chosen, chosen[1:]):
            if 1 < b - a <= args.max_interp + 1:
                for t in range(a + 1, b):
                    w = (t - a) / (b - a)
                    track[t] = ((1 - w) * track[a][0] + w * track[b][0], (1 - w) * track[a][1] + w * track[b][1],
                                "interp", -1, 0.0)

        out_csv = os.path.join(args.ball_folder, f"{name}_ball_track.csv")
        with open(out_csv, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["frame", "x_px", "y_px", "court_x_m", "court_y_m", "source", "sam3_obj_id", "score"])
            for t in range(n_frames):
                if t in track:
                    x, y, src, i, s = track[t]
                    cx, cy = to_court(Hs[t], x, y)
                    wr.writerow([t, f"{x:.1f}", f"{y:.1f}", f"{cx:.2f}", f"{cy:.2f}", src, i, f"{s:.3f}"])
                else:
                    wr.writerow([t, "", "", "", "", "none", "", ""])

        if not args.no_video:
            writer = cv2.VideoWriter(os.path.join(args.ball_folder, f"{name}_ball_track.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
            cand_by_t = {}
            for c in cands:
                cand_by_t.setdefault(c[0], []).append(c)
            for t in range(n_frames):
                ok, f = cap.read()
                if not ok:
                    break
                for c in cand_by_t.get(t, []):  # all on-court candidates: thin grey
                    cv2.circle(f, (int(c[1]), int(c[2])), 14, (160, 160, 160), 1, cv2.LINE_AA)
                trail = [track[u][:2] for u in range(max(0, t - args.trail), t + 1) if u in track]
                for p, q in zip(trail, trail[1:]):
                    cv2.line(f, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), (0, 200, 255), 2, cv2.LINE_AA)
                if t in track:
                    x, y, src, _, _ = track[t]
                    c = (0, 255, 255) if src == "det" else (255, 120, 0)  # yellow: detection, blue: interpolated
                    cv2.circle(f, (int(x), int(y)), 16, c, 2, cv2.LINE_AA)
                label = track[t][2] if t in track else "no ball"
                cv2.putText(f, f"{t}  {label}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
                writer.write(f)
            writer.release()
        cap.release()

        src = [track[t][2] if t in track else "none" for t in range(n_frames)]
        ids = [track[t][3] for t in chosen]
        stats = {"video": name, "frames": n_frames, "candidates": int(len(rows)), "off_court_dropped": off,
                 "unconfirmed_dropped": ghost,
                 "on_court_candidates": len(cands), "det_frames": src.count("det") / n_frames,
                 "interp_frames": src.count("interp") / n_frames, "none_frames": src.count("none") / n_frames,
                 "candidate_frames": len({c[0] for c in cands}) / n_frames,
                 "sam3_ids_used": sorted({int(i) for i in ids}),
                 "id_switches": int(sum(a != b for a, b in zip(ids, ids[1:]))),
                 "params": {k: v for k, v in vars(args).items() if k not in ("videos",)}}
        with open(os.path.join(args.ball_folder, f"{name}_ball_track_stats.json"), "w") as fh:
            json.dump(stats, fh, indent=2)
        print(json.dumps({k: v for k, v in stats.items() if k != "params"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--ball_folder", default="./output/ball", help="ball_sam3.py --video output")
    parser.add_argument("--court_folder", default="./output/court", help="court_projection.py output (<name>_court_H.npz)")
    parser.add_argument("--prompt", default="ball")
    parser.add_argument("--margin_m", default=3.0, type=float, help="off-court cut (a ball in the air projects beyond its floor point)")
    parser.add_argument("--vmax", default=0.06, type=float, help="max ball speed, frame heights per frame")
    parser.add_argument("--slack", default=0.02, type=float, help="extra allowed jump, frame heights")
    parser.add_argument("--max_gap", default=45, type=int, help="frames a path may skip between two detections")
    parser.add_argument("--reacquire_gap", default=10, type=int, help="after this many unseen frames the ball may reappear anywhere")
    parser.add_argument("--reacquire_cost", default=3.0, type=float)
    parser.add_argument("--det_reward", default=2.0, type=float)
    parser.add_argument("--gap_cost", default=1.0, type=float, help="per missing frame")
    parser.add_argument("--motion_cost", default=0.5, type=float, help="x jump / allowed jump")
    parser.add_argument("--id_switch_cost", default=0.5, type=float)
    parser.add_argument("--match_px", default=12.0, type=float, help="frame-mode detection this close to a video object counts as evidence")
    parser.add_argument("--obj_score_weight", default=0.2, type=float, help="weight of the per-object video score next to the frame-mode score")
    parser.add_argument("--evidence_window", default=15, type=int, help="frames on each side checked for frame-mode support")
    parser.add_argument("--evidence_score", default=0.15, type=float)
    parser.add_argument("--evidence_min", default=2, type=int, help="supported frames needed in the window, else the candidate is a ghost")
    parser.add_argument("--max_interp", default=15, type=int, help="fill gaps up to this many frames linearly")
    parser.add_argument("--trail", default=15, type=int)
    parser.add_argument("--no_video", action="store_true")
    main(parser.parse_args())
