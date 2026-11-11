# Render: jersey number over every player, team kit colour per team (same colours and roles as team_classify.py's
# _teams.mp4: the two teams in their kit colours, goalkeepers marked GK, everyone else grey).
#
# With a lineup (jersey_track_fix.py --lineup) unknown players show their free lineup numbers ("12/65?"), and
# --names adds the player's family name.
#
# Inputs  <video>, <tracks_dir>/<name>.npz (jersey_track_fix.py output: track_id + orig_track_id),
#         <tracks_dir>/<name>_jersey.csv (number per final track), <teams_folder>/<name>_teams_frames.csv (+ _kits.json)
# Output  <output_folder>/<name>_jersey.mp4
import argparse
import csv
import json
import os
from collections import defaultdict

import cv2
import numpy as np


def draw_label(frame, text, x, y, colour, scale):
    """Number on a filled tag in the team colour, black or white text by the tag's brightness."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    pad = max(2, int(3 * scale))
    x1 = int(np.clip(x - tw / 2 - pad, 0, frame.shape[1] - tw - 2 * pad))
    y2 = int(max(y, th + base + 2 * pad))
    y1 = y2 - th - base - 2 * pad
    b, g, r = colour
    ink = (0, 0, 0) if 0.114 * b + 0.587 * g + 0.299 * r > 110 else (255, 255, 255)
    cv2.rectangle(frame, (x1, y1), (x1 + tw + 2 * pad, y2), colour, -1)
    cv2.rectangle(frame, (x1, y1), (x1 + tw + 2 * pad, y2), (0, 0, 0), 1)
    cv2.putText(frame, text, (x1 + pad, y2 - base - pad + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, ink, 2, cv2.LINE_AA)


def main(args):
    os.makedirs(args.output_folder, exist_ok=True)
    for video in args.videos:
        name = os.path.splitext(os.path.basename(video))[0]
        d = np.load(os.path.join(args.tracks_dir, f"{name}.npz"))
        number = {}
        with open(os.path.join(args.tracks_dir, f"{name}_jersey.csv")) as f:
            for r in csv.DictReader(f):
                num = r["number"]
                if num and args.names and r.get("name"):
                    num += " " + r["name"].split()[0]  # family name first on Hungarian sheets
                elif not num and r.get("candidates"):
                    num = r["candidates"] + "?"  # lineup exclusion left only these numbers
                number[int(r["track_id"])] = num
        frame_info = {}  # (frame, orig id) -> (team of the track, per-frame role)
        with open(os.path.join(args.teams_folder, f"{name}_teams_frames.csv")) as f:
            for r in csv.DictReader(f):
                frame_info[(int(r["frame"]), int(r["track_id"]))] = (int(r["team_track"]), r["role"])
        with open(os.path.join(args.teams_folder, f"{name}_teams_kits.json")) as f:
            kit = {int(k): tuple(v) for k, v in json.load(f).items()}

        by_frame = defaultdict(list)
        for t, tid, orig, box in zip(d["frame"], d["track_id"], d["orig_track_id"], d["bbox"]):
            by_frame[int(t)].append((int(tid), int(orig), box))

        cap = cv2.VideoCapture(video)
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        out = os.path.join(args.output_folder, f"{name}_jersey.mp4")
        writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        scale = 0.55 * H / 720
        t = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            for tid, orig, box in by_frame.get(t, []):
                team, role = frame_info.get((t, orig), (-1, "other"))
                x1, y1, x2, y2 = (int(v) for v in box)
                num = number.get(tid, "")
                if role in ("player", "goalkeeper") and team in kit:
                    colour = kit[team]
                    text = (num or "?") + (" GK" if role == "goalkeeper" else "")
                else:
                    colour = (128, 128, 128)
                    text = num  # bench / staff / referees: number only if they have one
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
                cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
                if text:
                    draw_label(frame, text, (x1 + x2) / 2, y1 - 3, colour, scale)
            writer.write(frame)
            t += 1
        cap.release()
        writer.release()
        print(f"{name}: {t} frames -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--videos", nargs="+", required=True)
    p.add_argument("--tracks_dir", default="./tracks_jersey")
    p.add_argument("--teams_folder", default="./output/teams")
    p.add_argument("--output_folder", default="./output/jersey")
    p.add_argument("--names", action="store_true", help="add the family name from the lineup to the number")
    main(p.parse_args())
