# Mesh overlay coloured by team: the SAM 3D Body meshes of run_video.py (--tracks_dir) drawn on the video, each
# person in the colour of the team team_classify.py gave them in that frame.
# Runs in the sam_3d_body env (pyrender + OSMesa) - see team_overlay.sh.
#
# Inputs per video <name>:
#   <results_folder>/<name>_results.pkl   run_video.py --tracks_dir: meshes, camera translation, focal length
#   <teams_folder>/<name>_teams_frames.csv, <name>_teams_kits.json   team_classify.py
# Colours (none fixed per video): each team in its own kit colour as measured on this video by team_classify.py,
# brightened if dark so a dark kit does not render as a black blob; referees / unclear ("other") yellow.
# People off the court in that frame get no mesh, only a grey "side" label: the renderer's lighting turned
# even a dark grey mesh light grey, which looked like a white kit.
# Output: <teams_folder>/<name>_teams_overlay.mp4
import argparse
import colorsys
import csv
import json
import os
import pickle

os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")  # EGL does not work on this vGPU

import cv2
import numpy as np
from tqdm import tqdm

from court_mesh_render import load_faces
from sam_3d_body.visualization.renderer import Renderer

OTHER_RGB = (1.0, 0.85, 0.1)
SIDELINE_RGB = (0.5, 0.5, 0.5)  # label only
ROLE_TEXT = {"player": "", "goalkeeper": " GK"}


def display_rgb(kit_bgr, min_value=0.6):
    """Kit colour as RGB floats, with brightness raised to min_value (hue and saturation kept)."""
    h, s, v = colorsys.rgb_to_hsv(*(c / 255 for c in kit_bgr[::-1]))
    return colorsys.hsv_to_rgb(h, min(1.0, s * 1.3), max(v, min_value))


def load_roles(path):
    """(frame, track_id) -> (team of the track, role in that frame)."""
    with open(path) as f:
        return {(int(r["frame"]), int(r["track_id"])): (int(r["team_track"]), r["role"]) for r in csv.DictReader(f)}


def person_style(team, role, team_rgb):
    if role in ("player", "goalkeeper") and team in team_rgb:
        return team_rgb[team], f"T{team}{ROLE_TEXT[role]}"
    if role == "sideline":
        return SIDELINE_RGB, "side"
    return OTHER_RGB, "?"


def draw_legend(img, team_rgb, kits):
    y = 30
    for team, rgb in team_rgb.items():
        cv2.rectangle(img, (20, y - 18), (50, y + 6), tuple(int(c) for c in kits[team]), -1)
        cv2.rectangle(img, (55, y - 18), (85, y + 6), tuple(int(c * 255) for c in rgb[::-1]), -1)
        cv2.putText(img, f"T{team}  (kit | mesh)", (95, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, f"T{team}  (kit | mesh)", (95, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        y += 34
    for rgb, text in ((OTHER_RGB, "referee / unclear"), (SIDELINE_RGB, "off the court (label only)")):
        cv2.rectangle(img, (55, y - 18), (85, y + 6), tuple(int(c * 255) for c in rgb[::-1]), -1)
        cv2.putText(img, text, (95, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, text, (95, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        y += 34


def render(frame, outputs, styles, faces):
    """All meshes in one pass (correct mutual occlusion), per-vertex colours, as run_video.visualize_tracked."""
    n_v = len(outputs[0]["pred_vertices"])
    verts = np.concatenate([o["pred_vertices"] + o["pred_cam_t"] for o in outputs])
    all_faces = np.concatenate([faces + n_v * i for i in range(len(outputs))])
    colors = np.concatenate([np.tile(rgb, (n_v, 1)) for rgb, _ in styles])
    center = (verts.max(0) + verts.min(0)) / 2
    renderer = Renderer(focal_length=outputs[0]["focal_length"], faces=all_faces)
    img = renderer(verts - center, center, frame.copy(), mesh_base_color=(1, 1, 1), scene_bg_color=(1, 1, 1),
                   vertex_colors=colors) * 255
    return np.clip(img, 0, 255).astype(np.uint8)


def main(args):
    faces = load_faces(args.checkpoint_path, os.path.join(args.court_folder, "mhr_faces.npy"))
    for video in args.videos:
        name = os.path.splitext(os.path.basename(video))[0]
        with open(os.path.join(args.results_folder, f"{name}_results.pkl"), "rb") as f:
            results = pickle.load(f)
        roles = load_roles(os.path.join(args.teams_folder, f"{name}_teams_frames.csv"))
        with open(os.path.join(args.teams_folder, f"{name}_teams_kits.json")) as f:
            kits = {int(k): v for k, v in json.load(f).items()}
        team_rgb = {k: display_rgb(v) for k, v in kits.items()}

        cap = cv2.VideoCapture(video)
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_path = os.path.join(args.teams_folder, f"{name}_teams_overlay.mp4")
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), results["fps"], (W, H))
        frames = results["frames"][: args.max_frames] if args.max_frames > 0 else results["frames"]
        for t, outputs in enumerate(tqdm(frames, desc=name)):
            ok, frame = cap.read()
            if not ok:
                break
            if outputs:
                styles = [person_style(*roles.get((t, o["track_id"]), (-1, "other")), team_rgb) for o in outputs]
                on = [i for i, (_, text) in enumerate(styles) if text != "side"]
                if on:
                    frame = render(frame, [outputs[i] for i in on], [styles[i] for i in on], faces)
                for o, (rgb, text) in zip(outputs, styles):
                    x1, y1 = int(o["bbox"][0]), int(o["bbox"][1])
                    label, colour = f"{text} {o['track_id']}", tuple(int(c * 255) for c in rgb[::-1])
                    cv2.putText(frame, label, (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(frame, label, (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2, cv2.LINE_AA)
            draw_legend(frame, team_rgb, kits)
            writer.write(frame)
        cap.release()
        writer.release()
        print(f"{name}: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--results_folder", default="./output/videos_sam2")
    parser.add_argument("--teams_folder", default="./output/teams")
    parser.add_argument("--court_folder", default="./output/court", help="where mhr_faces.npy is cached")
    parser.add_argument("--checkpoint_path", default="./checkpoints/sam-3d-body-dinov3/model.ckpt", help="for the mesh faces")
    parser.add_argument("--max_frames", default=0, type=int, help="0 = all frames")
    main(parser.parse_args())
