# Side-by-side comparison videos (wham env): the six models' mesh-overlay videos in a 2x3 grid, one mp4 per test video,
# each tile labelled with the model (rank from report/metrics.json, body model, tracking).
# PromptHMR has no overlay video in this format, so it is rendered first from raw/prompthmr/<video>.npz with the same
# renderer and ID colouring as the others (its own tracker IDs, its own camera rescaled to full resolution).
import argparse
import json
import os
import os.path as osp
import sys

import cv2
import numpy as np
from tqdm import tqdm

H = osp.expanduser("~")
sys.path.insert(0, f"{H}/WHAM/WHAM")
from id_colors import id_color_rgb  # noqa: E402
from run_video import SceneRenderer  # noqa: E402

from models import VIDEOS  # noqa: E402

OVERLAYS = {  # model -> overlay video pattern
    "SAM 3D Body": f"{H}/Sam3DBody/sam-3d-body/output/videos_sam2/{{video}}_overlay.mp4",
    "GVHMR": f"{H}/GVHMR/GVHMR/output/videos/{{video}}_overlay.mp4",
    "WHAM": f"{H}/WHAM/WHAM/output/videos_sam2/{{video}}_overlay.mp4",
    "NLF": f"{H}/NLF/nlf/output/videos/{{video}}_overlay.mp4",
    "PromptHMR": f"{H}/ModelEval/videos/prompthmr_{{video}}_overlay.mp4",
    "CoMotion": f"{H}/CoMotion/ml-comotion/output/videos/{{video}}_overlay.mp4",
}
INFO = {
    "SAM 3D Body": "MHR | kepenkenti | SAM2-trackek",
    "GVHMR": "SMPL-X | video | SAM2-trackek",
    "WHAM": "SMPL | video | SAM2-trackek",
    "NLF": "SMPL | kepenkenti | SAM2-trackek",
    "PromptHMR": "SMPL-X | video | sajat tracking",
    "CoMotion": "SMPL | video | sajat tracking",
}


def render_prompthmr(video, src_video, out_path):
    with np.load(f"{H}/ModelEval/raw/prompthmr/{video}.npz") as z:
        d = {k: z[k] for k in z.files}
    import pickle
    faces = pickle.load(open(f"{H}/WHAM/WHAM/dataset/body_models/smpl/SMPL_NEUTRAL.pkl", "rb"), encoding="latin1")["f"]
    cap = cv2.VideoCapture(src_video)
    fps, W, Hh = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    renderer = SceneRenderer(W, Hh, d["K"], faces.astype(np.int64), "cuda")
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, Hh))
    for t in tqdm(range(int(d["num_frames"])), desc=f"PromptHMR overlay {video}"):
        ok, frame = cap.read()
        if not ok:
            break
        rows = np.where(d["frame"] == t)[0]
        verts = [d["vertices"][i].astype(np.float32) for i in rows]
        writer.write(renderer(verts, frame, [id_color_rgb(d["track_id"][i]) for i in rows]))
    writer.release()
    cap.release()


def label(tile, title, subtitle):
    bar = 64
    overlay = tile.copy()
    cv2.rectangle(overlay, (0, 0), (tile.shape[1], bar), (0, 0, 0), -1)
    tile = cv2.addWeighted(overlay, 0.65, tile, 0.35, 0)
    cv2.putText(tile, title, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(tile, subtitle, (14, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (210, 210, 210), 1, cv2.LINE_AA)
    return tile


def main(args):
    os.makedirs(args.output_folder, exist_ok=True)
    ranking = {}
    if osp.exists(args.metrics):
        final = json.load(open(args.metrics))["final"]
        ranking = {n: (i, v["score"]) for i, (n, v) in enumerate(sorted(final.items(), key=lambda x: -x[1]["score"]), 1)}
    order = sorted(OVERLAYS, key=lambda n: ranking.get(n, (99, 0))[0])

    for video in VIDEOS:
        src = f"{H}/Sam3DBody/{video}.mp4"
        p_overlay = OVERLAYS["PromptHMR"].format(video=video)
        if not osp.exists(p_overlay) or args.rerender:
            render_prompthmr(video, src, p_overlay)

        caps = [cv2.VideoCapture(OVERLAYS[n].format(video=video)) for n in order]
        src_cap = cv2.VideoCapture(src)
        fps = src_cap.get(cv2.CAP_PROP_FPS)
        n_frames = min(int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in caps)
        tw, th = args.tile_width, args.tile_width * 9 // 16
        out = osp.join(args.output_folder, f"{video}_6modell.mp4")
        writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (3 * tw, 2 * th))
        for t in tqdm(range(n_frames), desc=f"grid {video}"):
            tiles = []
            for n, c in zip(order, caps):
                ok, f = c.read()
                f = cv2.resize(f, (tw, th), interpolation=cv2.INTER_AREA) if ok else np.zeros((th, tw, 3), np.uint8)
                rank = f"{ranking[n][0]}. " if n in ranking else ""
                score = f"  (pontszam {ranking[n][1]:.2f})" if n in ranking else ""
                tiles.append(label(f, f"{rank}{n}{score}", INFO[n]))
            grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
            cv2.putText(grid, f"{video}  frame {t + 1}/{n_frames}", (3 * tw - 420, 2 * th - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(grid)
        writer.release()
        for c in caps:
            c.release()
        print(f"{out}: {3 * tw}x{2 * th}, {n_frames} frames, order: {order}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_folder", default=f"{H}/ModelEval/videos")
    parser.add_argument("--metrics", default=f"{H}/ModelEval/report/metrics.json")
    parser.add_argument("--tile_width", default=960, type=int)
    parser.add_argument("--rerender", action="store_true", help="re-render the PromptHMR overlay")
    main(parser.parse_args())
