# Converts every registered model output (models.py) into the common evaluation format (wham env: pytorch3d).
# common/<model slug>/<video>.npz, one row per (frame, person):
#   frame, track_id, kp2d (17, 2) px, kp3d (17, 3) camera frame [m], bbox (4) = projected mesh extent,
#   sil = per-person mesh silhouette at 1/4 resolution (packbits), K, num_frames
# COCO-17 keypoints: taken from the model output if present, otherwise regressed from the SMPL mesh with the same
# J_regressor_coco as WHAM (only valid for 6890-vertex SMPL meshes).
import argparse
import os
import os.path as osp
import pickle

import numpy as np
import torch
from pytorch3d.renderer import MeshRasterizer, PerspectiveCameras, RasterizationSettings
from pytorch3d.structures import Meshes
from tqdm import tqdm

from models import MODELS, VIDEOS, slug

DS = 4
J_COCO = np.load(osp.expanduser("~/WHAM/WHAM/dataset/body_models/J_regressor_coco.npy")).astype(np.float32)
SMPL_FACES = pickle.load(open(osp.expanduser("~/WHAM/WHAM/dataset/body_models/smpl/SMPL_NEUTRAL.pkl"), "rb"),
                         encoding="latin1")["f"].astype(np.int64)


def load(spec, video):
    path = spec["path"].format(video=video)
    if spec["kind"] == "vnpz":
        with np.load(path) as z:
            d = {k: z[k] for k in z.files}
        d["vertices"] = d["vertices"].astype(np.float32)
        d.setdefault("faces", SMPL_FACES)
        return d
    r = pickle.load(open(path, "rb"))
    rows = [(t, p) for t, ppl in enumerate(r["frames"]) for p in ppl]
    return dict(frame=np.array([t for t, _ in rows]), track_id=np.array([p["track_id"] for _, p in rows]),
                vertices=np.stack([p["pred_vertices"] for _, p in rows]).astype(np.float32),
                kp2d=np.stack([p["pred_keypoints_2d"] for _, p in rows]).astype(np.float32),
                kp3d=np.stack([p["pred_keypoints_3d"] for _, p in rows]).astype(np.float32),
                faces=SMPL_FACES, K=np.asarray(r["cam_int"], np.float32), num_frames=len(r["frames"]))


def silhouettes_opencv(V, faces, Kq, hs, ws, S=8):
    """CPU alternative to the pytorch3d rasterizer: per mesh, the projected triangles are filled with OpenCV on an
    S x supersampled crop around the person and sampled at the pixel centres. Not pixel-identical to pytorch3d
    (mean IoU ~0.91-0.94 against it), so it is only used to compare variants rendered the same way
    (--raster opencv writes to its own folder)."""
    import cv2
    sil = np.zeros((len(V), hs, ws), bool)
    for i in tqdm(range(len(V)), leave=False, desc="opencv raster"):
        p = V[i].astype(np.float64) @ Kq.T
        z = p[:, 2]
        uv = p[:, :2] / np.clip(z[:, None], 1e-3, None)
        tri = uv[faces][(z[faces] > 0).all(1)]
        if len(tri) == 0:
            continue
        x0, y0 = int(max(np.floor(tri[..., 0].min()) - 1, 0)), int(max(np.floor(tri[..., 1].min()) - 1, 0))
        x1, y1 = int(min(np.ceil(tri[..., 0].max()) + 1, ws)), int(min(np.ceil(tri[..., 1].max()) + 1, hs))
        if x1 <= x0 or y1 <= y0:
            continue
        big = np.zeros(((y1 - y0) * S, (x1 - x0) * S), np.uint8)
        cv2.fillPoly(big, np.round((tri - [x0, y0]) * S * 16).astype(np.int32), 1, shift=4)
        sil[i, y0:y1, x0:x1] = big[S // 2::S, S // 2::S][: y1 - y0, : x1 - x0] > 0
    return sil


def main(args):
    ref = np.load(osp.join(args.reference_dir, f"{VIDEOS[0]}.npz"))
    H, W = int(ref["height"]), int(ref["width"])
    hs, ws = H // DS, W // DS
    for name, spec in MODELS.items():
        if args.models and name not in args.models:
            continue
        for video in VIDEOS:
            path = spec["path"].format(video=video)
            if not osp.exists(path):
                print(f"[skip] {name} / {video}: {path} missing")
                continue
            d = load(spec, video)
            V, K = d["vertices"], d["K"]
            if "kp3d" not in d:
                assert V.shape[1] == 6890, "keypoints must come with non-SMPL meshes"
                d["kp3d"] = np.einsum("jv,nvc->njc", J_COCO, V)
                p = d["kp3d"] @ K.T
                d["kp2d"] = p[..., :2] / p[..., 2:]
            v2d = V @ K.T
            v2d = v2d[..., :2] / np.clip(v2d[..., 2:], 1e-3, None)
            bbox = np.concatenate([v2d.min(1), v2d.max(1)], 1)

            # per-person silhouettes (not occluded by others), 1/4 resolution
            Kq = K.copy(); Kq[:2] /= DS
            if args.raster == "opencv":
                sil = silhouettes_opencv(V, np.asarray(d["faces"], np.int64), Kq.astype(np.float64), hs, ws)
            else:
                sil = silhouettes_pytorch3d(V, d["faces"], Kq, hs, ws, args, f"{name} / {video}")
            out_dir = osp.join(args.output_folder, slug(name))
            os.makedirs(out_dir, exist_ok=True)
            np.savez_compressed(osp.join(out_dir, f"{video}.npz"), frame=d["frame"].astype(np.int32),
                                track_id=d["track_id"].astype(np.int32), kp2d=d["kp2d"].astype(np.float32),
                                kp3d=d["kp3d"].astype(np.float32), bbox=bbox.astype(np.float32),
                                sil=np.packbits(sil, axis=-1), sil_shape=np.array([hs, ws]), K=K,
                                num_frames=int(d["num_frames"]))
            print(f"{name} / {video}: {len(V)} rows")


def silhouettes_pytorch3d(V, faces, Kq, hs, ws, args, desc):
    cams = PerspectiveCameras(focal_length=((float(Kq[0, 0]), float(Kq[1, 1])),),
                              principal_point=((float(Kq[0, 2]), float(Kq[1, 2])),),
                              image_size=((hs, ws),), in_ndc=False, device=args.device)
    rast = MeshRasterizer(cameras=cams, raster_settings=RasterizationSettings(
        image_size=(hs, ws), blur_radius=0.0, faces_per_pixel=1, max_faces_per_bin=100000))
    faces = torch.from_numpy(np.asarray(faces, np.int64)).to(args.device)
    flip = torch.tensor([-1.0, -1.0, 1.0], device=args.device)
    sil = np.zeros((len(V), hs, ws), bool)
    B = args.batch
    for i in tqdm(range(0, len(V), B), desc=desc, leave=False):
        vb = torch.from_numpy(V[i:i + B]).to(args.device) * flip
        frag = rast(Meshes(verts=list(vb), faces=[faces] * len(vb)))
        sil[i:i + B] = (frag.pix_to_face[..., 0] >= 0).cpu().numpy()
    return sil


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", default=None, help="default: all registered models")
    parser.add_argument("--reference_dir", default=osp.expanduser("~/ModelEval/reference"))
    parser.add_argument("--output_folder", default=osp.expanduser("~/ModelEval/common"))
    parser.add_argument("--batch", type=int, default=16, help="meshes per rasterizer call (smaller: less GPU memory)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--raster", default="pytorch3d", choices=["pytorch3d", "opencv"],
                        help="opencv: CPU fallback, not pixel-identical; use its own --output_folder")
    main(parser.parse_args())
