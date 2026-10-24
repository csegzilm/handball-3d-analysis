# PromptHMR results.pkl -> "vertex npz" (phmr_pt2.6 env). Camera-frame SMPL-X (people[*]['smplx_cam']: rotmat,
# shape, trans) is evaluated with the same SMPLX settings as PromptHMR's pipeline and converted to the 6890-vertex
# SMPL mesh with PromptHMR's own smplx2smpl matrix, so the common exporter can treat it like the SMPL models.
# Camera: PromptHMR's own intrinsics (img_focal / img_center from the results; 660 px in the configured runs).
import argparse
import os
import os.path as osp
import pickle

import joblib
import numpy as np
import torch
from smplx import SMPLX

PHMR = osp.expanduser("~/PromptHMR")


def rotmat_to_aa(R):
    from scipy.spatial.transform import Rotation
    R = R.copy()
    R[np.abs(np.linalg.det(R)) < 1e-6] = np.eye(3)  # joints PromptHMR does not estimate (hands) are all-zero
    return Rotation.from_matrix(R.reshape(-1, 3, 3)).as_rotvec().reshape(*R.shape[:-2], 3)


@torch.no_grad()
def main(args):
    smplx = SMPLX(osp.join(PHMR, "data/body_models/smplx/SMPLX_NEUTRAL.npz"), use_pca=False, flat_hand_mean=True, num_betas=10)
    smplx2smpl = torch.from_numpy(pickle.load(open(osp.join(PHMR, "data/body_models/smplx2smpl.pkl"), "rb"))["matrix"]).float()
    os.makedirs(args.output_folder, exist_ok=True)
    for video in args.videos:
        d = joblib.load(osp.join(PHMR, "results", video, "results.pkl"))
        T = d["camera"]["pred_cam_R"].shape[0]
        # PromptHMR works on frames resized to max_height=896 and its intrinsics are in that resolution;
        # rescale to the original video resolution (camera-frame vertices are unaffected)
        f, (cx, cy) = float(d["camera"]["img_focal"]), d["camera"]["img_center"]
        scale = args.full_height / (2 * cy)
        K = np.array([[f * scale, 0, cx * scale], [0, f * scale, cy * scale], [0, 0, 1]], np.float32)
        rows = {k: [] for k in ["frame", "track_id", "vertices"]}
        for tid, p in d["people"].items():
            c = p["smplx_cam"]
            rot = np.asarray(c["rotmat"])  # (F, 55, 3, 3)
            aa = torch.from_numpy(rotmat_to_aa(rot)).float().reshape(len(rot), -1)
            out = smplx(global_orient=aa[:, :3], body_pose=aa[:, 3:66], jaw_pose=aa[:, 66:69], leye_pose=aa[:, 69:72],
                        reye_pose=aa[:, 72:75], left_hand_pose=aa[:, 75:120], right_hand_pose=aa[:, 120:165],
                        betas=torch.from_numpy(np.asarray(c["shape"])).float(),
                        transl=torch.from_numpy(np.asarray(c["trans"])).float(),
                        expression=torch.zeros(len(rot), 10))
            verts = torch.einsum("sx,fxc->fsc", smplx2smpl, out.vertices)
            rows["frame"].append(np.asarray(p["frames"]))
            rows["track_id"].append(np.full(len(rot), int(tid)))
            rows["vertices"].append(verts.numpy().astype(np.float16))
        out = {k: np.concatenate(v) for k, v in rows.items()}
        np.savez(osp.join(args.output_folder, f"{video}.npz"), frame=out["frame"].astype(np.int32),
                 track_id=out["track_id"].astype(np.int32), vertices=out["vertices"], K=K, num_frames=T)
        print(f"{video}: {len(out['frame'])} rows, focal {f:.0f}px at {2 * cy:.0f}px height -> {K[0, 0]:.0f}px at full res")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", nargs="+", default=["teszt_video_5mp", "teszt_video_mozgo"])
    parser.add_argument("--output_folder", required=True)
    parser.add_argument("--full_height", default=1080, type=int, help="height of the original videos")
    main(parser.parse_args())
