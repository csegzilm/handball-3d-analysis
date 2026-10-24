# SAM 3D Body results pkl -> "vertex npz" (sam_3d_body env: the pkl was written with numpy 2).
# MHR70 keypoints are mapped to COCO-17 by name; vertices/keypoints are made absolute (camera frame, metres)
# by adding pred_cam_t. Faces come from the MHR asset (character_torch.mesh.faces).
import argparse
import os
import os.path as osp
import pickle
import sys

import numpy as np
import torch

S3DB = osp.expanduser("~/Sam3DBody/sam-3d-body")
sys.path.insert(0, S3DB)
from sam_3d_body.metadata.mhr70 import pose_info  # noqa: E402

COCO17 = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow",
          "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
          "right_ankle"]


def main(args):
    name_to_id = {v["name"]: k for k, v in pose_info["keypoint_info"].items()}
    coco_idx = [name_to_id[n] for n in COCO17]
    mhr = torch.jit.load(osp.join(S3DB, "checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt"), map_location="cpu")
    faces = dict(mhr.named_buffers())["character_torch.mesh.faces"].numpy().astype(np.int32)

    os.makedirs(args.output_folder, exist_ok=True)
    for video in args.videos:
        d = pickle.load(open(osp.join(args.results_dir, f"{video}_results.pkl"), "rb"))
        rows = {k: [] for k in ["frame", "track_id", "vertices", "kp2d", "kp3d"]}
        for t, people in enumerate(d["frames"]):
            for j, p in enumerate(people):
                cam_t = p["pred_cam_t"]
                rows["frame"].append(t)
                rows["track_id"].append(p.get("track_id", -1))
                rows["vertices"].append((p["pred_vertices"] + cam_t).astype(np.float16))
                rows["kp2d"].append(p["pred_keypoints_2d"][coco_idx])
                rows["kp3d"].append(p["pred_keypoints_3d"][coco_idx] + cam_t)
        out = {k: np.array(v) for k, v in rows.items()}
        assert faces.max() < out["vertices"].shape[1]
        np.savez(osp.join(args.output_folder, f"{video}.npz"), frame=out["frame"].astype(np.int32),
                 track_id=out["track_id"].astype(np.int32), vertices=out["vertices"],
                 kp2d=out["kp2d"].astype(np.float32), kp3d=out["kp3d"].astype(np.float32), faces=faces,
                 K=np.asarray(d["cam_int"], np.float32), num_frames=len(d["frames"]))
        print(f"{video}: {len(out['frame'])} rows, {out['vertices'].shape[1]} vertices, tracker={d.get('tracker')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", nargs="+", default=["teszt_video_5mp", "teszt_video_mozgo"])
    parser.add_argument("--results_dir", default=osp.join(S3DB, "output/videos_sam2"))
    parser.add_argument("--output_folder", required=True)
    main(parser.parse_args())
