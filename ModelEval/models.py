# Registry of the evaluated models: where each model's output is and how to read it.
#   kind "pkl":  WHAM-style results pkl ("frames": per-frame lists of people with pred_vertices (SMPL 6890),
#                pred_keypoints_2d/3d (COCO-17), track_id)  -> WHAM, GVHMR, CoMotion, NLF
#   kind "vnpz": "vertex npz" written by adapters/export_*.py (frame, track_id, vertices, faces, K, [kp2d, kp3d])
# "main": the configuration that represents the model in the ranking; the others are extra variants
# (e.g. the same model with its own detector/tracker) shown in the tables for context.
import os.path as osp

H = osp.expanduser("~")
RAW = osp.join(H, "ModelEval/raw")
BENCH_RUNS = osp.join(H, "ModelEval/bench/runs")
VIDEOS = ["teszt_video_5mp", "teszt_video_mozgo"]

MODELS = {
    "SAM 3D Body": dict(kind="vnpz", path=f"{RAW}/sam3dbody/{{video}}.npz", main=True, body="MHR",
                        tracking="SAM2 (külső)", camera="MoGe-2"),
    "WHAM": dict(kind="pkl", path=f"{H}/WHAM/WHAM/output/videos_sam2/{{video}}_results.pkl", main=True, body="SMPL",
                 tracking="SAM2 (külső)", camera="MoGe-2 + DPVO"),
    # GVHMR / NLF: read from the pre-render npz (same data as their results pkl)
    "GVHMR": dict(kind="vnpz", path=f"{H}/GVHMR/GVHMR/output/videos/work/{{video}}_gvhmr.npz", main=True, body="SMPL-X→SMPL",
                  tracking="SAM2 (külső)", camera="MoGe-2 + SimpleVO"),
    "NLF": dict(kind="vnpz", path=f"{H}/NLF/nlf/output/videos/work/{{video}}_nlf.npz", main=True, body="SMPL",
                tracking="SAM2 (külső)", camera="MoGe-2"),
    "CoMotion": dict(kind="pkl", path=f"{H}/CoMotion/ml-comotion/output/videos/{{video}}_results.pkl", main=True,
                     body="SMPL", tracking="saját (beépített)", camera="MoGe-2"),
    "PromptHMR": dict(kind="vnpz", path=f"{RAW}/prompthmr/{{video}}.npz", main=True, body="SMPL-X→SMPL",
                      tracking="saját (SAM2)", camera="saját, 660 px fókusz"),
    # variants (not ranked)
    "WHAM (saját tracker)": dict(kind="pkl", path=f"{H}/WHAM/WHAM/output/videos/{{video}}_results.pkl", main=False,
                                 body="SMPL", tracking="YOLO + IoU", camera="MoGe-2 + DPVO"),
    "SAM 3D Body (saját detektor)": dict(kind="vnpz", path=f"{RAW}/sam3dbody_owndet/{{video}}.npz", main=False,
                                         body="MHR", tracking="nincs", camera="MoGe-2"),
    # native variants from the timing runs (~/ModelEval/bench/runs/, the same runs as the speed measurement)
    "GVHMR (saját tracker)": dict(kind="vnpz", path=f"{BENCH_RUNS}/gvhmr_native/baseline/work/{{video}}_gvhmr.npz",
                                  main=False, body="SMPL-X→SMPL", tracking="YOLOv8 (saját, minden track)",
                                  camera="MoGe-2 + SimpleVO"),
    "NLF (saját detektor)": dict(kind="vnpz", path=f"{BENCH_RUNS}/nlf_native/baseline/work/{{video}}_nlf.npz",
                                 main=False, body="SMPL", tracking="nincs (beépített detektor)", camera="MoGe-2"),
}


def slug(name):
    return name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("ö", "o").replace("é", "e")
