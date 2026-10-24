# WHAM inference on a video, with the same outputs as ~/Sam3DBody/sam-3d-body/run_video.py:
#   <out>/<name>_vis.mp4      (image | 2D keypoints | mesh overlay | side view), 2x downscaled
#   <out>/<name>_overlay.mp4  (mesh overlay only, original resolution)
#   <out>/<name>_results.pkl  (per-frame list of per-person predictions + per-track WHAM output)
# Camera intrinsics: calib/<name>.txt ("fx fy cx cy", same MoGe-2 estimate the SAM 3D Body run used)
# if present, otherwise WHAM's default (focal = image diagonal).
# Tracking: --tracker wham (YOLOv8 + IoU tracker, WHAM default) or --tracker sam2 (tracks/<name>.npz from
# sam2_track.sh). Meshes and skeletons are coloured by track ID (--mesh_color blue for the SAM 3D Body look).
import argparse
import os
import os.path as osp
import pickle
import sys
import time
from collections import defaultdict

import cv2
import joblib
import numpy as np
import scipy.signal as signal
import torch
from loguru import logger
from tqdm import tqdm

from configs.config import get_cfg_defaults
from lib.data.datasets import CustomDataset
from lib.models import build_body_model, build_network
from lib.models.preproc import detector as detector_module
from lib.models.preproc.detector import DetectionModel
from lib.models.preproc.extractor import FeatureExtractor
from lib.models.preproc.slam import SLAMModel
from lib.utils.imutils import avg_preds
from lib.utils.transforms import matrix_to_axis_angle
from pytorch3d.renderer import (
    HardPhongShader,
    Materials,
    MeshRasterizer,
    MeshRenderer,
    PerspectiveCameras,
    PointLights,
    RasterizationSettings,
    TexturesVertex,
)
from pytorch3d.structures import Meshes

from id_colors import id_color_bgr, id_color_rgb

sys.path.insert(0, osp.expanduser("~/ModelEval/bench"))
from stagetimer import bench  # no-op unless run by ~/ModelEval/bench/bench_run.py

LIGHT_BLUE = (0.65098039, 0.74117647, 0.85882353)  # same mesh color as the SAM 3D Body visualization
COCO_SKELETON = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7),
                 (6, 8), (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]


def read_calib(path, width, height):
    if path and osp.exists(path):
        fx, fy, cx, cy = map(float, open(path).read().split()[:4])
        source = path
    else:
        fx = fy = (width ** 2 + height ** 2) ** 0.5
        cx, cy = width / 2, height / 2
        source = "WHAM default (image diagonal)"
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32), source


def trim_video(video, max_frames, dst):
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for _ in range(max_frames):
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
    writer.release()
    cap.release()
    return dst


class ExternalTracks:
    """Drop-in for WHAM's DetectionModel that takes the tracks from sam2_track.py instead of YOLO + IoU
    tracking. ViTPose runs on the given boxes; process() returns the same format as DetectionModel.process().
    Gaps up to max_gap frames are interpolated, longer gaps split the track into segments
    (key = track_id + 10000 * segment, so the display ID is key % 10000)."""

    def __init__(self, npz_path, device, length, max_gap):
        from mmpose.apis import init_pose_model

        pose_cfg = osp.join(detector_module.VIT_DIR, "configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/ViTPose_huge_coco_256x192.py")
        pose_ckpt = osp.join(detector_module.ROOT_DIR, "checkpoints", "vitpose-h-multi-coco.pth")
        self.pose_model = init_pose_model(pose_cfg, pose_ckpt, device=device)

        d = np.load(npz_path)
        self.segments = {}  # key -> (frames, xyxy boxes), contiguous frames
        for tid in np.unique(d["track_id"]):
            sel = (d["track_id"] == tid) & (d["frame"] < length)
            if not sel.any():
                continue
            frames, boxes = d["frame"][sel], d["bbox"][sel]
            breaks = np.where(np.diff(frames) > max_gap + 1)[0] + 1
            for seg, (fs, bs) in enumerate(zip(np.split(frames, breaks), np.split(boxes, breaks))):
                full = np.arange(fs[0], fs[-1] + 1)
                self.segments[int(tid) + 10000 * seg] = (full, np.stack([np.interp(full, fs, bs[:, k]) for k in range(4)], 1))
        self.by_frame = defaultdict(list)
        for key, (frames, boxes) in self.segments.items():
            for t, box in zip(frames, boxes):
                self.by_frame[int(t)].append((key, box))
        self.keypoints = defaultdict(dict)
        self.frame_id = 0

    def track(self, img, fps, length):
        from mmpose.apis import inference_top_down_pose_model

        items = self.by_frame.get(self.frame_id, [])
        if items:
            pose_results, _ = inference_top_down_pose_model(
                self.pose_model, img, person_results=[{"bbox": box} for _, box in items],
                format="xyxy", return_heatmap=False, outputs=None)
            for (key, _), res in zip(items, pose_results):
                self.keypoints[key][self.frame_id] = res["keypoints"]
        self.frame_id += 1

    def process(self, fps):
        output = defaultdict(lambda: defaultdict(list))
        kernel = int(int(fps / 2) / 2) * 2 + 1  # same bbox smoothing as WHAM
        for key, (frames, b) in self.segments.items():
            if len(frames) < detector_module.MINIMUM_FRMAES:
                continue
            # WHAM's (cx, cy, scale) box: square, 1.2x the person, scale = side / 200
            bbox = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2,
                             np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]) * 1.2 / 200], 1)
            output[key]["frame_id"] = frames
            output[key]["bbox"] = np.array([signal.medfilt(p, kernel) for p in bbox.T]).T
            output[key]["keypoints"] = np.stack([self.keypoints[key][t] for t in frames])
        return output


@torch.no_grad()
def preprocess(cfg, video, work_dir, calib_file, width, height, fps, length, tracks_file=None, max_gap=10):
    """2D detection + tracking (YOLOv8 + IoU tracker, or SAM2 tracks) + ViTPose, camera motion (DPVO),
    image features (HMR2.0)."""
    with bench.stage("load_preproc"):
        if tracks_file:
            detector = ExternalTracks(tracks_file, cfg.DEVICE.lower(), length, max_gap)
        else:
            detector = DetectionModel(cfg.DEVICE.lower())
        extractor = FeatureExtractor(cfg.DEVICE.lower(), cfg.FLIP_EVAL)
        slam = SLAMModel(video, work_dir, width, height, calib_file)

    cap = cv2.VideoCapture(video)
    for _ in tqdm(range(length), desc="detection + tracking + SLAM"):
        with bench.stage("decode"):
            ok, img = cap.read()
        if not ok:
            break
        with bench.stage("vitpose" if tracks_file else "detect+track+vitpose"):
            detector.track(img, fps, length)
        with bench.stage("camera_dpvo"):
            slam.track()
    cap.release()

    with bench.stage("track_postprocess"):
        tracking_results = detector.process(fps)
    with bench.stage("camera_dpvo"):
        slam_results = slam.process()
    with bench.stage("features_hmr2"):
        tracking_results = extractor.run(video, tracking_results)
    return tracking_results, slam_results


@torch.no_grad()
def run_wham(cfg, network, dataset):
    """Same per-track inference as WHAM's demo.py (flip-averaged, no SMPLify)."""
    results = defaultdict(dict)
    for subj in range(len(dataset)):
        if cfg.FLIP_EVAL:
            _id, x, inits, features, mask, init_root, cam_angvel, frame_id, kwargs = dataset.load_data(subj, True)
            flipped_pred = network(x, inits, features, mask=mask, init_root=init_root,
                                   cam_angvel=cam_angvel, return_y_up=True, **kwargs)
            _id, x, inits, features, mask, init_root, cam_angvel, frame_id, kwargs = dataset.load_data(subj)
            pred = network(x, inits, features, mask=mask, init_root=init_root,
                           cam_angvel=cam_angvel, return_y_up=True, **kwargs)

            flipped_pose, flipped_shape = flipped_pred["pose"].squeeze(0), flipped_pred["betas"].squeeze(0)
            pose, shape = pred["pose"].squeeze(0), pred["betas"].squeeze(0)
            flipped_pose, pose = flipped_pose.reshape(-1, 24, 6), pose.reshape(-1, 24, 6)
            avg_pose, avg_shape = avg_preds(pose, shape, flipped_pose, flipped_shape)
            avg_pose = avg_pose.reshape(-1, 144)
            avg_contact = (flipped_pred["contact"][..., [2, 3, 0, 1]] + pred["contact"]) / 2

            network.pred_pose = avg_pose.view_as(network.pred_pose)
            network.pred_shape = avg_shape.view_as(network.pred_shape)
            network.pred_contact = avg_contact.view_as(network.pred_contact)
            output = network.forward_smpl(**kwargs)
            pred = network.refine_trajectory(output, cam_angvel, return_y_up=True)
        else:
            _id, x, inits, features, mask, init_root, cam_angvel, frame_id, kwargs = dataset.load_data(subj)
            pred = network(x, inits, features, mask=mask, init_root=init_root,
                           cam_angvel=cam_angvel, return_y_up=True, **kwargs)

        pred_body_pose = matrix_to_axis_angle(pred["poses_body"]).cpu().numpy().reshape(-1, 69)
        pred_root = matrix_to_axis_angle(pred["poses_root_cam"]).cpu().numpy().reshape(-1, 3)
        pred_root_world = matrix_to_axis_angle(pred["poses_root_world"]).cpu().numpy().reshape(-1, 3)
        results[_id]["pose"] = np.concatenate((pred_root, pred_body_pose), axis=-1)
        results[_id]["trans"] = (pred["trans_cam"] - network.output.offset).cpu().numpy()
        results[_id]["pose_world"] = np.concatenate((pred_root_world, pred_body_pose), axis=-1)
        results[_id]["trans_world"] = pred["trans_world"].cpu().squeeze(0).numpy()
        results[_id]["betas"] = pred["betas"].cpu().squeeze(0).numpy()
        results[_id]["verts"] = (pred["verts_cam"] + pred["trans_cam"].unsqueeze(1)).cpu().numpy()
        results[_id]["frame_ids"] = frame_id
        results[_id]["contact"] = pred["contact"].cpu().squeeze(0).numpy() if "contact" in pred else None
    return results


class SceneRenderer:
    """Full-frame pytorch3d renderer (CUDA rasterizer, no OpenGL), all people in one z-buffered scene."""

    def __init__(self, width, height, K, faces, device):
        self.device = device
        self.faces = torch.from_numpy(faces.astype(np.int64)).to(device)
        cameras = PerspectiveCameras(
            focal_length=((float(K[0, 0]), float(K[1, 1])),),
            principal_point=((float(K[0, 2]), float(K[1, 2])),),
            image_size=((height, width),), in_ndc=False, device=device)
        raster = RasterizationSettings(image_size=(height, width), blur_radius=0.0, faces_per_pixel=1,
                                       max_faces_per_bin=200000)
        lights = PointLights(device=device, location=[[0.0, 0.0, 0.0]])
        self.renderer = MeshRenderer(
            rasterizer=MeshRasterizer(cameras=cameras, raster_settings=raster),
            shader=HardPhongShader(device=device, cameras=cameras, lights=lights))
        self.materials = Materials(device=device, shininess=0, specular_color=((0.0, 0.0, 0.0),))
        # OpenCV camera (x right, y down) -> pytorch3d camera (x left, y up)
        self.flip = torch.tensor([-1.0, -1.0, 1.0], device=device)

    def __call__(self, verts_list, background_bgr, colors_rgb=None):
        if len(verts_list) == 0:
            return background_bgr.copy()
        verts = [torch.from_numpy(v).float().to(self.device) * self.flip for v in verts_list]
        colors_rgb = colors_rgb or [LIGHT_BLUE] * len(verts)
        colors = [torch.tensor(c, device=self.device).float().expand(len(v), 3) for c, v in zip(colors_rgb, verts)]
        meshes = Meshes(verts=verts, faces=[self.faces] * len(verts), textures=TexturesVertex(colors))
        meshes = Meshes(verts=[meshes.verts_packed()], faces=[meshes.faces_packed()],
                        textures=TexturesVertex([torch.cat(colors)]))
        rgba = self.renderer(meshes, materials=self.materials)[0]
        mask = (rgba[..., 3] > 0).cpu().numpy()[..., None]
        rgb = (rgba[..., :3].clamp(0, 1).cpu().numpy() * 255)[..., ::-1]
        return (mask * rgb + (1 - mask) * background_bgr).astype(np.uint8)


def side_view(verts_list, depths):
    """Rotate the scene 90 deg about the vertical axis, around the centre of the two people closest
    to the camera (same rule as the SAM 3D Body visualization)."""
    order = np.argsort(-np.asarray(depths))  # far -> near
    closest = np.concatenate([verts_list[i] for i in order[-2:]], axis=0)
    center = (closest.max(0) + closest.min(0)) / 2
    a = np.radians(90)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], dtype=np.float32)
    return [(v - center) @ R.T + center for v in verts_list]


def draw_keypoints(img, people):
    img = img.copy()
    for p in people:
        kp = p["pred_keypoints_2d"]
        color = id_color_bgr(p["track_id"])
        for a, b in COCO_SKELETON:
            cv2.line(img, tuple(np.round(kp[a]).astype(int)), tuple(np.round(kp[b]).astype(int)), color, 2, cv2.LINE_AA)
        for x, y in kp:
            cv2.circle(img, (int(round(x)), int(round(y))), 4, color, -1, cv2.LINE_AA)
        x, y = kp[[5, 6]].mean(0)  # shoulder centre
        cv2.putText(img, str(p["track_id"]), (int(x) - 8, int(y) - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, str(p["track_id"]), (int(x) - 8, int(y) - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    return img


def collect_frames(results, tracking_results, length, K, J_coco):
    """Re-group WHAM's per-track output into per-frame lists of people (like the SAM 3D Body pkl)."""
    frames = [[] for _ in range(length)]
    for _id, res in results.items():
        trk = tracking_results[_id]
        for i, f in enumerate(res["frame_ids"]):
            verts = res["verts"][i].astype(np.float32)
            kp3d = J_coco @ verts
            kp2d = (kp3d @ K.T)[:, :2] / kp3d[:, 2:3]
            cx, cy, s = trk["bbox"][i]
            half = s * 200 / 2
            frames[int(f)].append({
                "track_id": int(_id) % 10000,                             # SAM2 segments: key = id + 10000 * segment
                "segment_key": int(_id),
                "bbox": np.array([cx - half, cy - half, cx + half, cy + half], dtype=np.float32),
                "pred_vertices": verts,                                   # (6890, 3) camera coords, metres
                "pred_keypoints_3d": kp3d,                                # (17, 3) COCO joints from the mesh
                "pred_keypoints_2d": kp2d,                                # (17, 2) projected with K
                "vitpose_keypoints_2d": trk["keypoints"][i].astype(np.float32),  # (17, 3) detector input (x, y, conf)
                "global_orient": res["pose"][i, :3],
                "body_pose": res["pose"][i, 3:],
                "transl": res["trans"][i],
                "betas": res["betas"][i],
                "global_orient_world": res["pose_world"][i, :3],
                "transl_world": res["trans_world"][i],
                "focal_length": float(K[0, 0]),
            })
    return frames


def main(args):
    cfg = get_cfg_defaults()
    cfg.merge_from_file("configs/yamls/demo.yaml")
    detector_module.BBOX_CONF = args.bbox_thresh
    detector_module.MINIMUM_FRMAES = args.min_track_frames  # (sic) WHAM drops shorter tracks
    logger.info(f"GPU: {torch.cuda.get_device_name()}, bbox threshold {args.bbox_thresh}")

    with bench.stage("load"):
        smpl = build_body_model(cfg.DEVICE, cfg.TRAIN.BATCH_SIZE * cfg.DATASET.SEQLEN)
        network = build_network(cfg, smpl)
        network.eval()
    J_coco = np.load("dataset/body_models/J_regressor_coco.npy").astype(np.float32)

    os.makedirs(args.output_folder, exist_ok=True)
    for video in args.videos:
        name = osp.splitext(osp.basename(video))[0]
        work_dir = osp.join(args.output_folder, "work", name)
        os.makedirs(work_dir, exist_ok=True)
        if args.max_frames > 0:
            video = trim_video(video, args.max_frames, osp.join(work_dir, f"{name}_trim.mp4"))

        cap = cv2.VideoCapture(video)
        fps = cap.get(cv2.CAP_PROP_FPS)
        length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        calib_file = osp.join(args.calib_dir, f"{name}.txt")
        K, calib_source = read_calib(calib_file, W, H)
        logger.info(f"{name}: {length} frames, {W}x{H} @ {fps:.2f} fps, focal {K[0, 0]:.1f}px ({calib_source})")
        if not osp.exists(calib_file):
            calib_file = None  # SLAMModel then writes the same diagonal default into work_dir

        tracks_file = None
        if args.tracker == "sam2":
            tracks_file = osp.join(args.tracks_dir, f"{name}.npz")
            if not osp.exists(tracks_file):
                raise FileNotFoundError(f"{tracks_file} missing, run ./sam2_track.sh --videos {video} first")
            logger.info(f"  tracks: {tracks_file}")

        timing = {}
        t0 = time.time()
        tracking_results, slam_results = preprocess(cfg, video, work_dir, calib_file, W, H, fps, length,
                                                    tracks_file, args.max_gap)
        timing["preprocess_s"] = time.time() - t0
        joblib.dump(tracking_results, osp.join(work_dir, "tracking_results.pth"))
        joblib.dump(slam_results, osp.join(work_dir, "slam_results.pth"))

        t0 = time.time()
        with bench.stage("wham"):
            dataset = CustomDataset(cfg, tracking_results, slam_results, W, H, fps)
            dataset.intrinsics = torch.from_numpy(K)[None]  # use the same focal for the network as for DPVO
            results = run_wham(cfg, network, dataset)
        timing["wham_s"] = time.time() - t0
        logger.info(f"  {len(results)} tracks; preprocess {timing['preprocess_s']:.0f}s, WHAM {timing['wham_s']:.0f}s")

        frames_out = collect_frames(results, tracking_results, length, K, J_coco)
        n_people = [len(p) for p in frames_out]
        bench.meta(num_frames=length, video=name, width=W, height=H, num_tracks=len(results),
                   people_per_frame_mean=float(np.mean(n_people)), people_total=int(np.sum(n_people)))

        t0 = time.time()
        if args.no_render:
            with open(osp.join(args.output_folder, f"{name}_results.pkl"), "wb") as f:
                pickle.dump({"fps": fps, "cam_int": K, "calib_source": calib_source, "timing": timing,
                             "tracker": args.tracker, "frames": frames_out, "tracks": dict(results),
                             "slam_results": slam_results}, f)
            continue
        render_stage = bench.stage("render")
        render_stage.__enter__()
        renderer = SceneRenderer(W, H, K, smpl.faces, cfg.DEVICE)
        vis_size = (W * 4 // 2, H // 2)
        vis_writer = cv2.VideoWriter(osp.join(args.output_folder, f"{name}_vis.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), fps, vis_size)
        overlay_writer = cv2.VideoWriter(osp.join(args.output_folder, f"{name}_overlay.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        cap = cv2.VideoCapture(video)
        white = np.full((H, W, 3), 255, np.uint8)
        for people in tqdm(frames_out, desc="rendering"):
            ok, frame = cap.read()
            if not ok:
                break
            verts = [p["pred_vertices"] for p in people]
            colors = [id_color_rgb(p["track_id"]) for p in people] if args.mesh_color == "id" else None
            img_kp = draw_keypoints(frame, people)
            img_mesh = renderer(verts, frame, colors)
            img_side = renderer(side_view(verts, [v[:, 2].mean() for v in verts]), white, colors) if verts else white
            overlay_writer.write(img_mesh)
            vis = np.concatenate([frame, img_kp, img_mesh, img_side], axis=1)
            vis_writer.write(cv2.resize(vis, vis_size, interpolation=cv2.INTER_AREA))
        cap.release()
        vis_writer.release()
        overlay_writer.release()
        timing["render_s"] = time.time() - t0
        render_stage.__exit__(None, None, None)

        with open(osp.join(args.output_folder, f"{name}_results.pkl"), "wb") as f:
            pickle.dump({"fps": fps, "cam_int": K, "calib_source": calib_source, "timing": timing, "tracker": args.tracker,
                         "frames": frames_out, "tracks": dict(results), "slam_results": slam_results}, f)
        n_people = [len(p) for p in frames_out]
        logger.info(f"  persons per frame: min {min(n_people)}, mean {np.mean(n_people):.1f}, max {max(n_people)}; "
                    f"render {timing['render_s']:.0f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--output_folder", default="./output/videos")
    parser.add_argument("--calib_dir", default="./calib", help="<name>.txt with 'fx fy cx cy'; missing -> WHAM default")
    parser.add_argument("--tracker", default="wham", choices=["wham", "sam2"],
                        help="wham: YOLOv8 + IoU tracker; sam2: tracks from sam2_track.sh")
    parser.add_argument("--tracks_dir", default="./tracks", help="where sam2_track.sh wrote <name>.npz")
    parser.add_argument("--max_gap", default=10, type=int, help="sam2: interpolate gaps up to this many frames, split longer")
    parser.add_argument("--mesh_color", default="id", choices=["id", "blue"], help="colour meshes by track ID or light blue")
    parser.add_argument("--bbox_thresh", default=0.5, type=float, help="wham tracker: YOLO score threshold")
    parser.add_argument("--min_track_frames", default=30, type=int, help="WHAM default: tracks shorter than this are dropped")
    parser.add_argument("--max_frames", default=0, type=int, help="0 = all frames")
    parser.add_argument("--no_render", action="store_true", help="only the _results.pkl (timing runs)")
    main(parser.parse_args())
