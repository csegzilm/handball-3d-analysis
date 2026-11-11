# Places the SAM 3D Body meshes on the court plane and renders them next to the camera-view mesh overlay.
# Needs court_projection.sh to have run first (<court>/<name>_court_cam.npz: smoothed camera pose per frame).
#
# Per person and frame (court frame: x along the 40 m sideline, y along the 20 m goal line, floor at z = 0):
#   orientation: the mesh is rotated from camera to court coordinates with the frame's smoothed camera rotation R^T
#   position:    the sole point (x of the 2D toe/heel keypoints' mean, y of the lowest one; court_track_smoothing.
#                sole_point) projected through the smoothed homography gives the court (x, y); the mesh is
#                translated so its 3D foot point (mean of the toe/heel keypoints, above that sole point) lands
#                there, on the floor.
#   smoothing:   per player (track_id) - Kalman/RTS on each foot's court position, foot locking during floor
#                contact, Gaussian on the court-frame mesh (court_track_smoothing.py); --no_track_smoothing for raw
#   tilt:        a per-frame correction rotation (about each foot point) removes the systematic lean SAM 3D Body's
#                camera-relative orientation has in the court frame - see tilt_corrections.
# SAM 3D Body's own depth (pred_cam_t z, from apparent body size) is not used for the position - the homography
# ties every person to the same, metric floor.
#
# Outputs: <court>/<name>_court3d.mp4      camera view with mesh overlay | 3D court view
#          <court>/<name>_court_meshes.pkl per frame and person: track_id, R, t (court verts = verts @ R.T + t),
#                                          court_xy, tilt_deg (feet->hips axis vs floor normal, after correction)
import argparse
import os
import pickle

os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")  # EGL does not work on this vGPU

import cv2
import numpy as np
import pyrender
import trimesh
from tqdm import tqdm

from scipy.spatial.transform import Rotation

from court_smoothing import _fill_gaps, _smooth_segments
from court_track_smoothing import smooth_tracks, sole_point
from tools.id_colors import id_color_rgb

FOOT_KEYPOINTS = [15, 16, 17, 18, 19, 20]  # MHR70 toes and heels (same as court_projection.py)
HIP_KEYPOINTS = [9, 10]
COURT_LENGTH_M, COURT_WIDTH_M = 40.0, 20.0


def load_faces(checkpoint_path, cache_path):
    if os.path.exists(cache_path):
        return np.load(cache_path)
    import torch

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
    faces = ckpt.get("state_dict", ckpt)["head_pose.faces"].numpy().astype(np.int64)
    np.save(cache_path, faces)
    return faces


def project(H, pt):
    p = H @ np.array([pt[0], pt[1], 1.0])
    return p[:2] / p[2]


def body_axis(person):
    """Unit feet -> hips vector of a person, in camera coordinates."""
    k = person["pred_keypoints_3d"]
    a = k[HIP_KEYPOINTS].mean(axis=0) - k[FOOT_KEYPOINTS].mean(axis=0)
    return a / np.linalg.norm(a)


def tilt_corrections(frames, cam, up, sigma, min_people=3):
    """Per-frame rotation (rotvec) that turns the mean body axis of the frame's people upright.

    SAM 3D Body places people more upright *relative to the camera* than the court geometry says (measured
    ~13 deg on teszt_video_5mp): its people lean, all the same way, once rotated into the court frame. The
    systematic part is removed with one rotation per frame - the median axis of >= min_people people, gaps
    interpolated, Gaussian-smoothed over time - so individual lean (a lunge, a jump shot) stays."""
    T = len(frames)
    rotvecs = np.zeros((T, 3))
    ok = np.zeros(T, dtype=bool)
    for t, people in enumerate(frames):
        if t >= len(cam["valid"]) or not cam["valid"][t] or len(people) < min_people:
            continue
        # Median, not mean: seated people (bench, table) have far-from-vertical feet->hips axes.
        m = np.median([cam["R"][t].T @ body_axis(p) for p in people], axis=0)
        m /= np.linalg.norm(m)
        axis = np.cross(m, up)
        if np.linalg.norm(axis) < 1e-9:
            ok[t] = True
            continue
        rotvecs[t] = axis / np.linalg.norm(axis) * np.arccos(np.clip(m @ up, -1.0, 1.0))
        ok[t] = True
    rotvecs, have = _fill_gaps(rotvecs, ok, max_gap=T)
    return _smooth_segments(rotvecs, have, sigma)


def place_people(people, H, R, up, R_corr=np.eye(3)):
    """Court-frame pose of each mesh: (R_mesh, t) with court verts = verts @ R_mesh.T + t."""
    R_mesh = R_corr @ R.T  # camera -> court rotation, then the tilt correction (about the foot point)
    placed = []
    for p in people:
        xy = project(H, sole_point(p["pred_keypoints_2d"][FOOT_KEYPOINTS]))
        foot = p["pred_keypoints_3d"][FOOT_KEYPOINTS].mean(axis=0) @ R_mesh.T
        t = np.array([xy[0], xy[1], 0.0]) - foot
        tilt = np.degrees(np.arccos(np.clip((R_mesh @ body_axis(p)) @ up, -1.0, 1.0)))
        placed.append(dict(track_id=int(p.get("track_id", -1)), R=R_mesh, t=t, court_xy=xy, tilt_deg=float(tilt)))
    return placed


def write_smoothed_csv(path, frames, all_placed):
    with open(path, "w") as f:
        f.write("frame,person,track_id,x_m,y_m,contact_left,contact_right\n")
        for t, placed in enumerate(all_placed):
            for i, q in enumerate(placed):
                if "court_xy_smoothed" in q:
                    x, y = q["court_xy_smoothed"]
                    f.write(f"{t},{i},{q['track_id']},{x:.4f},{y:.4f},{int(q['foot_contact'][0])},{int(q['foot_contact'][1])}\n")


def look_at(eye, target, up):
    """pyrender (OpenGL) camera pose: the camera looks along -z, y is up."""
    f = (target - eye) / np.linalg.norm(target - eye)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = r, u, -f, eye
    return pose


def floor_mesh(texture_rgb, margin_m):
    x0, y0, x1, y1 = -margin_m, -margin_m, COURT_LENGTH_M + margin_m, COURT_WIDTH_M + margin_m
    positions = np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]], dtype=np.float32)
    # Texture row 0 is court y = -margin (court_diagram.draw_court_background); GL's v = 0 is the last row.
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], dtype=np.float32)
    material = pyrender.MetallicRoughnessMaterial(
        baseColorTexture=pyrender.Texture(source=texture_rgb, source_channels="RGB"),
        metallicFactor=0.0, roughnessFactor=1.0, doubleSided=True,
    )
    prim = pyrender.Primitive(positions=positions, texcoord_0=uv, indices=np.array([[0, 1, 2], [0, 2, 3]]),
                              normals=np.tile([0, 0, 1.0], (4, 1)).astype(np.float32), material=material)
    return pyrender.Mesh(primitives=[prim])


def people_mesh(court_verts, placed, faces):
    verts, tris, colors = [], [], []
    for i, (v, q) in enumerate(zip(court_verts, placed)):
        verts.append(v)
        tris.append(faces + i * len(v))
        c = id_color_rgb(q["track_id"]) if q["track_id"] >= 0 else (0.55, 0.75, 0.95)
        colors.append(np.tile([*c, 1.0], (len(v), 1)))
    tm = trimesh.Trimesh(np.concatenate(verts), np.concatenate(tris), process=False)
    material = pyrender.MetallicRoughnessMaterial(metallicFactor=0.0, roughnessFactor=0.8, baseColorFactor=(1.0, 1.0, 1.0, 1.0))  # floats: pyrender reads ints as 0-255
    prim = pyrender.Primitive(positions=tm.vertices, normals=tm.vertex_normals, indices=tm.faces,
                              color_0=np.concatenate(colors).astype(np.float32), material=material)
    return pyrender.Mesh(primitives=[prim])


def virtual_camera(view, up, real_C):
    centre = np.array([COURT_LENGTH_M / 2, COURT_WIDTH_M / 2, 0.0])
    if view == "top":
        eye = centre + up * 85.0
        return look_at(eye, centre, np.array([0.0, -1.0, 0.0]) if up[2] < 0 else np.array([0.0, 1.0, 0.0]))
    # Oblique: elevated, on the real camera's side of the court, far enough to see the whole court.
    side = np.sign(real_C[1] - centre[1]) or 1.0
    if view == "right_half":  # close-up of the x = 20..40 m half (demo)
        target = np.array([30.5, COURT_WIDTH_M / 2, 0.0])
        return look_at(target + np.array([0.0, side * 25.0, 0.0]) + up * 15.0, target + np.array([0.0, side * 1.0, 0.0]), up)
    # Far away with a narrow field of view: a steep, close camera makes upright people near the image edges lean
    # outwards (perspective), which reads as a pose error.
    eye = centre + np.array([0.0, side * 50.0, 0.0]) + up * 32.0
    return look_at(eye, centre + np.array([0.0, side * 1.0, 0.0]), up)


def main(args):
    faces = load_faces(args.checkpoint_path, os.path.join(args.court_folder, "mhr_faces.npy"))
    renderer = pyrender.OffscreenRenderer(args.width, args.height)
    for video in args.videos:
        name = os.path.splitext(os.path.basename(video))[0]
        cam = dict(np.load(os.path.join(args.court_folder, f"{name}_court_cam.npz")))
        with open(os.path.join(args.results_folder, f"{name}_results.pkl"), "rb") as f:
            results = pickle.load(f)
        real_C = np.nanmedian(cam["C"], axis=0)
        up = np.array([0.0, 0.0, -1.0 if real_C[2] < 0 else 1.0])

        scene = pyrender.Scene(bg_color=[0.93, 0.93, 0.93, 1.0], ambient_light=(0.45, 0.45, 0.45))
        scene.add(floor_mesh(cam["court_texture"], float(cam["texture_margin_m"])))
        scene.add(pyrender.PerspectiveCamera(yfov=np.radians(args.fov_deg), aspectRatio=args.width / args.height),
                  pose=virtual_camera(args.view, up, real_C))
        light_pose = look_at(np.array([20.0, 10.0, 0.0]) + up * 30 + np.array([0, -8.0, 0]), np.array([20.0, 10.0, 0.0]),
                             np.array([1.0, 0.0, 0.0]))
        scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=3.0), pose=light_pose)

        overlay = cv2.VideoCapture(os.path.join(args.results_folder, f"{name}_overlay.mp4"))
        fps = overlay.get(cv2.CAP_PROP_FPS)
        ow, oh = int(overlay.get(cv2.CAP_PROP_FRAME_WIDTH)), int(overlay.get(cv2.CAP_PROP_FRAME_HEIGHT))
        left_w = round(ow * args.height / oh)
        suffix = ("" if args.view == "oblique" else f"_{args.view}") + ("_nosmooth" if args.no_track_smoothing else "")
        out_path = os.path.join(args.court_folder, f"{name}_court3d{suffix}.mp4")
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (left_w + args.width, args.height))

        tilts = []
        frames = results["frames"][: args.max_frames] if args.max_frames > 0 else results["frames"]
        corr = np.zeros((len(frames), 3)) if args.no_tilt_correction else tilt_corrections(frames, cam, up, args.tilt_sigma)
        corr_deg = np.degrees(np.linalg.norm(corr, axis=1))
        all_placed = [place_people(people, cam["H"][t], cam["R"][t], up, Rotation.from_rotvec(corr[t]).as_matrix())
                      if cam["valid"][t] and people else [] for t, people in enumerate(frames)]
        smoothed = {}
        if not args.no_track_smoothing:
            smoothed, track_stats = smooth_tracks(frames, all_placed, cam["H"], fps, pose_sigma=args.pose_sigma)
            for (t, i), sm in smoothed.items():  # record the smoothed placement next to the raw one
                all_placed[t][i].update(t_smoothed=sm["t"], court_xy_smoothed=sm["court_xy"], foot_contact=sm["contact"])
            write_smoothed_csv(os.path.join(args.court_folder, f"{name}_court_positions_smoothed.csv"), frames,
                               all_placed)
            contact = sum(s["contact_frames"] for s in track_stats.values()) / sum(s["frames"] for s in track_stats.values())
            print(f"  per-player smoothing: {len(track_stats)} tracks, a foot planted in {contact:.0%} of person-frames")
        for t, people in enumerate(tqdm(frames, desc=name)):
            ok, left = overlay.read()
            if not ok:
                break
            placed = all_placed[t]
            node = None
            if placed:
                court_verts = [smoothed[(t, i)]["verts"] + smoothed[(t, i)]["t"] if (t, i) in smoothed
                               else p["pred_vertices"] @ q["R"].T + q["t"] for i, (p, q) in enumerate(zip(people, placed))]
                node = scene.add(people_mesh(court_verts, placed, faces))
                tilts += [q["tilt_deg"] for q in placed]
            right, _ = renderer.render(scene)
            if node is not None:
                scene.remove_node(node)
            right = np.ascontiguousarray(right[..., :3][..., ::-1])
            if not cam["valid"][t]:
                cv2.putText(right, "no court pose", (12, args.height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 220), 2)
            left = cv2.resize(left, (left_w, args.height), interpolation=cv2.INTER_AREA)
            cv2.putText(left, "SAM 3D Body - camera view", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(left, "SAM 3D Body - camera view", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            title = "court plane" + ("" if args.no_track_smoothing else " (per-player smoothing, foot locking)")
            cv2.putText(right, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 40), 2, cv2.LINE_AA)
            writer.write(np.concatenate([left, right], axis=1))
        overlay.release()
        writer.release()

        with open(os.path.join(args.court_folder, f"{name}_court_meshes{suffix}.pkl"), "wb") as f:
            pickle.dump({"fps": fps, "up": up, "tilt_correction_rotvec": corr, "camera_C": cam["C"], "camera_R": cam["R"], "frames": all_placed,
                         "note": "unsmoothed court-frame verts = pred_vertices @ R.T + t (pred_vertices from "
                                 "<name>_results.pkl); t_smoothed / court_xy_smoothed / foot_contact: per-player "
                                 "smoothing (court_track_smoothing.smooth_tracks, which also smooths the vertices)"}, f)
        print(f"{name}: tilt correction mean {corr_deg.mean():.1f} deg; body tilt vs floor normal after it: "
              f"median {np.median(tilts):.1f} deg, p90 {np.percentile(tilts, 90):.1f} deg"
              f" -> {out_path}")
    renderer.delete()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--results_folder", default="./output/videos_sam2",
                        help="run_video.py output: <name>_results.pkl and <name>_overlay.mp4")
    parser.add_argument("--court_folder", default="./output/court", help="court_projection.py output")
    parser.add_argument("--checkpoint_path", default="./checkpoints/sam-3d-body-dinov3/model.ckpt", help="for the mesh faces")
    parser.add_argument("--view", default="oblique", choices=["oblique", "top", "right_half"])
    parser.add_argument("--fov_deg", default=27.0, type=float, help="vertical field of view of the virtual camera")
    parser.add_argument("--width", default=1280, type=int)
    parser.add_argument("--height", default=720, type=int)
    parser.add_argument("--max_frames", default=0, type=int, help="0 = all frames")
    parser.add_argument("--no_tilt_correction", action="store_true", help="keep SAM 3D Body's lean (see tilt_corrections)")
    parser.add_argument("--tilt_sigma", default=8.0, type=float, help="Gaussian sigma (frames) of the tilt correction")
    parser.add_argument("--no_track_smoothing", action="store_true", help="no per-player smoothing / foot locking")
    parser.add_argument("--pose_sigma", default=1.5, type=float, help="Gaussian sigma (frames) of the per-player pose smoothing")
    main(parser.parse_args())
