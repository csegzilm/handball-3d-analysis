"""
Render PromptHMR results (results.pkl) to an mp4 video, without viser.

Example:
    python scripts/render_video.py --input_video data/examples/boxing.mp4
    python scripts/render_video.py --input_video data/examples/boxing.mp4 --mode overlay
"""
import os
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import sys
import joblib
import numpy as np
import torch
import trimesh
import pyrender
import imageio
import tyro
from typing import Literal
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__) + '/..')
from data_config import SMPLX_PATH
from prompt_hmr.smpl_family import SMPLX as SMPLX_Layer
from prompt_hmr.utils.rotation_conversions import axis_angle_to_matrix
from prompt_hmr.vis.traj import get_floor_mesh
from pipeline.utils import load_video_frames

# OpenCV camera (x right, y down, z forward) -> OpenGL camera (y up, z backward)
CV2GL = np.diag([1., -1., -1., 1.])


def smplx_verts(smplx, people, space):
    """Per track: {frame_idx: vertices (V,3)}.
    space='world': world coordinates (after SLAM + gravity alignment + post-opt).
    space='cam': the per-frame camera-space estimate, which aligns best with the image."""
    out = {}
    for pid, p in people.items():
        if space == 'world':
            w = p['smplx_world']
            rotmat = axis_angle_to_matrix(torch.tensor(np.asarray(w['pose'])).float().reshape(-1, 55, 3))
        else:
            w = p['smplx_cam']
            rotmat = torch.tensor(np.asarray(w['rotmat'])).float()
        with torch.no_grad():
            verts = smplx(global_orient=rotmat[:, :1].cuda(),
                          body_pose=rotmat[:, 1:22].cuda(),
                          betas=torch.tensor(np.asarray(w['shape'])).float().cuda(),
                          transl=torch.tensor(np.asarray(w['trans'])).float().cuda()).vertices.cpu().numpy()
        out[pid] = (int(p['track_id']), dict(zip(p['frames'].tolist(), verts)))
    return out


def look_at(eye, target, up):
    """OpenGL camera pose (camera-to-world) looking from eye at target."""
    z = eye - target
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, eye
    return T


class SceneRenderer:
    def __init__(self, width, height, faces, colors):
        self.r = pyrender.OffscreenRenderer(width, height)
        self.faces = faces
        self.colors = colors
        self.w, self.h = width, height

    def render(self, meshes, cam, cam_pose, floor=None, bg=None):
        """meshes: list of (track_id, verts). Returns RGB uint8 image."""
        bg_color = [1., 1., 1., 0.] if bg is not None else [0.95, 0.95, 0.95, 1.]
        scene = pyrender.Scene(bg_color=bg_color, ambient_light=[0.35, 0.35, 0.35])
        for tid, v in meshes:
            c = self.colors[tid % len(self.colors)]
            mat = pyrender.MetallicRoughnessMaterial(
                metallicFactor=0.0, roughnessFactor=0.7, alphaMode='OPAQUE',
                baseColorFactor=[c[0], c[1], c[2], 1.0])
            tm = trimesh.Trimesh(v, self.faces, process=False)
            scene.add(pyrender.Mesh.from_trimesh(tm, material=mat, smooth=True))
        if floor is not None:
            scene.add(floor)
        scene.add(cam, pose=cam_pose)
        scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=3.0), pose=cam_pose)

        flags = pyrender.RenderFlags.RGBA if bg is not None else pyrender.RenderFlags.NONE
        color, _ = self.r.render(scene, flags=flags)
        if bg is None:
            return color[..., :3]
        alpha = color[..., 3:4].astype(np.float32) / 255.
        return (color[..., :3] * alpha + bg * (1 - alpha)).astype(np.uint8)


def main(input_video: str = 'data/examples/boxing.mp4',
         mode: Literal['both', 'overlay', 'world'] = 'both',
         output: str | None = None,
         overlay_source: Literal['cam', 'world'] = 'cam',
         world_view: Literal['camera', 'top', 'behind'] = 'camera',
         max_frames: int | None = None,
         crf: int = 18):
    """
    Args:
        input_video: the same video that was passed to demo_video.py.
        mode: 'overlay' = meshes over the original frames, 'world' = 3D world view
              with floor, 'both' = the two side by side.
        overlay_source: 'cam' = camera-space estimate (best image alignment),
              'world' = world results projected back with the SLAM camera (shows drift).
        world_view: viewpoint of the 3D world panel. 'top' = bird's-eye view (floor tiles are
              0.5 m), 'camera' = from the real camera, 'behind' = far behind and above.
        output: output mp4 path (default: results/<name>/render_<mode>.mp4).
        max_frames: render only the first N frames (for quick tests).
        crf: H.264 quality (lower = better, 18 is visually lossless).
    """
    output_folder = 'results/' + os.path.basename(input_video).split('.')[0]
    res_file = f'{output_folder}/results.pkl'
    assert os.path.isfile(res_file), f'{res_file} not found, run scripts/demo_video.py first'
    results = joblib.load(res_file)

    # Frames are re-read exactly as the pipeline did (same resize / fps)
    images, _, fps = load_video_frames(input_video, output_folder, max_height=896, max_fps=60)
    cam_w = results['camera_world']
    # Rwc/Twc can be stale after post-optimization (older results.pkl), so derive them
    # from Rcw/Tcw, which is what the pipeline itself uses for export
    cam_w['Rwc'] = cam_w['Rcw'].transpose(0, 2, 1)
    cam_w['Twc'] = -np.einsum('bij,bj->bi', cam_w['Rwc'], cam_w['Tcw'])
    n = min(len(images), len(cam_w['Rcw']))
    if max_frames is not None:
        n = min(n, max_frames)
    H, W = images.shape[1:3]

    smplx = SMPLX_Layer(SMPLX_PATH).cuda()
    faces = smplx.faces if isinstance(smplx.faces, np.ndarray) else smplx.faces.cpu().numpy()
    colors = np.loadtxt(os.path.join(os.path.dirname(__file__), '../prompt_hmr/vis/colors.txt')) / 255.
    tracks = smplx_verts(smplx, results['people'], 'world')
    if mode != 'world':
        tracks_cam = smplx_verts(smplx, results['people'], overlay_source)
    renderer = SceneRenderer(W, H, faces, colors)

    def meshes_at(tr, i):
        return [(tid, fr[i]) for tid, fr in tr.values() if i in fr]

    # Overlay camera: the estimated intrinsics
    f = float(cam_w['img_focal'])
    cx, cy = cam_w['img_center']
    cam_overlay = pyrender.IntrinsicsCamera(fx=f, fy=f, cx=cx, cy=cy, znear=0.05, zfar=200.)

    # World view: fixed camera behind/above the average video camera, looking at the people
    if mode != 'overlay':
        all_v = np.concatenate([np.stack(list(fr.values()))[:, ::50] for _, fr in tracks.values()])
        gv, gf, gc = get_floor_mesh(torch.tensor(all_v), scale=1.3)
        floor_tm = trimesh.Trimesh(np.asarray(gv), np.asarray(gf), vertex_colors=np.asarray(gc).astype(np.uint8), process=False)
        floor = pyrender.Mesh.from_trimesh(floor_tm, smooth=False)

        up = np.array([0., 1., 0.])  # the world frame of the pipeline is y-up
        pts = all_v.reshape(-1, 3)
        target = (pts.min(0) + pts.max(0)) / 2
        cam_pos = cam_w['Twc'][:n].mean(0)
        # Horizontal viewing direction of the video camera
        fwd = cam_w['Rwc'][:n, :, 2].mean(0)
        fwd[1] = 0
        fwd = fwd / (np.linalg.norm(fwd) + 1e-8)
        side = np.cross(up, fwd)
        yfov = np.deg2rad(50)
        cam_world = pyrender.PerspectiveCamera(yfov=yfov, aspectRatio=W / H, znear=0.05, zfar=500.)

        if world_view == 'top':
            # Bird's-eye view, oriented like the video: up in the image = away from the camera
            span_depth = np.ptp(pts @ fwd)
            span_side = np.ptp(pts @ side)
            height = 1.15 * max(span_depth, span_side / (W / H)) / (2 * np.tan(yfov / 2))
            world_pose = look_at(target + up * (height + 2.0), target, fwd)
        elif world_view == 'camera':
            # The real camera (pose + intrinsics) in the world frame, so the people are
            # easy to match with the video; the floor shows where they stand in 3D
            pose = np.eye(4)
            pose[:3, :3] = cam_w['Rwc'][0]
            pose[:3, 3] = cam_pos
            world_pose = pose @ CV2GL
            cam_world = cam_overlay
        else:
            back = cam_pos - target
            back[1] = 0
            back = back / (np.linalg.norm(back) + 1e-8)
            dist = max(4.0, 0.9 * np.ptp(pts, axis=0).max())
            world_pose = look_at(target + back * dist + up * dist * 0.6, target, up)

    if output is None:
        output = f'{output_folder}/render_{mode}.mp4'
    writer = imageio.get_writer(output, fps=fps, codec='libx264', quality=None,
                                pixelformat='yuv420p', ffmpeg_params=['-crf', str(crf)],
                                macro_block_size=2)

    for i in tqdm(range(n), desc='Rendering'):
        panels = []
        if mode in ('both', 'overlay'):
            Twc = np.eye(4)
            if overlay_source == 'world':
                Twc[:3, :3], Twc[:3, 3] = cam_w['Rwc'][i], cam_w['Twc'][i]
            panels.append(renderer.render(meshes_at(tracks_cam, i), cam_overlay, Twc @ CV2GL, bg=images[i]))
        if mode in ('both', 'world'):
            panels.append(renderer.render(meshes_at(tracks, i), cam_world, world_pose, floor=floor))
        writer.append_data(np.concatenate(panels, axis=1))

    writer.close()
    print(f'Saved video to {output}')


if __name__ == '__main__':
    tyro.cli(main)
