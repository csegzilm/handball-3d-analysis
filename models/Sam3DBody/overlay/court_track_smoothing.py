# Per-player temporal smoothing and foot locking for the SAM 3D Body meshes placed on the court
# (court_mesh_render.py). SAM 3D Body works frame by frame, so its 2D foot keypoints jitter 1-4 px, which the
# perspective turns into several cm on the far side of the court (1 px = 3-4.5 cm at the far goal vs 0.8 cm near the
# camera on teszt_video_5mp). Per track (SAM2 track_id):
#   1. each foot is projected to the court separately, at its sole point (sole_point: x of its toe/heel keypoints' mean,
#      y of the lowest one - the mean alone sits above the sole);
#   2. Kalman filter + RTS smoother per foot (constant velocity, offline so no lag), with the measurement noise
#      scaled by the local metres-per-pixel of the homography - far players are trusted less;
#   3. foot contact: a foot is on the floor while its smoothed speed is low and it is not above the other foot;
#      during a contact the foot's court position is locked to the median of that stretch (ramped in and out);
#   4. the mesh is translated so the planted foot sits on its locked point (weighted mean of both feet);
#   5. the pose: court-frame mesh vertices (and 3D keypoints) are Gaussian-smoothed over time per track.
import numpy as np
from scipy.ndimage import gaussian_filter1d

FOOT = {"left": [15, 16, 17], "right": [18, 19, 20]}  # MHR70 big toe, small toe, heel


def sole_point(kp2d):
    """Image point of the sole under (N, 2) foot keypoints: x of their mean, y of the lowest one. The mean alone
    sits above the sole (the toe/heel keypoints are above it, a lifted foot pulls it up): on the tatabanya foot
    clicks it is 6.8 px too high (13.6 px median error, 0.57 m on the court); this is 1.8 px / 10.0 px / 0.31 m."""
    return np.array([kp2d[:, 0].mean(), kp2d[:, 1].max()])


def _project(H, pts):
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def metres_per_pixel(H, px):
    a = _project(H, np.array([px, px + [1.0, 0.0], px + [0.0, 1.0]]))
    return 0.5 * (np.linalg.norm(a[1] - a[0]) + np.linalg.norm(a[2] - a[0]))


def kalman_rts(z, sigma_meas, dt, accel_sigma):
    """Constant-velocity Kalman filter + Rauch-Tung-Striebel smoother on a [T, 2] series (NaN rows = missing).
    Returns smoothed positions [T, 2] and velocities [T, 2]."""
    T = len(z)
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    G = np.array([[0.5 * dt * dt, 0], [0, 0.5 * dt * dt], [dt, 0], [0, dt]])
    Q = G @ G.T * accel_sigma ** 2
    Hm = np.eye(2, 4)
    first = np.flatnonzero(np.all(np.isfinite(z), axis=1))[0]
    x = np.r_[z[first], 0.0, 0.0]
    P = np.diag([1.0, 1.0, 25.0, 25.0])
    xs_f, Ps_f, xs_p, Ps_p = np.zeros((T, 4)), np.zeros((T, 4, 4)), np.zeros((T, 4)), np.zeros((T, 4, 4))
    for t in range(T):
        if t > 0:
            x, P = F @ x, F @ P @ F.T + Q
        xs_p[t], Ps_p[t] = x, P
        if np.all(np.isfinite(z[t])):
            S = Hm @ P @ Hm.T + np.eye(2) * sigma_meas[t] ** 2
            K = P @ Hm.T @ np.linalg.inv(S)
            x = x + K @ (z[t] - Hm @ x)
            P = (np.eye(4) - K @ Hm) @ P
        xs_f[t], Ps_f[t] = x, P
    xs = xs_f.copy()
    for t in range(T - 2, -1, -1):
        C = Ps_f[t] @ F.T @ np.linalg.inv(Ps_p[t + 1])
        xs[t] = xs_f[t] + C @ (xs[t + 1] - xs_p[t + 1])
    return xs[:, :2], xs[:, 2:]


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return list(zip(edges[::2], edges[1::2]))


def contact_mask(speed, height_above_other, speed_thresh, height_thresh, min_frames):
    """Foot on the floor: slow and not lifted above the other foot; 1-frame gaps closed, short runs dropped."""
    c = (speed < speed_thresh) & (height_above_other < height_thresh)
    for a, b in _runs(~c):
        if b - a == 1 and 0 < a and b < len(c):
            c[a:b] = True
    for a, b in _runs(c):
        if b - a < min_frames:
            c[a:b] = False
    return c


def lock_feet(raw, smooth, contact, ramp):
    """Smoothed trajectory with every contact run replaced by the median of its raw positions; the offset is
    ramped in/out over `ramp` frames on both sides so the foot doesn't pop."""
    out = smooth.copy()
    T = len(smooth)
    weight_sum = np.zeros(T)
    offset = np.zeros((T, 2))
    for a, b in _runs(contact):
        seg = raw[a:b][np.all(np.isfinite(raw[a:b]), axis=1)]
        target = np.median(seg, axis=0) if len(seg) else np.median(smooth[a:b], axis=0)
        for t in range(max(0, a - ramp), min(T, b + ramp)):
            w = 1.0 if a <= t < b else 0.5 * (1 - np.cos(np.pi * (1 - (a - t if t < a else t - b + 1) / (ramp + 1))))
            offset[t] += w * (target - smooth[t])
            weight_sum[t] += w
    has = weight_sum > 0
    out[has] = smooth[has] + offset[has] / np.maximum(weight_sum[has], 1.0)[:, None]
    return out


def smooth_tracks(frames, placed, Hs, fps, accel_sigma=8.0, sigma_px=1.5, speed_thresh=0.6, height_thresh=0.05,
                  min_contact_frames=4, ramp=3, pose_sigma=1.5, lock_weight=10.0, weight_sigma=2.0, max_gap=10):
    """frames: run_video.py results["frames"]; placed: court_mesh_render.place_people output per frame (R per
    person: camera -> court incl. tilt correction); Hs: [T,3,3] image->court homographies.

    Returns {(t, i): dict(verts, t, court_xy, contact)} - verts are the smoothed court-frame vertices *relative to*
    the translation t (court verts = verts + t) - and per-track statistics."""
    dt = 1.0 / fps
    by_track = {}
    for t, people in enumerate(frames):
        if not placed[t]:  # no court pose this frame
            continue
        for i, p in enumerate(people):
            by_track.setdefault(int(p.get("track_id", -1)), []).append((t, i))
    out, stats = {}, {}
    for tid, obs in by_track.items():
        # Split the track at gaps longer than max_gap frames - smoothing across them would be a guess.
        pieces, cur = [], [obs[0]]
        for o in obs[1:]:
            if o[0] - cur[-1][0] > max_gap or tid < 0:
                pieces.append(cur)
                cur = []
            cur.append(o)
        pieces.append(cur)
        for piece in pieces:
            _smooth_piece(piece, frames, placed, Hs, dt, accel_sigma, sigma_px, speed_thresh, height_thresh,
                          min_contact_frames, ramp, pose_sigma, lock_weight, weight_sigma, out, stats, tid)
    return out, stats


def _smooth_piece(piece, frames, placed, Hs, dt, accel_sigma, sigma_px, speed_thresh, height_thresh,
                  min_contact_frames, ramp, pose_sigma, lock_weight, weight_sigma, out, stats, tid):
    t0, t1 = piece[0][0], piece[-1][0] + 1
    T = t1 - t0
    idx = {t: i for t, i in piece}
    n_v = len(frames[piece[0][0]][piece[0][1]]["pred_vertices"])
    verts = np.full((T, n_v, 3), np.nan, np.float32)
    kp3d = np.full((T, 70, 3), np.nan)
    feet_raw = {k: np.full((T, 2), np.nan) for k in FOOT}
    sig = {k: np.full(T, np.nan) for k in FOOT}
    for t, i in piece:
        p, R = frames[t][i], placed[t][i]["R"]
        verts[t - t0] = p["pred_vertices"] @ R.T
        kp3d[t - t0] = p["pred_keypoints_3d"] @ R.T
        for k, ids in FOOT.items():
            px = sole_point(p["pred_keypoints_2d"][ids])
            feet_raw[k][t - t0] = _project(Hs[t], px[None])[0]
            sig[k][t - t0] = max(sigma_px * metres_per_pixel(Hs[t], px), 0.01)
    # Frames the track skips inside the piece: interpolate the pose (positions come from the Kalman prediction).
    have = np.isfinite(kp3d[:, 0, 0])
    for arr in (verts, kp3d):
        for t in np.flatnonzero(~have):
            prev, nxt = np.flatnonzero(have[:t])[-1], t + np.flatnonzero(have[t:])[0]
            a = (t - prev) / (nxt - prev)
            arr[t] = (1 - a) * arr[prev] + a * arr[nxt]
    for k in sig:
        sig[k] = np.where(np.isfinite(sig[k]), sig[k], np.nanmedian(sig[k]))

    # Pose: Gaussian over time on the court-frame (rotated, root-relative) mesh and keypoints.
    if pose_sigma > 0 and T > 1:
        verts = gaussian_filter1d(verts, pose_sigma, axis=0, mode="nearest")
        kp3d = gaussian_filter1d(kp3d, pose_sigma, axis=0, mode="nearest")

    up = np.array([0.0, 0.0, -1.0]) if np.median(kp3d[:, 9, 2] - kp3d[:, 15, 2]) < 0 else np.array([0.0, 0.0, 1.0])
    foot3d = {k: kp3d[:, ids].mean(axis=1) for k, ids in FOOT.items()}
    height = {k: foot3d[k] @ up for k in FOOT}
    feet, contact = {}, {}
    for k, other in (("left", "right"), ("right", "left")):
        pos, vel = kalman_rts(feet_raw[k], sig[k], dt, accel_sigma)
        contact[k] = contact_mask(np.linalg.norm(vel, axis=1), height[k] - height[other], speed_thresh,
                                  height_thresh, min_contact_frames)
        feet[k] = lock_feet(feet_raw[k], pos, contact[k], ramp)

    # Translation: the planted foot (weight lock_weight) lands on its locked point and on the floor (z = 0).
    # Weights blend over ~weight_sigma frames: a hard switch between feet would jump the mesh by a stride.
    w = {k: 1.0 + (lock_weight - 1.0) * gaussian_filter1d(contact[k].astype(float), weight_sigma, mode="nearest")
         for k in FOOT}
    wsum = w["left"] + w["right"]
    trans = np.zeros((T, 3))
    for k in FOOT:
        target = np.c_[feet[k], np.zeros(T)]
        trans += (w[k] / wsum)[:, None] * (target - foot3d[k])
    for t, i in piece:
        r = t - t0
        out[(t, i)] = dict(verts=verts[r], t=trans[r],
                           court_xy=(w["left"][r] * feet["left"][r] + w["right"][r] * feet["right"][r]) / wsum[r],
                           contact=(bool(contact["left"][r]), bool(contact["right"][r])))
    st = stats.setdefault(tid, dict(frames=0, contact_frames=0))
    st["frames"] += T
    st["contact_frames"] += int((contact["left"] | contact["right"]).sum())
