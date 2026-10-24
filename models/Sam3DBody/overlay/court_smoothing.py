# Temporal smoothing of per-frame court homographies (court_projection.py).
#
# Step 1 (fusion, optional but default): the floor's frame-to-frame image motion is measured directly from the
# video (floor_motion: Lucas-Kanade corners on the floor, people masked out, RANSAC homography). Every frame's
# control points are then re-estimated from the raw line fits of the frames around it (Gaussian window,
# window_sigma frames), carried into this frame through that motion. This removes the slow wander of the line
# fits (up to 34 cm on teszt_video_5mp after the short Gaussian alone) while following real camera motion.
#
# Step 2 (short Gaussian):
# Four fixed image control points on the floor are projected through every frame's homography; their court
# positions (metres) are smoothed over time - Hampel outlier rejection, gap interpolation, centred Gaussian
# (offline, no lag) - and each frame's homography is rebuilt from the four smoothed correspondences. Four point
# pairs determine a homography exactly, so a noise-free sequence is returned unchanged (no bias), and a moving
# camera only moves the control points' court positions smoothly.
#
# Rejected alternative (see PALYA_VETITES.md): smoothing the 6-DOF camera pose K [r1 r2 t] under one fixed K.
# MoGe's K is not exactly consistent with the homographies (|r1|/|r2| = 0.988), so the rigid pose shifted the
# projection by 1-2 m.
#
# Camera pose is still recovered from the smoothed homography (decompose) - only for the mesh orientation.
# Court frame: x along the 40 m sideline, y along the 20 m goal line, z = x cross y. With this repo's court
# template z points *into* the floor (the camera centre C has negative z), so "up" is -z.
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d


def control_points(image_size, top=0.45, bottom=0.95, left=0.15, right=0.85):
    """Four image points (px) spanning the lower, floor-covered part of the frame."""
    w, h = image_size
    return np.array([[left * w, top * h], [right * w, top * h], [right * w, bottom * h], [left * w, bottom * h]],
                    dtype=np.float64)


def _project(H, pts):
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3], p[:, 2]


def decompose(H, K, image_size):
    """image->court homography -> (R world->camera, camera centre C in court metres, |r1|/|r2|).
    The ratio is 1 for a K that is exactly consistent with the homography."""
    m = np.linalg.inv(K) @ np.linalg.inv(H)
    lam = 2.0 / (np.linalg.norm(m[:, 0]) + np.linalg.norm(m[:, 1]))
    # Sign: the court point seen at the image centre must be in front of the camera (positive depth).
    q = H @ np.array([image_size[0] / 2, image_size[1] / 2, 1.0])
    if (m @ (q / q[2]))[2] < 0:
        lam = -lam
    r1, r2, t = lam * m[:, 0], lam * m[:, 1], lam * m[:, 2]
    u, _, vt = np.linalg.svd(np.stack([r1, r2, np.cross(r1, r2)], axis=1))
    R = u @ vt
    return R, -R.T @ t, np.linalg.norm(m[:, 0]) / np.linalg.norm(m[:, 1])


def _hampel(x, half_window, n_sigmas, floor):
    """Boolean outlier mask for a [T, D] series (NaN = missing); a frame is an outlier if any component
    deviates from the local median by more than max(n_sigmas * 1.4826 * MAD, floor)."""
    out = np.zeros(len(x), dtype=bool)
    for i in range(len(x)):
        win = x[max(0, i - half_window): i + half_window + 1]
        win = win[np.all(np.isfinite(win), axis=1)]
        if len(win) < 3 or not np.all(np.isfinite(x[i])):
            continue
        med = np.median(win, axis=0)
        mad = 1.4826 * np.median(np.abs(win - med), axis=0)
        out[i] = bool(np.any(np.abs(x[i] - med) > np.maximum(n_sigmas * mad, floor)))
    return out


def _fill_gaps(x, valid, max_gap):
    """Linear interpolation over invalid runs of at most max_gap frames (at the ends: nearest value).
    Returns (filled series, mask of frames that now have a value)."""
    idx = np.nonzero(valid)[0]
    have = valid.copy()
    x = x.copy()
    for i in np.nonzero(~valid)[0]:
        prev, nxt = idx[idx < i], idx[idx > i]
        if len(prev) and len(nxt) and nxt[0] - prev[-1] - 1 <= max_gap:
            a = (i - prev[-1]) / (nxt[0] - prev[-1])
            x[i], have[i] = (1 - a) * x[prev[-1]] + a * x[nxt[0]], True
        elif len(prev) and not len(nxt) and i - prev[-1] <= max_gap:
            x[i], have[i] = x[prev[-1]], True
        elif len(nxt) and not len(prev) and nxt[0] - i <= max_gap:
            x[i], have[i] = x[nxt[0]], True
    return x, have


def _smooth_segments(x, have, sigma):
    """Centred Gaussian smoothing separately on every contiguous run of `have` frames."""
    if sigma <= 0:
        return x
    x = x.copy()
    edges = np.flatnonzero(np.diff(np.r_[0, have.astype(int), 0]))
    for start, stop in zip(edges[::2], edges[1::2]):
        x[start:stop] = gaussian_filter1d(x[start:stop], sigma, axis=0, mode="nearest")
    return x


def floor_motion(video, Hs, boxes=None, max_corners=2000, min_inliers=40, court_margin_m=3.0):
    """Frame-to-frame image motion of the floor: D [T-1, 3, 3], D[t] maps frame t pixels to frame t+1 pixels
    (NaN where it couldn't be measured). Corners are tracked with pyramidal Lucas-Kanade (forward-backward
    checked) only on the floor - pixels the frame's raw court homography maps inside the court plus a margin -
    and outside the people's boxes; a RANSAC homography over them is the floor's motion, exact for a panning /
    zooming camera and for any camera motion as far as the floor plane is concerned.
    boxes: optional {frame: [N, 4] xyxy} of people to mask out."""
    cap = cv2.VideoCapture(video)
    ok, frame = cap.read()
    prev = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = prev.shape
    ys, xs = np.mgrid[0:h:8, 0:w:8]
    grid = np.c_[xs.ravel(), ys.ravel()].astype(np.float64)
    last_H = next((H for H in Hs if np.all(np.isfinite(H))), None)
    D = np.full((len(Hs) - 1, 3, 3), np.nan)
    for t in range(len(Hs) - 1):
        ok, frame = cap.read()
        if not ok:
            break
        cur = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if np.all(np.isfinite(Hs[t])):
            last_H = Hs[t]
        mask = np.zeros((h, w), np.uint8)
        if last_H is not None:
            xy, wz = _project(last_H, grid)
            inside = (wz * np.sign(np.median(wz)) > 0) & (xy[:, 0] > -court_margin_m) & (xy[:, 0] < 40 + court_margin_m) \
                & (xy[:, 1] > -court_margin_m) & (xy[:, 1] < 20 + court_margin_m)
            small = inside.reshape(ys.shape).astype(np.uint8) * 255
            mask = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        for x1, y1, x2, y2 in (boxes or {}).get(t, []):
            pad = 0.1 * (x2 - x1)
            mask[max(0, int(y1 - pad)): int(y2 + pad), max(0, int(x1 - pad)): int(x2 + pad)] = 0
        p0 = cv2.goodFeaturesToTrack(prev, max_corners, 0.01, 8, mask=mask)
        if p0 is not None and len(p0) >= min_inliers:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, winSize=(21, 21), maxLevel=3)
            pb, stb, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, winSize=(21, 21), maxLevel=3)
            good = (st.ravel() == 1) & (stb.ravel() == 1) & (np.linalg.norm((pb - p0).reshape(-1, 2), axis=1) < 0.5)
            if good.sum() >= min_inliers:
                M, inl = cv2.findHomography(p0[good], p1[good], cv2.RANSAC, 1.0)
                if M is not None and inl.sum() >= min_inliers:
                    D[t] = M / M[2, 2]
        prev = cur
    cap.release()
    return D


def _motion_px(D, image_size):
    """Per frame pair: mean displacement (px) of a 3x3 grid of image points under the floor motion."""
    w, h = image_size
    g = np.array([[x, y] for x in (0.2 * w, 0.5 * w, 0.8 * w) for y in (0.5 * h, 0.7 * h, 0.9 * h)])
    return np.array([np.linalg.norm(_project(M, g)[0] - g, axis=1).mean() if np.all(np.isfinite(M)) else np.inf
                     for M in D])


def _fuse_through_motion(Hs, court, D, src, window_sigma, motion_sigma_px, image_size, min_reject_m=0.1):
    """Re-estimates every frame's control-point court positions from the raw fits of the frames around it,
    carried into this frame with the measured image motion: frame s's fit, seen from frame t, is H_s . (t -> s).
    Robust weighted mean: Gaussian in time (window_sigma frames) times Gaussian in the image motion accumulated
    between the two frames (motion_sigma_px) - a chained motion estimate drifts with the motion it spans, so a
    still camera averages over seconds while a fast pan only over a few frames. Estimates further than
    3 MAD / min_reject_m from the median are dropped. The chain stops at a pair whose motion couldn't be measured."""
    T = len(Hs)
    reach = int(np.ceil(3 * window_sigma))
    step_px = _motion_px(D, image_size)
    fused = np.full_like(court, np.nan)
    for t in range(T):
        estimates, weights = [], []
        for direction in (1, -1):
            m = np.eye(3)  # frame t pixels -> frame s pixels
            path = 0.0  # image motion accumulated between t and s
            for s in range(t, t + direction * (reach + 1), direction):
                if s < 0 or s >= T:
                    break
                if s != t:
                    path += step_px[s - 1] if direction == 1 else step_px[s]
                    if path > 3 * motion_sigma_px:
                        break
                    step = D[s - 1] if direction == 1 else (np.linalg.inv(D[s]) if np.all(np.isfinite(D[s])) else None)
                    if step is None or not np.all(np.isfinite(step)):
                        break
                    m = step @ m
                if direction == -1 and s == t:
                    continue  # counted once, in the forward pass
                if np.all(np.isfinite(court[s])):
                    xy, wz = _project(Hs[s] @ m, src)
                    if np.all(wz * wz[0] > 0):
                        estimates.append(xy.ravel())
                        weights.append(np.exp(-0.5 * ((s - t) / window_sigma) ** 2 - 0.5 * (path / motion_sigma_px) ** 2))
        if not estimates:
            continue
        e, wgt = np.array(estimates), np.array(weights)
        med = np.median(e, axis=0)
        dev = np.abs(e - med).max(axis=1)
        keep = dev <= max(3 * 1.4826 * np.median(dev), min_reject_m)
        fused[t] = (e[keep] * wgt[keep, None]).sum(axis=0) / wgt[keep].sum()
    return fused


def smooth_homographies(Hs, image_size, sigma=4.0, hampel_half_window=7, hampel_sigmas=3.0, hampel_floor_m=0.1,
                        max_gap=15, K=None, motion=None, window_sigma=80.0, motion_sigma_px=20.0):
    """Hs: [T, 3, 3] image->court (NaN = no fit). Returns H [T,3,3] (smoothed), valid [T], outlier [T] and,
    when K is given, the camera pose of every smoothed frame: R [T,3,3] (world->camera), C [T,3] and the
    |r1|/|r2| ratio of the raw fits (how consistent K is with them).
    motion: optional floor_motion() output - then every frame is first re-estimated from the fits of the frames
    within ~3 * window_sigma around it (_fuse_through_motion), which removes the slow wander a short Gaussian
    can't; the Hampel / Gaussian steps follow on the fused series."""
    T = len(Hs)
    src = control_points(image_size)
    raw_ok = np.array([np.all(np.isfinite(H)) for H in Hs])
    court = np.full((T, 8), np.nan)
    for i in np.nonzero(raw_ok)[0]:
        xy, w = _project(Hs[i], src)
        if np.all(w * w[0] > 0):  # all four on the same (visible) side of the horizon
            court[i] = xy.ravel()
    raw_court = court
    if motion is not None:
        court = _fuse_through_motion(Hs, court, motion, src, window_sigma, motion_sigma_px, image_size)
    have_pts = np.all(np.isfinite(court), axis=1)

    outlier = _hampel(court, hampel_half_window, hampel_sigmas, hampel_floor_m)
    filled, have = _fill_gaps(np.nan_to_num(court), have_pts & ~outlier, max_gap)
    smoothed = _smooth_segments(filled, have, sigma)

    H_s = np.full((T, 3, 3), np.nan)
    for i in np.nonzero(have)[0]:
        H_s[i] = cv2.getPerspectiveTransform(src.astype(np.float32), smoothed[i].reshape(4, 2).astype(np.float32))
    out = {"H": H_s, "valid": have, "outlier": outlier, "control_points_px": src,
           "control_points_court_raw": raw_court, "control_points_court": np.where(have[:, None], smoothed, np.nan)}

    if K is not None:
        R = np.full((T, 3, 3), np.nan)
        C = np.full((T, 3), np.nan)
        ratio = np.full(T, np.nan)
        for i in np.nonzero(have)[0]:
            R[i], C[i], _ = decompose(H_s[i], K, image_size)
        for i in np.nonzero(raw_ok)[0]:
            ratio[i] = decompose(Hs[i], K, image_size)[2]
        out.update(R=R, C=C, r1_r2_ratio=ratio)
    return out
