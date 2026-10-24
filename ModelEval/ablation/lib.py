# Shared code for the ablation studies (sam_3d_body env: numpy 2 + scipy). Builds on ~/ModelEval/evaluate.py.
#
# Principles (see ~/ModelEval/ablation/README.md):
#   - a variant is always compared with ITS OWN baseline (raw metric delta), not min-max scored between models;
#   - FIXED people: the reference (frame, person) pairs that all six ranked baseline models reconstructed
#     (the same "common" set evaluate.py uses). A variant is evaluated on the part of that set that it also found,
#     and its baseline on exactly the same rows, so the delta is always on the same people;
#   - uncertainty: paired moving-block bootstrap over frames (blocks of 10 frames, consecutive frames are not
#     independent); the delta's 95% interval comes from the same resampled frames for both sides.
import os.path as osp
import sys

import numpy as np

ME = osp.expanduser("~/ModelEval")
sys.path.insert(0, ME)
import evaluate as ev  # noqa: E402
from models import MODELS, VIDEOS, slug  # noqa: E402

REF_DIR, COMMON_DIR = osp.join(ME, "reference"), osp.join(ME, "common")
MAIN = [n for n, s in MODELS.items() if s["main"]]
SCORED = [(k, d) for k, d, *_ in ev.METRICS if k not in ev.NOT_SCORED]
DIRECTION = {k: d for k, d, *_ in ev.METRICS}
GROUP = {k: g for k, _, _, g, _ in ev.METRICS}
UNIT = {k: u for k, _, u, _, _ in ev.METRICS}
BLOCK = 10


def load_ref(video):
    return ev.load_npz(osp.join(REF_DIR, f"{video}.npz"))


def load_common(name, video, common_dir=COMMON_DIR):
    p = osp.join(common_dir, slug(name), f"{video}.npz")
    return ev.load_npz(p) if osp.exists(p) else None


def fixed_common(ref, matches):
    """Reference rows found by all ranked models (matches: name -> match array)."""
    common = np.ones(len(ref["frame"]), bool)
    for n in MAIN:
        common &= matches[n] >= 0
    return common


# ---------------------------------------------------------------------------------------------------------------
# Per-item metric contributions. Mirrors ev.evaluate() exactly (check_against_evaluate() verifies it), but keeps
# every item with the frame it belongs to, so the metrics can be recomputed on any (bootstrap) subset of frames.
#   items[k] = (frames, num, den): metric = sum(num[sel]) / sum(den[sel]) over the selected items
# ---------------------------------------------------------------------------------------------------------------
def fit_plane(pts, method="ransac", iters=200, seed=0, thresh=0.15):
    """ransac: evaluate.py's estimator (most inliers within 15 cm, LS refit), with its own seed per call;
    lmeds: least median of squares (the plane with the smallest median distance), then the same LS refit.
    LMedS needs no threshold and is less ambiguous when the ankles lie close to a line."""
    rng = np.random.default_rng(seed)
    if method == "ransac":
        return ev.fit_plane_ransac(pts, thresh=thresh, iters=iters, rng=rng)
    best, best_med = None, np.inf
    for _ in range(iters):
        s = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        med = np.median(np.abs((pts - s[0]) @ n))
        if med < best_med:
            best, best_med = (n, s[0]), med
    n, p0 = best
    inl = np.abs((pts - p0) @ n) < max(thresh, 2.5 * best_med)
    c = pts[inl].mean(0)
    return np.linalg.svd(pts[inl] - c)[2][-1], c


def items(ref, m, mi, ok, ground=None):
    """ground: dict(method, iters, seed) for fit_plane; default = evaluate.py's RANSAC, seed = frame index."""
    ground = {"method": "ransac", "iters": 200, "seed": 0, **(ground or {})}
    it = {}
    F = ref["frame"]
    it["coverage"] = (F, 100.0 * (mi >= 0), np.ones(len(F)))  # coverage: all reference people

    a, b = ref["mask"][ok], m["sil"][mi[ok]]
    inter = np.bitwise_count(a & b).sum((1, 2), dtype=np.int64)
    union = np.bitwise_count(a | b).sum((1, 2), dtype=np.int64)
    it["sil_iou"] = (F[ok], inter / np.maximum(union, 1), np.ones(ok.sum()))

    kr = ref["kp2d"][ok]
    vis = np.isfinite(kr[..., 0]) & (np.nan_to_num(kr[..., 2]) > ev.KP_THRESH)
    size = np.maximum(ref["bbox"][ok, 2] - ref["bbox"][ok, 0], ref["bbox"][ok, 3] - ref["bbox"][ok, 1])
    err = np.linalg.norm(m["kp2d"][mi[ok]] - np.nan_to_num(kr[..., :2]), axis=-1) / size[:, None]
    for key, thr in [("pck10", 0.1), ("pck20", 0.2)]:
        it[key] = (F[ok], 100.0 * ((err < thr) & vis).sum(1), vis.sum(1).astype(float))

    fr, a2, a3, ad = [], [], [], []
    for tid in np.unique(ref["track_id"]):
        rows = np.where((ref["track_id"] == tid) & ok)[0]
        rows = rows[np.argsort(F[rows])]
        f = F[rows]
        trip = np.where((f[2:] - f[:-2]) == 2)[0]
        if len(trip) == 0:
            continue
        r0, r1, r2 = mi[rows[trip]], mi[rows[trip + 1]], mi[rows[trip + 2]]
        h = ref["bbox"][rows[trip + 1], 3] - ref["bbox"][rows[trip + 1], 1]
        k2 = m["kp2d"]
        a2.append(np.linalg.norm(k2[r2] - 2 * k2[r1] + k2[r0], axis=-1).mean(1) / h * 100)
        k3 = m["kp3d"]
        root = k3[:, ev.HIP].mean(1)
        rel = k3 - root[:, None]
        a3.append(np.linalg.norm(rel[r2] - 2 * rel[r1] + rel[r0], axis=-1).mean(1) * 1000)
        ad.append(np.abs(root[r2, 2] - 2 * root[r1, 2] + root[r0, 2]) * 1000)
        fr.append(f[trip + 1])
    fr = np.concatenate(fr) if fr else np.zeros(0, int)
    for key, v in [("acc2d", a2), ("acc3d", a3), ("acc_depth", ad)]:
        v = np.concatenate(v) if v else np.zeros(0)
        it[key] = (fr, v, np.ones(len(v)))

    gf, meds, inls = [], [], []
    for t in np.unique(F[ok]):
        rows = mi[ok & (F == t)]
        if len(rows) < 6:
            continue
        pts = m["kp3d"][rows][:, ev.ANK].reshape(-1, 3)
        n, c = fit_plane(pts, ground["method"], ground["iters"], ground["seed"] * 100003 + int(t))
        d = np.abs((pts - c) @ n)
        gf.append(t); meds.append(100 * np.median(d)); inls.append(100 * (d < 0.15).mean())
    gf = np.array(gf, int)
    it["ground_med"] = (gf, np.array(meds), np.ones(len(gf)))
    it["ground_inl"] = (gf, np.array(inls), np.ones(len(gf)))

    # stature std: one item per track (>= 10 rows); tagged with the track's middle frame
    st = ev.stature(m["kp3d"][mi[ok]])
    tids, ff = ref["track_id"][ok], F[ok]
    sf, sv = [], []
    for t in np.unique(tids):
        if (tids == t).sum() >= 10:
            sv.append(100 * st[tids == t].std()); sf.append(int(np.median(ff[tids == t])))
    it["stature_std"] = (np.array(sf, int), np.array(sv), np.ones(len(sv)))
    return it


def aggregate(it, weights=None):
    """metric values; weights: per-frame multiplicity (bootstrap), None = all frames once."""
    out = {}
    for k, (f, num, den) in it.items():
        w = np.ones(len(f)) if weights is None else weights[f]
        d = (w * den).sum()
        out[k] = float((w * num).sum() / d) if d > 0 else float("nan")
    return out


def block_bootstrap_weights(num_frames, n_boot, rng, block=BLOCK):
    """(n_boot, num_frames) frame multiplicities of a circular moving-block bootstrap."""
    nb = int(np.ceil(num_frames / block))
    W = np.zeros((n_boot, num_frames))
    for i in range(n_boot):
        starts = rng.integers(0, num_frames, nb)
        idx = ((starts[:, None] + np.arange(block)[None]) % num_frames).ravel()[:num_frames]
        W[i] = np.bincount(idx, minlength=num_frames)
    return W


def _boot_values(item, W):
    """metric value for every bootstrap row of W (n_boot, num_frames)."""
    f, num, den = item
    Wf = W[:, f]
    d = Wf @ den
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(d > 0, (Wf @ num) / d, np.nan)


def paired_delta(it_base, it_var, num_frames, n_boot=2000, seed=0):
    """-> {metric: (baseline, variant, delta, lo95, hi95)} with a paired block bootstrap over frames."""
    base, var = aggregate(it_base), aggregate(it_var)
    W = block_bootstrap_weights(num_frames, n_boot, np.random.default_rng(seed))
    out = {}
    for k in base:
        ds = _boot_values(it_var[k], W) - _boot_values(it_base[k], W)
        ds = ds[np.isfinite(ds)]
        lo, hi = np.percentile(ds, [2.5, 97.5]) if len(ds) else (np.nan, np.nan)
        out[k] = (base[k], var[k], var[k] - base[k], float(lo), float(hi))
    return out


def pooled_delta(per_video, n_boot=2000, seed=0):
    """Both videos together: per_video = [(it_base, it_var, num_frames)]. Each video is resampled on its own and
    the metric is the mean of the two per-video values (as in evaluate.py's scoring)."""
    rng = np.random.default_rng(seed)
    res = {}
    for k in per_video[0][0]:
        b = np.mean([aggregate({k: ib[k]})[k] for ib, _, _ in per_video])
        v = np.mean([aggregate({k: iv[k]})[k] for _, iv, _ in per_video])
        ds = np.mean([_boot_values(iv[k], W) - _boot_values(ib[k], W)
                      for (ib, iv, n), W in zip(per_video, [block_bootstrap_weights(n, n_boot, rng)
                                                            for _, _, n in per_video])], 0)
        ds = ds[np.isfinite(ds)]
        lo, hi = np.percentile(ds, [2.5, 97.5]) if len(ds) else (np.nan, np.nan)
        res[k] = (float(b), float(v), float(v - b), float(lo), float(hi))
    return res


def check_against_evaluate(ref, m, mi, ok):
    """Sanity check: the per-item aggregation reproduces ev.evaluate() on the same rows."""
    r, _, _ = ev.evaluate(ref, m, mi, ok)
    a = aggregate(items(ref, m, mi, ok))
    # ground_*: evaluate.py's RANSAC shares one generator across all calls (default argument), so its value
    # depends on the evaluation order; here every frame gets a fresh seed -> small differences are expected
    tol = {"ground_med": 2.0, "ground_inl": 3.0}  # seed spread measured: ~±0.5 cm on the 6-model mean
    bad = {k: (r[k], a[k]) for k in a
           if not np.isclose(r[k], a[k], rtol=1e-6, atol=tol.get(k, 1e-6), equal_nan=True)}
    assert not bad, f"per-item metrics differ from evaluate(): {bad}"
    return r, a


# ---------------------------------------------------------------------------------------------------------------
# Scoring (same scheme as evaluate.py by default, with alternatives for ablation F)
# ---------------------------------------------------------------------------------------------------------------
def normalise(vals, direction, how="minmax"):
    vals = np.asarray(vals, float)
    if how == "minmax":
        lo, hi = vals.min(), vals.max()
        s = np.full(len(vals), 0.5) if hi == lo else (vals - lo) / (hi - lo)
        return s if direction > 0 else 1 - s
    if how == "rank":  # 1 = best, 0 = worst, ties averaged
        from scipy.stats import rankdata
        r = rankdata(vals * direction)
        return (r - 1) / (len(vals) - 1)
    if how == "zscore":  # mapped through the normal CDF so that it stays in [0, 1]
        from scipy.stats import norm
        sd = vals.std()
        z = np.zeros(len(vals)) if sd == 0 else (vals - vals.mean()) / sd
        return norm.cdf(direction * z)
    raise ValueError(how)


def score(results, models, weights, speed=None, how="minmax", metrics=None):
    """results[(model, video)] -> metric dict. -> {model: (total, {group: score})}"""
    metrics = metrics or [k for k, _ in SCORED]
    per = {n: {} for n in models}
    for k in metrics:
        vs = []
        for v in VIDEOS:
            vs.append(normalise([results[(n, v)][k] for n in models], DIRECTION[k], how))
        for i, n in enumerate(models):
            per[n][k] = float(np.mean([x[i] for x in vs]))
    if speed:
        sp = [n for n in models if n in speed]
        logs = np.log([speed[n] for n in sp])
        for n, s in zip(sp, normalise(logs, -1, how)):
            per[n]["speed"] = float(s)
    final = {}
    for n in models:
        g = {}
        for k, s in per[n].items():
            g.setdefault(GROUP.get(k, "Sebesség"), []).append(s)
        g = {k: float(np.mean(v)) for k, v in g.items()}
        avail = [k for k in weights if k in g and weights[k] > 0]
        final[n] = (sum(weights[k] * g[k] for k in avail) / sum(weights[k] for k in avail), g)
    return final


def ranking(final):
    return [n for n, _ in sorted(final.items(), key=lambda kv: -kv[1][0])]


def fmt(x, nd=1):
    return "–" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def nd_of(k):
    return 3 if k == "sil_iou" else 1
