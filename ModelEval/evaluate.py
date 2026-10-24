# Metrics, scoring and report for the model comparison (any env with numpy + scipy; reads common/ and reference/).
# See ~/ModelEval/KIERTEKELES.md for what each metric means and why.
#
# Every model row is matched per frame to the reference people (SAM2 tracks) by box IoU (Hungarian, IoU >= 0.4,
# model box = projected mesh extent), so all models are treated the same way regardless of their own IDs.
import argparse
import json
import os
import os.path as osp
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from models import MODELS, VIDEOS, slug

KP_THRESH = 0.05      # Keypoint R-CNN visibility threshold (same as detectron2's visualizer)
MATCH_IOU = 0.4
HIP, SHO, NOSE, ANK, KNEE = [11, 12], [5, 6], 0, [15, 16], [13, 14]

# name, direction (+1 higher is better), unit, group, description
METRICS = [
    ("coverage", +1, "%", "Lefedettség", "a referencia-emberek hány %-át rekonstruálja"),
    ("sil_iou", +1, "", "2D illeszkedés", "mesh-sziluett és SAM2-maszk IoU"),
    ("pck10", +1, "%", "2D illeszkedés", "PCK@0.1 a Keypoint R-CNN-hez képest"),
    ("pck20", +1, "%", "2D illeszkedés", "PCK@0.2 a Keypoint R-CNN-hez képest"),
    ("acc2d", -1, "%h/f²", "Időbeli stabilitás", "2D kulcspont-gyorsulás, box-magasság %-ában"),
    ("acc3d", -1, "mm/f²", "Időbeli stabilitás", "gyökér-relatív 3D ízületgyorsulás"),
    ("acc_depth", -1, "mm/f²", "Időbeli stabilitás", "a gyökér mélységének gyorsulása"),
    ("ground_med", -1, "cm", "3D konzisztencia", "a bokák medián távolsága a közös talajsíktól"),
    ("ground_inl", +1, "%", "3D konzisztencia", "a bokák hány %-a van a síktól 15 cm-en belül"),
    ("stature_ok", +1, "%", "3D konzisztencia", "a testmagasságok hány %-a esik 1,55–2,10 m közé (nem pontozott, lásd NOT_SCORED)"),
    ("stature_std", -1, "cm", "3D konzisztencia", "egy ember becsült magasságának szórása időben"),
]


# Shown in the tables but left out of the score: the joint-based stature estimate is ~20-30 cm short for every
# model (sole and top of the head are missing), so the fixed 1.55-2.10 m window mostly measures that bias.
NOT_SCORED = {"stature_ok"}


def box_iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None] - inter + 1e-9)


def load_npz(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def match(ref, m):
    """-> array len(ref rows): matched model row index or -1."""
    out = np.full(len(ref["frame"]), -1)
    for t in np.unique(ref["frame"]):
        ri, mi = np.where(ref["frame"] == t)[0], np.where(m["frame"] == t)[0]
        iou = box_iou(ref["bbox"][ri], m["bbox"][mi])
        if iou.size:
            r, c = linear_sum_assignment(-iou)
            ok = iou[r, c] >= MATCH_IOU
            out[ri[r[ok]]] = mi[c[ok]]
    return out


def fit_plane_ransac(pts, thresh=0.15, iters=200, rng=np.random.default_rng(0)):
    best, best_n = None, -1
    for _ in range(iters):
        s = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        d = np.abs((pts - s[0]) @ n)
        if (d < thresh).sum() > best_n:
            best, best_n = (n, s[0]), (d < thresh).sum()
    n, p0 = best
    inl = np.abs((pts - p0) @ n) < thresh
    c = pts[inl].mean(0)  # least-squares refit on inliers
    n = np.linalg.svd(pts[inl] - c)[2][-1]
    return n, c


def stature(kp3d):
    """Approximate standing height from COCO joints (m): leg + trunk + neck/head + ~10 cm to the top of the head."""
    leg = (np.linalg.norm(kp3d[:, ANK] - kp3d[:, KNEE], axis=-1) + np.linalg.norm(kp3d[:, KNEE] - kp3d[:, HIP], axis=-1)).mean(1)
    hip, sho = kp3d[:, HIP].mean(1), kp3d[:, SHO].mean(1)
    return leg + np.linalg.norm(sho - hip, axis=-1) + np.linalg.norm(kp3d[:, NOSE] - sho, axis=-1) + 0.10


def evaluate(ref, m, mi=None, subset=None):
    """Coverage on all reference people; every other metric only on `subset` (default: all matched) so that
    models are compared on the same people (a model that finds only the easy, large people is not favoured)."""
    res, extra = {}, {}
    if mi is None:
        mi = match(ref, m)
    res["coverage"] = 100 * (mi >= 0).mean()
    ok = (mi >= 0) if subset is None else (mi >= 0) & subset
    extra["evaluated_rows"] = int(ok.sum())
    extra["unmatched_model_rows"] = int(len(m["frame"]) - len(np.unique(mi[mi >= 0])))
    extra["model_persons_per_frame"] = len(m["frame"]) / int(ref["num_frames"])

    # silhouette IoU (1/4 resolution)
    assert tuple(ref["mask_shape"]) == tuple(m["sil_shape"]), "reference mask and silhouette resolution differ"
    a, b = ref["mask"][ok], m["sil"][mi[ok]]  # bit-packed; popcount instead of unpacking (8x less memory)
    inter = np.bitwise_count(a & b).sum((1, 2), dtype=np.int64)
    union = np.bitwise_count(a | b).sum((1, 2), dtype=np.int64)
    res["sil_iou"] = float((inter / np.maximum(union, 1)).mean())

    # PCK against Keypoint R-CNN
    kr = ref["kp2d"][ok]
    vis = np.isfinite(kr[..., 0]) & (np.nan_to_num(kr[..., 2]) > KP_THRESH)
    size = np.maximum(ref["bbox"][ok, 2] - ref["bbox"][ok, 0], ref["bbox"][ok, 3] - ref["bbox"][ok, 1])
    err = np.linalg.norm(m["kp2d"][mi[ok]] - np.nan_to_num(kr[..., :2]), axis=-1) / size[:, None]
    res["pck10"] = 100 * (err[vis] < 0.1).mean()
    res["pck20"] = 100 * (err[vis] < 0.2).mean()

    # temporal stability along the reference tracks (only frame triplets matched in all three frames)
    a2, a3, ad = [], [], []
    for tid in np.unique(ref["track_id"]):
        rows = np.where((ref["track_id"] == tid) & ok)[0]
        rows = rows[np.argsort(ref["frame"][rows])]
        f = ref["frame"][rows]
        trip = np.where((f[2:] - f[:-2]) == 2)[0]
        if len(trip) == 0:
            continue
        r0, r1, r2 = mi[rows[trip]], mi[rows[trip + 1]], mi[rows[trip + 2]]
        h = (ref["bbox"][rows[trip + 1], 3] - ref["bbox"][rows[trip + 1], 1])
        k2 = m["kp2d"]
        a2 += list((np.linalg.norm(k2[r2] - 2 * k2[r1] + k2[r0], axis=-1).mean(1) / h * 100))
        k3 = m["kp3d"]; root = k3[:, HIP].mean(1)
        rel = k3 - root[:, None]
        a3 += list(np.linalg.norm(rel[r2] - 2 * rel[r1] + rel[r0], axis=-1).mean(1) * 1000)
        ad += list(np.abs(root[r2, 2] - 2 * root[r1, 2] + root[r0, 2]) * 1000)
    res["acc2d"], res["acc3d"], res["acc_depth"] = float(np.mean(a2)), float(np.mean(a3)), float(np.mean(ad))

    # ground plane: per frame, RANSAC plane through the ankles of everyone matched in that frame
    meds, inls, normals = [], [], []
    for t in np.unique(ref["frame"][ok]):
        rows = mi[ok & (ref["frame"] == t)]
        if len(rows) < 6:
            continue
        pts = m["kp3d"][rows][:, ANK].reshape(-1, 3)
        n, c = fit_plane_ransac(pts)
        d = np.abs((pts - c) @ n)
        meds.append(np.median(d)); inls.append((d < 0.15).mean()); normals.append(n * np.sign(n[1] or 1))
    if normals:
        res["ground_med"], res["ground_inl"] = 100 * float(np.mean(meds)), 100 * float(np.mean(inls))
        nm = np.median(normals, 0); nm /= np.linalg.norm(nm)
        extra["ground_normal_jitter_deg"] = float(np.degrees(np.arccos(np.clip(np.abs(np.array(normals) @ nm), 0, 1))).mean())
    else:  # fewer than 6 matched people in every frame
        res["ground_med"] = res["ground_inl"] = extra["ground_normal_jitter_deg"] = float("nan")

    # stature
    st = stature(m["kp3d"][mi[ok]])
    tids = ref["track_id"][ok]
    per_track = [st[tids == t] for t in np.unique(tids) if (tids == t).sum() >= 10]
    med = np.array([np.median(s) for s in per_track])
    res["stature_ok"] = 100 * float(((med > 1.55) & (med < 2.10)).mean())
    res["stature_std"] = 100 * float(np.mean([s.std() for s in per_track]))
    extra["stature_median_m"] = float(np.median(med))

    # tracking vs. reference (only meaningful for models with their own tracker)
    sw, frag = 0, []
    for tid in np.unique(ref["track_id"][ok]):
        rows = np.where((ref["track_id"] == tid) & ok)[0]
        ids = m["track_id"][mi[rows[np.argsort(ref["frame"][rows])]]]
        sw += int((ids[1:] != ids[:-1]).sum()); frag.append(len(np.unique(ids)))
    extra["id_switches_per_100_frames"] = 100 * sw / int(ref["num_frames"])
    extra["model_ids_per_reference_person"] = float(np.mean(frag))
    return res, extra, mi


def pa_mpjpe(x, y):
    """Procrustes-aligned MPJPE (mm) between (N, J, 3) arrays."""
    out = []
    for a, b in zip(x, y):
        a, b = a - a.mean(0), b - b.mean(0)
        U, S, Vt = np.linalg.svd(b.T @ a)
        R = U @ Vt
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1; R = U @ Vt
        s = S.sum() / (b ** 2).sum()
        out.append(np.linalg.norm(a - s * b @ R, axis=-1).mean())
    return 1000 * float(np.mean(out))


def main(args):
    cfg = json.load(open(args.config))
    weights, speed = cfg["weights"], cfg.get("speed_s_per_frame", {})
    results, extras, matches, commons = {}, {}, {}, {}
    for video in VIDEOS:
        ref = load_npz(osp.join(args.reference_dir, f"{video}.npz"))
        loaded = {}
        for name in MODELS:
            p = osp.join(args.common_dir, slug(name), f"{video}.npz")
            if not osp.exists(p):
                print(f"[skip] {name} / {video}")
                continue
            m = load_npz(p)
            loaded[name] = (m, match(ref, m))
        # quality metrics on the reference people that every ranked model reconstructed
        common = np.ones(len(ref["frame"]), bool)
        for name, (m, mi) in loaded.items():
            if MODELS[name]["main"]:
                common &= mi >= 0
        print(f"{video}: {common.sum()} of {len(common)} reference (frame, person) pairs found by all ranked models")
        for name, (m, mi) in loaded.items():
            r, e, mi = evaluate(ref, m, mi, None if args.all_people else common)
            results[(name, video)], extras[(name, video)], matches[(name, video)] = r, e, mi
            commons[(name, video)] = m["kp3d"]
            print(f"{name:30s} {video:18s} " + " ".join(f"{k}={v:.2f}" for k, v in r.items()))

    # cross-model agreement (PA-MPJPE on reference people matched by both models)
    agree = defaultdict(dict)
    names = [n for n in MODELS if all((n, v) in results for v in VIDEOS)]
    for a in names:
        for b in names:
            if a >= b:
                continue
            vals = []
            for v in VIDEOS:
                ma, mb = matches[(a, v)], matches[(b, v)]
                both = (ma >= 0) & (mb >= 0)
                vals.append(pa_mpjpe(commons[(a, v)][ma[both]], commons[(b, v)][mb[both]]))
            agree[a][b] = agree[b][a] = float(np.mean(vals))

    # scoring: per video and metric, min-max over the ranked ("main") models -> [0, 1]; weighted mean over groups
    main_models = [n for n in names if MODELS[n]["main"]]
    scores = {n: defaultdict(list) for n in main_models}
    for v in VIDEOS:
        for key, direction, *_ in METRICS:
            if key in NOT_SCORED:
                continue
            vals = np.array([results[(n, v)][key] for n in main_models])
            lo, hi = vals.min(), vals.max()
            for n, x in zip(main_models, vals):
                s = 0.5 if hi == lo else (x - lo) / (hi - lo)
                scores[n][key].append(s if direction > 0 else 1 - s)
        if speed:
            sp = {n: speed[n] for n in main_models if n in speed}
            lo, hi = np.log(min(sp.values())), np.log(max(sp.values()))
            for n, x in sp.items():
                scores[n]["speed"].append(1 - (np.log(x) - lo) / (hi - lo))
    group_of = {k: g for k, _, _, g, _ in METRICS}
    final = {}
    for n in main_models:
        g = defaultdict(list)
        for key, vals in scores[n].items():
            g[group_of.get(key, "Sebesség")].append(np.mean(vals))
        group_scores = {k: float(np.mean(v)) for k, v in g.items()}
        # groups a model has no data for (e.g. no clean speed measurement) are left out, weights renormalised
        avail = [k for k in weights if k in group_scores]
        total = sum(weights[k] * group_scores[k] for k in avail) / sum(weights[k] for k in avail)
        final[n] = (total, group_scores)

    write_report(args, results, extras, agree, final, weights, speed, cfg)


def write_report(args, results, extras, agree, final, weights, speed, cfg):
    os.makedirs(args.output_folder, exist_ok=True)
    rows = []
    for (n, v), r in results.items():
        rows.append({"model": n, "video": v, **r, **extras[(n, v)]})
    json.dump({"metrics": rows, "agreement_pa_mpjpe_mm": agree,
               "final": {n: {"score": s, "groups": g} for n, (s, g) in final.items()}, "weights": weights},
              open(osp.join(args.output_folder, "metrics.json"), "w"), indent=1, ensure_ascii=False)
    keys = list(rows[0].keys())
    with open(osp.join(args.output_folder, "metrics.csv"), "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.4g}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")

    L = ["# Modell-összehasonlítás – automatikus kiértékelés", "",
         ("A minőségi metrikák (2D, stabilitás, 3D) **minden modellnél ugyanazokon az embereken** számolódnak: azokon a "
          "referencia-embereken, akiket mind a hat rangsorolt modell megtalált. A lefedettség az összes emberre vonatkozik."
          if not args.all_people else "A minőségi metrikák modellenként az összes illesztett emberen számolódnak."), "",
         "A metrikák leírása és a módszertan: `~/ModelEval/KIERTEKELES.md`. Referencia: a SAM2-trackek emberei, "
         "a SAM2 maszkjai és a Keypoint R-CNN 2D kulcspontjai (egyik modell sem használja bemenetként).", ""]
    L += ["## Összesített rangsor", "", "Súlyok: " + ", ".join(f"{k} {w}" for k, w in weights.items()), "",
          "| # | Modell | Pontszám (0–1) | " + " | ".join(weights) + " |", "|---|---|---|" + "---|" * len(weights)]
    for i, (n, (s, g)) in enumerate(sorted(final.items(), key=lambda x: -x[1][0]), 1):
        L.append(f"| {i} | **{n}** | **{s:.2f}** | " + " | ".join(f"{g.get(k, float('nan')):.2f}" for k in weights) + " |")
    L += ["", "A csoportpontszám a csoport metrikáinak átlaga; egy metrika pontszáma videónként min–max normált a hat "
          "modell között (1 = legjobb, 0 = leggyengébb), majd a két videóra átlagolva.", ""]
    for v in VIDEOS:
        L += [f"## Metrikák – {v}", "",
              "| Modell | " + " | ".join(f"{k} ({u})" if u else k for k, _, u, _, _ in METRICS) + " | személy/frame | ID-váltás/100 frame |",
              "|---" * (len(METRICS) + 3) + "|"]
        for n, spec in MODELS.items():
            if (n, v) not in results:
                continue
            r, e = results[(n, v)], extras[(n, v)]
            nm = n if spec["main"] else f"*{n}*"
            L.append(f"| {nm} | " + " | ".join(f"{r[k]:.1f}" if k != "sil_iou" else f"{r[k]:.3f}" for k, *_ in METRICS)
                     + f" | {e['model_persons_per_frame']:.1f} | {e['id_switches_per_100_frames']:.1f} |")
        L.append("")
    L += ["## Metrikák jelentése", "", "| Metrika | Irány | Csoport | Leírás |", "|---|---|---|---|"]
    L += [f"| {k} | {'↑' if d > 0 else '↓'} | {g} | {desc} |" for k, d, _, g, desc in METRICS]
    L += ["", "## Modellek közötti egyezés (PA-MPJPE, mm; a közösen illesztett embereken)", "",
          "| | " + " | ".join(agree) + " |", "|---" * (len(agree) + 1) + "|"]
    for a in agree:
        L.append(f"| {a} | " + " | ".join("–" if a == b else f"{agree[a].get(b, float('nan')):.0f}" for b in agree) + " |")
    if speed:
        L += ["", "## Sebesség (s/frame, inferencia renderelés nélkül)", "", cfg.get("speed_note", ""), "",
              "| Modell | s/frame |", "|---|---|"] + [f"| {n} | {s:.2f} |" for n, s in speed.items()]
    open(osp.join(args.output_folder, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[:20]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=osp.expanduser("~/ModelEval/config.json"))
    parser.add_argument("--reference_dir", default=osp.expanduser("~/ModelEval/reference"))
    parser.add_argument("--common_dir", default=osp.expanduser("~/ModelEval/common"))
    parser.add_argument("--output_folder", default=osp.expanduser("~/ModelEval/report"))
    parser.add_argument("--all_people", action="store_true",
                        help="quality metrics on all matched people of each model instead of the common subset")
    main(parser.parse_args())
