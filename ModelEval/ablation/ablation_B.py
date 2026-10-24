# Ablation B: post-hoc temporal smoothing, the same filters for every model (sam_3d_body env, CPU only).
#
# The 3D COCO keypoints of every model track (model's own IDs, contiguous frame runs) are smoothed in the camera
# frame; the 2D keypoints get the same change through the camera (kp2d + proj(kp3d_s) - proj(kp3d)), so an
# unfiltered run reproduces the model's own 2D output exactly. Mesh silhouettes and boxes are left as they are
# (sil_iou and the matching do not change; every variant is evaluated on the same people as its baseline).
#   filters: Savitzky-Golay (offline, centred; polyorder 2, window w frames)
#            One-Euro (causal, usable live; min cutoff fc in Hz, speed coefficient beta in 1/(m/s))
# Output: report/ablation_B.md (+ .json, _tradeoff.png)
#   ~/miniconda3/envs/sam_3d_body/bin/python ablation_B.py
import argparse
import json
import os
import os.path as osp

import numpy as np
from scipy.signal import savgol_filter

import lib

FPS = 30.0
FILTERS = [("none", {})] + [(f"sg{w}", {"kind": "sg", "w": w}) for w in (5, 9, 15, 25)] + [
    (f"oe{fc:g}_b{b:g}", {"kind": "oe", "fc": fc, "beta": b}) for fc in (4.0, 2.0, 1.0, 0.5) for b in (0.0, 1.0)]
KEY_METRICS = ["pck10", "pck20", "acc2d", "acc3d", "acc_depth", "ground_med", "ground_inl", "stature_std"]


def runs_of(m):
    """index arrays of contiguous runs (same model track, consecutive frames), each sorted by frame."""
    out = []
    for tid in np.unique(m["track_id"]):
        idx = np.where(m["track_id"] == tid)[0]
        idx = idx[np.argsort(m["frame"][idx], kind="stable")]
        f = m["frame"][idx]
        cut = np.where(np.diff(f) != 1)[0] + 1  # gaps and duplicate frames both break a run
        out += [r for r in np.split(idx, cut) if len(r)]
    return out


def one_euro(x, fc, beta, d_cutoff=1.0, fps=FPS):
    """causal One-Euro filter along axis 0 of x (T, ...), per element."""
    def alpha(cut):
        tau = 1.0 / (2 * np.pi * cut)
        return 1.0 / (1.0 + tau * fps)
    y = np.empty_like(x)
    y[0], dx = x[0], np.zeros_like(x[0])
    a_d = alpha(d_cutoff)
    for t in range(1, len(x)):
        dx = a_d * (x[t] - y[t - 1]) * fps + (1 - a_d) * dx
        # speed of the whole joint (norm over xyz) drives the cutoff, as in the 3D variants of the filter
        speed = np.linalg.norm(dx, axis=-1, keepdims=True)
        a = alpha(fc + beta * speed)
        y[t] = a * x[t] + (1 - a) * y[t - 1]
    return y


def smooth(m, spec):
    if not spec:
        return m
    kp3 = m["kp3d"].astype(np.float64).copy()
    for r in runs_of(m):
        x = kp3[r]
        if spec["kind"] == "sg":
            w = min(spec["w"], len(r) if len(r) % 2 else len(r) - 1)
            if w >= 5:
                kp3[r] = savgol_filter(x, w, 2, axis=0, mode="interp")
        else:
            kp3[r] = one_euro(x, spec["fc"], spec["beta"])
    K = m["K"].astype(np.float64)

    def proj(p):
        q = p @ K.T
        return q[..., :2] / np.clip(q[..., 2:], 1e-3, None)
    out = dict(m)
    out["kp3d"] = kp3.astype(np.float32)
    out["kp2d"] = (m["kp2d"] + proj(kp3) - proj(m["kp3d"].astype(np.float64))).astype(np.float32)
    return out


def main(args):
    os.makedirs(args.out, exist_ok=True)
    data = {}  # video -> (ref, {model: (m, mi)}, fixed)
    for v in lib.VIDEOS:
        ref = lib.load_ref(v)
        mm = {n: lib.load_common(n, v) for n in lib.MAIN}
        mm = {n: (m, lib.ev.match(ref, m)) for n, m in mm.items()}
        data[v] = (ref, mm, lib.fixed_common(ref, {n: mi for n, (_, mi) in mm.items()}))

    # items for every (model, filter, video)
    IT = {}
    for n in lib.MAIN:
        for fname, spec in FILTERS:
            for v, (ref, mm, ok) in data.items():
                m, mi = mm[n]
                IT[(n, fname, v)] = lib.items(ref, smooth(m, spec), mi, ok)
            print(f"{n:12s} {fname:10s} " + " ".join(
                f"{k}={np.mean([lib.aggregate(IT[(n, fname, v)])[k] for v in lib.VIDEOS]):.2f}" for k in KEY_METRICS))

    def pooled(a, b):  # (model, filter) pairs; same fixed rows on both sides
        return lib.pooled_delta([(IT[(*a, v)], IT[(*b, v)], int(data[v][0]["num_frames"])) for v in lib.VIDEOS],
                                n_boot=args.n_boot)

    res = {"filters": dict(FILTERS), "metrics": {}, "delta_vs_raw": {}, "chosen": {}, "vs_gvhmr": {}, "ranking": {}}
    for n in lib.MAIN:
        for fname, _ in FILTERS:
            res["metrics"][f"{n}|{fname}"] = {k: float(np.mean([lib.aggregate(IT[(n, fname, v)])[k] for v in lib.VIDEOS]))
                                              for k in KEY_METRICS}
            if fname != "none":
                res["delta_vs_raw"][f"{n}|{fname}"] = pooled((n, "none"), (n, fname))

    # per model: the strongest filter of each family that costs at most 0.5 percentage points of PCK@0.1
    # (a practical bound: with ~3000 rows even a 0.1 pp loss is statistically significant) -- fixed in advance
    for n in lib.MAIN:
        for fam in ("sg", "oe"):
            cands = [f for f, s in FILTERS if s.get("kind") == fam]
            ok_f = [f for f in cands if res["delta_vs_raw"][f"{n}|{f}"]["pck10"][2] >= -0.5]
            # strongest = lowest acc3d among the accepted ones
            best = min(ok_f, key=lambda f: res["metrics"][f"{n}|{f}"]["acc3d"]) if ok_f else "none"
            res["chosen"][f"{n}|{fam}"] = best

    # the key question: do the smoothed per-image models beat raw GVHMR (paired, same people)?
    for n in ["SAM 3D Body", "NLF"]:
        for fam in ("sg", "oe"):
            f = res["chosen"][f"{n}|{fam}"]
            res["vs_gvhmr"][f"{n}|{f}"] = pooled(("GVHMR", "none"), (n, f))

    # ranking when every model gets the same filter (no speed group: smoothing costs ~nothing)
    w = {k: v for k, v in json.load(open(osp.join(lib.ME, "config.json")))["weights"].items() if k != "Sebesség"}
    for fname, _ in FILTERS:
        results = {(n, v): lib.aggregate(IT[(n, fname, v)]) for n in lib.MAIN for v in lib.VIDEOS}
        fin = lib.score(results, lib.MAIN, w)
        res["ranking"][fname] = {n: s for n, (s, _) in fin.items()}
    # and: per-image models smoothed (their chosen SG filter), video models raw
    mixed = {}
    for n in lib.MAIN:
        f = res["chosen"][f"{n}|sg"] if n in ("SAM 3D Body", "NLF") else "none"
        for v in lib.VIDEOS:
            mixed[(n, v)] = lib.aggregate(IT[(n, f, v)])
    res["ranking"]["képenkéntiek simítva (SG)"] = {n: s for n, (s, _) in lib.score(mixed, lib.MAIN, w).items()}

    json.dump(res, open(osp.join(args.out, "ablation_B.json"), "w"), indent=1, ensure_ascii=False)
    plot(res, osp.join(args.out, "ablation_B_tradeoff.png"))
    write_md(res, osp.join(args.out, "ablation_B.md"), w)


def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = dict(zip(lib.MAIN, ["#2a6fdb", "#e07b00", "#1a9e55", "#c43c39", "#7a52c7", "#7f7f7f"]))
    for ax, ykey, ylab in [(axes[0], "acc3d", "acc3d – póz-remegés (mm/frame², ↓)"),
                           (axes[1], "acc_depth", "acc_depth – mélység-remegés (mm/frame², ↓)")]:
        for n in lib.MAIN:
            for fam, ls, mk in [("sg", "-", "o"), ("oe", "--", "s")]:
                fs = ["none"] + [f for f, s in FILTERS if s.get("kind") == fam and (fam == "sg" or s["beta"] == 1.0)]
                xs = [res["metrics"][f"{n}|{f}"]["pck10"] for f in fs]
                ys = [res["metrics"][f"{n}|{f}"][ykey] for f in fs]
                ax.plot(xs, ys, ls, marker=mk, color=colors[n], label=f"{n} ({'SG' if fam == 'sg' else 'One-Euro β=1'})",
                        alpha=0.9, ms=4)
            ax.plot([res["metrics"][f"{n}|none"]["pck10"]], [res["metrics"][f"{n}|none"][ykey]], "*", color=colors[n], ms=13)
        ax.set_xlabel("PCK@0.1 (%, ↑)"); ax.set_ylabel(ylab); ax.set_yscale("log"); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, ncol=2)
    fig.suptitle("Simítás: remegés vs. 2D pontosság (★ = simítás nélkül; a vonalak az erősödő szűrést mutatják)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def write_md(res, path, w):
    D = res["delta_vs_raw"]
    L = ["# Ablation B – utólagos időbeli simítás", "",
         "Minden modell ugyanazokat a szűrőket kapja a saját trackjein. A szűrő a 3D kulcspontokra fut "
         "(kamerakoordinátában), a 2D kulcspontok ugyanazt a változást kapják a kamerán át vetítve. A mesh-sziluett és a "
         "box nem változik, ezért a `sil_iou` és az illesztés is ugyanaz marad. A metrikák a rögzített közös "
         "embercsoporton (a hat baseline modell közös halmaza) számolódnak, a két videó átlagaként. "
         "Δ = szűrt − nyers, 95%-os konfidenciaintervallum párosított, 10 frame-es blokkos bootstrappel.", "",
         "- **SG w:** Savitzky–Golay, 2-es fokszám, w frame-es ablak. Offline (a jövőbeli frame-eket is használja).",
         "- **One-Euro fc, β:** kauzális, ezért élőben is használható. fc a minimális vágási frekvencia (Hz), β a sebességfüggés "
         "(nagyobb sebességnél kisebb a késés).", "",
         "**A szűrőerősség kiválasztásának szabálya** (előre rögzítve): szűrőcsaládonként és modellenként a legerősebb "
         "(legkisebb acc3d-t adó) beállítás, amelynél a PCK@0.1 legfeljebb 0,5 százalékponttal csökken. Ez gyakorlati "
         "küszöb: ennyi adatnál már a 0,1 pontos romlás is statisztikailag szignifikáns, ezért a szignifikancia nem "
         "lenne jó feltétel.", "",
         "![trade-off](ablation_B_tradeoff.png)", "",
         "## Mennyit javít a választott szűrő (Δ a nyers kimenethez képest)", "",
         "| Modell | szűrő | " + " | ".join(KEY_METRICS) + " |", "|---|---|" + "---|" * len(KEY_METRICS)]
    for n in lib.MAIN:
        L.append(f"| **{n}** | nyers | " + " | ".join(lib.fmt(res['metrics'][f'{n}|none'][k], 1) for k in KEY_METRICS) + " |")
        for fam in ("sg", "oe"):
            f = res["chosen"][f"{n}|{fam}"]
            if f == "none":
                L.append(f"| | {fam.upper()}: egyik sem fér bele | " + " | ".join("" for _ in KEY_METRICS) + " |")
                continue
            d = D[f"{n}|{f}"]
            L.append(f"| | {f} | " + " | ".join(f"{d[k][2]:+.1f} [{d[k][3]:+.1f}, {d[k][4]:+.1f}]" for k in KEY_METRICS) + " |")
    L += ["", "## A fő kérdés: a simított képenkénti modell megveri-e a nyers GVHMR-t?", "",
          "Δ = (simított modell) − (nyers GVHMR), ugyanazokon az embereken. A ↓ metrikáknál a negatív, a ↑ "
          "metrikáknál a pozitív Δ jelenti, hogy a simított modell jobb. A **félkövér** érték azt jelzi, hogy a "
          "konfidenciaintervallum nem tartalmazza a 0-t.", "",
          "| Összevetés | " + " | ".join(KEY_METRICS) + " |", "|---|" + "---|" * len(KEY_METRICS)]
    for key, d in res["vs_gvhmr"].items():
        n, f = key.split("|")
        cells = []
        for k in KEY_METRICS:
            s = f"{d[k][2]:+.1f} [{d[k][3]:+.1f}, {d[k][4]:+.1f}]"
            cells.append(f"**{s}**" if d[k][3] > 0 or d[k][4] < 0 else s)
        L.append(f"| {n} ({f}) − GVHMR | " + " | ".join(cells) + " |")
    L += ["", "## Rangsor, ha mindenki ugyanazt a szűrőt kapja", "",
          "Súlyok: a `config.json` súlyai sebesség nélkül (" + ", ".join(f"{k} {v}" for k, v in w.items()) + "). "
          "A pontszám min–max normált a hat modell között, ugyanúgy, mint az `evaluate.py`-ban.", "",
          "| Szűrő | " + " | ".join(lib.MAIN) + " | 1. hely |", "|---|" + "---|" * (len(lib.MAIN) + 1)]
    for fname, sc in res["ranking"].items():
        top = max(sc, key=sc.get)
        L.append(f"| {fname} | " + " | ".join(f"{sc[n]:.2f}" for n in lib.MAIN) + f" | {top} |")
    L += ["", "## Minden szűrő, minden modell (két videó átlaga)", "",
          "| Modell | szűrő | " + " | ".join(KEY_METRICS) + " |", "|---|---|" + "---|" * len(KEY_METRICS)]
    for n in lib.MAIN:
        for f, _ in FILTERS:
            L.append(f"| {n} | {f} | " + " | ".join(lib.fmt(res['metrics'][f'{n}|{f}'][k], 2) for k in KEY_METRICS) + " |")
    L += ["", "Korlátok: a szűrés csak a kulcspontokat érinti, a mesh-t nem; a `sil_iou` ezért nem változik. A remegés-metrikák "
          "(acc*) a valódi mozgás gyorsulását is tartalmazzák, ezért a nulla nem cél: a túl erős szűrő a PCK-t és a "
          "talajsík-illeszkedést rontja (késés, levágott csúcsok). A PromptHMR és a CoMotion saját trackjei rövidebbek "
          "vagy töredezettebbek lehetnek, rajtuk a szűrő kevesebb kontextust kap."]
    open(path, "w").write("\n".join(L) + "\n")
    print("\n".join(L[:60]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=osp.join(lib.ME, "report"))
    p.add_argument("--n_boot", type=int, default=2000)
    main(p.parse_args())
