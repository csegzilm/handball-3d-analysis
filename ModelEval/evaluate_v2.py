# Model comparison, version 2 (sam_3d_body env, CPU only). Same metrics and scoring scheme as evaluate.py (v1), plus
# what the timing runs and the ablations (~/ModelEval/OSSZEFOGLALO_ablation_session.md) taught us:
#   - speed: the clean timing runs (bench/report/bench_baseline.csv, free GPU, 3 repetitions), offline s/frame with
#     the SAM2 tracker included for the models that use it (v1: mixed, partly contended measurements, two missing);
#   - ground plane: RANSAC with a fixed seed per frame (v1 shared one generator across all calls, so a model's value
#     depended on the evaluation order);
#   - uncertainty: 95% intervals of every metric and how often each model would rank first (block bootstrap);
#   - two rankings: the models' raw output, and every model with the same post-hoc smoothing (Savitzky-Golay,
#     9 frames; ablation B showed it changes the top), each with and without the speed group;
#   - the native variants (own detector / tracker) as unranked context, with their coverage and speed.
# Output: report_v2/report.md, metrics.csv, metrics.json
#   ~/miniconda3/envs/sam_3d_body/bin/python evaluate_v2.py
import argparse
import csv
import json
import os
import os.path as osp
import sys

import numpy as np

ME = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, osp.join(ME, "ablation"))
import lib  # noqa: E402
from ablation_B import smooth  # noqa: E402

SG9 = {"kind": "sg", "w": 9}
NATIVE = ["SAM 3D Body (saját detektor)", "WHAM (saját tracker)", "GVHMR (saját tracker)", "NLF (saját detektor)"]
CV_DIR = osp.join(ME, "common_cv")  # natives rendered with --raster opencv when the GPU was full (see ablation C)
ALL_METRICS = [k for k, *_ in lib.ev.METRICS if k not in lib.ev.NOT_SCORED]  # stature_ok: not scored (see v1)


def load_speed(path):
    rows = list(csv.DictReader(open(path)))
    out = {}
    for m in {r["model"] for r in rows}:
        rs = [r for r in rows if r["model"] == m]
        f = lambda k: [float(r[k]) for r in rs if r.get(k) not in (None, "", "None")]
        off = f("s_per_frame_with_sam2") or f("s_per_frame")
        out[m] = {"offline": float(np.mean(off)), "model_only": float(np.mean(f("s_per_frame"))),
                  "steady": float(np.mean(f("s_per_frame_steady"))) if f("s_per_frame_steady") else None,
                  "gpu_mib": float(np.max(f("gpu_peak_over_idle_mib"))), "people": float(np.mean(f("people_per_frame")))}
    return out


def metric_ci(per_video_items, n_boot, seed=0):
    """mean of the two per-video values, with a block-bootstrap 95% interval."""
    rng = np.random.default_rng(seed)
    out = {}
    for k in per_video_items[0][0]:
        val = np.mean([lib.aggregate({k: it[k]})[k] for it, _ in per_video_items])
        bs = np.mean([lib._boot_values(it[k], lib.block_bootstrap_weights(n, n_boot, rng)) for it, n in per_video_items], 0)
        bs = bs[np.isfinite(bs)]
        lo, hi = np.percentile(bs, [2.5, 97.5]) if len(bs) else (np.nan, np.nan)
        out[k] = (float(val), float(lo), float(hi))
    return out


def rank_probabilities(IT, models, weights, speed, n_boot, data):
    """block bootstrap over frames: share of resamples in which each model is first, mean rank."""
    W = {v: lib.block_bootstrap_weights(int(data[v][0]["num_frames"]), n_boot, np.random.default_rng(1)) for v in lib.VIDEOS}
    first, ranks = {n: 0 for n in models}, {n: [] for n in models}
    for b in range(n_boot):
        r = {(n, v): lib.aggregate(IT[(n, v)], W[v][b]) for n in models for v in lib.VIDEOS}
        rk = lib.ranking(lib.score(r, models, weights, speed))
        first[rk[0]] += 1
        for i, n in enumerate(rk):
            ranks[n].append(i + 1)
    return {n: {"first": first[n] / n_boot, "mean_rank": float(np.mean(ranks[n])),
                "rank_95": [int(np.percentile(ranks[n], 2.5)), int(np.percentile(ranks[n], 97.5))]} for n in models}


def main(args):
    cfg = json.load(open(osp.join(ME, "config.json")))
    weights = cfg["weights"]
    w_q = {k: v for k, v in weights.items() if k != "Sebesség"}
    speed = load_speed(args.bench_csv)
    sp_rank = {n: speed[n]["offline"] for n in lib.MAIN}

    data, IT = {}, {}
    for v in lib.VIDEOS:
        ref = lib.load_ref(v)
        mm = {n: lib.load_common(n, v) for n in lib.MAIN}
        mis = {n: lib.ev.match(ref, m) for n, m in mm.items()}
        fixed = lib.fixed_common(ref, mis)
        data[v] = (ref, fixed)
        print(f"{v}: {fixed.sum()} of {len(fixed)} reference (frame, person) pairs found by all six models")
        for n in lib.MAIN:
            IT[("raw", n, v)] = lib.items(ref, mm[n], mis[n], fixed)
            IT[("sg9", n, v)] = lib.items(ref, smooth(mm[n], SG9), mis[n], fixed)
        for n in NATIVE:  # unranked: quality on the fixed people they found, coverage on everyone
            m = lib.load_common(n, v)
            if m is None:
                m = lib.load_common(n, v, CV_DIR)
            mi = lib.ev.match(ref, m)
            IT[("raw", n, v)] = lib.items(ref, m, mi, fixed & (mi >= 0))
        print(f"  items done for {v}")

    nf = {v: int(data[v][0]["num_frames"]) for v in lib.VIDEOS}
    res = {"metrics": {}, "rankings": {}, "rank_prob": {}, "speed": speed, "weights": weights}
    for var in ("raw", "sg9"):
        for n in lib.MAIN + (NATIVE if var == "raw" else []):
            res["metrics"][f"{var}|{n}"] = metric_ci([(IT[(var, n, v)], nf[v]) for v in lib.VIDEOS], args.n_boot)
        per = {(n, v): lib.aggregate(IT[(var, n, v)]) for n in lib.MAIN for v in lib.VIDEOS}
        for with_speed in (True, False):
            fin = lib.score(per, lib.MAIN, weights if with_speed else w_q, sp_rank if with_speed else None)
            res["rankings"][f"{var}|{'speed' if with_speed else 'nospeed'}"] = {
                n: {"score": s, "groups": g} for n, (s, g) in fin.items()}
            sub = {(n, v): IT[(var, n, v)] for n in lib.MAIN for v in lib.VIDEOS}
            res["rank_prob"][f"{var}|{'speed' if with_speed else 'nospeed'}"] = rank_probabilities(
                sub, lib.MAIN, weights if with_speed else w_q, sp_rank if with_speed else None, args.n_rank_boot, data)
            print(f"ranking {var} {'with' if with_speed else 'without'} speed: " + " > ".join(lib.ranking(fin)))

    os.makedirs(args.out, exist_ok=True)
    json.dump(res, open(osp.join(args.out, "metrics.json"), "w"), indent=1, ensure_ascii=False)
    with open(osp.join(args.out, "metrics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "model"] + [x for k in ALL_METRICS for x in (k, f"{k}_lo95", f"{k}_hi95")])
        for key, mt in res["metrics"].items():
            var, n = key.split("|")
            w.writerow([var, n] + [f"{x:.4g}" for k in ALL_METRICS for x in mt[k]])
    write_md(res, args, data)


def write_md(res, args, data):
    M = lib.MAIN
    sp = res["speed"]
    groups = list(res["weights"])

    def rank_block(key, title):
        r, p = res["rankings"][key], res["rank_prob"][key]
        order = sorted(M, key=lambda n: -r[n]["score"])
        gs = [g for g in groups if any(g in r[n]["groups"] for n in M)]
        L = [f"### {title}", "", "| # | Modell | Pontszám | " + " | ".join(gs) + " | 1. hely (bootstrap) | helyezés 95% |",
             "|---|---|---|" + "---|" * len(gs) + "---|---|"]
        for i, n in enumerate(order, 1):
            L.append(f"| {i} | **{n}** | **{r[n]['score']:.2f}** | " + " | ".join(lib.fmt(r[n]['groups'].get(g), 2) for g in gs)
                     + f" | {100 * p[n]['first']:.0f}% | {p[n]['rank_95'][0]}–{p[n]['rank_95'][1]} |")
        return L + [""]

    def metric_table(var, models):
        L = ["| Modell | " + " | ".join(f"{k} ({lib.UNIT[k]})" if lib.UNIT[k] else k for k in ALL_METRICS) + " |",
             "|---" * (len(ALL_METRICS) + 1) + "|"]
        for n in models:
            mt = res["metrics"][f"{var}|{n}"]
            cells = []
            for k in ALL_METRICS:
                v, lo, hi = mt[k]; nd = lib.nd_of(k)
                cells.append(f"{v:.{nd}f} <sub>[{lo:.{nd}f}–{hi:.{nd}f}]</sub>")
            L.append(f"| {n} | " + " | ".join(cells) + " |")
        return L + [""]

    w = res["weights"]
    L = ["# Modell-összehasonlítás – 2. verzió", "",
         "Hat 3D emberrekonstrukciós modell kézilabdás videókon (`teszt_video_5mp`: álló kamera, 162 frame; "
         "`teszt_video_mozgo`: mozgó kamera, 217 frame). Ugyanazok a metrikák és ugyanaz a pontozási séma, mint az 1. "
         "verzióban (`report/report.md`), a futásidő-mérés és az ablation study tanulságaival kiegészítve. A szöveges "
         "összefoglaló: `~/ModelEval/OSSZEFOGLALO_v2.md`.", "",
         "**Változások az 1. verzióhoz képest:**",
         "- **Sebesség:** tiszta mérés szabad GPU-n, 3 ismétlés, renderelés nélkül, mind a hat modellre "
         "(`bench/report/bench_baseline.md`). A SAM2-trackeket használó modelleknél a tracker ideje is benne van. Az 1. "
         "verzióban két modell sebessége hiányzott, kettőé zavart volt.",
         "- **Talajsík:** a RANSAC frame-enként rögzített seeddel fut. Az 1. verzióban egyetlen közös véletlengenerátort "
         "használt, így az eredmény a kiértékelés sorrendjétől is függött (±0,3–0,7 cm).",
         "- **Bizonytalanság:** minden metrika mellett 95%-os intervallum, a rangsor mellett az, hogy egy modell a "
         "videók újramintavételezésekor milyen gyakran lenne első (10 frame-es blokkos bootstrap).",
         "- **Két kimenet:** a modellek nyers kimenete, és minden modell ugyanazzal az utólagos simítással "
         "(Savitzky–Golay, 9 frame, kb. 133 ms késleltetés; lásd `report/ablation_B.md`).",
         "- **Natív változatok:** a modellek saját detektorral vagy trackerrel, rangsoron kívül (`report/ablation_C.md`).", "",
         "Súlyok (`config.json`): " + ", ".join(f"{k} {v}" for k, v in w.items()) + ". A metrikák a hat modell közös "
         "embercsoportján számolódnak (" + ", ".join(f"{v}: {int(data[v][1].sum())} (frame, ember) pár" for v in lib.VIDEOS)
         + "); a lefedettség az összes referencia-emberen. Egy metrika pontszáma videónként min–max normált a hat modell "
         "között (1 = legjobb, 0 = leggyengébb), a sebesség logaritmikus skálán.", "",
         "## 1. Rangsor", ""]
    L += rank_block("raw|speed", "A modellek nyers kimenete, sebességgel (fő rangsor)")
    L += rank_block("raw|nospeed", "Nyers kimenet, sebesség nélkül")
    L += rank_block("sg9|speed", "Mindenki SG9 simítással, sebességgel")
    L += rank_block("sg9|nospeed", "Mindenki SG9 simítással, sebesség nélkül")
    L += ["## 2. Sebesség és erőforrás", "",
          "Szabad GPU (GRID A100-20C), renderelés nélkül, a két videó átlaga. Offline s/frame = a teljes futás a "
          "betöltés nélkül, a bemelegítéssel együtt (a pontozás ezt használja). Állandósult = a frame-enkénti idők "
          "mediánja (élő használat; csak a képenkénti / online modelleknél). RT = hányszor lassabb a valós időnél (30 fps).", "",
          "| Modell | offline s/frame (+SAM2) | ebből a modell | állandósult s/frame | RT offline | RT állandósult | GPU-csúcs (GB) |",
          "|---|---|---|---|---|---|---|"]
    for n in M + NATIVE:
        s = sp.get(n)
        if not s:
            continue
        st = s["steady"]
        L.append(f"| {n} | {s['offline']:.2f} | {s['model_only']:.2f} | {lib.fmt(st, 2)} | {30 * s['offline']:.0f}× "
                 f"| {'–' if st is None else f'{30 * st:.0f}×'} | {s['gpu_mib'] / 1024:.1f} |")
    L += ["", "A SAM2-tracker önmagában kb. 0,8 s/frame (kb. 25× a valós időnél). A natív változatok nem használják.", "",
          "## 3. Metrikák (két videó átlaga, 95%-os intervallum)", "", "### Nyers kimenet", ""]
    L += metric_table("raw", M)
    L += ["### SG9 simítással", "", "A simítás csak a kulcspontokat érinti, a mesh-t nem: a `sil_iou` és a lefedettség "
          "nem változik.", ""]
    L += metric_table("sg9", M)
    L += ["### Natív változatok (rangsoron kívül)", "",
          "Lefedettség: az összes referencia-emberen. A többi metrika a közös embercsoport azon részén, amelyet a "
          "változat megtalált, ezért nem pontosan ugyanaz a halmaz, mint fent. A GVHMR és az NLF natív sziluettjei "
          "CPU-n, OpenCV-vel készültek (a GPU foglalt volt), az ő `sil_iou` értékük ezért nem vethető össze a "
          "többiekével. A párosított összevetés: `report/ablation_C.md`.", ""]
    L += metric_table("raw", NATIVE)
    L += ["## 4. Metrikák jelentése", "", "| Metrika | Irány | Csoport | Leírás |", "|---|---|---|---|"]
    L += [f"| {k} | {'↑' if d > 0 else '↓'} | {g} | {desc} |" for k, d, _, g, desc in lib.ev.METRICS if k in ALL_METRICS]
    L += ["", "## 5. Ismert korlátok", "",
          "- **Nincs ground truth:** a referencia (SAM2-maszk, Keypoint R-CNN) is téved; a mérés relatív.",
          "- **PromptHMR:** még mindig a saját, 660 px-es fókuszával fut (a többiek a közös MoGe-2 fókusszal); ez a "
          "mélységet, a talajsíkot és a magasságot érinti. Igazságos összevetéshez újra kell futtatni (A tengely).",
          "- **Két rövid videó:** a különbségek egy része zajszintű; a bootstrap-intervallumok ezt mutatják.",
          "- A pontszám relatív (min–max), egy kis nyers különbség is nagy pontkülönbséget adhat; a nyers metrikák a 3. "
          "pontban vannak."]
    open(osp.join(args.out, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[:60]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=osp.join(ME, "report_v2"))
    p.add_argument("--bench_csv", default=osp.join(ME, "bench/report/bench_baseline.csv"))
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--n_rank_boot", type=int, default=500)
    main(p.parse_args())
