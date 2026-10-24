# Ablation C: where the people come from -- the SAM2 tracks vs the model's own detector / tracker
# (sam_3d_body env, CPU only; needs common/ for the native variants, see README.md).
#
# Per model: baseline = SAM2 tracks (the ranked configuration), variant = the model as its authors ship it.
#   - coverage on all reference people (delta = what the own detector / tracker loses or gains),
#   - quality on the fixed people (the six-model common set) that the native variant also found; the baseline is
#     evaluated on exactly the same rows, so the delta isolates the effect of the box source on the reconstruction,
#   - extras: model persons / frame, model rows matching nobody (bench, spectators, false detections),
#     ID switches / 100 frames (meaningless for the trackerless per-image variants),
#   - cost: s/frame and ms/person from the timing runs (report/bench_baseline.csv), SAM2 included for the baseline.
# Output: report/ablation_C.md (+ .json)
import argparse
import csv
import json
import os
import os.path as osp

import numpy as np

import lib

PAIRS = [("SAM 3D Body", "SAM 3D Body (saját detektor)"), ("WHAM", "WHAM (saját tracker)"),
         ("GVHMR", "GVHMR (saját tracker)"), ("NLF", "NLF (saját detektor)")]
# GVHMR / NLF pairs: both sides rendered with make_common.py --raster opencv (the GPU was full when the native
# variants were added), so their silhouette IoU delta compares like with like. The other metrics do not use the
# silhouette and are identical in both folders.
CV_DIR = osp.join(lib.ME, "common_cv")
CV_PAIRS = {"GVHMR", "NLF"}
OWN_ONLY = ["CoMotion", "PromptHMR"]
TRACKERLESS = {"SAM 3D Body (saját detektor)", "NLF (saját detektor)"}  # per-image, no IDs across frames  # no SAM2 variant: their tracker is part of the model
QUALITY = ["sil_iou", "pck10", "pck20", "acc2d", "acc3d", "acc_depth", "ground_med", "ground_inl", "stature_std"]


def bench_speed(path):
    """model -> dict of the timing summary (two-video mean of the medians)."""
    if not osp.exists(path):
        return {}
    rows = list(csv.DictReader(open(path)))
    out = {}
    for m in {r["model"] for r in rows}:
        rs = [r for r in rows if r["model"] == m]
        def mean(k):
            vals = [float(r[k]) for r in rs if r.get(k) not in (None, "", "None")]
            return float(np.mean(vals)) if vals else None
        out[m] = {k: mean(k) for k in ["s_per_frame", "s_per_frame_with_sam2", "s_per_frame_steady", "people_per_frame",
                                       "gpu_peak_over_idle_mib"]}
    return out


def main(args):
    speed = bench_speed(args.bench_csv)
    res = {"pairs": {}, "own_only": {}}
    per_video = {}
    for v in lib.VIDEOS:
        ref = lib.load_ref(v)
        mm, cv = {}, {}
        for n in lib.MAIN + [b for _, b in PAIRS]:
            m = lib.load_common(n, v)
            if m is None and osp.exists(osp.join(CV_DIR, lib.slug(n), f"{v}.npz")):
                m = lib.load_common(n, v, CV_DIR)
            if m is None:
                raise SystemExit(f"common/{lib.slug(n)}/{v}.npz missing: run make_common.py for it first (README.md)")
            mm[n] = (m, lib.ev.match(ref, m))
        for base, var in PAIRS:
            if base in CV_PAIRS:
                for n in (base, var):
                    m = lib.load_common(n, v, CV_DIR)
                    if m is None:
                        raise SystemExit(f"common_cv/{lib.slug(n)}/{v}.npz missing (make_common.py --raster opencv)")
                    cv[n] = (m, lib.ev.match(ref, m))
        per_video[v] = (ref, mm, lib.fixed_common(ref, {n: mm[n][1] for n in lib.MAIN}), cv)

    for base, var in PAIRS + [(n, n) for n in OWN_ONLY]:
        pv, extras = [], {}
        for v, (ref, mm, fixed, cv) in per_video.items():
            src = cv if base in CV_PAIRS and base != var else mm
            (mb, mib), (mv, miv) = src[base], src[var]
            rows = fixed & (miv >= 0)
            pv.append((lib.items(ref, mb, mib, rows), lib.items(ref, mv, miv, rows), int(ref["num_frames"])))
            _, eb, _ = lib.ev.evaluate(ref, mb, mib, rows)
            _, e, _ = lib.ev.evaluate(ref, mv, miv, rows)
            extras[v] = {"fixed_rows": int(fixed.sum()), "fixed_rows_found": int(rows.sum()),
                         "persons_per_frame": e["model_persons_per_frame"], "unmatched_rows": e["unmatched_model_rows"],
                         "id_switches": e["id_switches_per_100_frames"], "ids_per_person": e["model_ids_per_reference_person"],
                         "base_persons_per_frame": eb["model_persons_per_frame"],
                         "base_unmatched_rows": eb["unmatched_model_rows"], "base_id_switches": eb["id_switches_per_100_frames"]}
        d = lib.pooled_delta(pv, n_boot=args.n_boot)
        key = "own_only" if base == var else "pairs"
        res[key][var] = {"base": base, "delta": d, "extras": extras,
                         "speed_base": speed.get(base), "speed_var": speed.get(var)}
        print(f"{var:30s} coverage {d['coverage'][0]:.1f} -> {d['coverage'][1]:.1f}; "
              + " ".join(f"{k} {d[k][2]:+.2f}" for k in QUALITY))
    json.dump(res, open(osp.join(args.out, "ablation_C.json"), "w"), indent=1, ensure_ascii=False)
    write_md(res, osp.join(args.out, "ablation_C.md"), speed)


def write_md(res, path, speed):
    def sp(s, k):
        return lib.fmt(s.get(k) if s else None, 2)
    L = ["# Ablation C – honnan jönnek az emberek: SAM2-trackek vagy a modell saját detektora/trackere", "",
         "**Baseline:** a modell a SAM2-trackekkel (a rangsorolt beállítás). **Variáns:** a modell úgy, ahogy a "
         "szerzők kiadták, a saját detektorával vagy trackerével. Lefedettség: az összes referencia-emberen. "
         "Minőség: a rögzített közös embercsoport (a hat baseline modell közös halmaza) azon részén, amelyet a natív "
         "változat is megtalált, a baseline-t pontosan ugyanezeken a sorokon értékelve. Így a Δ csak a dobozok "
         "forrásának hatását méri. Δ = natív − SAM2, a két videó átlaga, 95%-os CI párosított blokkos bootstrappel. "
         "A **félkövér** érték azt jelzi, hogy a CI nem tartalmazza a 0-t.", "",
         "*A GVHMR és az NLF párjainál a mesh-sziluetteket CPU-n, OpenCV-vel rajzoltuk ki mindkét oldalon (a GPU foglalt "
         "volt). Ez nem pixelre azonos a pytorch3d-vel (átlagos IoU egymáshoz kb. 0,91–0,94), ezért ezeknél a sorainál a "
         "sil_iou abszolút értéke nem vethető össze a többi modellével. A Δ viszont igen, mert a pár mindkét tagja "
         "ugyanúgy készült. A többi metrika nem használja a sziluettet.*", "",
         "## Lefedettség, hamis emberek, költség", "",
         "| Modell | lefedettség SAM2 → natív (%) | Δ [95% CI] | fő/frame SAM2 / natív | illesztetlen sorok SAM2 / natív | ID-váltás/100 frame SAM2 / natív | s/frame SAM2 (+tracker) / natív | állandósult s/frame natív |",
         "|---|---|---|---|---|---|---|---|"]
    for var, r in res["pairs"].items():
        d, e = r["delta"]["coverage"], r["extras"]
        mean = lambda k: np.mean([x[k] for x in e.values()])
        id_sw = "–" if var in TRACKERLESS else f"{mean('id_switches'):.1f}"
        L.append(f"| **{r['base']}** → {var} | {d[0]:.1f} → {d[1]:.1f} | {d[2]:+.1f} [{d[3]:+.1f}, {d[4]:+.1f}] "
                 f"| {mean('base_persons_per_frame'):.1f} / {mean('persons_per_frame'):.1f} "
                 f"| {mean('base_unmatched_rows'):.0f} / {mean('unmatched_rows'):.0f} "
                 f"| {mean('base_id_switches'):.1f} / {id_sw} "
                 f"| {sp(r['speed_base'], 's_per_frame_with_sam2')} / {sp(r['speed_var'], 's_per_frame')} "
                 f"| {sp(r['speed_var'], 's_per_frame_steady')} |")
    for var, r in res["own_only"].items():
        d, e = r["delta"]["coverage"], r["extras"]
        mean = lambda k: np.mean([x[k] for x in e.values()])
        L.append(f"| {var} (csak saját) | – → {d[1]:.1f} | | – / {mean('persons_per_frame'):.1f} | – / {mean('unmatched_rows'):.0f} "
                 f"| – / {mean('id_switches'):.1f} | – / {sp(r['speed_var'], 's_per_frame')} | {sp(r['speed_var'], 's_per_frame_steady')} |")
    L += ["", "Az illesztetlen sorok olyan rekonstruált emberek, akiket a modell talált, de egyik referencia-emberhez sem "
          "illeszkednek: kispadon ülők, nézők, téves detekciók (frame-szám összesen, a két videó átlaga). A SAM2-trackekhez "
          "képest mért ID-váltás a SAM2-es oldalon a box-illesztés zajszintje (két közeli ember boxa felcserélődhet); "
          "a tracking nélküli képenkénti változatoknál (SAM 3D Body és NLF saját detektorral) nem értelmezhető (–).", "",
          "## Minőség ugyanazokon az embereken (Δ = natív − SAM2)", "",
          "| Modell | sorok (közös halmazból megtalálva) | " + " | ".join(QUALITY) + " |",
          "|---|---|" + "---|" * len(QUALITY)]
    for var, r in res["pairs"].items():
        e = r["extras"]
        found = sum(x["fixed_rows_found"] for x in e.values()); tot = sum(x["fixed_rows"] for x in e.values())
        cells = []
        for k in QUALITY:
            b, vv, dd, lo, hi = r["delta"][k]
            nd = lib.nd_of(k)
            s = f"{dd:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"
            cells.append(f"**{s}**" if lo > 0 or hi < 0 else s)
        L.append(f"| {var} | {found}/{tot} ({100 * found / tot:.0f}%) | " + " | ".join(cells) + " |")
    L += ["", "Irányok: ↑ jobb: sil_iou, pck10, pck20, ground_inl; ↓ jobb: acc2d, acc3d, acc_depth, ground_med, stature_std.", "",
          "## Abszolút értékek (natív változat, ugyanazokon a sorokon)", "",
          "| Modell | " + " | ".join(QUALITY) + " |", "|---|" + "---|" * len(QUALITY)]
    for var, r in list(res["pairs"].items()) + list(res["own_only"].items()):
        L.append(f"| {var} | " + " | ".join(lib.fmt(r['delta'][k][1], lib.nd_of(k)) for k in QUALITY) + " |")
    L += ["", "A sebességadatok forrása: `~/ModelEval/bench/report/bench_baseline.csv` (szabad GPU, renderelés nélkül, 3 "
          "ismétlés mediánja, a két videó átlaga)." if speed else "Sebességadat még nincs (`bench_baseline.csv` hiányzik)."]
    open(path, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=osp.join(lib.ME, "report"))
    p.add_argument("--bench_csv", default=osp.join(lib.ME, "bench/report/bench_baseline.csv"))
    p.add_argument("--n_boot", type=int, default=2000)
    main(p.parse_args())
