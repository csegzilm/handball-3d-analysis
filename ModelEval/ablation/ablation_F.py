# Ablation F: how robust is the ranking to the evaluation protocol itself? (sam_3d_body env, CPU only)
#
# The six ranked models' outputs are fixed; only the measuring changes:
#   protocol: matching IoU (0.3 / 0.4 / 0.5), people set (common / each model's own matches), ground-plane
#             estimator (RANSAC with 10 seeds / LMedS), 2D reference (Keypoint R-CNN / ViTPose-H),
#   scoring:  weights (config, without speed, clean speed from the timing runs, equal, one group dominant,
#             10 000 random Dirichlet weights), normalisation (min-max / rank / z-score),
#   sampling: block bootstrap over frames (how often each model would be first on a resampled video).
# ViTPose reference: the ViTPose-H keypoints WHAM computed on the SAM2 track boxes (~/WHAM/WHAM/output/videos_sam2),
# confidence >= 0.3. WHAM, GVHMR and PromptHMR take ViTPose as input, so this reference favours them -- that bias is
# exactly what the comparison with the independent Keypoint R-CNN reference shows.
# Output: report/ablation_F.md (+ .json)
import argparse
import csv
import json
import os.path as osp
import pickle
from itertools import combinations

import numpy as np

import lib

QUAL_GROUPS = ["Lefedettség", "2D illeszkedés", "Időbeli stabilitás", "3D konzisztencia"]
VITPOSE_CONF = 0.3


def kendall_tau(a, b):
    """Kendall tau between two rankings (lists of the same names)."""
    pa, pb = {n: i for i, n in enumerate(a)}, {n: i for i, n in enumerate(b)}
    s = sum(np.sign(pa[x] - pa[y]) * np.sign(pb[x] - pb[y]) for x, y in combinations(a, 2))
    return s / (len(a) * (len(a) - 1) / 2)


def vitpose_reference(ref, video):
    """ref kp2d (N, 17, 3) from WHAM's ViTPose on the SAM2 boxes; rows without ViTPose -> NaN (= not visible)."""
    d = pickle.load(open(osp.expanduser(f"~/WHAM/WHAM/output/videos_sam2/{video}_results.pkl"), "rb"))
    vp = {(t, p["track_id"]): p["vitpose_keypoints_2d"] for t, ppl in enumerate(d["frames"]) for p in ppl}
    out = np.full(ref["kp2d"].shape, np.nan, np.float32)
    for i, (t, tid) in enumerate(zip(ref["frame"], ref["track_id"])):
        k = vp.get((int(t), int(tid)))
        if k is not None:
            k = k.copy()
            k[:, 2] = np.where(k[:, 2] >= VITPOSE_CONF, 1.0, 0.0)  # lib.items uses conf > 0.05 as "visible"
            out[i] = k
    return out, float(np.isfinite(out[:, 0, 0]).mean())


def protocol_items(data, iou=0.4, people="common", ground=None, ref_kp=None):
    """-> ({(model, video): items}, {video: number of evaluated common rows})"""
    old = lib.ev.MATCH_IOU
    lib.ev.MATCH_IOU = iou
    try:
        IT, nrows = {}, {}
        for v, (ref, mm) in data.items():
            r = dict(ref)
            if ref_kp is not None:
                r["kp2d"] = ref_kp[v]
            mis = {n: lib.ev.match(r, m) for n, m in mm.items()}
            fixed = lib.fixed_common(r, mis)
            nrows[v] = int(fixed.sum())
            for n, m in mm.items():
                ok = fixed if people == "common" else mis[n] >= 0
                IT[(n, v)] = lib.items(r, m, mis[n], ok, ground)
        return IT, nrows
    finally:
        lib.ev.MATCH_IOU = old


def bench_speed(path, steady=False):
    """ranked model -> s/frame from the timing runs (SAM2 time included for the SAM2-fed models)."""
    if not osp.exists(path):
        return None
    rows = list(csv.DictReader(open(path)))
    out = {}
    for n in lib.MAIN:
        rs = [r for r in rows if r["model"] == n]
        if not rs:
            continue
        vals = []
        for r in rs:
            sam2 = float(r["s_per_frame_with_sam2"]) - float(r["s_per_frame"]) if r["s_per_frame_with_sam2"] not in ("", "None") else 0.0
            base = r["s_per_frame_steady"] if steady and r["s_per_frame_steady"] not in ("", "None") else r["s_per_frame"]
            vals.append(float(base) + sam2)
        out[n] = float(np.mean(vals))
    return out


def main(args):
    cfg = json.load(open(osp.join(lib.ME, "config.json")))
    w_cfg = cfg["weights"]
    w_q = {k: v for k, v in w_cfg.items() if k != "Sebesség"}
    data = {v: (lib.load_ref(v), {n: lib.load_common(n, v) for n in lib.MAIN}) for v in lib.VIDEOS}
    agg = lambda IT: {k: lib.aggregate(it) for k, it in IT.items()}

    # --- 1) protocol variants (scored with the quality weights, min-max) ---
    base_IT, base_rows = protocol_items(data)
    base = agg(base_IT)
    prot = {"alap (IoU 0,4; közös emberek; RANSAC seed 0; Keypoint R-CNN)": (base, base_rows)}
    for iou in (0.3, 0.5):
        IT, nr = protocol_items(data, iou=iou)
        prot[f"illesztési IoU {iou}"] = (agg(IT), nr)
    IT, nr = protocol_items(data, people="all")
    prot["minden modell a saját illesztett emberein (--all_people)"] = (agg(IT), nr)
    seeds = {}
    for s in range(10):
        IT, _ = protocol_items(data, ground={"seed": s})
        seeds[s] = agg(IT)
    for s in (1, 2):
        prot[f"talajsík: RANSAC seed {s}"] = (seeds[s], base_rows)
    IT, _ = protocol_items(data, ground={"method": "lmeds", "iters": 2000})
    prot["talajsík: LMedS (2000 iteráció)"] = (agg(IT), base_rows)
    vp, cov = {}, {}
    for v, (ref, _) in data.items():
        vp[v], cov[v] = vitpose_reference(ref, v)
    IT, _ = protocol_items(data, ref_kp=vp)
    prot["2D referencia: ViTPose-H (a WHAM/GVHMR/PromptHMR bemenete!)"] = (agg(IT), base_rows)

    ref_rank = lib.ranking(lib.score(base, lib.MAIN, w_q))
    res = {"protocols": {}, "scoring": {}, "dirichlet": {}, "bootstrap": {}, "ground_seed_spread": {},
           "vitpose_coverage": cov, "reference_ranking": ref_rank}
    for name, (r, nr) in prot.items():
        fin = lib.score(r, lib.MAIN, w_q)
        rk = lib.ranking(fin)
        res["protocols"][name] = {"scores": {n: s for n, (s, _) in fin.items()}, "ranking": rk,
                                  "tau": kendall_tau(ref_rank, rk), "rows": nr,
                                  "metrics": {f"{n}|{v}": r[(n, v)] for n, v in r}}
        print(f"{name:70s} " + " > ".join(rk))

    # ground-plane metric spread over the RANSAC seeds (two-video mean)
    for n in lib.MAIN:
        for k in ("ground_med", "ground_inl"):
            vals = [np.mean([seeds[s][(n, v)][k] for v in lib.VIDEOS]) for s in seeds]
            res["ground_seed_spread"][f"{n}|{k}"] = (float(np.mean(vals)), float(np.std(vals)), float(min(vals)), float(max(vals)))
    seed_ranks = [lib.ranking(lib.score(seeds[s], lib.MAIN, w_q)) for s in seeds]
    res["ground_seed_rank1"] = {n: sum(r[0] == n for r in seed_ranks) for n in lib.MAIN}

    # --- 2) scoring variants on the default protocol ---
    sp_old = cfg.get("speed_s_per_frame", {})
    sp_new, sp_steady = bench_speed(args.bench_csv), bench_speed(args.bench_csv, steady=True)
    schemes = {"config.json súlyai, régi (zavart) sebességgel": (w_cfg, sp_old, "minmax"),
               "config.json súlyai, sebesség nélkül": (w_q, None, "minmax")}
    if sp_new:
        schemes["config.json súlyai, tiszta sebességméréssel (offline s/frame, +SAM2)"] = (w_cfg, sp_new, "minmax")
        schemes["config.json súlyai, tiszta sebesség, állandósult (élő) s/frame"] = (w_cfg, sp_steady, "minmax")
    schemes["egyenlő súlyok (4 minőségi csoport)"] = ({g: 0.25 for g in QUAL_GROUPS}, None, "minmax")
    for g in QUAL_GROUPS:
        schemes[f"{g} domináns (0,55; a többi 0,15)"] = ({h: 0.55 if h == g else 0.15 for h in QUAL_GROUPS}, None, "minmax")
    schemes["rang-normálás (min–max helyett)"] = (w_q, None, "rank")
    schemes["z-score normálás"] = (w_q, None, "zscore")
    for name, (w, sp, how) in schemes.items():
        fin = lib.score(base, lib.MAIN, w, sp, how)
        rk = lib.ranking(fin)
        res["scoring"][name] = {"scores": {n: s for n, (s, _) in fin.items()}, "ranking": rk,
                                "tau": kendall_tau(ref_rank, rk), "speed": sp}
        print(f"{name:70s} " + " > ".join(rk))

    # --- 3) random weights: how often is each model first? ---
    rng = np.random.default_rng(0)
    group_scores = {n: g for n, (_, g) in lib.score(base, lib.MAIN, w_q).items()}
    for label, groups, sp in [("4 minőségi csoport", QUAL_GROUPS, None)] + (
            [("4 minőségi csoport + tiszta sebesség", QUAL_GROUPS + ["Sebesség"], sp_new)] if sp_new else []):
        gs = {n: g for n, (_, g) in lib.score(base, lib.MAIN, w_q, sp).items()} if sp else group_scores
        W = rng.dirichlet(np.ones(len(groups)), args.n_dirichlet)
        M = np.array([[gs[n][g] for g in groups] for n in lib.MAIN])  # (models, groups)
        S = W @ M.T  # (samples, models)
        first = np.bincount(S.argmax(1), minlength=len(lib.MAIN)) / len(S)
        ranks = (-S).argsort(1).argsort(1) + 1
        res["dirichlet"][label] = {n: {"first": float(first[i]), "mean_rank": float(ranks[:, i].mean())}
                                   for i, n in enumerate(lib.MAIN)}

    # --- 4) sampling uncertainty: block bootstrap over frames, default protocol and weights ---
    Wb = {v: lib.block_bootstrap_weights(int(data[v][0]["num_frames"]), args.n_boot, np.random.default_rng(1))
          for v in lib.VIDEOS}
    firsts, rank_of = [], {n: [] for n in lib.MAIN}
    for b in range(args.n_boot):
        r = {(n, v): lib.aggregate(base_IT[(n, v)], Wb[v][b]) for n in lib.MAIN for v in lib.VIDEOS}
        rk = lib.ranking(lib.score(r, lib.MAIN, w_q))
        firsts.append(rk[0])
        for i, n in enumerate(rk):
            rank_of[n].append(i + 1)
    res["bootstrap"] = {n: {"first": firsts.count(n) / len(firsts), "mean_rank": float(np.mean(rank_of[n])),
                            "rank_95": [int(np.percentile(rank_of[n], 2.5)), int(np.percentile(rank_of[n], 97.5))]}
                        for n in lib.MAIN}
    json.dump(res, open(osp.join(args.out, "ablation_F.json"), "w"), indent=1, ensure_ascii=False, default=float)
    write_md(res, osp.join(args.out, "ablation_F.md"), w_q)


def write_md(res, path, w_q):
    M = lib.MAIN
    def rank_table(title, block):
        L = [f"## {title}", "", "| Változat | " + " | ".join(M) + " | sorrend | Kendall τ az alaphoz |",
             "|---|" + "---|" * (len(M) + 2)]
        for name, r in block.items():
            L.append(f"| {name} | " + " | ".join(f"{r['scores'][n]:.2f}" for n in M)
                     + f" | {' > '.join(r['ranking'])} | {r['tau']:+.2f} |")
        return L + [""]
    L = ["# Ablation F – mennyire függ a rangsor magától a kiértékeléstől?", "",
         "A hat modell kimenete rögzített, csak a mérés módja változik. A pontszám min–max normált a hat modell között "
         "(ugyanaz a séma, mint az `evaluate.py`-ban). Alapértelmezésben a `config.json` minőségi súlyaival számol, "
         "sebesség nélkül: " + ", ".join(f"{k} {v}" for k, v in w_q.items()) + ". A Kendall τ = 1 azt jelenti, hogy a "
         "sorrend azonos az alappal, a τ = −1 pedig azt, hogy fordított.", "",
         f"**Alap sorrend:** {' > '.join(res['reference_ranking'])}", ""]
    L += rank_table("1. Mérési protokoll", res["protocols"])
    L += rank_table("2. Pontozás: súlyok és normálás", res["scoring"])
    L += ["## 3. Véletlen súlyok (Dirichlet, egyenletes eloszlás a súlyok szimplexén)", "",
          "Milyen gyakran lenne egy modell első, ha a csoportsúlyokat véletlenszerűen választanánk?", "",
          "| Súlytér | " + " | ".join(M) + " |", "|---|" + "---|" * len(M)]
    for label, d in res["dirichlet"].items():
        L.append(f"| {label}: 1. hely | " + " | ".join(f"{100 * d[n]['first']:.0f}%" for n in M) + " |")
        L.append(f"| {label}: átlagos helyezés | " + " | ".join(f"{d[n]['mean_rank']:.1f}" for n in M) + " |")
    L += ["", "## 4. Mintavételi bizonytalanság (blokkos bootstrap a frame-eken, alap protokoll és súlyok)", "",
          "Ha a két videót újramintavételeznénk (10 frame-es blokkokban), milyen gyakran lenne egy modell első?", "",
          "| | " + " | ".join(M) + " |", "|---|" + "---|" * len(M),
          "| 1. hely | " + " | ".join(f"{100 * res['bootstrap'][n]['first']:.0f}%" for n in M) + " |",
          "| átlagos helyezés | " + " | ".join(f"{res['bootstrap'][n]['mean_rank']:.1f}" for n in M) + " |",
          "| helyezés 95%-os tartománya | " + " | ".join("{}–{}".format(*res['bootstrap'][n]['rank_95']) for n in M) + " |", "",
          "## 5. A talajsík-metrika érzékenysége a RANSAC véletlenszámaira", "",
          "Az `evaluate.py` frame-enként RANSAC-kal illeszt síkot a bokákra (200 iteráció). Ha a játékosok közel egy "
          "vonalban állnak, a sík a vonal körül elfordulhat, ezért az eredmény a véletlen mintavételtől is függ. Itt 10 "
          "különböző seeddel ismételtük meg (a két videó átlaga):", "",
          "| Modell | ground_med átlag ± szórás (cm) | min–max | ground_inl átlag ± szórás (%) |", "|---|---|---|---|"]
    for n in M:
        a, b = res["ground_seed_spread"][f"{n}|ground_med"], res["ground_seed_spread"][f"{n}|ground_inl"]
        L.append(f"| {n} | {a[0]:.2f} ± {a[1]:.2f} | {a[2]:.2f}–{a[3]:.2f} | {b[0]:.1f} ± {b[1]:.1f} |")
    L += ["", "Az első hely a 10 seed közül: " + ", ".join(f"{n} {c}×" for n, c in res["ground_seed_rank1"].items() if c), "",
          "**Megjegyzés az `evaluate.py`-hoz:** a `fit_plane_ransac` alapértelmezett `rng` argumentuma egyetlen közös "
          "generátor, amelyet minden hívás továbbléptet. Így egy modell talajsík-értéke attól is függ, hányadikként "
          "értékelődik ki. Az ablation-kód minden frame-hez saját, rögzített seedet ad.", "",
          "## 6. ViTPose-referencia: kinek kedvez?", "",
          "PCK@0.1 a Keypoint R-CNN-hez, illetve a ViTPose-H-hoz mérve (a két videó átlaga). A WHAM, a GVHMR és a "
          "PromptHMR a ViTPose kulcspontjait bemenetként kapja, ezért a ViTPose-referencia nekik kedvez. A ViTPose-pontok "
          f"a referencia-sorok {100 * np.mean(list(res['vitpose_coverage'].values())):.0f}%-ára vannak meg (a WHAM 30 "
          "frame-nél hosszabb SAM2-trackjei). Fontos különbség: a ViTPose 0,3-as megbízhatósági küszöbnél a pontok "
          "kb. 99%-át adja láthatónak, a Keypoint R-CNN 0,05-ös küszöbnél csak kb. 59%-át. A mérés szerint ennek ellenére "
          "minden modell PCK-ja nő: a ViTPose pontjai közelebb esnek a mesh-ből számolt kulcspontokhoz, mint a Keypoint "
          "R-CNN-éi. A modellek közötti *különbség* változása a lényeges.", "",
          "| Modell | PCK@0.1 Keypoint R-CNN | PCK@0.1 ViTPose | Δ |", "|---|---|---|---|"]
    kr = res["protocols"][next(iter(res["protocols"]))]["metrics"]
    vp = res["protocols"]["2D referencia: ViTPose-H (a WHAM/GVHMR/PromptHMR bemenete!)"]["metrics"]
    for n in M:
        a = np.mean([kr[f"{n}|{v}"]["pck10"] for v in lib.VIDEOS]); b = np.mean([vp[f"{n}|{v}"]["pck10"] for v in lib.VIDEOS])
        L.append(f"| {n} | {a:.1f} | {b:.1f} | {b - a:+.1f} |")
    open(path, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=osp.join(lib.ME, "report"))
    p.add_argument("--bench_csv", default=osp.join(lib.ME, "bench/report/bench_baseline.csv"))
    p.add_argument("--n_dirichlet", type=int, default=10000)
    p.add_argument("--n_boot", type=int, default=500)
    main(p.parse_args())
