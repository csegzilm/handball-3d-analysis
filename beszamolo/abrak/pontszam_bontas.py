# Figure for munka.tex: weighted contribution of each criterion group to the total score, raw vs. SG9-smoothed
# (both with speed). Data: ~/msc_onlab2_source/ModelEval/report_v2/metrics.json (written by evaluate_v2.py).
#   python3 pontszam_bontas.py   ->  pontszam_bontas.pdf next to this script
import json
import os.path as osp

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = osp.dirname(osp.abspath(__file__))
SRC = osp.join(HERE, "..", "..", "ModelEval", "report_v2", "metrics.json")
d = json.load(open(SRC))
W = d["weights"]
GROUPS = ["3D konzisztencia", "2D illeszkedés", "Időbeli stabilitás", "Lefedettség", "Sebesség"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # fixed categorical order
PANELS = [("raw|speed", "Nyers kimenet"), ("sg9|speed", "SG9-simítással")]
VIDEO = {"WHAM", "GVHMR", "PromptHMR"}  # video models (temporal model built in), marked with (V)
LABEL = {m: f"{m} (V)" for m in VIDEO}

raw = d["rankings"]["raw|speed"]
models = sorted(raw, key=lambda m: raw[m]["score"])  # bottom -> top, so the best is on top

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": "#666666",
                     "xtick.color": "#666666", "ytick.color": "#191919", "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.85), sharey=True)
for ax, (key, title) in zip(axes, PANELS):
    r = d["rankings"][key]
    wsum = sum(W[g] for g in GROUPS)
    for y, m in enumerate(models):
        left = 0.0
        for g, c in zip(GROUPS, COLORS):
            v = W[g] * r[m]["groups"].get(g, 0.0) / wsum
            ax.barh(y, v, left=left, height=0.62, color=c, edgecolor="white", linewidth=1.0)
            left += v
        ax.text(left + 0.012, y, f"{r[m]['score']:.2f}".replace(".", ","), va="center", fontsize=8.5,
                color="#191919")
    ax.set_title(title, fontsize=9.5, color="#191919")
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "0,25", "0,5", "0,75", "1"])
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
axes[0].set_yticks(range(len(models)))
axes[0].set_yticklabels([LABEL.get(m, m) for m in models])
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS]
fig.legend(handles, [f"{g} ({W[g]:.2f})".replace(".", ",") for g in GROUPS], loc="upper center", ncol=3,
           frameon=False, fontsize=7.5, handlelength=1.0, columnspacing=1.0, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.86))
fig.savefig(osp.join(HERE, "pontszam_bontas.pdf"))
fig.savefig(osp.join(HERE, "pontszam_bontas.png"), dpi=200)
print("ok")
