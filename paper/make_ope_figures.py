"""Draw the two rows of Figure 3 (EU's advantage over each baseline, six engagement outcomes) from the Top-q OPE outputs.

Run after paper/run_all.sh (step 6 there):
    python paper/make_ope_figures.py .
Inputs: <W>/baselines_topq_differences_90ci.csv and <W>/baselines_topq_rates.csv, with
        <W> = processed_data_KuaiRand/kuairand_full_catalog_baselines_v1/evaluation/with_level_ci
Outputs: results/figures/ope_row1_like_hate_share.png and results/figures/ope_row2_profile_longview_shortview.png
(the paper uses them as ope_row1_like_hate_share-v3.png and ope_row2_profile_longview_shortview-v3.png).

Each point is EU's Top-q outcome rate minus one baseline's, in percentage points; for hates and short views (lower is
better) the sign is flipped, so points above 0 always favor EU. Bars are 90% user-cluster bootstrap intervals; filled
markers: the interval excludes 0. The percentage in each panel title is the outcome's rate in the randomized log.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
W = ROOT / "processed_data_KuaiRand/kuairand_full_catalog_baselines_v1/evaluation/with_level_ci"
OUT = ROOT / "results/figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
    "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})

D = pd.read_csv(W / "baselines_topq_differences_90ci.csv")
D = D[(D.population == "all users") & (D.a == "EU")]
Rt = pd.read_csv(W / "baselines_topq_rates.csv")
rate = Rt[Rt.population == "all users"].groupby("outcome").random_pct.first()
Q = [0.5, 1, 2, 5, 10]
B = ["completion", "D2Q", "D2Q_watch", "WTG", "DVR", "PDA"]
NAMES = {"completion": "Completion", "D2Q": "D2Q", "D2Q_watch": "D2Q (watch)", "WTG": "WTG", "DVR": "DVR", "PDA": "PDA"}
COLORS = {"completion": "#000000", "D2Q": "#E69F00", "D2Q_watch": "#56B4E9", "WTG": "#009E73", "DVR": "#0072B2", "PDA": "#CC79A7"}
MARKERS = {"completion": "o", "D2Q": "s", "D2Q_watch": "^", "WTG": "D", "DVR": "v", "PDA": "P"}
ROWS = {"ope_row1_like_hate_share.png": [("is_like", "Like", 1), ("is_hate", "Hate", -1), ("is_forward", "Share", 1)],
        "ope_row2_profile_longview_shortview.png": [("is_profile_enter", "Profile enter", 1), ("long_view", "Long view", 1),
                                                    ("short_view_lt2s", "Short view (< 2 s)", -1)]}


def pct(v):
    """Two significant figures, as a percentage string."""
    return f"{float(f'{v:.2g}'):g}%"


def draw_row(fname, spec, legend):
    h = 2.25 if legend else 1.95
    fig, axes = plt.subplots(1, 3, figsize=(5.4, h))
    offs = np.linspace(-0.26, 0.26, len(B))
    for ax, (o, title, sgn) in zip(axes, spec):
        ax.axhline(0, color="0.6", lw=0.6, ls="--", zorder=0)
        for k, b in enumerate(B):
            r = D[(D.outcome == o) & (D.b == b)].set_index("q").loc[Q]
            y = sgn * r.diff_pp
            lo, hi = (r.lo, r.hi) if sgn > 0 else (-r.hi, -r.lo)
            x = np.arange(len(Q)) + offs[k]
            ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="none", ecolor=COLORS[b], elinewidth=0.7, capsize=0, zorder=2)
            for xi, yi, sig in zip(x, y, r.excludes_zero):
                ax.plot(xi, yi, marker=MARKERS[b], ms=2.6, mec=COLORS[b], mfc=COLORS[b] if sig else "white", mew=0.6, ls="none", zorder=3)
        ax.set_xticks(range(len(Q)), [f"{q:g}" for q in Q])
        ax.set_xlim(-0.45, len(Q) - 0.55)
        ax.margins(y=0.05)
        ax.set_title(f"{title} ({pct(rate[o])})", fontsize=8, pad=2)
        ax.tick_params(labelsize=7, length=2.5, pad=1.5)
    axes[0].set_ylabel("EU advantage (pp)", fontsize=7, labelpad=2)
    bottom = 0.30 if legend else 0.18
    fig.subplots_adjust(left=0.085, right=0.995, top=0.90, bottom=bottom, wspace=0.2)
    fig.text(0.54, bottom - 0.095 * (1.95 / h), "Top q (%) of 7,571 candidates", ha="center", va="top", fontsize=7)
    if legend:
        h1 = [Line2D([], [], color=COLORS[b], marker=MARKERS[b], ms=3.0, mfc=COLORS[b], ls="none", label=NAMES[b]) for b in B]
        h2 = [Line2D([], [], color="0.3", marker="o", ms=3.0, mfc="0.3", ls="none", label="90% interval excludes 0"),
              Line2D([], [], color="0.3", marker="o", ms=3.0, mfc="white", ls="none", label="90% interval includes 0")]
        fig.legend(handles=h1, loc="lower center", bbox_to_anchor=(0.54, 0.055), ncol=6, fontsize=7, handlelength=0.8,
                   handletextpad=0.3, columnspacing=1.1, borderaxespad=0)
        fig.legend(handles=h2, loc="lower center", bbox_to_anchor=(0.54, -0.01), ncol=2, fontsize=7, handlelength=0.8,
                   handletextpad=0.3, columnspacing=1.5, borderaxespad=0)
    fig.savefig(OUT / fname)
    plt.close(fig)
    print(f"wrote {OUT / fname}")


if __name__ == "__main__":
    for i, (fname, spec) in enumerate(ROWS.items()):
        draw_row(fname, spec, legend=(i == 1))
