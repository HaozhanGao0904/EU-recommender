"""Paper figures from the evaluation outputs (run after evaluation/ope_baselines_levels_90ci.py and
evaluation/completion_by_duration_bins_full_all.py). Writes PDF and PNG files to results/figures/.

fig_ope_curves:        Top-q rate (%) vs q for the six main outcomes, all seven rankers; EU drawn with its 90% interval band.
fig_completion_gap:    EU minus each baseline in completion rate (pp) if EU had that baseline's video-duration mix, 90% intervals.
Usage: python paper/make_figures.py [repo root]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
EV = ROOT / "processed_data_KuaiRand/kuairand_full_catalog_baselines_v1/evaluation/with_level_ci"
OUT = ROOT / "results/figures"; OUT.mkdir(parents=True, exist_ok=True)
RANKERS = ["EU", "completion", "D2Q", "D2Q_watch", "WTG", "DVR", "PDA"]
COLORS = {"EU": "#c0392b", "completion": "#2c3e50", "D2Q": "#2980b9", "D2Q_watch": "#7fb3d5", "WTG": "#27ae60", "DVR": "#82e0aa", "PDA": "#8e44ad"}
OUTCOMES = [("is_like", "Like (%)"), ("is_hate", "Hate (%), lower is better"), ("is_profile_enter", "Profile enter (%)"),
            ("y_complete", "Completion (%)"), ("long_view", "Long view (%)"), ("short_view_lt2s", "Short view < 2 s (%), lower is better")]
Q = [0.5, 1, 2, 5, 10]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    """Save a figure as PDF and PNG (300 dpi) in results/figures and close it."""
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def ope_curves():
    """Figure: Top-q rates of six outcomes for every ranker (all users), with the EU ranker's 90% band and the
    random-log rate as a dashed line.
    """
    r = pd.read_csv(EV / "baselines_topq_rates.csv"); r = r[r.population == "all users"]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.2))
    for ax, (o, title) in zip(axes.ravel(), OUTCOMES):
        x = r[r.outcome == o]
        for n in RANKERS:
            s = x[x.ranker == n].set_index("q").loc[Q]
            ax.plot(Q, s.pct, marker="o", ms=2.5, lw=1.8 if n == "EU" else 1.0, color=COLORS[n], label=n, zorder=3 if n == "EU" else 2)
            if n == "EU":
                ax.fill_between(Q, s.lo, s.hi, color=COLORS[n], alpha=0.15, lw=0)
        ax.axhline(x.random_pct.iloc[0], color="grey", ls="--", lw=0.8)
        ax.set_xscale("log"); ax.set_xticks(Q); ax.set_xticklabels([f"{q:g}" for q in Q]); ax.set_title(title, fontsize=8); ax.set_xlabel("Top q (%)")
    axes[0, 0].legend(fontsize=6, frameon=False, ncol=2)
    fig.tight_layout(); save(fig, "fig_ope_curves")


def completion_gap():
    """Figure: EU's completion rate minus each baseline's, standardized to the baseline's duration mix, with 90%
    intervals, by q.
    """
    s = pd.read_csv(EV / "completion_by_duration_all/completion_decomposition.csv"); s = s[s.binning == "fine"]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    offsets = dict(zip(RANKERS[1:], np.linspace(-0.12, 0.12, 6)))
    for n in RANKERS[1:]:
        x = s[s.comparator == n].set_index("q").loc[Q]
        xs = np.array(Q) * np.exp(offsets[n])
        ax.errorbar(xs, x.std_to_comparator_mix, yerr=[x.std_to_comparator_mix - x.std_to_comparator_mix_lo, x.std_to_comparator_mix_hi - x.std_to_comparator_mix],
                    fmt="o-", ms=2.5, lw=1, capsize=1.5, color=COLORS[n], label=f"EU − {n}")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xscale("log"); ax.set_xticks(Q); ax.set_xticklabels([f"{q:g}" for q in Q]); ax.set_xlabel("Top q (%)")
    ax.set_ylabel("Completion-rate gap (pp)\nat the baseline's duration mix"); ax.legend(fontsize=5.5, frameon=False, ncol=2)
    fig.tight_layout(); save(fig, "fig_completion_gap")


if __name__ == "__main__":
    ope_curves(); completion_gap(); print("figures written to", OUT)
