"""Draw Figure 4 (appendix G.4): distributions of video duration, play duration, and watch ratio in the standard log.

Needs the raw KuaiRand-27K standard log of April 8-21, 2022 in KuaiRand-27K/data/ (see README, Data):
    python paper/make_watch_distributions.py .                 # all rows (about 10 GB of CSV; several minutes)
    python paper/make_watch_distributions.py . --max-rows 2000000   # quick check on the first rows of each file
Uses impressions with a positive duration; play duration and watch ratio use impressions with positive play time.
Watch ratio = play time / duration. Long tails are clipped for display (duration and play time at 300 s, watch ratio at 3).
Outputs: results/figures/video_duration.png, results/figures/play_duration.png, results/figures/watch_ratio.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("root", nargs="?", default=".")
ap.add_argument("--max-rows", type=int, default=None, help="read at most this many rows from each file (quick check)")
ap.add_argument("--data", default=None, help="folder with the raw logs (default: <root>/KuaiRand-27K/data)")
args = ap.parse_args()
ROOT = Path(args.root)
DATA = Path(args.data) if args.data else ROOT / "KuaiRand-27K/data"
OUT = ROOT / "results/figures"
OUT.mkdir(parents=True, exist_ok=True)
FILES = [DATA / "log_standard_4_08_to_4_21_27k_part1.csv", DATA / "log_standard_4_08_to_4_21_27k_part2.csv"]

# Fixed histogram bins, filled chunk by chunk so the 10 GB log never has to fit in memory.
SPECS = {"video_duration": ("Video duration (s)", np.linspace(0, 300, 151)),
         "play_duration": ("Play duration (s)", np.linspace(0, 300, 151)),
         "watch_ratio": ("Watch ratio (play time / duration)", np.linspace(0, 3, 151))}
counts = {k: np.zeros(len(v[1]) - 1) for k, v in SPECS.items()}

for f in FILES:
    reader = pd.read_csv(f, usecols=["play_time_ms", "duration_ms"], chunksize=2_000_000, nrows=args.max_rows)
    for chunk in reader:
        dur = chunk.duration_ms.to_numpy(dtype=float) / 1000
        play = chunk.play_time_ms.to_numpy(dtype=float) / 1000
        ok = dur > 0
        played = ok & (play > 0)
        values = {"video_duration": dur[ok], "play_duration": play[played], "watch_ratio": play[played] / dur[played]}
        for k, (_, edges) in SPECS.items():
            v = np.clip(values[k], edges[0], edges[-1] - 1e-9)  # clip the long tail into the last bin
            counts[k] += np.histogram(v, bins=edges)[0]
    print(f"read {f.name}")

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
for k, (xlabel, edges) in SPECS.items():
    fig, ax = plt.subplots(figsize=(3.2, 2.4))
    density = counts[k] / counts[k].sum() / np.diff(edges)
    ax.bar(edges[:-1], density, width=np.diff(edges), align="edge", color="#4C72B0", linewidth=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    fig.savefig(OUT / f"{k}.png")
    plt.close(fig)
    print(f"wrote {OUT / (k + '.png')} ({int(counts[k].sum()):,} impressions)")
