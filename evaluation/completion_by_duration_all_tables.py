"""Short doc tables from <dir>/completion_by_duration_bins.csv and completion_decomposition.csv (fine bins; EU vs every baseline):
(1) for Top 1%, 5%, 10%: completion rate (%) of each ranker's selected videos in each duration bin; bold = highest in the row,
    \\* = EU minus this ranker has a 90% interval excluding 0, – = fewer than 50 selected videos;
(2) EU minus each baseline, standardized to that baseline's duration mix (pp), all q. Writes <dir>/tables_simple.md.
Usage: python completion_by_duration_all_tables.py <completion_by_duration_all dir>"""
import sys
import numpy as np, pandas as pd
from pathlib import Path
D = Path(sys.argv[1]); b = pd.read_csv(D / "completion_by_duration_bins.csv"); s = pd.read_csv(D / "completion_decomposition.csv")
b = b[b.binning == "fine"]; s = s[s.binning == "fine"]
B = ["completion", "D2Q", "D2Q_watch", "WTG", "DVR", "PDA"]; bins = list(dict.fromkeys(b.bin_s)); out = []
for q in [1.0, 5.0, 10.0]:
    out += [f"**Top {q:g}%**", "", "| Video duration (s) | EU | " + " | ".join(B) + " |", "|---" * (len(B) + 2) + "|"]
    for lab in bins:
        x = b[(b.q == q) & (b.bin_s == lab)].set_index("comparator")
        rates = {"EU": (x.rate_EU.iloc[0], x.n_EU.iloc[0])} | {c: (x.loc[c].rate_comp, x.loc[c].n_comp) for c in B}
        ok = {k: n >= 50 for k, (r, n) in rates.items()}
        best = max((k for k in rates if ok[k]), key=lambda k: rates[k][0], default=None)
        cells = []
        for k in ["EU"] + B:
            if not ok[k]: cells.append("–"); continue
            c = f"{rates[k][0]:.1f}"; c = f"**{c}**" if k == best else c
            if k != "EU" and ok["EU"] and np.isfinite(x.loc[k].lo) and (x.loc[k].lo > 0 or x.loc[k].hi < 0): c += "\\*"
            cells.append(c)
        out.append(f"| {lab.replace(', inf)', ', ∞)')} | " + " | ".join(cells) + " |")
    out.append("")
out += ["**EU minus each baseline, standardized to that baseline's duration mix (pp)**", "", "| q | " + " | ".join(f"− {c}" for c in B) + " |", "|---" * (len(B) + 1) + "|"]
for q in [0.5, 1.0, 2.0, 5.0, 10.0]:
    cells = []
    for c in B:
        r = s[(s.q == q) & (s.comparator == c)].iloc[0]
        t = f"{r.std_to_comparator_mix:+.2f} [{r.std_to_comparator_mix_lo:+.2f}, {r.std_to_comparator_mix_hi:+.2f}]"
        cells.append(f"**{t}**" if (r.std_to_comparator_mix_lo > 0 or r.std_to_comparator_mix_hi < 0) else t)
    out.append(f"| {q:g}% | " + " | ".join(cells) + " |")
out += ["", "Share of each baseline's selected videos inside the bins used for that column (≥ 50 selected videos on both sides):", "",
        "| q | " + " | ".join(B) + " |", "|---" * (len(B) + 1) + "|"]
for q in [0.5, 1.0, 2.0, 5.0, 10.0]:
    out.append(f"| {q:g}% | " + " | ".join(f"{100 * s[(s.q == q) & (s.comparator == c)].iloc[0].coverage_comparator:.0f}%" for c in B) + " |")
(D / "tables_simple.md").write_text("\n".join(out) + "\n"); print("\n".join(out))
