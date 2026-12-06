"""Markdown tables from an OPE evaluation folder (no numbers typed by hand): tables_bold_best.md (level rates with 90% intervals, best ranker
in bold, * = EU vs that ranker significant) and tables_eu_minus_method_colored.md (EU minus each method with paired 90% intervals; green/red
square = direction of EU's point estimate, bold = significant). Reads <dir>/baselines_topq_rates.csv (with lo/hi) and
<dir>/baselines_topq_differences_90ci.csv. Usage: python make_ope_tables.py <dir>"""
import sys
import pandas as pd
from pathlib import Path
D = Path(sys.argv[1]); a = pd.read_csv(D / "baselines_topq_rates.csv"); d = pd.read_csv(D / "baselines_topq_differences_90ci.csv")
R = ["EU", "completion", "D2Q", "D2Q_watch", "WTG", "DVR", "PDA"]; B = R[1:]
SPEC = [("is_like", "Like", "higher", 3), ("is_hate", "Hate", "lower", 3), ("is_profile_enter", "Profile enter", "higher", 3),
        ("y_complete", "Completion", "higher", 1), ("long_view", "Long view", "higher", 1), ("short_view_lt2s", "Short view < 2 s", "lower", 1)]
row_d = lambda o, q, b: d[(d.population == "all users") & (d.outcome == o) & (d.q == q) & (d.a == "EU") & (d.b == b)].iloc[0]
out = []
for o, title, good, dg in SPEC:
    x = a[(a.population == "all users") & (a.outcome == o)]
    out += [f"#### {title}{' (lower is better)' if good == 'lower' else ''} (random {x.random_pct.iloc[0]:.{3 if dg == 3 else 2}f}%)\n",
            "| q | EU | completion | D2Q | D2Q_watch | WTG | DVR | PDA |", "|---|---|---|---|---|---|---|---|"]
    for q in [0.5, 1, 2, 5, 10]:
        xs = x[x.q == q].set_index("ranker"); best = xs.pct.idxmax() if good == "higher" else xs.pct.idxmin(); cells = []
        for n in R:
            r = xs.loc[n]; c = f"{r.pct:.{dg}f} [{r.lo:.{dg}f}, {r.hi:.{dg}f}]"
            star = "\\*" if n != "EU" and row_d(o, q, n).excludes_zero else ""
            cells.append((f"**{c}**" if n == best else c) + star)
        out.append(f"| {q:g}% | " + " | ".join(cells) + " |")
    out.append("")
(D / "tables_bold_best.md").write_text("\n".join(out))
out, cnt = [], {}
for o, title, good, dg in SPEC:
    dg2 = 3 if dg == 3 else 2
    out += [f"#### {title}: EU minus method, pp ({good} is better, so green = EU's point estimate is {good})\n",
            "| q | − completion | − D2Q | − D2Q_watch | − WTG | − DVR | − PDA |", "|---|---|---|---|---|---|---|"]
    for q in [0.5, 1, 2, 5, 10]:
        cells = []
        for b in B:
            r = row_d(o, q, b); c = f"{r.diff_pp:+.{dg2}f} [{r.lo:+.{dg2}f}, {r.hi:+.{dg2}f}]"
            mark = "⬜" if round(r.diff_pp, dg2) == 0 else ("🟩" if ((r.diff_pp > 0) if good == "higher" else (r.diff_pp < 0)) else "🟥")
            cnt[mark] = cnt.get(mark, 0) + 1
            cells.append(f"{mark} **{c}**" if r.excludes_zero else f"{mark} {c}")
        out.append(f"| {q:g}% | " + " | ".join(cells) + " |")
    out.append("")
(D / "tables_eu_minus_method_colored.md").write_text("\n".join(out))
print("written; colour counts", cnt)
