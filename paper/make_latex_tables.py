"""LaTeX tables for the paper, generated from the evaluation outputs (no numbers typed by hand).

Reads the OPE and duration-bin CSVs (results/reference by default; pass the evaluation folder written by
paper/run_all.sh to use freshly regenerated ones), results/tables/link2_coefficients.md and the reduced-form CSVs
in processed_data_KuaiRand/, and writes one .tex file per table to paper/latex_tables/. Each file holds only a
tabular (no float), so the paper decides captions and placement.

    python paper/make_latex_tables.py [EVAL_DIR]
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVAL = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/reference"
OUT = ROOT / "paper/latex_tables"
OUT.mkdir(parents=True, exist_ok=True)
RANKERS = ["EU", "completion", "D2Q", "D2Q_watch", "WTG", "DVR", "PDA"]
NAMES = {"EU": "EU (ours)", "completion": "Completion", "D2Q": "D2Q", "D2Q_watch": "D2Q-watch", "WTG": "WTG",
         "DVR": "DVR", "PDA": "PDA"}
OUTCOMES = {"is_like": "Like", "is_hate": "Hate", "is_profile_enter": "Profile enter", "long_view": "Long view",
            "short_view_lt2s": "Short view", "y_complete": "Completion", "is_comment": "Comment",
            "is_forward": "Forward", "is_follow": "Follow"}
LOWER = {"is_hate", "short_view_lt2s"}           # lower is better
DECIMALS = {"long_view": 1, "short_view_lt2s": 1, "y_complete": 1}
Q = [0.5, 1.0, 2.0, 5.0, 10.0]


def fmt(x, d, sign=False):
    """Number with d decimals (optionally signed), using a true minus sign."""
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "$-$")


def cell2(top, bottom):
    """Two-line table cell: value on top, interval below in smaller type."""
    return rf"\makecell{{{top}\\{{\scriptsize {bottom}}}}}"


def write(name, lines):
    """Write a table file and report it."""
    (OUT / name).write_text("\n".join(lines) + "\n")
    print("wrote", OUT / name)


rates = pd.read_csv(EVAL / "ope/baselines_topq_rates.csv")
rates = rates[rates.population == "all users"]
diffs = pd.read_csv(EVAL / "ope/baselines_topq_differences_90ci.csv")
diffs = diffs[(diffs.population == "all users") & (diffs.a == "EU")]


def rate(o, q, r):
    """Row of the rates table for outcome o, cutoff q, ranker r."""
    return rates[(rates.outcome == o) & (rates.q == q) & (rates.ranker == r)].iloc[0]


def sig(o, q, r):
    """Whether EU minus ranker r has a 90% interval that excludes zero."""
    if r == "EU":
        return False
    x = diffs[(diffs.outcome == o) & (diffs.q == q) & (diffs.b == r)]
    return bool(x.excludes_zero.iloc[0])


def best(o, q):
    """Ranker with the best point estimate for outcome o at cutoff q."""
    vals = {r: rate(o, q, r).pct for r in RANKERS}
    return (min if o in LOWER else max)(vals, key=vals.get)


# Main text: Top 1% and Top 5% rates of six outcomes, one row per ranker.
main_outcomes = ["is_like", "is_hate", "is_profile_enter", "long_view", "short_view_lt2s", "y_complete"]
lines = [r"\begin{tabular}{l" + "r" * len(main_outcomes) + "}", r"\toprule",
         " & " + " & ".join(OUTCOMES[o] + (r" $\downarrow$" if o in LOWER else "") for o in main_outcomes) + r" \\"]
for q in [1.0, 5.0]:
    lines += [r"\midrule", rf"\multicolumn{{{len(main_outcomes) + 1}}}{{l}}{{\emph{{Top {q:g}\%}}}} \\"]
    for r in RANKERS:
        cells = []
        for o in main_outcomes:
            v = fmt(rate(o, q, r).pct, DECIMALS.get(o, 3))
            v = rf"\textbf{{{v}}}" if best(o, q) == r else v
            cells.append(v + ("$^{*}$" if sig(o, q, r) else ""))
        lines.append(NAMES[r] + " & " + " & ".join(cells) + r" \\")
lines += [r"\midrule", "Random log & " + " & ".join(fmt(rate(o, 1.0, "EU").random_pct, DECIMALS.get(o, 3))
                                                   for o in main_outcomes) + r" \\", r"\bottomrule", r"\end{tabular}"]
write("tab_topq_main.tex", lines)

# Appendix: rates with 90% intervals, one table per outcome (rows q, columns rankers).
for o, label in OUTCOMES.items():
    d = DECIMALS.get(o, 3)
    lines = [r"\begin{tabular}{l" + "c" * len(RANKERS) + "}", r"\toprule",
             "Top $q$ & " + " & ".join(NAMES[r] for r in RANKERS) + r" \\", r"\midrule"]
    for q in Q:
        cells = []
        for r in RANKERS:
            x = rate(o, q, r)
            v = fmt(x.pct, d)
            v = rf"\textbf{{{v}}}" if best(o, q) == r else v
            v += "$^{*}$" if sig(o, q, r) else ""
            cells.append(cell2(v, f"[{fmt(x.lo, d)}, {fmt(x.hi, d)}]"))
        lines.append(f"{q:g}\\% & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(f"tab_rates_{o}.tex", lines)

# Appendix: EU minus each method (percentage points) with 90% intervals.
for o in main_outcomes:
    d = DECIMALS.get(o, 3) + (1 if o in DECIMALS else 0)
    others = RANKERS[1:]
    lines = [r"\begin{tabular}{l" + "c" * len(others) + "}", r"\toprule",
             "Top $q$ & " + " & ".join(r"$-$ " + NAMES[r] for r in others) + r" \\", r"\midrule"]
    for q in Q:
        cells = []
        for r in others:
            x = diffs[(diffs.outcome == o) & (diffs.q == q) & (diffs.b == r)].iloc[0]
            v = fmt(x.diff_pp, d, sign=True)
            v = rf"\textbf{{{v}}}" if x.excludes_zero else v
            cells.append(cell2(v, f"[{fmt(x.lo, d, True)}, {fmt(x.hi, d, True)}]"))
        lines.append(f"{q:g}\\% & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(f"tab_diff_{o}.tex", lines)

# Completion standardized to each baseline's duration mix (EU minus baseline, pp).
dec = pd.read_csv(EVAL / "completion_by_duration/completion_decomposition.csv")
dec = dec[dec.binning == "fine"]
others = RANKERS[1:]
lines = [r"\begin{tabular}{l" + "c" * len(others) + "}", r"\toprule",
         "Top $q$ & " + " & ".join(r"$-$ " + NAMES[r] for r in others) + r" \\", r"\midrule"]
for q in Q:
    cells = []
    for r in others:
        x = dec[(dec.q == q) & (dec.comparator == r)].iloc[0]
        v = fmt(x.std_to_comparator_mix, 2, True)
        s = (x.std_to_comparator_mix_lo > 0) or (x.std_to_comparator_mix_hi < 0)
        v = rf"\textbf{{{v}}}" if s else v
        cells.append(cell2(v, f"[{fmt(x.std_to_comparator_mix_lo, 2, True)}, {fmt(x.std_to_comparator_mix_hi, 2, True)}]"))
    lines.append(f"{q:g}\\% & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_completion_standardized.tex", lines)

# Completion rate within duration bins at Top 5% (one column per ranker).
bins = pd.read_csv(EVAL / "completion_by_duration/completion_by_duration_bins.csv")
bins = bins[(bins.binning == "fine") & (bins.q == 5.0)]
order = list(dict.fromkeys(bins.bin_s))
lines = [r"\begin{tabular}{l" + "r" * len(RANKERS) + "}", r"\toprule",
         "Duration (s) & " + " & ".join(NAMES[r] for r in RANKERS) + r" \\", r"\midrule"]
for b in order:
    x = bins[bins.bin_s == b]
    vals = {"EU": (x.rate_EU.iloc[0], x.n_EU.iloc[0], False)}
    for r in others:
        y = x[x.comparator == r].iloc[0]
        vals[r] = (y.rate_comp, y.n_comp, (y.lo > 0) or (y.hi < 0))
    shown = {r: v for r, v in vals.items() if v[1] >= 50}
    top = max(shown, key=lambda r: shown[r][0]) if shown else None
    cells = []
    for r in RANKERS:
        v, n, s = vals[r]
        if n < 50:
            cells.append("--")
            continue
        t = fmt(v, 1)
        t = rf"\textbf{{{t}}}" if r == top else t
        cells.append(t + ("$^{*}$" if s else ""))
    lines.append(b.replace("inf", r"$\infty$") + " & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_completion_bins_top5.tex", lines)

# Second-link context coefficients, parsed from the generated markdown table.
FEATURES = {
    "i_video_duration_log1p": r"$\log(1+\text{duration})$", "base_session_position": "Position in session",
    "base_session_position_sq": "Position in session, squared", "block_size_log1p": r"$\log(1+\text{videos in request})$",
    "ctx_time_sin": "Hour of day (sine)", "ctx_time_cos": "Hour of day (cosine)", "ctx_is_weekend": "Weekend",
    "hist_has_author_history": "Watched this author before", "hist_ema_watch_ratio": "Recent watch ratio (EMA)",
    "hist_ema_any_watch": "Recent any-play rate (EMA)", "hist_ema_complete": "Recent completion rate (EMA)",
    "hist_ema_long_view": "Recent long-view rate (EMA)", "hist_ema_rewatch": "Recent rewatch rate (EMA)",
    "hist_ema_short_view": "Recent short-view rate (EMA)",
    "hist_ema_active_engagement": "Recent explicit-action rate (EMA)",
    "hist_user_cat1_ema_long_view": "Long-view rate in this category (EMA)",
    "hist_has_cat1_history": "Watched this category before", "hist_cat1_recency": "Recency of this category",
    "hist_cat_entropy_l2": "Entropy of recent categories", "hist_author_recency": "Recency of this author",
    "hist_prev_session_request_count_log1p": r"$\log(1+\text{requests in previous session})$",
    "hist_intersession_gap_hours": "Hours since previous session"}
md = (ROOT / "results/tables/link2_coefficients.md").read_text()
rows = re.findall(r"^\| `(\w+)` \| ([+-][\d.]+) \| ([+-][\d.]+) \|$", md, flags=re.M)
lines = [r"\begin{tabular}{lrr}", r"\toprule", r"Context feature & Not interested ($z=0$) & Interested ($z=1$) \\",
         r"\midrule"]
for name, b0, b1 in rows:
    lines.append(f"{FEATURES.get(name, name)} & {fmt(float(b0), 3, True)} & {fmt(float(b1), 3, True)} " + r"\\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_link2_coefficients.tex", lines)

# Reduced form: joint regressions with all three exposures (new EU label).
P = ROOT / "processed_data_KuaiRand"
ses = pd.read_csv(P / "kuairand_full_session_new_eu_completion_score_return_v1/"
                      "full_session_eu_completion_score_return_joint_standardized_twfe.csv")
fk = pd.read_csv(P / "kuairand_first_k_daily_new_eu_completion_score_positive_watch_v1/"
                     "first_k_daily_eu_completion_score_positive_watch_joint_standardized_twfe.csv")


def effect(x, pp):
    """Coefficient per within-fixed-effect SD with 95% CI: percentage points, or percent change for log outcomes."""
    f = (lambda v: 100 * v) if pp else (lambda v: 100 * np.expm1(v))
    v = fmt(f(x.coefficient_per_within_fe_sd), 2, True) + (" pp" if pp else r"\%")
    v = rf"\textbf{{{v}}}" if x.p_value < 0.05 else v
    return cell2(v, f"[{fmt(f(x.ci95_low), 2, True)}, {fmt(f(x.ci95_high), 2, True)}]")


ses_rows = [("return_within_1h", "Return within 1 hour", True), ("return_within_6h", "Return within 6 hours", True),
            ("return_within_24h", "Return within 24 hours", True),
            ("log1p_next_session_gap_minutes", "Gap to next session", False)]
lines = [r"\begin{tabular}{lcccr}", r"\toprule",
         r"Outcome & Mean EU & Mean pred.\ completion & Mean rec.\ score & Sessions \\", r"\midrule",
         r"\multicolumn{5}{l}{\emph{(a) Session level: return to the app}} \\"]
for key, label, pp in ses_rows:
    x = ses[ses.outcome == key].set_index("exposure")
    cells = [effect(x.loc[e], pp) for e in ["full_session_mean_eu", "full_session_mean_completion",
                                             "full_session_mean_score"]]
    lines.append(f"{label} & " + " & ".join(cells) + f" & {int(x.n_observations.iloc[0]):,} " + r"\\")
lines += [r"\midrule", r"\multicolumn{5}{l}{\emph{(b) Same day: positive plays after the first $K$ recommendations}} \\"]
for k in [30, 50, 100]:
    for m in [1, 10]:
        x = fk[(fk.K == k) & (fk.minimum_early_eu_labels == m)].set_index("exposure")
        cells = [effect(x.loc[e], False) for e in ["early_mean_eu", "early_mean_completion", "early_mean_score"]]
        lines.append(f"$K={k}$, $\\geq {m}$ EU labels & " + " & ".join(cells)
                     + f" & {int(x.n_observations.iloc[0]):,} " + r"\\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_reduced_form.tex", lines)
