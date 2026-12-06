"""Markdown tables (no hand-typed numbers) for the reduced-form retention / same-day usage results, old vs new EU labels.
Reads the joint standardized TWFE CSVs of the four runs; writes processed_data_KuaiRand/retention_reduced_form_tables_20261205.md.
With a second argument (the folder written by paper/reduced_form_from_panels.py, holding new/ and old/), it reads the
re-estimated coefficients and the recomputed panel summaries from there instead, and writes <folder>/retention_reduced_form_tables.md.
Usage: python make_retention_tables.py <project root> [results/reduced_form]"""
import sys, json, numpy as np, pandas as pd
from pathlib import Path
P = Path(sys.argv[1]) / "processed_data_KuaiRand"
S_NEW, S_OLD = P / "kuairand_full_session_new_eu_completion_score_return_v1", P / "kuairand_full_session_eu_completion_score_return_v2"
F_NEW, F_OLD = P / "kuairand_first_k_daily_new_eu_completion_score_positive_watch_v1", P / "kuairand_first_k_daily_eu_completion_score_positive_watch_v2"
EST = Path(sys.argv[2]) if len(sys.argv) > 2 else None
if EST is not None:  # re-estimated coefficients and recomputed summaries
    S_NEW, S_OLD, F_NEW, F_OLD = EST / "new", EST / "old", EST / "new", EST / "old"
    summaries = json.load(open(EST / "new" / "panel_summaries.json"))
sn = pd.read_csv(S_NEW / "full_session_eu_completion_score_return_joint_standardized_twfe.csv")
so = pd.read_csv(S_OLD / "full_session_eu_completion_score_return_joint_standardized_twfe.csv")
base = summaries["session"]["outcome_baselines"] if EST is not None else json.load(open(S_NEW / "run_summary.json"))["outcome_baselines"]
def cell(r):
    """Format one coefficient with its 95% CI: percentage points for return probabilities, percent change for log
    outcomes; bold when p < 0.05.
    """
    if r.outcome.startswith("return_within"): v, lo, hi, u = 100 * r.coefficient_per_within_fe_sd, 100 * r.ci95_low, 100 * r.ci95_high, " pp"
    else:
        v, lo, hi = (100 * np.expm1(x) for x in (r.coefficient_per_within_fe_sd, r.ci95_low, r.ci95_high)); u = "%"
    t = f"{v:+.2f}{u} [{lo:+.2f}, {hi:+.2f}]"
    return f"**{t}**" if r.p_value < 0.05 else t
names = {"return_within_1h": ("Return within 1 hour", f"{100*base['return_within_1h']:.1f}%"),
         "return_within_6h": ("Return within 6 hours", f"{100*base['return_within_6h']:.1f}%"),
         "return_within_24h": ("Return within 24 hours", f"{100*base['return_within_24h']:.2f}%"),
         "log1p_next_session_gap_minutes": ("Gap to next session", f"median {base['median_next_session_gap_minutes']:.0f} min, mean {base['next_session_gap_minutes']:.0f} min")}
out = ["| Outcome | Base rate | Session mean EU, new label | Session mean EU, old label | Session mean predicted completion (new-label model) | Session mean recommender score (new-label model) | Sessions |", "|---|---|---|---|---|---|---|"]
for o in ["return_within_1h", "return_within_6h", "return_within_24h", "log1p_next_session_gap_minutes"]:
    g = lambda t, e: t[(t.outcome == o) & (t.exposure == e)].iloc[0]
    r_eu, r_old, r_c, r_s = g(sn, "full_session_mean_eu"), g(so, "full_session_mean_eu"), g(sn, "full_session_mean_completion"), g(sn, "full_session_mean_score")
    out.append(f"| {names[o][0]} | {names[o][1]} | {cell(r_eu)} | {cell(r_old)} | {cell(r_c)} | {cell(r_s)} | {int(r_eu.n_observations):,} |")
sd_new = sn[sn.exposure == "full_session_mean_eu"].within_fe_exposure_sd.iloc[0]; sd_old = so[so.exposure == "full_session_mean_eu"].within_fe_exposure_sd.iloc[0]
out += ["", f"Within-fixed-effect standard deviation of session mean EU: new label {sd_new:.3f}, old label {sd_old:.3f}.", ""]
fn = pd.read_csv(F_NEW / "first_k_daily_eu_completion_score_positive_watch_joint_standardized_twfe.csv")
fo = pd.read_csv(F_OLD / "first_k_daily_eu_completion_score_positive_watch_joint_standardized_twfe.csv")
summ = {d["K"]: d for d in (summaries["first_k"] if EST is not None else json.load(open(F_NEW / "run_summary.json"))["panel_summaries"])}
def pc(r):
    """Format a log-outcome coefficient and its 95% CI as percent changes; bold when p < 0.05."""
    v, lo, hi = (100 * np.expm1(x) for x in (r.coefficient_per_within_fe_sd, r.ci95_low, r.ci95_high))
    t = f"{v:+.2f}% [{lo:+.2f}, {hi:+.2f}]"; return f"**{t}**" if r.p_value < 0.05 else t
out += ["| K | Minimum EU-labeled early recommendations | Early mean EU, new label | Early mean EU, old label | Early mean predicted completion (new-label model) | Early mean recommender score (new-label model) | User-days | Users | Mean remaining positive-play recommendations |", "|---|---|---|---|---|---|---|---|---|"]
for k in [30, 50, 100]:
    for m in [1, 10]:
        g = lambda t, e: t[(t.K == k) & (t.minimum_early_eu_labels == m) & (t.exposure == e)].iloc[0]
        r = g(fn, "early_mean_eu")
        out.append(f"| {k} | {m} | {pc(r)} | {pc(g(fo, 'early_mean_eu'))} | {pc(g(fn, 'early_mean_completion'))} | {pc(g(fn, 'early_mean_score'))} | {int(r.n_observations):,} | {int(r.n_users):,} | {summ[k]['mean_remaining_positive_watch_recommendations']:.0f} |")
(EST / "retention_reduced_form_tables.md" if EST is not None else P / "retention_reduced_form_tables_20261205.md").write_text("\n".join(out) + "\n"); print("\n".join(out))
