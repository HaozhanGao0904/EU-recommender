"""Generated extra sections for the full-catalog results doc (no numbers typed by hand). Writes <full eval>/with_level_ci/doc_extras.md:
(1) secondary outcomes (comment, forward, follow): Top-q rates with 90% intervals and event counts, and EU-minus-method coloured table;
(2) significant cells per ranker (sign-adjusted, 9 outcomes x 5 q), full catalog vs videos-only;
(3) six main outcomes x 5 q x 6 methods (180 cells): cells whose significance status or point-estimate direction differs between the specs;
(4) Top-0.5% like/hate event counts and mean duration of the selected exposures (full catalog);
(5) mean duration within fine bins, EU vs completion (full catalog, rows with a completion label), q = 1, 5, 10.
Usage: python full_catalog_doc_extras.py <project root>"""
import sys
import numpy as np, pandas as pd
from pathlib import Path
R = Path(sys.argv[1]); PD = R / "processed_data_KuaiRand"
FULL = PD / "kuairand_full_catalog_baselines_v1/evaluation/with_level_ci"; VO = PD / "kuairand_eval_videos_only_v1/evaluation/with_level_ci"
RK = ["EU", "completion", "D2Q", "D2Q_watch", "WTG", "DVR", "PDA"]; B = RK[1:]; Q = [0.5, 1.0, 2.0, 5.0, 10.0]
LOWER = {"is_hate", "short_view_lt2s"}
NAME = {"is_like": "like", "is_hate": "hate", "is_profile_enter": "profile enter", "y_complete": "completion", "long_view": "long view",
        "short_view_lt2s": "short view < 2 s", "is_comment": "comment", "is_forward": "forward", "is_follow": "follow"}
MAIN = ["is_like", "is_hate", "is_profile_enter", "y_complete", "long_view", "short_view_lt2s"]
SEC = ["is_comment", "is_forward", "is_follow"]
a = pd.read_csv(FULL / "baselines_topq_rates.csv"); a = a[a.population == "all users"]
eu = lambda d: d[(d.population == "all users") & (d.a == "EU") & (d.b.isin(B))].set_index(["outcome", "q", "b"]).sort_index()
F = eu(pd.read_csv(FULL / "baselines_topq_differences_90ci.csv"))
V = eu(pd.read_csv(VO / "baselines_topq_differences_90ci.csv")) if (VO / "baselines_topq_differences_90ci.csv").exists() else None  # videos-only run is optional
def status(r, o):
    """Classify one EU-minus-method difference: "not significant" if its interval includes 0, else whether EU is better
    (for outcomes where lower is better, a negative difference is better).
    """
    if not r.excludes_zero: return "not significant"
    return "EU better" if ((r.diff_pp > 0) != (o in LOWER)) else "EU worse"
fmt = lambda r, dg: f"{r.diff_pp:+.{dg}f} [{r.lo:+.{dg}f}, {r.hi:+.{dg}f}]"
out = []
# (1) secondary outcomes
out += ["#### Secondary outcomes: Top-q rate (%) [90% interval] (events)\n"]
for o in SEC:
    x = a[a.outcome == o]
    out += [f"**{NAME[o].capitalize()}** (random {x.random_pct.iloc[0]:.3f}%)\n", "| q | " + " | ".join(RK) + " |", "|---" * (len(RK) + 1) + "|"]
    for q in Q:
        xs = x[x.q == q].set_index("ranker")
        out.append(f"| {q:g}% | " + " | ".join(f"{xs.loc[n].pct:.3f} [{xs.loc[n].lo:.3f}, {xs.loc[n].hi:.3f}] ({int(xs.loc[n].events)})" for n in RK) + " |")
    out.append("")
out += ["#### Secondary outcomes: EU minus method, pp (higher is better; 🟩 = EU's point estimate higher, 🟥 = lower, ⬜ = rounds to 0; bold = 90% interval excludes 0)\n"]
for o in SEC:
    out += [f"**{NAME[o].capitalize()}**\n", "| q | " + " | ".join(f"− {b}" for b in B) + " |", "|---" * (len(B) + 1) + "|"]
    for q in Q:
        cells = []
        for b in B:
            r = F.loc[(o, q, b)]; c = fmt(r, 3)
            mark = "⬜" if round(r.diff_pp, 3) == 0 else ("🟩" if r.diff_pp > 0 else "🟥")
            cells.append(f"{mark} **{c}**" if r.excludes_zero else f"{mark} {c}")
        out.append(f"| {q:g}% | " + " | ".join(cells) + " |")
    out.append("")
# (2) significant-cell counts
out += ["#### Significant cells per ranker (90% interval excludes 0, sign-adjusted), 9 outcomes × 5 q = 45 per ranker\n",
        "| vs | Full catalog: EU better / worse | Videos-only: EU better / worse |", "|---|---|---|"]
for b in B:
    cnt = {}
    for nm, T in (("F", F), ("V", V)):
        if T is None: cnt[nm] = "n/a (videos-only run not included)"; continue
        s = [status(T.loc[(o, q, b)], o) for o in MAIN + SEC for q in Q]
        cnt[nm] = f"{s.count('EU better')} / {s.count('EU worse')}"
    out.append(f"| {b} | {cnt['F']} | {cnt['V']} |")
out.append("")
# (3) differences between specs on the six main outcomes
if V is not None:
    rows, flips, same = [], 0, 0
    for o in MAIN:
        for q in Q:
            for b in B:
                rf, rv = F.loc[(o, q, b)], V.loc[(o, q, b)]
                sf, sv = status(rf, o), status(rv, o)
                dg = 3 if o.startswith("is_") else 2
                if np.sign(round(rf.diff_pp, dg)) != np.sign(round(rv.diff_pp, dg)): flips += 1
                if sf != sv: rows.append(f"| {NAME[o]} | {q:g}% | − {b} | {fmt(rf, dg)} ({sf}) | {fmt(rv, dg)} ({sv}) |")
                else: same += 1
    out += [f"#### Full catalog vs videos-only, six main outcomes (180 cells)\n",
            f"Same significance status in {same} of 180 cells; point-estimate direction differs (after rounding) in {flips} cells. Cells whose status differs:\n",
            "| Outcome | q | EU minus | Full catalog | Videos-only |", "|---|---|---|---|---|"] + rows + [""]
# (4) event counts and mean duration
ev = a[(a.q == 0.5) & a.outcome.isin(["is_like", "is_hate"])].pivot(index="ranker", columns="outcome", values="events").loc[RK]
du = pd.read_csv(FULL / "baselines_topq_duration.csv"); du = du[(du.population == "all users") & (du.q == 0.5)].set_index("ranker").loc[RK]
out += ["Event counts at Top 0.5% (like / hate): " + ", ".join(f"{n} {int(ev.loc[n, 'is_like'])} / {int(ev.loc[n, 'is_hate'])}" for n in RK) + ".\n",
        "Mean duration of the Top-0.5% selected exposures (s): " + ", ".join(f"{n} {du.loc[n, 'mean_duration_s']:.1f}" for n in RK) + ".\n"]
# (5) mean duration within fine bins, EU vs completion
f = pd.read_parquet(FULL / "analysis_frame.parquet", columns=["duration_ms", "rank_eu_raw_history", "rank_completion_13d", "mask_y_complete"])
f = f[f.mask_y_complete == 1]; dur = f.duration_ms.to_numpy() / 1000
edges = [0, 7, 8, 9, 10, 11, 12, 14, 16, 20, 25, 30, 45, 60, 120, np.inf]; bi = np.digitize(dur, edges[1:-1])
labels = [f"[{edges[i]:g}, {edges[i+1]:g})" for i in range(len(edges) - 1)]
tab = {}
for q in [1.0, 5.0, 10.0]:
    k = int(round(q * 7571 / 100)); sE = f.rank_eu_raw_history.to_numpy() <= k; sC = f.rank_completion_13d.to_numpy() <= k
    for j, lab in enumerate(labels):
        mE, mC = sE & (bi == j), sC & (bi == j)
        tab[(lab, q)] = f"{dur[mE].mean() - dur[mC].mean():+.1f}" if (mE.sum() >= 50 and mC.sum() >= 50) else "–"
out += ["#### Mean duration within fine bins, EU minus completion (s); – = fewer than 50 selected rows on either side\n",
        "| Duration (s) | Top 1% | Top 5% | Top 10% |", "|---|---|---|---|"] + [f"| {lab} | {tab[(lab, 1.0)]} | {tab[(lab, 5.0)]} | {tab[(lab, 10.0)]} |" for lab in labels] + [""]
(FULL / "doc_extras.md").write_text("\n".join(out)); print("\n".join(out))
