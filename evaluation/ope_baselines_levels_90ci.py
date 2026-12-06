"""LEVEL-CI COPY of ope_baselines_90ci.py (full 7,571-item catalog, ads and picture posts included): identical estimates, plus a 90%
user-cluster bootstrap percentile interval for each ranker's Top-q rate (same 500 draws), and the analysis frame for follow-ups.
Outputs go to kuairand_full_catalog_baselines_v1/evaluation/with_level_ci/.

Top-q SNIPS OPE of the literature baselines (D2Q, D2Q mapped to watch time, WTG, DVR, PDA) next to the raw-history EU ranker
(V0) and the 13d completion ranker, on the same covered users' random exposures as ope_raw_history_90ci.py (copied from it;
same outcomes, q grid, populations, bootstrap: 500 multinomial user-cluster draws, seed 20261106 + 1, 90% percentile intervals,
two-sided bootstrap p). Baseline ranks come from processed_data_KuaiRand/kuairand_full_catalog_baselines_v1 (13d pipeline +
baseline scorer); rows are joined on (source_file, source_row_index).
Checks first: every covered row is present once in every rank file; the baseline run's rank_completion and rank_eu equal the
frozen 13d run's, row for row.
Reported: each ranker's Top-q rate and events; EU minus each other ranker; each baseline minus completion; mean duration (s) of
the videos each ranker puts in its Top-q set (logged exposures only), as a duration-bias diagnostic.
Usage: python ope_baselines_levels_90ci.py <project root> [--from-frame]"""
import sys
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.csv as pcsv, pyarrow.parquet as pq
from pathlib import Path
R = Path(sys.argv[1]); P = R / "processed_data_KuaiRand"
RUN, BASE, OLD = P / "kuairand_full_catalog_raw_history_eu_v1", P / "kuairand_full_catalog_baselines_v1", P / "kuairand_full_catalog_best_eu_20261104_v1"
OUT = BASE / "evaluation" / "with_level_ci"; OUT.mkdir(parents=True, exist_ok=True)
KEYS = ["source_file", "source_row_index"]
O = ["is_like", "is_hate", "is_forward", "is_profile_enter", "is_comment", "is_follow", "long_view", "y_complete", "short_view_lt2s"]
MASK = {"long_view": "mask_y_long_view", "y_complete": "mask_y_complete", "short_view_lt2s": "mask_short"}
BL = ["rank_d2q", "rank_d2q_watch", "rank_wtg", "rank_dvr", "rank_pda"]
FROM_FRAME = "--from-frame" in sys.argv  # repo quickstart: start from the saved analysis frame instead of the rank files + raw log
if FROM_FRAME:
    df = pd.read_parquet(OUT / "analysis_frame.parquet"); assert len(df) == 1053068, len(df)
else:
    new = pd.concat([pq.read_table(f, columns=KEYS + ["user_id", "video_id", "rank_eu_raw_history"]).to_pandas() for f in sorted((RUN / "results/rank_parts").glob("part-*.parquet"))])
    base = pq.read_table(BASE / "logged_video_ranks.parquet", columns=KEYS + ["rank_eu", "rank_completion"] + BL).to_pandas()
    old = pq.read_table(OLD / "logged_video_ranks.parquet", columns=KEYS + ["rank_eu", "rank_completion"]).to_pandas().rename(columns={"rank_eu": "rank_eu_13d", "rank_completion": "rank_completion_13d"})
    st = pq.read_table(P / "kuairand_post_random_static_features.parquet", columns=KEYS + ["play_time_ms", "duration_ms"] + [o for o in O if o != "short_view_lt2s"]
                       + [MASK.get(o, f"mask_{o}") for o in O if o != "short_view_lt2s"]).to_pandas()
    st["short_view_lt2s"] = (st.play_time_ms < 2000).astype(float); st["mask_short"] = 1
    assert len(base) == len(old) == 1184031, (len(base), len(old))
    df = new.merge(base, on=KEYS, validate="1:1").merge(old, on=KEYS, validate="1:1").merge(st, on=KEYS, validate="1:1")
    assert len(df) == len(new) == 1053068, (len(df), len(new))
    align = {c: float((df[c] == df[c + "_13d"]).mean()) for c in ["rank_completion", "rank_eu"]}
    align_all = {c: float((base.merge(old, on=KEYS)[c] == base.merge(old, on=KEYS)[c + "_13d"]).mean()) for c in ["rank_completion", "rank_eu"]}
    print("share of rows whose rank equals the frozen 13d run: covered rows", align, "| all 1,184,031 rows", align_all, flush=True)
    assert min(align.values()) >= 0.999, "baseline run does not reproduce the 13d ranks; do not compare"
    likes = {}
    for f in ["log_standard_4_08_to_4_21_27k_part1.csv", "log_standard_4_08_to_4_21_27k_part2.csv"]:
        tb = pcsv.read_csv(R / "KuaiRand-27K/data" / f, convert_options=pcsv.ConvertOptions(include_columns=["user_id", "is_like"], column_types={"user_id": pa.int64(), "is_like": pa.int8()}))
        s = pd.Series(tb.column(1).to_numpy()).groupby(tb.column(0).to_numpy()).sum(); likes = s.add(pd.Series(likes, dtype=float), fill_value=0).to_dict() if likes else s.to_dict()
    df["pre_likes"] = df.user_id.map(likes).fillna(0)
    _keep = ["source_file", "source_row_index", "user_id", "video_id", "duration_ms", "play_time_ms", "pre_likes", "rank_eu_raw_history", "rank_completion_13d",
             *BL, *O, *[MASK.get(o, f"mask_{o}") for o in O]]
    df[_keep].to_parquet(OUT / "analysis_frame.parquet", index=False)
rankers = {"EU": "rank_eu_raw_history", "completion": "rank_completion_13d", "D2Q": "rank_d2q", "D2Q_watch": "rank_d2q_watch",
           "WTG": "rank_wtg", "DVR": "rank_dvr", "PDA": "rank_pda"}
pairs = [("EU", b) for b in rankers if b != "EU"] + [(b, "completion") for b in ["D2Q", "D2Q_watch", "WTG", "DVR", "PDA"]]
rates, diffs, durs = [], [], []
for pop, popmask in [("all users", np.ones(len(df), bool)), ("pre-period likes < 20", df.pre_likes.to_numpy() < 20), ("pre-period likes >= 20", df.pre_likes.to_numpy() >= 20)]:
    d0 = df[popmask]; _, ua = np.unique(d0.user_id.to_numpy(), return_inverse=True); g = ua.max() + 1
    W = np.random.default_rng(20261106 + 1).multinomial(g, np.full(g, 1.0 / g), size=500).astype(float)
    for q in [0.5, 1, 2, 5, 10]:
        k = int(round(q * 7571 / 100))
        for n, c in rankers.items():
            sel = d0[c].to_numpy() <= k
            durs.append({"population": pop, "q": q, "ranker": n, "rows_selected": int(sel.sum()), "mean_duration_s": d0.duration_ms.to_numpy()[sel].mean() / 1000,
                         "median_duration_s": np.median(d0.duration_ms.to_numpy()[sel]) / 1000, "random_mean_duration_s": d0.duration_ms.mean() / 1000})
        for o in O:
            mk = d0[MASK.get(o, f"mask_{o}")].to_numpy() == 1; y = d0[o].to_numpy().astype(float)[mk]; u = ua[mk]
            pt, bs = {}, {}
            for n, c in rankers.items():
                s = (d0[c].to_numpy()[mk] <= k).astype(float); us = np.bincount(u, weights=s, minlength=g); uy = np.bincount(u, weights=s * y, minlength=g)
                pt[n] = uy.sum() / us.sum(); den = W @ us; bs[n] = np.divide(W @ uy, den, out=np.full(500, np.nan), where=den > 0)
                rates.append({"population": pop, "q": q, "outcome": o, "ranker": n, "pct": 100 * pt[n], "lo": 100 * np.nanquantile(bs[n], .05), "hi": 100 * np.nanquantile(bs[n], .95), "events": int(uy.sum()), "rows_selected": int(us.sum()), "random_pct": 100 * y.mean()})
            for a, b in pairs:
                d = bs[a] - bs[b]; d = d[np.isfinite(d)]; lo, hi = np.quantile(d, [.05, .95])
                diffs.append({"population": pop, "q": q, "outcome": o, "a": a, "b": b, "diff_pp": 100 * (pt[a] - pt[b]), "lo": 100 * lo, "hi": 100 * hi,
                              "p": min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())), "excludes_zero": bool(lo > 0 or hi < 0)})
rates, diffs, durs = pd.DataFrame(rates), pd.DataFrame(diffs), pd.DataFrame(durs)
rates.to_csv(OUT / "baselines_topq_rates.csv", index=False); diffs.to_csv(OUT / "baselines_topq_differences_90ci.csv", index=False); durs.to_csv(OUT / "baselines_topq_duration.csv", index=False)
pd.set_option("display.width", 320); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 2000)
wide = rates[rates.population == "all users"].pivot_table(index=["outcome", "q"], columns="ranker", values="pct")[list(rankers)]
print("\nTop-q rate (%), all covered users\n", wide.round(3).to_string(), flush=True)
dd = diffs[(diffs.population == "all users")].copy(); dd["cell"] = dd.apply(lambda r: f"{r.diff_pp:+.3f} [{r.lo:+.3f},{r.hi:+.3f}]{'*' if r.excludes_zero else ''}", axis=1)
print("\nEU minus ranker (pp, 90% CI, * = excludes 0), all covered users\n", dd[dd.a == "EU"].pivot_table(index=["outcome", "q"], columns="b", values="cell", aggfunc="first").to_string())
print("\nbaseline minus completion (pp, 90% CI), all covered users\n", dd[dd.b == "completion"].pivot_table(index=["outcome", "q"], columns="a", values="cell", aggfunc="first").to_string())
print("\nmean duration (s) of Top-q selected exposures, all covered users\n", durs[durs.population == "all users"].pivot_table(index="q", columns="ranker", values="mean_duration_s")[list(rankers)].round(1).to_string())
for pop in ["pre-period likes < 20", "pre-period likes >= 20"]:
    sub = diffs[(diffs.population == pop) & (diffs.a == "EU") & diffs.outcome.isin(["is_like", "is_hate", "short_view_lt2s", "long_view"])].copy()
    sub["cell"] = sub.apply(lambda r: f"{r.diff_pp:+.3f} [{r.lo:+.3f},{r.hi:+.3f}]{'*' if r.excludes_zero else ''}", axis=1)
    print(f"\nEU minus ranker, {pop}\n", sub.pivot_table(index=["outcome", "q"], columns="b", values="cell", aggfunc="first").to_string())
print(f"\nrows {len(df):,}; users {df.user_id.nunique():,}")
