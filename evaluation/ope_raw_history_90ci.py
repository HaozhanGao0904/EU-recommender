"""Top-q SNIPS OPE of the raw-history EU ranker (V0) on covered users' random exposures, against (i) the 13d completion ranker and
(ii) the previous utility-only EU ranker, on the same rows. q = 0.5, 1, 2, 5, 10%; outcomes: like, hate, forward, profile enter,
comment, follow, long view, completion, short view (< 2 s). Paired user-cluster bootstrap (500 multinomial draws, rng seed
20261106 + 1, the same as before), 90% intervals (5th/95th percentiles), two-sided bootstrap p.
Populations (pre-specified on 2026-12-05 before this run): all covered users (primary); users with < 20 and >= 20 likes in the raw
standard log 4/08-4/21 (secondary; pre-period information only).
Usage: python ope_raw_history_90ci.py <project root>"""
import sys
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.csv as pcsv, pyarrow.parquet as pq
from pathlib import Path
R = Path(sys.argv[1]); P = R / "processed_data_KuaiRand"
RUN, PREV, OLD = P / "kuairand_full_catalog_raw_history_eu_v1", P / "kuairand_full_catalog_utility_only_eu_v1", P / "kuairand_full_catalog_best_eu_20261104_v1"
KEYS = ["source_file", "source_row_index"]
O = ["is_like", "is_hate", "is_forward", "is_profile_enter", "is_comment", "is_follow", "long_view", "y_complete", "short_view_lt2s"]
MASK = {"long_view": "mask_y_long_view", "y_complete": "mask_y_complete", "short_view_lt2s": "mask_short"}
new = pd.concat([pq.read_table(f, columns=KEYS + ["user_id", "rank_eu_raw_history"]).to_pandas() for f in sorted((RUN / "results/rank_parts").glob("part-*.parquet"))])
prev = pd.concat([pq.read_table(f, columns=KEYS + ["rank_eu_expanded"]).to_pandas() for f in sorted((PREV / "results/rank_parts").glob("part-*.parquet"))])
old = pq.read_table(OLD / "logged_video_ranks.parquet", columns=KEYS + ["rank_completion"]).to_pandas()
st = pq.read_table(P / "kuairand_post_random_static_features.parquet", columns=KEYS + ["play_time_ms"] + [o for o in O if o != "short_view_lt2s"]
                   + [MASK.get(o, f"mask_{o}") for o in O if o != "short_view_lt2s"]).to_pandas()
st["short_view_lt2s"] = (st.play_time_ms < 2000).astype(float); st["mask_short"] = 1
df = new.merge(prev, on=KEYS, validate="1:1").merge(old, on=KEYS, validate="1:1").merge(st, on=KEYS, validate="1:1")
assert len(df) == len(new) == len(prev), (len(df), len(new), len(prev))
likes = {}
for f in ["log_standard_4_08_to_4_21_27k_part1.csv", "log_standard_4_08_to_4_21_27k_part2.csv"]:
    tb = pcsv.read_csv(R / "KuaiRand-27K/data" / f, convert_options=pcsv.ConvertOptions(include_columns=["user_id", "is_like"], column_types={"user_id": pa.int64(), "is_like": pa.int8()}))
    s = pd.Series(tb.column(1).to_numpy()).groupby(tb.column(0).to_numpy()).sum(); likes = s.add(pd.Series(likes, dtype=float), fill_value=0).to_dict() if likes else s.to_dict()
df["pre_likes"] = df.user_id.map(likes).fillna(0)
rankers = {"raw_history_EU": "rank_eu_raw_history", "previous_EU": "rank_eu_expanded", "completion": "rank_completion"}
rows = []
for pop, popmask in [("all users", np.ones(len(df), bool)), ("pre-period likes < 20", df.pre_likes.to_numpy() < 20), ("pre-period likes >= 20", df.pre_likes.to_numpy() >= 20)]:
    d0 = df[popmask]; _, ua = np.unique(d0.user_id.to_numpy(), return_inverse=True); g = ua.max() + 1
    W = np.random.default_rng(20261106 + 1).multinomial(g, np.full(g, 1.0 / g), size=500).astype(float)
    for q in [0.5, 1, 2, 5, 10]:
        k = int(round(q * 7571 / 100))
        for o in O:
            mk = d0[MASK.get(o, f"mask_{o}")].to_numpy() == 1; y = d0[o].to_numpy().astype(float)[mk]; u = ua[mk]
            pt, bs, ev = {}, {}, {}
            for n, c in rankers.items():
                s = (d0[c].to_numpy()[mk] <= k).astype(float); us = np.bincount(u, weights=s, minlength=g); uy = np.bincount(u, weights=s * y, minlength=g)
                pt[n], ev[n] = uy.sum() / us.sum(), int(uy.sum()); den = W @ us; bs[n] = np.divide(W @ uy, den, out=np.full(500, np.nan), where=den > 0)
            row = {"population": pop, "q": q, "outcome": o, "random_pct": 100 * y.mean(), "rows_selected": int((d0[rankers['raw_history_EU']].to_numpy()[mk] <= k).sum())}
            for n in rankers:
                row[f"{n}_pct"] = 100 * pt[n]; row[f"{n}_events"] = ev[n]
            for base in ["completion", "previous_EU"]:
                d = bs["raw_history_EU"] - bs[base]; d = d[np.isfinite(d)]; lo, hi = np.quantile(d, [.05, .95])
                row[f"diff_vs_{base}_pp"] = 100 * (pt["raw_history_EU"] - pt[base]); row[f"lo_vs_{base}"] = 100 * lo; row[f"hi_vs_{base}"] = 100 * hi
                row[f"p_vs_{base}"] = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
            rows.append(row)
res = pd.DataFrame(rows); (RUN / "evaluation").mkdir(exist_ok=True); res.to_csv(RUN / "evaluation/raw_history_vs_completion_and_previous_90ci.csv", index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
show = ["population", "q", "outcome", "raw_history_EU_pct", "completion_pct", "previous_EU_pct", "diff_vs_completion_pp", "lo_vs_completion", "hi_vs_completion",
        "diff_vs_previous_EU_pp", "lo_vs_previous_EU", "hi_vs_previous_EU", "raw_history_EU_events", "completion_events"]
print(res[res.population == "all users"][show].round(4).to_string(index=False))
print(res[res.population != "all users"][show].round(4).to_string(index=False))
print(f"rows {len(df):,}; users {df.user_id.nunique():,}; share of rows with pre-period likes >= 20: {(df.pre_likes >= 20).mean():.3f}")
