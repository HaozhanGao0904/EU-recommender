"""Checks on the collected utility-only labels: alignment, finiteness, new vs old (state-model) EU, action lifts, empty cells."""
import json
import numpy as np, pandas as pd, pyarrow.parquet as pq
from pathlib import Path
R = Path(__import__("os").environ.get("CFP_ROOT", str(Path(__file__).resolve().parents[1])))
NEW = R / "processed_data_KuaiRand/kuairand_structural_eu_utility_only_expanded_v1"
OLD = R / "processed_data_KuaiRand/kuairand_structural_eu_actions_expanded_v1"
ACT = R / "overnight_runner/root/processed_data_KuaiRand/kuairand_structural_eu_actions_labels_expanded_v1/parts"
A = ["is_like", "is_follow", "is_comment", "is_forward", "is_profile_enter", "is_hate"]
names = sorted(p.name for p in (NEW / "eu_labels").glob("part-*.parquet"))
assert names == sorted(p.name for p in (OLD / "eu_labels").glob("part-*.parquet")) and len(names) == 32
groups = ["all", "no_action", "like", "hate", "two_plus_positive"]
acc = {g: np.zeros(8) for g in groups}  # n, sum new D, sum old D, sum new, sum old, sumsq new, sumsq old, cross
sample = []
rng = np.random.default_rng(0)
for name in names:
    n = pq.read_table(NEW / "eu_labels" / name, columns=["static_row_index", "EU", "EU_watch_only"]).to_pandas()
    o = pq.read_table(OLD / "eu_labels" / name, columns=["static_row_index", "EU", "EU_watch_only"]).to_pandas()
    a = pq.read_table(ACT / name).to_pandas()
    assert np.array_equal(n["static_row_index"].to_numpy(), o["static_row_index"].to_numpy()) and len(a) == len(n), name
    assert np.isfinite(n[["EU", "EU_watch_only"]].to_numpy()).all(), name
    pos = sum(((a[f"a_{s}"] == 1) & (a[f"m_{s}"] == 1)).astype(int) for s in A[:5])
    hate = (a["a_is_hate"] == 1) & (a["m_is_hate"] == 1)
    like = (a["a_is_like"] == 1) & (a["m_is_like"] == 1)
    masks = {"all": np.ones(len(n), bool), "no_action": ((pos == 0) & ~hate).to_numpy(), "like": like.to_numpy(),
             "hate": hate.to_numpy(), "two_plus_positive": (pos >= 2).to_numpy()}
    en, eo = n["EU"].to_numpy(np.float64), o["EU"].to_numpy(np.float64)
    dn, do = en - n["EU_watch_only"].to_numpy(np.float64), eo - o["EU_watch_only"].to_numpy(np.float64)
    for g, m in masks.items():
        acc[g] += [m.sum(), dn[m].sum(), do[m].sum(), en[m].sum(), eo[m].sum(), (en[m] ** 2).sum(), (eo[m] ** 2).sum(), (en[m] * eo[m]).sum()]
    sample.append(en[rng.random(len(en)) < 0.01])
out = {}
for g, (k, sdn, sdo, sn, so, qn, qo, x) in acc.items():
    mn, mo = sn / k, so / k
    vn, vo = qn / k - mn ** 2, qo / k - mo ** 2
    out[g] = {"rows": int(k), "share": k / acc["all"][0], "mean_EU_new": mn, "mean_EU_old": mo, "sd_EU_new": vn ** .5, "sd_EU_old": vo ** .5,
              "corr_new_old": (x / k - mn * mo) / (vn * vo) ** .5, "mean_lift_new (EU - EU_watch_only)": sdn / k, "mean_lift_old": sdo / k}
s = np.concatenate(sample)
out["EU_new_quantiles_1pct_sample"] = dict(zip(["p0.1", "p1", "p10", "p50", "p90", "p99", "p99.9"], np.quantile(s, [.001, .01, .1, .5, .9, .99, .999]).round(3).tolist()))
p = pd.read_parquet(NEW / "user_category_utility_parameters.parquet")
empty = p["structural_positive_rows"] == 0
out["empty_cells"] = {"count": int(empty.sum()), "max_abs_mu_minus_anchor": float((p.loc[empty, "mu_hat"] - p.loc[empty, "mu_score_anchor"]).abs().max()),
                      "max_abs_mu_active": float(p.loc[~empty, "mu_hat"].abs().max()), "finite": bool(np.isfinite(p[["mu_hat", "sigma_hat"]].to_numpy()).all())}
e0 = pq.read_table(NEW / "eu_labels" / names[0], columns=["user_id", "dense_category_index", "mu_hat"]).to_pandas()
j = e0.merge(p[["user_id", "dense_category_index", "mu_hat"]], on=["user_id", "dense_category_index"], suffixes=("_row", "_table"))
out["table_vs_label_mu_max_abs_diff_part0"] = float((j["mu_hat_row"] - j["mu_hat_table"]).abs().max())
(NEW / "verification.json").write_text(json.dumps(out, indent=2, default=float))
print(json.dumps(out, indent=2, default=float))
