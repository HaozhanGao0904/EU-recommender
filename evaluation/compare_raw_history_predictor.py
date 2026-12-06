"""Validation (role 4) comparison: current EU predictor (utility-only labels, 94 + 3 structural features) vs the raw-history
variants, same rows. Metrics: R2; weighted R2 (weights_validation.npy, random-log composition); R2 within user x category cells;
R2 within request blocks (EU and prediction demeaned within each (user, time_ms) block with >= 2 rows); R2 by user-activity and
video-popularity group (training-row counts); per-user top 1/5/10% of validation rows by prediction: mean EU and completion rate
(log_watch_ratio >= 0). Differences vs current get 90% intervals from a user-cluster bootstrap (500 draws, 5th/95th pct).
Usage: python compare_raw_history_predictor.py <project root>"""
import sys, glob, json
import numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow.compute as pc
from pathlib import Path
R = Path(sys.argv[1]) / "processed_data_KuaiRand"
S, U, V, C, T, Lw, Rr = [], [], [], [], [], [], []
for f in sorted(glob.glob(str(R / "kuairand_structural_eu_utility_only_expanded_v1/eu_labels/*.parquet"))):
    t = pq.read_table(f, columns=["static_row_index", "user_id", "video_id", "session_role_code", "dense_category_index", "time_ms", "log_watch_ratio"])
    t = t.filter(pc.less_equal(t["session_role_code"], 4))
    S.append(t["static_row_index"].to_numpy()); U.append(t["user_id"].to_numpy().astype(np.int64)); V.append(t["video_id"].to_numpy())
    C.append(t["dense_category_index"].to_numpy().astype(np.int64)); T.append(t["time_ms"].to_numpy()); Lw.append(t["log_watch_ratio"].to_numpy())
    Rr.append(t["session_role_code"].to_numpy().astype(np.int8))
S, U, V, C, T, Lw, Rr = map(np.concatenate, (S, U, V, C, T, Lw, Rr)); tr, va = Rr <= 3, Rr == 4
uu, uc = np.unique(U[tr], return_counts=True); vv, vc = np.unique(V[tr], return_counts=True)
def cnt(k, c, x):
    """Look up values x in sorted keys k and return their counts from c (0 for keys not present)."""
    j = np.minimum(np.searchsorted(k, x), len(k) - 1); return np.where(k[j] == x, c[j], 0)
Uv, Vv, Cv, Tv, comp = U[va], V[va], C[va], T[va], (Lw[va] >= 0).astype(np.float64)
nu, nv = cnt(uu, uc, Uv), cnt(vv, vc, Vv); q50, q90 = np.quantile(uc, .5), np.quantile(uc, .9)
ugrp = np.where(nu <= q50, "users: lightest 50%", np.where(nu <= q90, "users: middle 40%", "users: heaviest 10%"))
vgrp = pd.cut(nv, [-1, 9, 29, 99, 999, np.inf], labels=["videos: <10 rows", "videos: 10-29", "videos: 30-99", "videos: 100-999", "videos: >=1000"]).astype(str)
w = np.load(R / "kuairand_eu_predictor_utility_only_v1/inputs/weights_validation.npy").astype(np.float64)
cell = pd.factorize(Uv * 1000 + Cv)[0]; blk = pd.factorize(pd.MultiIndex.from_arrays([Uv, Tv]))[0]; bc = np.bincount(blk); multi = bc[blk] >= 2
def dm(x, g):
    """Demean x within the groups g."""
    return x - (np.bincount(g, x) / np.bincount(g))[g]
runs = {"current": R / "kuairand_eu_predictor_utility_only_v1/results/structural"}
for d in sorted(glob.glob(str(R / "kuairand_eu_predictor_raw_history_v1/results/*"))):
    if (Path(d) / "validation_predictions.parquet").exists():
        runs[Path(d).name] = Path(d)
P = {}
for name, d in runs.items():
    p = pq.read_table(d / "validation_predictions.parquet", columns=["static_row_index", "EU", "predicted_EU"]).to_pandas()
    assert np.array_equal(p.static_row_index.to_numpy(), S[va]); P[name] = p.predicted_EU.to_numpy(np.float64); y = p.EU.to_numpy(np.float64)
def r2(yy, pp, ww=None):
    """Return the (optionally weighted) R-squared of predictions pp for targets yy."""
    ww = np.ones_like(yy) if ww is None else ww; m = np.average(yy, weights=ww); return 1 - np.average((yy - pp) ** 2, weights=ww) / np.average((yy - m) ** 2, weights=ww)
yc, yb = dm(y, cell), dm(y, blk)
tab = {}
for name, f in P.items():
    o = {"R2": r2(y, f), "weighted R2": r2(y, f, w), "within user x category R2": 1 - ((yc - dm(f, cell)) ** 2).sum() / (yc ** 2).sum(),
         "within request R2": 1 - (((yb - dm(f, blk)) ** 2)[multi]).sum() / ((yb ** 2)[multi]).sum()}
    for g in [ugrp, vgrp]:
        for k in sorted(set(g)):
            m = g == k; o[f"R2 {k} ({m.mean()*100:.1f}%)"] = r2(y[m], f[m])
    tab[name] = o
pd.set_option("display.width", 250); D = pd.DataFrame(tab)
for c in D.columns[1:]:
    D[f"{c} - current"] = D[c] - D["current"]
print(D.round(4).to_string())
# per-user top-q with user-cluster bootstrap
ucode, uinv = np.unique(Uv, return_inverse=True); G = len(ucode); nU = np.bincount(uinv); first = np.r_[0, np.cumsum(nU)[:-1]]
rng = np.random.default_rng(20261205); Wb = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(500)]).astype(np.float64)
def per_user(x):
    """Sum x within each user (users indexed by uinv)."""
    return np.bincount(uinv, x, G)
rows = []
stats = {}
for name, f in P.items():
    o = np.lexsort((-f, uinv)); rank = np.empty(len(f), np.int64); rank[o] = np.arange(len(f)) - first[uinv[o]]
    for q in [0.01, 0.05, 0.10]:
        sel = (rank < np.ceil(q * nU[uinv])).astype(np.float64)
        stats[(name, f"top {q:.0%} mean EU")] = (per_user(sel * y), per_user(sel))
        stats[(name, f"top {q:.0%} completion rate")] = (per_user(sel * comp), per_user(sel))
one = np.ones(G)
for metric in [k[1] for k in stats if k[0] == "current"]:
    a0, b0 = stats[("current", metric)]; base = (one @ a0) / (one @ b0); bb = (Wb @ a0) / (Wb @ b0); row = {"metric": metric, "current": base}
    for name in P:
        if name == "current":
            continue
        a, b = stats[(name, metric)]; v = (one @ a) / (one @ b); dd = (Wb @ a) / (Wb @ b) - bb
        row[name] = v; row[f"{name} diff [90%]"] = f"{v-base:+.4f} [{np.quantile(dd,.05):+.4f}, {np.quantile(dd,.95):+.4f}]"
    rows.append(row)
print(pd.DataFrame(rows).round(4).to_string(index=False))
print(f"validation rows {len(y):,}, users {G:,}")
