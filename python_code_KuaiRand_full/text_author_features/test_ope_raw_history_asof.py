"""Local checks of the OPE as-of features (kuairand_raw_history_asof.py + the assets of build_ope_raw_history_assets.py).

(a) Same numbers as training: 40 random users' validation rows are treated as contexts whose only candidate is the logged video;
    stores are built from the pre-period log; every one of the 62 columns must equal the training inputs (raw_history_v1).
(b) Brute force: 30 random OPE contexts x 25 random pool candidates; the asset-based features must equal a direct computation
    (events with the same key and request time strictly earlier) on the raw logs.
(c) Scramble: stores rebuilt from the filtered raw rows (must equal the asset-based features), then every outcome at or after a
    cutoff is shuffled; features of contexts at or before the cutoff must not change at all.
"""
import glob, json, sys, time
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.csv as pcsv, pyarrow.parquet as pq, pyarrow.compute as pc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import kuairand_raw_history_asof as A
from build_ope_raw_history_assets import FILES, TYPES, TEXT, META, OPE, OUT, P, D, derive

t0 = time.time()
def log(m):
    """Print a message with the seconds elapsed since the script started."""
    print(f"{m} ({time.time()-t0:.0f}s)", flush=True)
tv = pq.read_table(TEXT / "video_texts.parquet", columns=["video_id", "has_text"]); text_ids, text_has = tv.column(0).to_numpy(), tv.column(1).to_numpy()
text_pca = np.load(TEXT / "pca32.npy", mmap_mode="r")
mm = {k: np.load(META / f"{k}.npy", mmap_mode="r") for k in ["author_id", "cat_level2_id", "cat_level3_id", "music_id", "video_duration_ms"]}
g = json.loads((OUT / "global_rates.json").read_text())


def stream(files, keep):
    """Concatenate derived event columns of rows where keep(e) is true."""
    parts = []
    for f in files:
        reader = pcsv.open_csv(D / f, read_options=pcsv.ReadOptions(block_size=1 << 28), convert_options=pcsv.ConvertOptions(include_columns=list(TYPES), column_types=TYPES))
        for batch in reader:
            e = derive(pa.Table.from_batches([batch]), text_ids, text_has, mm); k = keep(e)
            parts.append({c: v[k] for c, v in e.items()})
    return {c: np.concatenate([p[c] for p in parts]) for c in parts[0]}


def build(uni, ev, users):
    """Build the video, author and user stores from the given events (user stores for `users` only)."""
    vidx, aidx, midx = A.event_keys(uni, ev["video_id"], ev["author"], ev["music"])
    vs, as_ = A.video_store(vidx, ev["time_ms"], ev), A.author_store(aidx, ev["time_ms"], ev)
    m = np.isin(ev["user_id"], users)
    us = A.UserStores(ev["user_id"][m], ev["time_ms"][m], aidx[m], ev["cat2"][m], ev["cat3"][m], midx[m], ev["dbin"][m], ev["comp"][m],
                      ev["is_like"][m], ev["is_follow"][m], ev["has_text"][m], np.asarray(text_pca[ev["tix"][m]], np.float32))
    return vs, as_, us


res = {}
# ---------------- (a) training-equivalence on validation rows
val = pq.read_table(P / "kuairand_eu_predictor_raw_history_v1/inputs/validation.parquet", columns=["static_row_index", "user_id", "time_ms"] + A.NEW).to_pandas()
users_a = np.random.default_rng(1).choice(val.user_id.unique(), 40, replace=False); va = val[val.user_id.isin(users_a)].reset_index(drop=True)
lab = []
for f in sorted(glob.glob(str(P / "kuairand_structural_eu_utility_only_expanded_v1/eu_labels/*.parquet"))):
    t = pq.read_table(f, columns=["static_row_index", "video_id", "session_role_code"]); t = t.filter(pc.equal(t["session_role_code"], 4))
    lab.append(t.select(["static_row_index", "video_id"]).to_pandas())
lab = pd.concat(lab); va = va.merge(lab, on="static_row_index", how="left"); assert va.video_id.notna().all()
uni_a = A.Universe.from_meta(np.unique(va.video_id.to_numpy(np.int64)), META, text_ids, text_has, text_pca)
uv, ua = set(uni_a.video_id.tolist()), set(uni_a.authors.tolist())
ev = stream(FILES[:2], lambda e: np.isin(e["video_id"], uni_a.video_id) | np.isin(e["author"], uni_a.authors) | np.isin(e["user_id"], users_a))
vs, as_, us = build(uni_a, ev, users_a)
cand = np.searchsorted(uni_a.video_id, va.video_id.to_numpy(np.int64))[:, None]
F = A.features(uni_a, vs, as_, us, g, va.user_id.to_numpy(), va.time_ms.to_numpy(), cand)
diff = {c: float(np.abs(F[c][:, 0].astype(np.float64) - va[c].to_numpy(np.float64)).max()) for c in A.NEW}
worst = max(diff.values()); res["a_training_equivalence"] = {"rows": int(len(va)), "users": 40, "max_abs_diff": worst, "worst_feature": max(diff, key=diff.get)}
assert worst < 2e-5, f"(a) training-equivalence failed: {sorted(diff.items(), key=lambda x: -x[1])[:5]}"
log(f"(a) passed {res['a_training_equivalence']}")
del ev, vs, as_, us

# ---------------- (b) brute force on OPE contexts with the assets
uni = A.Universe.load(OUT / "universe.npz")
vs_full, as_full = A.KeyStore.from_npz(np.load(OUT / "video_store.npz")), A.KeyStore.from_npz(np.load(OUT / "author_store.npz"))
cov = np.load(OPE / "covered_users.npy").astype(np.int64)
ctx = pq.read_table(P / "kuairand_full_catalog_best_eu_20261104_v1/inputs/eligible_random_static.parquet", columns=["user_id", "time_ms", "i_cat_level1_id"]).to_pandas()
ctx = ctx[ctx.user_id.isin(cov) & (ctx.i_cat_level1_id > 0)]
rng = np.random.default_rng(2); C = ctx.iloc[rng.choice(len(ctx), 30, replace=False)].sort_values("time_ms").reset_index(drop=True)
users_b = np.unique(C.user_id.to_numpy(np.int64)); cand = np.stack([rng.choice(len(uni.video_id), 25, replace=False) for _ in range(30)])
ue = pd.concat([pq.read_table(f, filters=[("user_id", "in", users_b.tolist())]).to_pandas() for f in sorted((OUT / "user_events").glob("part-*.parquet"))])
us_full = A.UserStores(ue.user_id, ue.time_ms, ue.aidx, ue.cat2, ue.cat3, ue.midx, ue.dbin, ue.comp, ue.is_like, ue.is_follow, ue.has_text,
                       np.asarray(text_pca[ue.tix.to_numpy()], np.float32))
Fa = A.features(uni, vs_full, as_full, us_full, g, C.user_id.to_numpy(), C.time_ms.to_numpy(), cand)
cv = uni.video_id[np.unique(cand)]; ca = uni.author[np.unique(cand)]; ca = ca[ca > 0]
ev = stream(FILES, lambda e: np.isin(e["video_id"], cv) | np.isin(e["author"], ca) | np.isin(e["user_id"], users_b))
log(f"(b) filtered raw rows {len(ev['user_id']):,}")
worst = 0.0
for b in range(30):
    u, tau = int(C.user_id[b]), int(C.time_ms[b]); past = ev["time_ms"] < tau; mu = past & (ev["user_id"] == u)
    mc = mu & (ev["comp"] == 1) & (ev["has_text"] == 1); kc = mc.sum(); tsum = np.asarray(text_pca[ev["tix"][mc]], np.float64).sum(0)
    for c_i, j in enumerate(cand[b]):
        r = {}; v = uni.video_id[j]; mv = past & (ev["video_id"] == v); n = mv.sum()
        for o in A.OUTCOMES:
            r[f"vid_{o}_rate"] = (ev[o][mv].sum() + A.KV * g[o]) / (n + A.KV)
        r["vid_n_log1p"] = np.log1p(n)
        a = uni.author[j]; ma = past & (ev["author"] == a); n = ma.sum(); okA = a > 0
        r["auth_comp_rate"] = (ev["comp"][ma].sum() + A.KV * g["comp"]) / (n + A.KV) if okA else g["comp"]
        r["auth_is_like_rate"] = (ev["is_like"][ma].sum() + A.KV * g["is_like"]) / (n + A.KV) if okA else g["is_like"]
        r["auth_is_follow_rate"] = (ev["is_follow"][ma].sum() + A.KV * g["is_follow"]) / (n + A.KV) if okA else g["is_follow"]
        r["auth_n_log1p"] = np.log1p(n) if okA else 0
        mua = mu & (ev["author"] == a); n = mua.sum()
        r["ua_n_log1p"] = np.log1p(n) if okA else 0
        r["ua_comp_rate"] = (ev["comp"][mua].sum() + A.KU * g["comp"]) / (n + A.KU) if okA else g["comp"]
        r["ua_like_log1p"] = np.log1p(ev["is_like"][mua].sum()) if okA else 0
        r["ua_follow_any"] = float(ev["is_follow"][mua].sum() > 0) if okA else 0
        c2 = uni.cat2[j]; m2 = mu & (ev["cat2"] == c2); n = m2.sum()
        r["uc2_n_log1p"] = np.log1p(n) if c2 >= 0 else 0
        r["uc2_comp_rate"] = (ev["comp"][m2].sum() + A.KU * g["comp"]) / (n + A.KU) if c2 >= 0 else g["comp"]
        r["uc2_like_rate"] = (ev["is_like"][m2].sum() + A.KU * g["is_like"]) / (n + A.KU) if c2 >= 0 else g["is_like"]
        for name, col, val_, ok in [("uc3", "cat3", uni.cat3[j], uni.cat3[j] >= 0), ("umus", "music", uni.music[j], uni.music[j] > 0), ("udur", "dbin", uni.dbin[j], True)]:
            mk = mu & (ev[col] == val_); n = mk.sum()
            r[f"{name}_n_log1p"] = np.log1p(n) if ok else 0
            r[f"{name}_comp_rate"] = (ev["comp"][mk].sum() + A.KU * g["comp"]) / (n + A.KU) if ok else g["comp"]
        r["taste_n_log1p"] = np.log1p(kc)
        e = uni.pca[j].astype(np.float64)
        r["taste_cos"] = float(tsum @ e / (np.linalg.norm(tsum) * np.linalg.norm(e))) if (kc > 0 and uni.has_text[j] == 1) else 0.0
        for k, val_ in r.items():
            d = abs(float(Fa[k][b, c_i]) - float(val_)); worst = max(worst, d)
            assert d < 2e-5, f"(b) brute-force mismatch {k} context {b} candidate {j}: {Fa[k][b, c_i]} vs {val_}"
res["b_brute_force"] = {"contexts": 30, "candidates_per_context": 25, "max_abs_diff": worst}; log(f"(b) passed {res['b_brute_force']}")

# ---------------- (c) rebuilt stores equal the assets; scrambling the future changes nothing earlier
vs1, as1, us1 = build(uni, ev, users_b)
F1 = A.features(uni, vs1, as1, us1, g, C.user_id.to_numpy(), C.time_ms.to_numpy(), cand)
same = max(float(np.abs(F1[k] - Fa[k]).max()) for k in A.NEW); assert same < 1e-6, f"(c) rebuilt stores differ from the assets by {same}"
cut = int(np.median(C.time_ms)); late = ev["time_ms"] >= cut; ev2 = dict(ev); rs = np.random.default_rng(3)
for o in A.OUTCOMES + ["has_text"]:
    x = ev[o].copy(); x[late] = rs.permutation(x[late]); ev2[o] = x
vs2, as2, us2 = build(uni, ev2, users_b)
F2 = A.features(uni, vs2, as2, us2, g, C.user_id.to_numpy(), C.time_ms.to_numpy(), cand)
before = C.time_ms.to_numpy() <= cut
mb = max(float(np.abs(F1[k][before] - F2[k][before]).max()) for k in A.NEW)
ma_ = sum(float(np.abs(F1[k][~before] - F2[k][~before]).max()) > 0 for k in A.NEW)
assert mb == 0.0, f"(c) a feature at or before the cutoff changed by {mb}"
res["c_scramble"] = {"rebuilt_vs_assets_max_diff": same, "contexts_at_or_before_cutoff": int(before.sum()), "max_change_before": mb, "features_changed_after": int(ma_)}
log(f"(c) passed {res['c_scramble']}")
(OUT.parent / "asof_checks.json").write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))
