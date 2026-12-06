"""Inputs for the raw-history EU predictor (new folder; the utility-only inputs are not modified).

Rows and order = the utility-only predictor inputs (train = roles 0-3, validation = role 4); their columns are kept unchanged and
these 62 columns are appended:
  text_pc_00..31, has_text   candidate video's text vector (bge-small-zh, v1 PCA 32; zeros without text), text table v2
  taste_cos, taste_n_log1p   cosine(mean text vector of the user's earlier completed plays, candidate vector), log1p(count)
  vid_* (10)                 all users' earlier plays of the video: complete, short, long-view, like, follow, comment, forward,
                             hate, profile-enter rates (20 virtual plays at the global rate), log1p plays
  auth_* (4)                 all users' earlier plays of the author's videos: complete, like, follow rates (20 virtual), log1p plays
  ua_* (4)                   the user's earlier plays of the author: log1p plays, complete rate (5 virtual), log1p likes, any follow
  uc2_* (3)                  the user's earlier plays in the level-2 category: log1p plays, complete rate, like rate (5 virtual)
  uc3_*, umus_*, udur_* (6)  same user, same level-3 category / music / duration bucket: log1p plays, complete rate (5 virtual)
Rule for every feature: only raw-log rows whose request time (time_ms) is strictly earlier than the row's request time.
History = every row of the raw standard log 4/08-4/21 (all users); later logs are later than every training/validation row.
Outcomes from the raw log only (no EU): complete = play_time_ms >= duration_ms, short = play_time_ms < 2000, long_view, is_*.
A missing key (no level-2/3 category, music_id <= 0, author_id <= 0) counts as no history (count 0, rate = global rate).
Global rates = means over raw rows earlier than the first validation row (constants).
Duration buckets (s): 0-7, 7-15, 15-30, 30-60, 60-120, >120, from the video metadata duration.

--smoke N: N random label users with validation rows; timeline = their raw rows only; writes small train/validation files to
the smoke folder and runs (a) a brute-force check of every feature on random query rows and (b) a scramble test: outcomes of
all rows at or after a cutoff are shuffled, and every feature of every query row at or before the cutoff must be unchanged.
The full run repeats the brute-force check on 40 rows.
"""
import argparse, glob, json, time
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.csv as pcsv, pyarrow.parquet as pq
from pathlib import Path

ROOT = Path(__import__("os").environ.get("CFP_ROOT", str(Path(__file__).resolve().parents[2]))); P = ROOT / "processed_data_KuaiRand"
RAW = ["log_standard_4_08_to_4_21_27k_part1.csv", "log_standard_4_08_to_4_21_27k_part2.csv"]
LABELS = P / "kuairand_structural_eu_utility_only_expanded_v1/eu_labels"
BASE = P / "kuairand_eu_predictor_utility_only_v1/inputs"
TEXT = P / "kuairand_video_text_v2"
META = P / "kuairand_video_metadata_memmap_v2"
OUT_FULL = P / "kuairand_eu_predictor_raw_history_v1/inputs"
OUT_SMOKE = P / "kuairand_eu_predictor_raw_history_v1/smoke"
KV, KU = 20.0, 5.0
DUR_EDGES = np.array([7_000, 15_000, 30_000, 60_000, 120_000])
OUTCOMES = ["comp", "short", "long_view", "is_like", "is_follow", "is_comment", "is_forward", "is_hate", "is_profile_enter"]
PC = [f"text_pc_{k:02d}" for k in range(32)]
VID = [f"vid_{o}_rate" for o in OUTCOMES] + ["vid_n_log1p"]
AUTH = ["auth_comp_rate", "auth_is_like_rate", "auth_is_follow_rate", "auth_n_log1p"]
UA = ["ua_n_log1p", "ua_comp_rate", "ua_like_log1p", "ua_follow_any"]
UC2 = ["uc2_n_log1p", "uc2_comp_rate", "uc2_like_rate"]
UOTHER = [f"{g}_{s}" for g in ["uc3", "umus", "udur"] for s in ["n_log1p", "comp_rate"]]
HIST = ["taste_cos", "taste_n_log1p"] + VID + AUTH + UA + UC2 + UOTHER
NEW = PC + ["has_text"] + HIST
t0 = time.time()
def log(m):
    """Print a message with the seconds elapsed since the script started."""
    print(f"{m} ({time.time()-t0:.0f}s)", flush=True)


def starts(*keys):
    """For rows sorted by `keys`, return for each row the index of the first row of its run of equal keys."""
    n = len(keys[0]); b = np.zeros(n, bool); b[0] = True
    for k in keys:
        b[1:] |= k[1:] != k[:-1]
    idx = np.flatnonzero(b); return np.repeat(idx, np.diff(np.r_[idx, n]))


def past_sums(keys, t, cols, q):
    """For timeline positions q: sums of each col over timeline rows with the same keys and strictly earlier t."""
    o = np.lexsort((t,) + tuple(reversed(keys))); inv = np.empty(len(t), np.int64); inv[o] = np.arange(len(t)); sel = inv[q]; del inv
    ks = [k[o] for k in keys]; s = starts(*ks)[sel]; f = starts(*ks, t[o])[sel]; del ks
    out = []
    for x in cols:
        cs = np.zeros(len(t) + 1); np.cumsum(x[o], out=cs[1:]); out.append(cs[f] - cs[s])
    return out


def load_timeline(users=None):
    """Load the raw KuaiRand-27K logs (standard and random) as one timeline of NumPy columns, sorted by user and time.

    Adds completion (play time >= duration) and short-view (play time < 2 s) flags. With `users`, only those users
    are kept. Returns the timeline and the row offsets of each raw file.
    """
    types = {"user_id": pa.int32(), "video_id": pa.int64(), "time_ms": pa.int64(), "play_time_ms": pa.int64(), "duration_ms": pa.int64(),
             "long_view": pa.int8(), **{c: pa.int8() for c in OUTCOMES if c.startswith("is_")}}
    parts, off = [], [0]
    for f in RAW:
        tb = pcsv.read_csv(ROOT / "KuaiRand-27K/data" / f, convert_options=pcsv.ConvertOptions(include_columns=list(types), column_types=types))
        parts.append({c: tb.column(c).to_numpy() for c in types}); off.append(off[-1] + tb.num_rows); del tb
    T = {c: np.concatenate([p[c] for p in parts]) for c in types}; del parts
    T["raw_pos"] = np.arange(len(T["user_id"]), dtype=np.int64)
    if users is not None:
        keep = np.isin(T["user_id"], users); T = {c: v[keep] for c, v in T.items()}
    T["comp"] = (T["play_time_ms"] >= T["duration_ms"]).astype(np.int8); T["short"] = (T["play_time_ms"] < 2000).astype(np.int8)
    del T["play_time_ms"], T["duration_ms"]
    return T, np.asarray(off)


def video_meta(T, vt_ids, vt_has):
    """Add each timeline row's author, level-2/3 categories, music id, duration bin and position in the video-text table.
    """
    vid = T["video_id"]
    T["author"] = np.asarray(np.load(META / "author_id.npy", mmap_mode="r")[vid]).astype(np.int64)
    T["cat2"] = np.asarray(np.load(META / "cat_level2_id.npy", mmap_mode="r")[vid]).astype(np.int32)
    T["cat3"] = np.asarray(np.load(META / "cat_level3_id.npy", mmap_mode="r")[vid]).astype(np.int32)
    T["music"] = np.asarray(np.load(META / "music_id.npy", mmap_mode="r")[vid]).astype(np.int64)
    T["dbin"] = np.searchsorted(DUR_EDGES, np.asarray(np.load(META / "video_duration_ms.npy", mmap_mode="r")[vid]), side="right").astype(np.int8)
    j = np.searchsorted(vt_ids, vid); j = np.minimum(j, len(vt_ids) - 1); ok = vt_ids[j] == vid
    assert ok.all(), f"{(~ok).sum()} timeline videos missing from text table v2"
    T["tix"] = j.astype(np.int64); T["has_text"] = vt_has[j].astype(np.int8)


def compute(T, q, pca, g):
    """All history features for timeline positions q; returns dict name -> float32 array."""
    F = {}; n = len(T["user_id"]); one = np.ones(n, np.int8)
    def rate(s, m, k, gr):
        """Smoothed rate (s + k * gr) / (m + k): s events in m trials, shrunk toward the global rate gr with strength k.
        """
        return ((s + k * gr) / (m + k)).astype(np.float32)
    sums = past_sums((T["video_id"],), T["time_ms"], [one] + [T[o] for o in OUTCOMES], q)
    for o, s in zip(OUTCOMES, sums[1:]):
        F[f"vid_{o}_rate"] = rate(s, sums[0], KV, g[o])
    F["vid_n_log1p"] = np.log1p(sums[0]).astype(np.float32)
    okA = T["author"][q] > 0
    m, sc, sl, sf = past_sums((T["author"],), T["time_ms"], [one, T["comp"], T["is_like"], T["is_follow"]], q)
    F["auth_comp_rate"] = np.where(okA, rate(sc, m, KV, g["comp"]), g["comp"]).astype(np.float32)
    F["auth_is_like_rate"] = np.where(okA, rate(sl, m, KV, g["is_like"]), g["is_like"]).astype(np.float32)
    F["auth_is_follow_rate"] = np.where(okA, rate(sf, m, KV, g["is_follow"]), g["is_follow"]).astype(np.float32)
    F["auth_n_log1p"] = np.where(okA, np.log1p(m), 0).astype(np.float32)
    m, sc, sl, sf = past_sums((T["user_id"], T["author"]), T["time_ms"], [one, T["comp"], T["is_like"], T["is_follow"]], q)
    F["ua_n_log1p"] = np.where(okA, np.log1p(m), 0).astype(np.float32)
    F["ua_comp_rate"] = np.where(okA, rate(sc, m, KU, g["comp"]), g["comp"]).astype(np.float32)
    F["ua_like_log1p"] = np.where(okA, np.log1p(sl), 0).astype(np.float32)
    F["ua_follow_any"] = np.where(okA, sf > 0, 0).astype(np.float32)
    ok2 = T["cat2"][q] >= 0
    m, sc, sl = past_sums((T["user_id"], T["cat2"]), T["time_ms"], [one, T["comp"], T["is_like"]], q)
    F["uc2_n_log1p"] = np.where(ok2, np.log1p(m), 0).astype(np.float32)
    F["uc2_comp_rate"] = np.where(ok2, rate(sc, m, KU, g["comp"]), g["comp"]).astype(np.float32)
    F["uc2_like_rate"] = np.where(ok2, rate(sl, m, KU, g["is_like"]), g["is_like"]).astype(np.float32)
    for name, key, okk in [("uc3", "cat3", T["cat3"][q] >= 0), ("umus", "music", T["music"][q] > 0), ("udur", "dbin", np.ones(len(q), bool))]:
        m, sc = past_sums((T["user_id"], T[key]), T["time_ms"], [one, T["comp"]], q)
        F[f"{name}_n_log1p"] = np.where(okk, np.log1p(m), 0).astype(np.float32)
        F[f"{name}_comp_rate"] = np.where(okk, rate(sc, m, KU, g["comp"]), g["comp"]).astype(np.float32)
    # taste: users in chunks of (user, time)-sorted rows
    o = np.lexsort((T["time_ms"], T["user_id"])); inv = np.empty(n, np.int64); inv[o] = np.arange(n); qs = inv[q]; del inv
    us = T["user_id"][o]; ub = np.r_[np.flatnonzero(us[1:] != us[:-1]) + 1, n]; edges = [0]
    for b in ub:
        if b - edges[-1] >= 3_000_000 or b == n:
            edges.append(b)
    cos = np.zeros(len(q), np.float32); cnt = np.zeros(len(q), np.float32)
    qorder = np.argsort(qs); qs_sorted = qs[qorder]
    for lo, hi in zip(edges[:-1], edges[1:]):
        a, b = np.searchsorted(qs_sorted, lo), np.searchsorted(qs_sorted, hi)
        if a == b:
            continue
        rows = o[lo:hi]; loc = qs_sorted[a:b] - lo; qi = qorder[a:b]
        u, t = T["user_id"][rows], T["time_ms"][rows]
        c = ((T["comp"][rows] == 1) & (T["has_text"][rows] == 1)).astype(np.float64)
        E = pca[T["tix"][rows]].astype(np.float64)
        s, f = starts(u)[loc], starts(u, t)[loc]
        cs = np.zeros(len(rows) + 1); np.cumsum(c, out=cs[1:]); k = cs[f] - cs[s]
        cE = np.zeros((len(rows) + 1, 32)); np.cumsum(E * c[:, None], axis=0, out=cE[1:]); sE = cE[f] - cE[s]; del cE
        Eq = E[loc]; den = np.linalg.norm(sE, axis=1) * np.linalg.norm(Eq, axis=1)
        good = (k > 0) & (T["has_text"][rows][loc] == 1) & (den > 0)
        cos[qi] = np.where(good, (sE * Eq).sum(1) / np.maximum(den, 1e-300), 0); cnt[qi] = k
    F["taste_cos"] = cos; F["taste_n_log1p"] = np.log1p(cnt).astype(np.float32)
    return F


def brute(T, qpos, pca, g):
    """Direct definition, one query row at a time (slow)."""
    t = T["time_ms"]; u = T["user_id"][qpos]; tq = t[qpos]; v = T["video_id"][qpos]; past = t < tq
    def rate(s, m, k, gr):
        """Smoothed rate (s + k * gr) / (m + k): s events in m trials, shrunk toward the global rate gr with strength k.
        """
        return (s + k * gr) / (m + k)
    r = {}
    mv = past & (T["video_id"] == v); n = mv.sum()
    for o in OUTCOMES:
        r[f"vid_{o}_rate"] = rate(T[o][mv].sum(), n, KV, g[o])
    r["vid_n_log1p"] = np.log1p(n)
    a = T["author"][qpos]; ma = past & (T["author"] == a); n = ma.sum()
    r["auth_comp_rate"] = rate(T["comp"][ma].sum(), n, KV, g["comp"]) if a > 0 else g["comp"]
    r["auth_is_like_rate"] = rate(T["is_like"][ma].sum(), n, KV, g["is_like"]) if a > 0 else g["is_like"]
    r["auth_is_follow_rate"] = rate(T["is_follow"][ma].sum(), n, KV, g["is_follow"]) if a > 0 else g["is_follow"]
    r["auth_n_log1p"] = np.log1p(n) if a > 0 else 0
    mu = past & (T["user_id"] == u); mua = mu & (T["author"] == a); n = mua.sum()
    r["ua_n_log1p"] = np.log1p(n) if a > 0 else 0
    r["ua_comp_rate"] = rate(T["comp"][mua].sum(), n, KU, g["comp"]) if a > 0 else g["comp"]
    r["ua_like_log1p"] = np.log1p(T["is_like"][mua].sum()) if a > 0 else 0
    r["ua_follow_any"] = float(T["is_follow"][mua].sum() > 0) if a > 0 else 0
    c2 = T["cat2"][qpos]; m2 = mu & (T["cat2"] == c2); n = m2.sum()
    r["uc2_n_log1p"] = np.log1p(n) if c2 >= 0 else 0
    r["uc2_comp_rate"] = rate(T["comp"][m2].sum(), n, KU, g["comp"]) if c2 >= 0 else g["comp"]
    r["uc2_like_rate"] = rate(T["is_like"][m2].sum(), n, KU, g["is_like"]) if c2 >= 0 else g["is_like"]
    for name, key, ok in [("uc3", "cat3", T["cat3"][qpos] >= 0), ("umus", "music", T["music"][qpos] > 0), ("udur", "dbin", True)]:
        mk = mu & (T[key] == T[key][qpos]); n = mk.sum()
        r[f"{name}_n_log1p"] = np.log1p(n) if ok else 0
        r[f"{name}_comp_rate"] = rate(T["comp"][mk].sum(), n, KU, g["comp"]) if ok else g["comp"]
    mc = mu & (T["comp"] == 1) & (T["has_text"] == 1); k = mc.sum()
    r["taste_n_log1p"] = np.log1p(k)
    if k > 0 and T["has_text"][qpos] == 1:
        mean = pca[T["tix"][mc]].astype(np.float64).mean(0); e = pca[T["tix"][qpos]].astype(np.float64)
        r["taste_cos"] = float(mean @ e / (np.linalg.norm(mean) * np.linalg.norm(e)))
    else:
        r["taste_cos"] = 0.0
    return r


def check_brute(T, q, F, pca, g, n_rows, seed):
    """Recompute the features of `n_rows` random query rows by brute force and assert they match (within 2e-4).

    Returns:
        The number of rows checked and the largest absolute difference.
    """
    rng = np.random.default_rng(seed); pick = rng.choice(len(q), min(n_rows, len(q)), replace=False); worst = 0.0
    for i in pick:
        b = brute(T, q[i], pca, g)
        for k, val in b.items():
            d = abs(float(F[k][i]) - float(val)); worst = max(worst, d)
            assert d < 2e-4, f"brute-force mismatch {k} row {i}: {F[k][i]} vs {val}"
    return {"rows_checked": int(len(pick)), "max_abs_diff": worst}


def main():
    """Build the raw-history predictor inputs: match query rows to the raw timeline, compute history features from
    strictly earlier rows, run the brute-force (and, in smoke runs, scramble) checks, and write the train,
    validation and test files with a feature contract and manifest.
    """
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", type=int, default=0); args = ap.parse_args()
    OUT = OUT_SMOKE if args.smoke else OUT_FULL; OUT.mkdir(parents=True, exist_ok=True)
    cols = ["static_row_index", "source_file", "source_row_index", "user_id", "video_id", "time_ms", "session_role_code"]
    L = {c: [] for c in cols}
    for f in sorted(glob.glob(str(LABELS / "part-*.parquet"))):
        tb = pq.read_table(f, columns=cols)
        for c in cols:
            L[c].append(tb.column(c).to_numpy(zero_copy_only=False))
    L = {c: np.concatenate(v) for c, v in L.items()}
    keepq = L["session_role_code"] <= 4; L = {c: v[keepq] for c, v in L.items()}
    users = None
    if args.smoke:
        cand = np.unique(L["user_id"][L["session_role_code"] == 4])
        users = np.random.default_rng(20261205).choice(cand, args.smoke, replace=False)
        m = np.isin(L["user_id"], users); L = {c: v[m] for c, v in L.items()}
    o = np.argsort(L["static_row_index"]); L = {c: v[o] for c, v in L.items()}
    log(f"query rows {len(L['static_row_index']):,}")
    T, off = load_timeline(users); log(f"timeline rows {len(T['user_id']):,}")
    vt = pq.read_table(TEXT / "video_texts.parquet", columns=["video_id", "has_text"])
    vt_ids, vt_has = vt.column("video_id").to_numpy(), vt.column("has_text").to_numpy(); pca = np.load(TEXT / "pca32.npy")
    assert pca.shape == (len(vt_ids), 32)
    video_meta(T, vt_ids, vt_has)
    rawpos = off[np.where(L["source_file"] == RAW[0], 0, 1)] + L["source_row_index"]
    q = np.searchsorted(T["raw_pos"], rawpos); assert (T["raw_pos"][q] == rawpos).all()
    assert (T["user_id"][q] == L["user_id"]).all() and (T["video_id"][q] == L["video_id"]).all() and (T["time_ms"][q] == L["time_ms"]).all()
    log("query rows matched to raw rows (user, video, time all equal)")
    t_val0 = L["time_ms"][L["session_role_code"] == 4].min()
    early = T["time_ms"] < t_val0; g = {o_: float(T[o_][early].mean()) for o_ in OUTCOMES}
    F = compute(T, q, pca, g); log("features computed")
    checks = {"brute_force": check_brute(T, q, F, pca, g, 300 if args.smoke else 40, 1)}; log(f"brute-force check passed {checks['brute_force']}")
    for k, v in F.items():
        assert np.isfinite(v).all(), k
        if k.endswith("_rate") or k == "ua_follow_any":
            assert (v >= 0).all() and (v <= 1).all(), k
    if args.smoke:  # scramble every outcome at or after a cutoff: features at or before the cutoff must not move
        cut = np.quantile(L["time_ms"], 0.6); late = T["time_ms"] >= cut; rng = np.random.default_rng(7); T2 = dict(T)
        for o_ in OUTCOMES:
            x = T[o_].copy(); x[late] = rng.permutation(x[late]); T2[o_] = x
        F2 = compute(T2, q, pca, g); before = L["time_ms"] <= cut
        moved_before = {k: float(np.abs(F[k][before] - F2[k][before]).max()) for k in F}
        moved_after = {k: float(np.abs(F[k][~before] - F2[k][~before]).max()) for k in F}
        assert max(moved_before.values()) == 0.0, f"a feature at or before the cutoff changed: {moved_before}"
        assert moved_after["vid_comp_rate"] > 0, "scramble had no effect after the cutoff"
        checks["scramble"] = {"query_rows_at_or_before_cutoff": int(before.sum()), "max_change_at_or_before": 0.0,
                              "features_changed_after_cutoff": int(sum(v > 0 for v in moved_after.values()))}
        log(f"scramble test passed {checks['scramble']}")
    # write: base columns unchanged + new columns, joined on static_row_index
    sri, tixq, hasq = L["static_row_index"], T["tix"][q], T["has_text"][q].astype(np.float32)
    counts = {}
    for split in ["train", "validation"]:
        src = pq.ParquetFile(BASE / f"{split}.parquet"); w = None; rows = 0
        for batch in src.iter_batches(batch_size=1_000_000):
            tb = pa.Table.from_batches([batch]); b = tb.column("static_row_index").to_numpy()
            if args.smoke:
                keepb = np.isin(b, sri)
                if not keepb.any():
                    continue
                tb = tb.filter(pa.array(keepb)); b = b[keepb]
            j = np.searchsorted(sri, b); assert (sri[j] == b).all()
            pcs = pca[tixq[j]].astype(np.float32)
            for k_, name in enumerate(PC):
                tb = tb.append_column(name, pa.array(pcs[:, k_]))
            tb = tb.append_column("has_text", pa.array(hasq[j]))
            for name in HIST:
                tb = tb.append_column(name, pa.array(F[name][j]))
            if w is None:
                w = pq.ParquetWriter(OUT / f"{split}.parquet", tb.schema, compression="zstd")
            w.write_table(tb); rows += tb.num_rows
        w.close(); counts[split] = rows; log(f"{split}: {rows:,} rows written")
    base_m = json.loads((BASE / "inputs_manifest.json").read_text())
    if not args.smoke:
        assert counts["train"] == base_m["train_rows"] and counts["validation"] == base_m["validation_rows"]
    contract = json.loads((BASE / "feature_contract.json").read_text())
    contract["feature_contract_note"] = contract.get("feature_contract_note", "") + "; raw-history run appends " + ", ".join(NEW) + " (passed as extras)"
    (OUT / "feature_contract.json").write_text(json.dumps(contract, indent=2))
    man = {"status": "complete", "smoke_users": args.smoke, "train_rows": counts["train"], "validation_rows": counts["validation"],
           "rows_by_role": base_m["rows_by_role"] if not args.smoke else None, "new_columns": NEW, "global_rates": g,
           "kappa_video_author": KV, "kappa_user": KU, "duration_edges_ms": DUR_EDGES.tolist(), "timeline_rows": int(len(T["user_id"])),
           "checks": checks, "feature_means_query": {k: float(v.mean()) for k, v in F.items()}, "seconds": time.time() - t0}
    (OUT / "inputs_manifest.json").write_text(json.dumps(man, indent=2)); print(json.dumps(man, indent=2), flush=True)


if __name__ == "__main__":
    main()
