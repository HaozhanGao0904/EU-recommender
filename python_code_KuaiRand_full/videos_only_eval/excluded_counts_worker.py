"""Videos-only evaluation catalog: for every random-log context, count how many of the excluded catalog items (ads, LongPicture, PictureSet;
see build_excluded_items.py) outrank the logged video under each ranker. The logged video's rank in the 7,279-item videos-only catalog is then
    rank_videos_only = rank_full_catalog - count,
exactly, because ranks are 1 + #(score > logged) + #(score == logged and tie key > logged's tie key), the tie key depends only on
(source_row_index, video_id, seed), and the full catalog is the disjoint union of the kept and the excluded items.

Two shard functions, copied from the full-catalog workers (which are imported, not modified), with the candidate matrix replaced by
[logged video, 292 excluded items]:
  baseline_counts_shard      <- baselines/full_catalog_worker_baselines.process_full_catalog_shard (EU 13d, completion, video score, D2Q, D2Q_watch,
                                WTG, DVR, PDA)
  raw_history_counts_shard   <- text_author_features/kuairand_full_catalog_worker_raw_history.process_shard (raw-history EU V0)
Contexts whose logged item is itself excluded are dropped (a videos-only policy never recommends it).
Pilot mode (32 contexts) also scores the full 7,571 catalog and the 7,279 kept catalog directly and checks rank_full - count == rank_kept_direct
for every ranker and context; the pilot part file keeps both direct ranks so rank_full can be compared with the stored full-catalog run.
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

import kuairand_eu_mlp as eu
import kuairand_post_random_eu_features as features
from kuairand_best_of_k_candidate_features import CANDIDATE_HISTORY, _assert_features_equal
from kuairand_best_of_k_evaluation import _logged_candidate_ranks
from kuairand_full_catalog_worker import KEYS, OUTCOMES, _model_row_validity, _replace_items, _tie_priorities
from kuairand_preperiod_context import construct_context_arrays
from kuairand_topq_cloud_worker import PairHistoryState

CODE_VERSION = 1


def candidates_from_ids(contexts: pl.DataFrame, pool: pl.DataFrame, ids: np.ndarray, pair_state: PairHistoryState,
                        feature_columns: list[str], seed: int) -> tuple[pl.DataFrame, np.ndarray, float]:
    """make_full_candidates for an explicit id matrix (column 0 = logged video); same features, checks and tie keys."""
    if not np.array_equal(ids[:, 0], contexts["video_id"].to_numpy()):
        raise AssertionError("Column 0 of the candidate matrix must be the logged video")
    candidates, repeated = _replace_items(contexts, pool, ids)
    replacements = pair_state.query(contexts, candidates, repeated)
    candidates = candidates.with_columns(*[pl.Series(name, value) for name, value in replacements.items()])
    actual = candidates[np.arange(contexts.height) * ids.shape[1]]
    maximum = _assert_features_equal(actual, contexts, feature_columns, "Logged-video reconstruction")
    fixed = [name for name in feature_columns if not name.startswith("i_") and name not in CANDIDATE_HISTORY]
    _assert_features_equal(candidates, contexts[repeated], fixed, "Protected user/context features")
    ties = _tie_priorities(contexts["source_row_index"].to_numpy(), ids, seed)
    return candidates.select(feature_columns), ties, maximum


def subset_ids(contexts: pl.DataFrame, excluded_ids: np.ndarray) -> np.ndarray:
    """Return, for each context, the candidate ids to score: the logged video followed by every excluded item."""
    logged = contexts["video_id"].to_numpy()
    return np.column_stack([logged, np.broadcast_to(excluded_ids, (contexts.height, len(excluded_ids)))]).astype(logged.dtype)


def full_ids(contexts: pl.DataFrame, catalog_ids: np.ndarray) -> np.ndarray:
    """The id matrix of make_full_candidates for a given sorted catalog (logged video swapped to column 0)."""
    logged = contexts["video_id"].to_numpy()
    positions = np.searchsorted(catalog_ids, logged)
    if np.any(positions >= len(catalog_ids)) or not np.array_equal(catalog_ids[positions], logged):
        raise AssertionError("Logged video is absent from the catalog")
    ids = np.broadcast_to(catalog_ids, (contexts.height, len(catalog_ids))).copy()
    ids[np.arange(contexts.height), positions] = catalog_ids[0]
    ids[:, 0] = logged
    return ids.astype(logged.dtype)


def _excluded(excluded_path: Path, pool_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Load the excluded item ids (checked to be unique catalog items) and return them with the kept catalog ids."""
    excluded = np.sort(pl.read_parquet(excluded_path)["video_id"].to_numpy()).astype(pool_ids.dtype)
    if len(np.unique(excluded)) != len(excluded) or not np.isin(excluded, pool_ids).all():
        raise AssertionError("Excluded items must be unique catalog items")
    kept = pool_ids[~np.isin(pool_ids, excluded)]
    return excluded, kept


def _pilot_check(contexts: pl.DataFrame, counts: np.ndarray, score_ids, pool_ids: np.ndarray, kept_ids: np.ndarray, names: list[str]) -> tuple[dict, np.ndarray, np.ndarray]:
    """Pilot check: for a few contexts, compare full-catalog rank minus excluded count with the rank computed directly in
    the kept catalog, for every ranker. Returns the check summary and both rank arrays.
    """
    full_r, kept_r = [], []
    for start in range(0, contexts.height, 16):
        batch = contexts.slice(start, 16)
        for ids, store in [(full_ids(batch, pool_ids), full_r), (full_ids(batch, kept_ids), kept_r)]:
            scores, ties, _ = score_ids(batch, ids)
            store.append(_logged_candidate_ranks(scores, ties))
    full_r, kept_r = np.concatenate(full_r), np.concatenate(kept_r)
    derived = full_r - counts
    check = {"rows": int(len(counts)),
             "identical": {n: int((derived[:, j] == kept_r[:, j]).sum()) for j, n in enumerate(names)},
             "max_abs_difference": {n: int(np.abs(derived[:, j] - kept_r[:, j]).max()) for j, n in enumerate(names)},
             "rows_with_positive_count": {n: int((counts[:, j] > 0).sum()) for j, n in enumerate(names)}}
    check["passed"] = all(v == len(counts) for v in check["identical"].values())
    return check, full_r, kept_r


def _write(result: pl.DataFrame, audit: dict, part_path: Path, audit_path: Path) -> None:
    """Write a count part (through a temporary file) and its audit JSON."""
    tmp = part_path.with_suffix(".building.parquet")
    result.write_parquet(tmp, compression="snappy")
    tmp.replace(part_path)
    features.atomic_json(audit_path, audit)


def baseline_counts_shard(project_root: Path, shard_index: int, total_shards: int, output_root: Path, model_fingerprint: str,
                          model_sha256: str, excluded_path: Path, batch_contexts: int = 256, seed: int = 20261104,
                          lower_user: int = 0, upper_user: int = 0, max_contexts: int = 0, pilot: bool = False) -> dict[str, Any]:
    """Count, for one baseline-side shard, how many excluded items outrank the logged video under every baseline ranker.

    Uses the same scores and tie rule as the full-catalog run; the rank in the kept catalog is rank_full minus that
    count. Returns the shard audit.
    """
    import baseline_scoring as bs
    import full_catalog_worker_baselines as fwb
    started = time.time()
    project_root, output_root = Path(project_root), Path(output_root)
    for name in ["count_parts", "part_audits"]:
        (output_root / name).mkdir(parents=True, exist_ok=True)
    part_path = output_root / "count_parts" / f"part-{shard_index:04d}.parquet"
    audit_path = output_root / "part_audits" / f"part-{shard_index:04d}.json"
    if part_path.exists() and audit_path.exists() and not pilot:
        prior = json.loads(audit_path.read_text())
        if prior.get("status") == "complete" and prior.get("code_version") == CODE_VERSION:
            return {**prior, "reused": True}
    feature_config = features.PostRandomFeatureConfig(project_root, "full", output_root)
    raw = pl.read_parquet(feature_config.random_static_path)
    pool = pl.read_parquet(project_root / "validation/candidate_pool.parquet").sort("video_id")
    if pool["video_id"].n_unique() != pool.height or not (pool["i_cat_level1_id"] > 0).all():
        raise AssertionError("Candidate catalog must have unique IDs and known level-1 categories")
    pool_ids = pool["video_id"].to_numpy()
    excluded_ids, kept_ids = _excluded(excluded_path, pool_ids)
    selected = raw.filter(pl.col("user_id").is_between(lower_user, upper_user) & (pl.col("i_cat_level1_id") > 0)).sort("source_row_index")
    if max_contexts:
        selected = selected.head(max_contexts)
    del raw
    if not (selected["is_rand"] == 1).all() or selected["source_kind"].unique().to_list() != ["random"]:
        raise AssertionError("Only actual random exposures may be evaluation contexts")
    source_rows = selected.height
    selected = selected.with_columns(pl.col("source_row_index").alias("context_id"))
    lookup = features.VideoHistoryLookup(feature_config)
    canonical, canonical_audit = features.load_canonical_timeline(feature_config, lower_user, upper_user, lookup)
    if max_contexts:
        canonical = canonical.filter(pl.col("user_id").is_in(selected["user_id"].unique()))
    contexts, context_audit = features.construct_target_history_and_belief(canonical, selected)
    contexts = contexts.sort("source_row_index")
    arrays, _ = construct_context_arrays(contexts["time_ms"].to_numpy(), contexts["tab"].to_numpy())
    contexts = contexts.with_columns(*[pl.Series(name, value) for name, value in arrays.items()])
    models = fwb._models(project_root, output_root, model_fingerprint, model_sha256)
    baselines = bs.load_baselines(project_root, models)
    rank_columns = [*fwb.BASE_RANK_COLUMNS, *[f"rank_{n}" for n in baselines["columns"]]]
    score_columns = [*fwb.BASE_SCORE_COLUMNS, *[f"pred_{n}" for n in baselines["columns"]]]
    contract = models[0]["eu_spec"]["feature_contract"]
    feature_columns = eu._feature_columns(contract)
    valid, reasons = _model_row_validity(contexts, contract)
    if not valid.all():
        raise AssertionError("The full-catalog run excluded no rows; a dynamic exclusion here would change the row set")
    before = contexts.height
    drop = np.isin(contexts["video_id"].to_numpy(), excluded_ids)
    contexts = contexts.filter(pl.Series(~drop))
    pair_state = PairHistoryState(canonical)
    del canonical, lookup
    gc.collect()
    pre_seconds = time.time() - started
    max_err = 0.0

    def score_ids(batch: pl.DataFrame, ids: np.ndarray):
        """Score the given candidate ids in a batch of contexts with every baseline; return scores, tie keys and the
        largest logged-candidate feature difference.
        """
        nonlocal max_err
        cand, ties, err = candidates_from_ids(batch, pool, ids, pair_state, feature_columns, seed)
        max_err = max(max_err, err)
        scores = bs.score_candidates_with_baselines(cand, models, baselines).reshape(batch.height, ids.shape[1], len(rank_columns))
        return scores, ties, err

    counts, logged = [], []
    for start in range(0, contexts.height, batch_contexts):
        batch = contexts.slice(start, batch_contexts)
        scores, ties, _ = score_ids(batch, subset_ids(batch, excluded_ids))
        counts.append((_logged_candidate_ranks(scores, ties) - 1).astype(np.int32))
        logged.append(scores[:, 0].copy())
    counts, logged = np.concatenate(counts), np.concatenate(logged)
    result = contexts.select([*KEYS, "user_id", "video_id"]).with_columns(
        *[pl.Series("count_" + n.removeprefix("rank_"), counts[:, j]) for j, n in enumerate(rank_columns)],
        *[pl.Series(n, logged[:, j]) for j, n in enumerate(score_columns)])
    check = {}
    if pilot:
        check, full_r, kept_r = _pilot_check(contexts, counts, score_ids, pool_ids, kept_ids, rank_columns)
        result = result.with_columns(*[pl.Series(n + "_full_direct", full_r[:, j]) for j, n in enumerate(rank_columns)],
                                     *[pl.Series(n + "_kept_direct", kept_r[:, j]) for j, n in enumerate(rank_columns)])
    audit = {"status": "complete" if not pilot else "pilot", "code_version": CODE_VERSION, "shard_index": shard_index,
             "lower_user": lower_user, "upper_user": upper_user, "staged_source_rows": source_rows, "contexts_before_drop": before,
             "dropped_logged_excluded": int(drop.sum()), "rows": result.height, "excluded_items": int(len(excluded_ids)),
             "kept_items": int(len(kept_ids)), "rank_columns": rank_columns, "max_logged_feature_difference": max_err,
             "count_max": {n: int(counts[:, j].max()) if len(counts) else 0 for j, n in enumerate(rank_columns)},
             "pilot_check": check, "baseline_checkpoints": baselines["describe"], "model_sha256": model_sha256,
             "canonicalization": canonical_audit, "context_history": context_audit,
             "preprocessing_seconds": pre_seconds, "seconds": time.time() - started, "gpu": torch.cuda.get_device_name(models[3])}
    _write(result, audit, part_path, audit_path)
    return audit


def raw_history_counts_shard(project_root: Path, output_root: Path, shard: dict, model_dir: Path, model_sha256: str,
                             mu_path: Path, video_path: Path, covered_users: np.ndarray, asof_dir: Path, text_pca_path: Path,
                             excluded_path: Path, batch_contexts: int = 256, seed: int = 20261104, max_contexts: int = 0) -> dict[str, Any]:
    """Count, for one raw-history shard, how many excluded items outrank the logged video under the raw-history EU and
    completion rankers. Returns the shard audit.
    """
    import kuairand_raw_history_asof as A
    import kuairand_full_catalog_worker_raw_history as W
    started = time.time()
    pilot = bool(max_contexts)
    shard_index, lower_user, upper_user = int(shard["shard_index"]), int(shard["lower_user"]), int(shard["upper_user"])
    for name in ["count_parts", "part_audits"]:
        (output_root / name).mkdir(parents=True, exist_ok=True)
    part_path = output_root / "count_parts" / f"part-{shard_index:04d}.parquet"
    audit_path = output_root / "part_audits" / f"part-{shard_index:04d}.json"
    if part_path.exists() and audit_path.exists() and not pilot:
        prior = json.loads(audit_path.read_text())
        if prior.get("status") == "complete" and prior.get("code_version") == CODE_VERSION:
            return {**prior, "reused": True}
    contract, stats, model, device, lookup_s = W._load(model_dir, mu_path, video_path, model_sha256)
    uni, vs, as_, g, pca = W._load_asof(asof_dir, text_pca_path)
    feature_columns = eu._feature_columns(contract)
    feature_config = features.PostRandomFeatureConfig(project_root, "full", output_root)
    raw = pl.read_parquet(feature_config.random_static_path)
    pool = pl.read_parquet(project_root / "validation/candidate_pool.parquet").sort("video_id")
    if pool["video_id"].n_unique() != pool.height or not (pool["i_cat_level1_id"] > 0).all():
        raise AssertionError("Candidate catalog must have unique IDs and known level-1 categories")
    pool_ids = pool["video_id"].to_numpy()
    excluded_ids, kept_ids = _excluded(excluded_path, pool_ids)
    selected = raw.filter(pl.col("user_id").is_between(lower_user, upper_user) & (pl.col("i_cat_level1_id") > 0)
                          & pl.col("user_id").is_in([int(u) for u in covered_users])).sort("source_row_index")
    if max_contexts:
        selected = selected.head(max_contexts)
    del raw
    if not (selected["is_rand"] == 1).all():
        raise AssertionError("Only random exposures may be evaluation contexts")
    source_rows = selected.height
    selected = selected.with_columns(pl.col("source_row_index").alias("context_id"))
    vlookup = features.VideoHistoryLookup(feature_config)
    canonical, canonical_audit = features.load_canonical_timeline(feature_config, lower_user, upper_user, vlookup)
    if max_contexts:
        canonical = canonical.filter(pl.col("user_id").is_in(selected["user_id"].unique().to_list()))
    contexts, context_audit = features.construct_target_history_and_belief(canonical, selected)
    contexts = contexts.sort("source_row_index")
    arrays, _ = construct_context_arrays(contexts["time_ms"].to_numpy(), contexts["tab"].to_numpy())
    contexts = contexts.with_columns(*[pl.Series(name, value) for name, value in arrays.items()])
    logged_extra = lookup_s.values(contexts["user_id"].to_numpy().astype(np.int64), contexts["i_cat_level1_id"].to_numpy(),
                                   contexts["video_id"].to_numpy().astype(np.int64))
    contexts = contexts.with_columns(*[pl.Series(k, v) for k, v in logged_extra.items()])
    if not np.array_equal(uni.video_id, np.sort(pool_ids.astype(np.int64))):
        raise AssertionError("as-of universe differs from the candidate pool")
    us = W._user_stores(asof_dir, shard_index, pca)
    lv = contexts["video_id"].to_numpy().astype(np.int64); li = np.searchsorted(uni.video_id, lv)
    if not np.array_equal(uni.video_id[np.minimum(li, len(uni.video_id) - 1)], lv):
        raise AssertionError("a logged video is outside the as-of universe")
    lf = A.features(uni, vs, as_, us, g, contexts["user_id"].to_numpy(), contexts["time_ms"].to_numpy(), li[:, None])
    contexts = contexts.with_columns(*[pl.Series(k, v[:, 0]) for k, v in lf.items()])
    valid, reasons = _model_row_validity(contexts, contract)
    if not valid.all():
        raise AssertionError("The full-catalog run excluded no rows; a dynamic exclusion here would change the row set")
    before = contexts.height
    drop = np.isin(contexts["video_id"].to_numpy(), excluded_ids)
    contexts = contexts.filter(pl.Series(~drop))
    pair_state = PairHistoryState(canonical)
    del canonical, vlookup
    gc.collect()
    pre_seconds = time.time() - started
    max_err = 0.0

    def score_ids(batch: pl.DataFrame, ids: np.ndarray):
        """Build the candidates' structural and as-of raw-history features, score them with the raw-history EU model, and
        return scores, tie keys and the largest logged-candidate feature difference.
        """
        nonlocal max_err
        cand, ties, err = candidates_from_ids(batch, pool, ids, pair_state, feature_columns, seed)
        max_err = max(max_err, err)
        users = np.repeat(batch["user_id"].to_numpy().astype(np.int64), ids.shape[1])
        vals = lookup_s.values(users, cand["i_cat_level1_id"].to_numpy(), ids.ravel().astype(np.int64))
        cand = cand.with_columns(*[pl.Series(k, v) for k, v in vals.items()])
        nf = A.features(uni, vs, as_, us, g, batch["user_id"].to_numpy(), batch["time_ms"].to_numpy(), np.searchsorted(uni.video_id, ids.astype(np.int64)))
        if max(float(np.abs(nf[k][:, 0].astype(np.float64) - batch[k].to_numpy().astype(np.float64)).max()) for k in A.NEW) > 1e-6:
            raise AssertionError("as-of features of the logged candidate differ from the context row")
        cand = cand.with_columns(*[pl.Series(k, nf[k].ravel()) for k in A.NEW])
        scores = W._score(cand, contract, stats, model, device).reshape(batch.height, ids.shape[1])[:, :, None]
        return scores, ties, err

    counts, logged = [], []
    for start in range(0, contexts.height, batch_contexts):
        batch = contexts.slice(start, batch_contexts)
        scores, ties, _ = score_ids(batch, subset_ids(batch, excluded_ids))
        counts.append((_logged_candidate_ranks(scores, ties) - 1).astype(np.int32))
        logged.append(scores[:, 0, 0].copy())
    counts, logged = np.concatenate(counts), np.concatenate(logged)
    result = contexts.select([*KEYS, "user_id", "video_id"]).with_columns(pl.Series("count_eu_raw_history", counts[:, 0]),
                                                                         pl.Series("pred_eu_raw_history", logged))
    check = {}
    if pilot:
        check, full_r, kept_r = _pilot_check(contexts, counts, score_ids, pool_ids, kept_ids, ["rank_eu_raw_history"])
        result = result.with_columns(pl.Series("rank_eu_raw_history_full_direct", full_r[:, 0]),
                                     pl.Series("rank_eu_raw_history_kept_direct", kept_r[:, 0]))
    audit = {"status": "complete" if not pilot else "pilot", "code_version": CODE_VERSION, "shard": shard,
             "covered_source_rows": source_rows, "contexts_before_drop": before, "dropped_logged_excluded": int(drop.sum()),
             "rows": result.height, "excluded_items": int(len(excluded_ids)), "kept_items": int(len(kept_ids)),
             "max_logged_feature_difference": max_err, "count_max": int(counts.max()) if len(counts) else 0, "pilot_check": check,
             "model_sha256": model_sha256, "canonicalization": canonical_audit, "context_history": context_audit,
             "preprocessing_seconds": pre_seconds, "seconds": time.time() - started, "gpu": torch.cuda.get_device_name(device)}
    _write(result, audit, part_path, audit_path)
    return audit
