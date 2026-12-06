"""Full-catalog scoring with EU, completion, video score and the three baselines.

Generated from kuairand_full_catalog_worker.py with these changes only:
  * scores come from baseline_scoring.score_candidates_with_baselines, which
    reproduces the original three columns and appends D2Q (quantile), D2Q (watch time), WTG and PDA;
  * rank/score columns gain rank_<baseline> / pred_<baseline> for the selected baselines;
  * the frozen score-gold check covers the original three score columns;
  * the shard audit records the baseline checkpoints.
"""

from __future__ import annotations

import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

import kuairand_eu_mlp as eu
import kuairand_post_random_eu_features as features
import kuairand_post_random_rank_predictions as ranking
from kuairand_best_of_k_candidate_features import (
    CANDIDATE_HISTORY, _assert_features_equal, _query_pair_histories,
)
from kuairand_best_of_k_evaluation import _logged_candidate_ranks
from kuairand_preperiod_context import construct_context_arrays
from kuairand_topq_cloud_worker import PairHistoryState
import baseline_scoring as bs


CODE_VERSION = 101  # baseline-extended worker
OUTCOMES = ["is_like", "is_hate", "is_follow", "is_forward"]
BASE_RANK_COLUMNS = ["rank_eu", "rank_completion", "rank_video_score"]  # baseline columns are appended per run
BASE_SCORE_COLUMNS = ["pred_eu", "pred_y_complete", "pred_video_score"]
GOLD_COLUMNS = ["pred_eu", "pred_y_complete", "pred_video_score"]
KEYS = ["source_file", "source_row_index"]
_MODEL_CACHE: dict[str, tuple] = {}


def _sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in 8 MB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _model_row_validity(frame: pl.DataFrame, contract: dict) -> tuple[np.ndarray, np.ndarray]:
    """Assign the first concrete input error without requiring response values."""
    reasons = np.full(frame.height, "", dtype=object)
    for name in eu._feature_columns(contract):
        if name not in frame.columns:
            reasons[reasons == ""] = f"missing_feature_column:{name}"
            continue
        values = frame[name].to_numpy()
        valid = np.isfinite(values)
        if name in contract["binary_features"]:
            valid &= np.isin(values, [0, 1])
        elif name in contract["categorical_cardinalities"]:
            valid &= (values >= 0) & (values < int(contract["categorical_cardinalities"][name]))
            valid &= values == np.floor(values)
        reasons[(reasons == "") & ~valid] = f"invalid_feature:{name}"
    return reasons == "", reasons


def _tie_priorities(context_ids: np.ndarray, video_ids: np.ndarray, seed: int) -> np.ndarray:
    """Stateless keys depend on context/video identity, never logged position."""
    with np.errstate(over="ignore"):
        value = (
            np.asarray(context_ids, dtype=np.uint64)[:, None] * np.uint64(0xD6E8FEB86659FD93)
            ^ np.asarray(video_ids, dtype=np.uint64)
            ^ np.uint64(seed)
        )
        value = value + np.uint64(0x9E3779B97F4A7C15)
        value = (value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        value ^= value >> np.uint64(31)
    return (value >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))


def _replace_items(contexts: pl.DataFrame, pool: pl.DataFrame, ids: np.ndarray) -> tuple[pl.DataFrame, np.ndarray]:
    """Repeat each context once per candidate id and replace the video columns with those of the candidate videos.

    Returns:
        (candidate frame, index of the context of each candidate row).
    """
    repeated = np.repeat(np.arange(contexts.height), ids.shape[1])
    positions = np.searchsorted(pool["video_id"].to_numpy(), ids.ravel())
    if np.any(positions >= pool.height) or not np.array_equal(pool["video_id"].to_numpy()[positions], ids.ravel()):
        raise AssertionError("Counterfactual candidate is outside the fixed catalog")
    frame = contexts[repeated].with_columns(
        pl.Series("video_id", ids.ravel()),
        *[pl.Series(name, pool[name].to_numpy()[positions]) for name in pool.columns if name.startswith("i_")],
    )
    return frame, repeated


def make_full_candidates(contexts: pl.DataFrame, pool: pl.DataFrame, pair_state: PairHistoryState,
                         feature_columns: list[str], seed: int) -> tuple[pl.DataFrame, np.ndarray, float]:
    """Build one candidate row per (context, catalog video), with pair-history features as of the context's time.

    Returns:
        (candidate feature frame, tie-breaking keys, largest feature difference between the rebuilt logged candidate
        and its original context row).
    """
    pool_ids = pool["video_id"].to_numpy()
    logged = contexts["video_id"].to_numpy()
    positions = np.searchsorted(pool_ids, logged)
    if np.any(positions >= len(pool_ids)) or not np.array_equal(pool_ids[positions], logged):
        raise AssertionError("Logged video is absent from the fixed catalog")
    # Enumerate each video exactly once. A swap places the logged video at
    # column zero for the established rank helper; no candidate sampling occurs.
    ids = np.broadcast_to(pool_ids, (contexts.height, len(pool_ids))).copy()
    ids[np.arange(contexts.height), positions] = pool_ids[0]
    ids[:, 0] = logged
    candidates, repeated = _replace_items(contexts, pool, ids)
    replacements = pair_state.query(contexts, candidates, repeated)
    candidates = candidates.with_columns(*[pl.Series(name, value) for name, value in replacements.items()])
    actual = candidates[np.arange(contexts.height) * pool.height]
    maximum = _assert_features_equal(actual, contexts, feature_columns, "Full-catalog logged-video reconstruction")
    fixed = [name for name in feature_columns if not name.startswith("i_") and name not in CANDIDATE_HISTORY]
    _assert_features_equal(candidates, contexts[repeated], fixed, "Protected user/context features")
    ties = _tie_priorities(contexts["source_row_index"].to_numpy(), ids, seed)
    return candidates.select(feature_columns), ties, maximum


def audit_counterfactual_features(canonical: pl.DataFrame, contexts: pl.DataFrame,
                                  pool: pl.DataFrame, pair_state: PairHistoryState,
                                  feature_columns: list[str]) -> dict:
    """Independently compare indexed pair queries with slow as-of replay."""
    positions = np.unique(np.linspace(0, contexts.height - 1, min(8, contexts.height), dtype=np.int64))
    queries = contexts[positions]
    chosen = pool.unique("i_cat_level1_id", keep="first").sort("video_id")
    extras = pool[np.unique(np.linspace(0, pool.height - 1, min(12, pool.height), dtype=np.int64))]
    selections = [chosen, extras]
    # Deliberately exercise authors present in the real recorded past too.
    for row in queries.select(["user_id", "time_ms"]).iter_rows(named=True):
        previous_authors = canonical.filter(
            (pl.col("user_id") == row["user_id"]) & (pl.col("time_ms") < row["time_ms"])
        )["i_author_id"].unique()
        matched = pool.filter(pl.col("i_author_id").is_in(previous_authors.implode())).head(2)
        if matched.height:
            selections.append(matched)
    chosen = pl.concat(selections).unique("video_id").sort("video_id")
    ids = np.broadcast_to(chosen["video_id"].to_numpy(), (queries.height, chosen.height)).copy()
    candidates, repeated = _replace_items(queries, pool, ids)
    fast = pair_state.query(queries, candidates, repeated)
    slow = _query_pair_histories(canonical, queries, candidates, repeated)
    fast_frame = candidates.with_columns(*[pl.Series(name, value) for name, value in fast.items()])
    slow_frame = candidates.with_columns(*[pl.Series(name, value) for name, value in slow.items()])
    maxima = {}
    for name in CANDIDATE_HISTORY:
        maxima[name] = _assert_features_equal(fast_frame, slow_frame, [name], "Independent counterfactual as-of replay")
    protected = [name for name in feature_columns if not name.startswith("i_") and name not in CANDIDATE_HISTORY]
    protected_error = _assert_features_equal(fast_frame, queries[repeated], protected, "Independent audit protected context")
    return {
        "status": "passed", "rows": queries.height * chosen.height,
        "max_abs_difference": max([protected_error, *maxima.values()]),
        "contexts": queries.height, "candidate_videos": chosen.height,
        "candidate_categories": chosen["i_cat_level1_id"].n_unique(),
        "candidate_authors": chosen["i_author_id"].n_unique(),
        "maximum_absolute_difference": maxima, "protected_context_max_difference": protected_error,
        "category_history_present": int(np.sum(fast["hist_has_cat1_history"])),
        "category_history_absent": int(np.sum(fast["hist_has_cat1_history"] == 0)),
        "author_history_present": int(np.sum(fast["hist_has_author_history"])),
        "author_history_absent": int(np.sum(fast["hist_has_author_history"] == 0)),
        "reference": "Independent Polars backward as-of joins, exact timestamp excluded",
    }


def _models(project_root: Path, output_root: Path, fingerprint: str, digest: str) -> tuple:
    """Load (once per process) the scoring models on CUDA, checking that the EU checkpoint is the selected one."""
    cache_key = f"{project_root}:{fingerprint}:{digest}:cuda"
    if cache_key not in _MODEL_CACHE:
        config = ranking.RankingConfig(project_root, "full", output_root, device_request="cuda")
        checkpoint = config.eu_model_root / "model/best_model.pt"
        if _sha256(checkpoint) != digest:
            raise AssertionError("Staged EU checkpoint is not the selected best model")
        resources = ranking.load_contracts(config, expected_eu_fingerprint=fingerprint)
        if not torch.cuda.is_available():
            raise RuntimeError("Full-catalog scoring requires a CUDA GPU")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        _MODEL_CACHE[cache_key] = (resources, *ranking.load_models(config, resources))
    return _MODEL_CACHE[cache_key]


def process_full_catalog_shard(project_root: Path, shard_index: int, total_shards: int,
                               output_root: Path, model_fingerprint: str, model_sha256: str,
                               batch_contexts: int = 16, seed: int = 20261104,
                               lower_user: int | None = None, upper_user: int | None = None,
                               max_contexts: int = 0, pilot: bool = False) -> dict[str, Any]:
    """Score the full fixed catalog in every random-log context of one user shard and write the logged video's rank
    under each ranker (EU, completion, video score and the baselines), with its outcomes.

    Checks the rebuilt logged-candidate features and, where available, the frozen score gold. Returns the shard audit.
    """
    started = time.time()
    project_root, output_root = Path(project_root), Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    if lower_user is None or upper_user is None:
        config = json.loads((output_root / "experiment_contract.json").read_text())
        shard = config["shards"][shard_index]
        lower_user, upper_user = int(shard["lower_user"]), int(shard["upper_user"])
    if not 0 <= shard_index < total_shards or batch_contexts < 1 or lower_user > upper_user:
        raise ValueError("Invalid full-catalog shard specification")
    for name in ["rank_parts", "part_audits", "excluded_parts"]:
        (output_root / name).mkdir(exist_ok=True)
    part_path = output_root / "rank_parts" / f"part-{shard_index:04d}.parquet"
    audit_path = output_root / "part_audits" / f"part-{shard_index:04d}.json"
    signature = {
        "code_version": CODE_VERSION, "shard_index": shard_index, "total_shards": total_shards,
        "lower_user": lower_user, "upper_user": upper_user, "seed": seed,
        "max_contexts": max_contexts, "pilot": pilot,
        "model_fingerprint": model_fingerprint, "model_sha256": model_sha256,
    }
    source_path = features.PostRandomFeatureConfig(project_root, "full", output_root).random_static_path
    pool_path = project_root / "validation/candidate_pool.parquet"
    signature["source_static_bytes"] = source_path.stat().st_size
    signature["source_static_mtime_ns"] = source_path.stat().st_mtime_ns
    signature["candidate_pool_sha256"] = _sha256(pool_path) if pool_path.is_file() else None
    if part_path.exists() and audit_path.exists():
        prior = json.loads(audit_path.read_text())
        if prior.get("signature") == signature and prior.get("status") == "complete":
            return {**prior, "reused": True}
    feature_config = features.PostRandomFeatureConfig(project_root, "full", output_root)
    raw = pl.read_parquet(feature_config.random_static_path)
    item_columns = [name for name in raw.columns if name.startswith("i_")]
    pool = pl.read_parquet(pool_path) if pool_path.is_file() else raw.select(["video_id", *item_columns]).unique("video_id").filter(pl.col("i_cat_level1_id") > 0)
    pool = pool.sort("video_id")
    if pool["video_id"].n_unique() != pool.height or not (pool["i_cat_level1_id"] > 0).all():
        raise AssertionError("Candidate catalog must have unique IDs and known level-1 categories")
    selected = raw.filter(pl.col("user_id").is_between(lower_user, upper_user) & (pl.col("i_cat_level1_id") > 0)).sort("source_row_index")
    if max_contexts:
        selected = selected.head(max_contexts)
    del raw
    if selected.is_empty():
        raise ValueError("No eligible random contexts in the requested user range")
    if not (selected["is_rand"] == 1).all() or selected["source_kind"].unique().to_list() != ["random"]:
        raise AssertionError("Only actual random exposures may be evaluation contexts")
    for outcome in OUTCOMES:
        if selected[outcome].null_count() or not selected[outcome].is_in([0, 1]).all() or not (selected[f"mask_{outcome}"] == 1).all():
            raise AssertionError(f"Invalid outcome label in staged cohort: {outcome}")
    source_rows = selected.height
    selected = selected.with_columns(pl.col("source_row_index").alias("context_id"))
    lookup = features.VideoHistoryLookup(feature_config)
    canonical, canonical_audit = features.load_canonical_timeline(feature_config, lower_user, upper_user, lookup)
    if max_contexts:
        canonical = canonical.filter(pl.col("user_id").is_in(selected["user_id"].unique()))
    # Corrupt/conflicting timeline joins fail closed in the original routine.
    contexts, context_audit = features.construct_target_history_and_belief(canonical, selected)
    contexts = contexts.sort("source_row_index")
    arrays, _ = construct_context_arrays(contexts["time_ms"].to_numpy(), contexts["tab"].to_numpy())
    contexts = contexts.with_columns(*[pl.Series(name, value) for name, value in arrays.items()])
    models = _models(project_root, output_root, model_fingerprint, model_sha256)
    baselines = bs.load_baselines(project_root, models)
    rank_columns = [*BASE_RANK_COLUMNS, *[f"rank_{n}" for n in baselines["columns"]]]
    score_columns = [*BASE_SCORE_COLUMNS, *[f"pred_{n}" for n in baselines["columns"]]]
    contract = models[0]["eu_spec"]["feature_contract"]
    feature_columns = eu._feature_columns(contract)
    valid, reasons = _model_row_validity(contexts, contract)
    excluded = contexts.filter(pl.Series(~valid)).select([*KEYS, "user_id", "video_id", "time_ms"]).with_columns(pl.Series("exclusion_reason", reasons[~valid], dtype=pl.String))
    excluded.write_parquet(output_root / "excluded_parts" / f"part-{shard_index:04d}.parquet")
    contexts = contexts.filter(pl.Series(valid))
    if contexts.is_empty():
        raise ValueError("Every reconstructed context has invalid model inputs; see exclusion ledger")
    feature_gold_audit = {"overlap_rows": 0, "maximum_absolute_difference": None}
    feature_gold_path = project_root / "validation/feature_gold.parquet"
    if feature_gold_path.is_file():
        golden = pl.read_parquet(feature_gold_path)
        overlap = contexts.select([*KEYS, *feature_columns]).join(golden.select([*KEYS, *feature_columns]), on=KEYS, how="inner", validate="1:1", suffix="_gold")
        if overlap.height:
            reference = overlap.select([pl.col(name + "_gold").alias(name) for name in feature_columns])
            error = _assert_features_equal(overlap, reference, feature_columns, "Stored original-feature gold")
            feature_gold_audit = {"overlap_rows": overlap.height, "maximum_absolute_difference": error}
    pair_state = PairHistoryState(canonical)
    pair_audit = audit_counterfactual_features(canonical, contexts, pool, pair_state, feature_columns) if pilot else {"performed": False}
    del canonical, lookup
    gc.collect()
    preprocessing_seconds = time.time() - started
    rank_arrays, actual_scores = [], []
    feature_seconds, inference_seconds = 0.0, 0.0
    max_feature_error = 0.0
    for start in range(0, contexts.height, batch_contexts):
        batch = contexts.slice(start, batch_contexts)
        tick = time.time()
        candidates, tie_keys, error = make_full_candidates(batch, pool, pair_state, feature_columns, seed)
        max_feature_error = max(max_feature_error, error)
        feature_seconds += time.time() - tick
        tick = time.time()
        scores = bs.score_candidates_with_baselines(candidates, models, baselines).reshape(batch.height, pool.height, len(rank_columns))
        ranks = _logged_candidate_ranks(scores, tie_keys)
        inference_seconds += time.time() - tick
        rank_arrays.append(ranks.astype(np.int32))
        actual_scores.append(scores[:, 0].copy())
        if start % (16 * batch_contexts) == 0:
            print(f"Shard {shard_index}: full-catalog scored {min(start + batch.height, contexts.height):,}/{contexts.height:,} contexts", flush=True)
    ranks, original_scores = np.concatenate(rank_arrays), np.concatenate(actual_scores)
    if not np.isfinite(original_scores).all() or np.any((ranks < 1) | (ranks > pool.height)):
        raise AssertionError("Invalid logged scores or catalog ranks")
    keep = ["context_id", *KEYS, "user_id", "video_id", "time_ms", "date", "hourmin", *OUTCOMES]
    result = contexts.select(keep).with_columns(
        *[pl.Series(name, ranks[:, j]) for j, name in enumerate(rank_columns)],
        *[pl.Series(name, original_scores[:, j]) for j, name in enumerate(score_columns)],
    )
    score_gold_audit = {"overlap_rows": 0, "maximum_absolute_difference": None}
    score_gold_path = project_root / "validation/score_gold.parquet"
    if score_gold_path.is_file():
        overlap = result.select([*KEYS, *GOLD_COLUMNS]).join(pl.read_parquet(score_gold_path).select([*KEYS, *GOLD_COLUMNS]), on=KEYS, how="inner", validate="1:1", suffix="_gold")
        if overlap.height:
            actual = overlap.select(GOLD_COLUMNS).to_numpy()
            expected = overlap.select([name + "_gold" for name in GOLD_COLUMNS]).to_numpy()
            differences = np.max(np.abs(actual - expected), axis=0)
            if not np.allclose(actual, expected, atol=2e-5, rtol=1e-5):
                raise AssertionError(f"Frozen score gold mismatch: {dict(zip(GOLD_COLUMNS, differences.tolist()))}")
            score_gold_audit = {"overlap_rows": overlap.height, "maximum_absolute_difference": dict(zip(GOLD_COLUMNS, differences.tolist()))}
    temporary = part_path.with_suffix(".building.parquet")
    result.write_parquet(temporary, compression="snappy")
    temporary.replace(part_path)
    device = models[3]
    audit = {
        "status": "complete", "signature": signature, "rows": result.height,
        "staged_source_rows": source_rows, "excluded_dynamic_rows": excluded.height,
        "users": result["user_id"].n_unique(), "total_candidates": pool.height,
        "candidate_rows_scored": result.height * pool.height,
        "pool_video_ids_sha256": hashlib.sha256(pool["video_id"].to_numpy().tobytes()).hexdigest(),
        "outcome_events": {name: int(result[name].sum()) for name in OUTCOMES},
        "nonpositive_play_rows": contexts.filter(~(pl.col("play_time_ms") > 0).fill_null(False)).height,
        "original_candidate_max_feature_difference": max_feature_error,
        "feature_gold": feature_gold_audit, "score_gold": score_gold_audit,
        "paired_counterfactual_audit": pair_audit,
        "counterfactual_audit": pair_audit,
        "device": str(device), "gpu": torch.cuda.get_device_name(device),
        "checkpoints": models[4], "baseline_checkpoints": baselines["describe"], "model_fingerprint": model_fingerprint, "model_sha256": model_sha256,
        "rank_path": str(part_path), "canonicalization": canonical_audit,
        "context_history": context_audit, "preprocessing_seconds": preprocessing_seconds,
        "candidate_feature_seconds": feature_seconds, "scoring_seconds": inference_seconds,
        "seconds": time.time() - started, "reused": False,
        "candidate_definition": "All fixed eligible catalog IDs exactly once; no sampled alternatives",
        "tie_definition": "SplitMix64 hash of source_row_index, video_id and seed, shared by all rankers",
    }
    features.atomic_json(audit_path, audit)
    return audit
