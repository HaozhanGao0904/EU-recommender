"""Replay historical state to score alternative videos at random-log contexts.

Hypothetical candidates are queries only: none can update the recorded history.
The existing pre/post target files are read to reconstruct past state; models
and all earlier artifacts are left unchanged.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numba as nb
import numpy as np
import polars as pl
import pyarrow.parquet as pq

import kuairand_post_random_eu_features as existing
from kuairand_eu_mlp import BELIEF_PROBABILITY_COLUMNS
from kuairand_preperiod_context import construct_context_arrays
from kuairand_preperiod_history import (
    _add_block_ids,
    _make_row_signals,
    compute_author_window_start_blocks,
)


CODE_VERSION = 2
KEYS = ["source_file", "source_row_index"]
CANDIDATE_HISTORY = [
    "hist_user_cat1_ema_long_view", "hist_has_cat1_history", "hist_cat1_recency",
    "hist_has_author_history", "hist_author_recency", "belief_category_rank",
]


@nb.njit(cache=True)
def _post_pair_ema(users, entities, signals, alpha):
    """EMA after each real pair event, using the original initialization rule."""
    output = np.zeros(len(users), dtype=np.float32)
    last_user = -1
    last_entity = -1
    state = 0.0
    initialized = False
    for j in range(len(users)):
        if j == 0 or users[j] != last_user or entities[j] != last_entity:
            state = 0.0
            initialized = False
            last_user = users[j]
            last_entity = entities[j]
        if np.isfinite(signals[j]):
            if initialized:
                state = alpha * signals[j] + (1.0 - alpha) * state
            else:
                state = signals[j]
                initialized = True
        output[j] = state
    return output


def _query_pair_histories(
    canonical: pl.DataFrame,
    context: pl.DataFrame,
    candidates: pl.DataFrame,
    repeated_context_positions: np.ndarray,
) -> dict[str, np.ndarray]:
    """Look up candidate categories and authors strictly before the context."""
    timeline = _add_block_ids(_make_row_signals(canonical))
    categories = (
        timeline.filter(pl.col("i_cat_level1_id") > 0)
        .group_by(["_block_id", "user_id", "time_ms", "i_cat_level1_id"])
        .agg(pl.col("_sig_long_view").mean().alias("_pair_signal"))
        .sort(["user_id", "i_cat_level1_id", "time_ms"])
    )
    post_ema = _post_pair_ema(
        categories["user_id"].to_numpy().astype(np.int64),
        categories["i_cat_level1_id"].to_numpy().astype(np.int64),
        categories["_pair_signal"].to_numpy().astype(np.float64),
        existing.HISTORY_ALPHA,
    )
    category_state = categories.select(
        ["user_id", "i_cat_level1_id", pl.col("time_ms").alias("_last_cat_time")]
    ).with_columns(pl.Series("_post_ema", post_ema))
    queries = candidates.select(["user_id", "time_ms", "i_cat_level1_id", "i_author_id"])
    queries = queries.with_row_index("_query_row")
    category_queries = (
        queries.sort(["user_id", "i_cat_level1_id", "time_ms"])
        .join_asof(
            category_state,
            left_on="time_ms", right_on="_last_cat_time",
            by=["user_id", "i_cat_level1_id"],
            strategy="backward", allow_exact_matches=False, check_sortedness=False,
        )
        .sort("_query_row")
    )
    cat_has = category_queries["_last_cat_time"].is_not_null().to_numpy()
    cat_last = category_queries["_last_cat_time"].fill_null(0).to_numpy()
    times = candidates["time_ms"].to_numpy()
    cat_recency = np.where(cat_has, np.log1p(np.maximum(times - cat_last, 0) / 3_600_000.0), 0)
    cat_ema = category_queries["_post_ema"].fill_null(0).to_numpy()

    author_state = (
        timeline.filter(pl.col("i_author_id") > 0)
        .select(["user_id", "i_author_id", "time_ms", "_block_id"])
        .unique(subset=["_block_id", "i_author_id"])
        .rename({"time_ms": "_last_author_time", "_block_id": "_last_author_block"})
        .sort(["user_id", "i_author_id", "_last_author_time"])
    )
    author_queries = (
        queries.sort(["user_id", "i_author_id", "time_ms"])
        .join_asof(
            author_state,
            left_on="time_ms", right_on="_last_author_time",
            by=["user_id", "i_author_id"],
            strategy="backward", allow_exact_matches=False, check_sortedness=False,
        )
        .sort("_query_row")
    )
    blocks = timeline.group_by("_block_id").agg(
        pl.col("user_id").first(), pl.len().alias("_block_row_count")
    ).sort("_block_id")
    starts = compute_author_window_start_blocks(
        blocks["user_id"].to_numpy().astype(np.int64),
        blocks["_block_row_count"].to_numpy().astype(np.int64),
        existing.AUTHOR_WINDOW_RECOMMENDATIONS,
    )
    query_blocks = context["_block_id"].to_numpy()[repeated_context_positions]
    last_author_block = author_queries["_last_author_block"].fill_null(-1).to_numpy()
    author_has = last_author_block >= starts[query_blocks]
    last_author_time = author_queries["_last_author_time"].fill_null(0).to_numpy()
    author_recency = np.where(
        author_has,
        np.log1p(np.maximum(times - last_author_time, 0) / 3_600_000.0),
        0,
    )
    probability = context.select(BELIEF_PROBABILITY_COLUMNS).to_numpy()[repeated_context_positions]
    cat = candidates["i_cat_level1_id"].to_numpy().astype(np.int64)
    selected = probability[np.arange(len(cat)), cat]
    known = probability[:, 1:]
    rank = 1 + (known > selected[:, None]).sum(axis=1) + 0.5 * (
        (known == selected[:, None]).sum(axis=1) - 1
    )
    return {
        "hist_user_cat1_ema_long_view": cat_ema.astype(np.float32),
        "hist_has_cat1_history": cat_has.astype(np.int8),
        "hist_cat1_recency": cat_recency.astype(np.float32),
        "hist_has_author_history": author_has.astype(np.int8),
        "hist_author_recency": author_recency.astype(np.float32),
        "belief_category_rank": rank.astype(np.float32),
    }


def _assert_features_equal(left: pl.DataFrame, right: pl.DataFrame, columns: list[str], label: str) -> float:
    """Assert that two frames agree on the given columns (within 2e-6) and return the largest absolute difference."""
    maximum = 0.0
    for column in columns:
        a, b = left[column].to_numpy(), right[column].to_numpy()
        if not np.allclose(a, b, rtol=2e-6, atol=2e-6, equal_nan=False):
            difference = float(np.max(np.abs(a.astype(float) - b.astype(float))))
            raise AssertionError(f"{label}: feature {column} differs by {difference}")
        maximum = max(maximum, float(np.max(np.abs(a.astype(float) - b.astype(float)))))
    return maximum


def _feature_fingerprint(config, sample, pool, candidate_ids, code_version):
    """Hash the sample, candidates, pool, inputs and code version that define a candidate-feature build."""
    digest = hashlib.sha256()
    digest.update(str(code_version).encode())
    digest.update(sample.sort("context_id").select(KEYS + ["user_id", "video_id", "time_ms"]).write_json().encode())
    digest.update(np.ascontiguousarray(candidate_ids).tobytes())
    digest.update(pool.sort("video_id").write_json().encode())
    for path in [config.preperiod_targets_path, config.postperiod_targets_path]:
        digest.update(f"{path}:{path.stat().st_size}:{path.stat().st_mtime_ns}".encode())
    return digest.hexdigest()[:20]


def _verified_context_cache(root, sample, pool, config, feature_columns):
    """Accept old actual-candidate inputs only for the identical experiment rows."""
    root = Path(root).resolve()
    manifest_path = root / "candidate_features" / "run_summary.json"
    if not (root / "_SUCCESS").is_file() or not manifest_path.is_file():
        raise FileNotFoundError("The context-reuse experiment is not complete")
    manifest = json.loads(manifest_path.read_text())
    old_sample = pl.read_parquet(root / "sample_rows.parquet")
    identity = ["context_id", *KEYS, "user_id", "video_id", "time_ms", "date", "hourmin", "tab"]
    if not sample.sort("context_id").select(identity).equals(old_sample.sort("context_id").select(identity)):
        raise AssertionError("Cached context reuse requires exactly the same sampled observations")
    old_pool = pl.read_parquet(root / "candidate_pool.parquet")
    if not pool.sort("video_id").equals(old_pool.sort("video_id")):
        raise AssertionError("The cached and requested item pools differ")
    old_ids = np.load(root / "candidate_video_ids.npy", mmap_mode="r")
    expected = _feature_fingerprint(config, old_sample, old_pool, old_ids, manifest["code_version"])
    if expected != manifest["fingerprint"] or manifest["feature_columns"] != feature_columns:
        raise AssertionError("Cached context features have different history inputs or model columns")
    return root / "candidate_features" / "parts", manifest["fingerprint"]


def _prepare_part(
    config, selected: pl.DataFrame, pool: pl.DataFrame, candidate_ids: np.ndarray,
    lookup, feature_columns: list[str], prior_feature_path: Path,
    cached_context_path: Path | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Rebuild the history state of the selected users and compute features for every candidate at each context.

    Checks that the rebuilt logged candidate matches its stored features and that all candidate features are finite.
    Returns the candidate frame and an audit.
    """
    lower, upper = int(selected["user_id"].min()), int(selected["user_id"].max())
    canonical, canonical_audit = existing.load_canonical_timeline(config, lower, upper, lookup)
    canonical = canonical.filter(pl.col("user_id").is_in(selected["user_id"].unique()))
    if cached_context_path is None:
        context, dynamic_audit = existing.construct_target_history_and_belief(canonical, selected)
    else:
        cached = (
            pl.scan_parquet(cached_context_path)
            .filter(pl.col("candidate_index") == 0)
            .select(["context_id", pl.col("video_id").alias("_cached_video"), *feature_columns])
            .collect()
        )
        context = selected.drop([c for c in feature_columns if c in selected.columns]).join(
            cached, on="context_id", how="left", validate="1:1",
        )
        if context["_cached_video"].null_count() or not (context["video_id"] == context["_cached_video"]).all():
            raise AssertionError("Cached actual-video features do not match the selected contexts")
        block_map = _add_block_ids(canonical).select(["user_id", "time_ms", "_block_id"]).unique(["user_id", "time_ms"])
        context = context.join(block_map, on=["user_id", "time_ms"], how="left", validate="m:1")
        if context["_block_id"].null_count():
            raise AssertionError("A cached context does not map to the canonical timeline")
        dynamic_audit = {"source": "verified previous actual-candidate inputs", "cached_contexts": context.height}
    context = context.sort("context_id")
    arrays, _ = construct_context_arrays(context["time_ms"].to_numpy(), context["tab"].to_numpy())
    context = context.with_columns([pl.Series(c, v) for c, v in arrays.items()])
    context_ids = context["context_id"].to_numpy().astype(np.int64)
    ids = candidate_ids[context_ids]
    if not np.array_equal(ids[:, 0], context["video_id"].to_numpy()):
        raise AssertionError("Candidate zero is not the actually logged video")
    k = ids.shape[1]
    repeated = np.repeat(np.arange(context.height), k)
    candidates = context[repeated]
    sorted_pool = pool.sort("video_id")
    pool_ids = sorted_pool["video_id"].to_numpy()
    positions = np.searchsorted(pool_ids, ids.ravel())
    if np.any(positions >= len(pool_ids)) or not np.array_equal(pool_ids[positions], ids.ravel()):
        raise AssertionError("A candidate is outside the supplied pool")
    item_columns = [c for c in sorted_pool.columns if c.startswith("i_")]
    candidates = candidates.with_columns([
        pl.Series("video_id", ids.ravel()),
        pl.Series("candidate_index", np.tile(np.arange(k, dtype=np.int16), context.height)),
        *[pl.Series(c, sorted_pool[c].to_numpy()[positions]) for c in item_columns],
    ])
    histories = _query_pair_histories(canonical, context, candidates, repeated)
    candidates = candidates.with_columns([pl.Series(c, v) for c, v in histories.items()])
    actual = candidates.filter(pl.col("candidate_index") == 0)
    actual_error = _assert_features_equal(actual, context, feature_columns, "Replayed actual candidate")
    prior = pl.read_parquet(prior_feature_path, columns=KEYS + feature_columns)
    overlap = context.select(KEYS + feature_columns).join(prior, on=KEYS, how="inner", suffix="_prior")
    prior_error = 0.0
    if overlap.height:
        right = overlap.select([pl.col(c + "_prior").alias(c) for c in feature_columns])
        prior_error = _assert_features_equal(overlap, right, feature_columns, "Stored Notebook 12 overlap")
    result = candidates.select(["context_id", "candidate_index", "video_id", *feature_columns])
    for c in feature_columns:
        if result[c].null_count() or not np.isfinite(result[c].to_numpy()).all():
            raise AssertionError(f"Candidate feature is missing/nonfinite: {c}")
    return result, {
        "contexts": context.height, "rows": result.height,
        "candidate_zero_maximum_feature_difference": actual_error,
        "notebook12_overlap_rows": overlap.height,
        "notebook12_maximum_feature_difference": prior_error,
        "canonicalization": canonical_audit, "dynamic_features": dynamic_audit,
    }


def prepare_candidates(
    project_root: Path, sample: pl.DataFrame, pool: pl.DataFrame,
    candidate_ids: np.ndarray, output_root: Path,
    reuse_context_root: Path | None = None,
) -> dict[str, Any]:
    """Write candidate features; all current-outcome filters are prohibited."""
    project_root, output_root = Path(project_root).resolve(), Path(output_root).resolve()
    if not np.array_equal(np.sort(sample["context_id"].to_numpy()), np.arange(sample.height)):
        raise AssertionError("context_id must index exactly 0,...,N-1")
    if candidate_ids.shape[0] != sample.height or candidate_ids.shape[1] < 2:
        raise AssertionError("Invalid candidate matrix dimensions")
    if not (sample["is_rand"] == 1).all():
        raise AssertionError("Only randomized exposure contexts can be used")
    if not (pool["i_cat_level1_id"] > 0).all():
        raise AssertionError("Pool must be restricted by known category, independently of outcomes")
    destination = output_root / "candidate_features"
    parts_root, audits_root = destination / "parts", destination / "part_audits"
    parts_root.mkdir(parents=True, exist_ok=True)
    audits_root.mkdir(parents=True, exist_ok=True)
    config = existing.PostRandomFeatureConfig(project_root, "full", destination)
    contract = existing.load_model_feature_contract(config)
    feature_columns = existing.model_feature_columns(contract)
    lookup = existing.VideoHistoryLookup(config)
    fingerprint = _feature_fingerprint(config, sample, pool, candidate_ids, CODE_VERSION)
    cached_parts, reused_fingerprint = None, None
    if reuse_context_root is not None:
        cached_parts, reused_fingerprint = _verified_context_cache(reuse_context_root, sample, pool, config, feature_columns)
    original_root = project_root / "processed_data_KuaiRand" / "kuairand_post_random_eu_features_v1" / "parts"
    original_parts = sorted(original_root.glob("part-*.parquet"))
    if len(original_parts) != 128:
        raise AssertionError("Expected the existing 128 feature partitions")
    bounds = [int(pl.scan_parquet(p).select(pl.col("user_id").max()).collect().item()) for p in original_parts]
    bounds[-1] = max(bounds[-1], int(sample["user_id"].max()))
    user_shards = np.searchsorted(np.asarray(bounds), sample["user_id"].to_numpy(), side="left")
    sample = sample.with_columns(pl.Series("_ope_shard", user_shards))
    all_audits, paths = [], []
    start = time.time()
    for index, original_path in enumerate(original_parts):
        selected = sample.filter(pl.col("_ope_shard") == index).drop("_ope_shard")
        if selected.is_empty():
            continue
        path, audit_path = parts_root / original_path.name, audits_root / (original_path.stem + ".json")
        expected = selected.height * candidate_ids.shape[1]
        if path.is_file() and audit_path.is_file():
            audit = json.loads(audit_path.read_text())
            if audit.get("fingerprint") == fingerprint and pq.ParquetFile(path).metadata.num_rows == expected:
                paths.append(str(path)); all_audits.append(audit)
                print(f"Candidate features {index+1}/128: cached {selected.height:,} contexts", flush=True)
                continue
        part_start = time.time()
        cached_path = None if cached_parts is None else cached_parts / original_path.name
        result, audit = _prepare_part(config, selected, pool, candidate_ids, lookup, feature_columns, original_path, cached_path)
        if result.height != expected:
            raise AssertionError("Candidate feature row count changed")
        temporary = path.with_suffix(".building.parquet")
        result.write_parquet(temporary, compression="snappy")
        temporary.replace(path)
        audit.update({"fingerprint": fingerprint, "part": path.name, "seconds": time.time()-part_start})
        existing.atomic_json(audit_path, audit)
        paths.append(str(path)); all_audits.append(audit)
        print(f"Candidate features {index+1}/128: {selected.height:,} contexts in {audit['seconds']:.1f}s", flush=True)
    manifest = {
        "status": "complete", "fingerprint": fingerprint, "code_version": CODE_VERSION,
        "contexts": sample.height, "k": candidate_ids.shape[1], "candidate_rows": int(candidate_ids.size),
        "parts": paths, "feature_columns": feature_columns, "part_audits": all_audits,
        "preperiod_targets_read_for_past_state_only": True, "rankers_retrained": False,
        "hypothetical_candidates_update_history": False,
        "reused_context_feature_fingerprint": reused_fingerprint,
        "seconds": time.time()-start,
    }
    if sum(a["rows"] for a in all_audits) != candidate_ids.size:
        raise AssertionError("Some sampled contexts were not prepared")
    existing.atomic_json(destination / "run_summary.json", manifest)
    (destination / "_SUCCESS").write_text("complete\n")
    return manifest
