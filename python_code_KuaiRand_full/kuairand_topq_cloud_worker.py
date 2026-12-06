"""Stream candidate scoring for a complete-user OPE shard.

The worker keeps one user-range history in memory, queries its candidate pair
states in small batches, and writes only original-video ranks and labels.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numba as nb
import numpy as np
import polars as pl
import pyarrow as pa
import torch

import kuairand_eu_mlp as eu
import kuairand_multitask_mlp as engagement
import kuairand_post_random_eu_features as features
import kuairand_post_random_rank_predictions as ranking
from kuairand_best_of_k_candidate_features import _assert_features_equal, _post_pair_ema
from kuairand_best_of_k_evaluation import _logged_candidate_ranks
from kuairand_preperiod_context import construct_context_arrays
from kuairand_preperiod_history import _add_block_ids, _make_row_signals, compute_author_window_start_blocks


CODE_VERSION = 2
OUTCOMES = ["is_like", "is_hate", "is_follow", "is_forward"]
RANK_COLUMNS = ["rank_eu", "rank_completion", "rank_video_score"]
_MODEL_CACHE: dict[str, Any] = {}


@nb.njit(cache=True)
def _lookup_pair_state(query_users, query_entities, query_times, query_starts,
                       keys, offsets, times, blocks, states, author_window):
    """For each query (user, entity, time), find the user's last earlier block with that entity and return whether one
    exists, its recency and the running EMA of the pair signal (numba). With `author_window`, only blocks after
    the query's window start count.
    """
    n = len(query_users)
    has = np.zeros(n, dtype=np.int8)
    recency = np.zeros(n, dtype=np.float32)
    ema = np.zeros(n, dtype=np.float32)
    for i in range(n):
        key = (np.int64(query_users[i]) << 32) + np.int64(query_entities[i])
        pair = np.searchsorted(keys, key)
        if pair >= len(keys) or keys[pair] != key:
            continue
        left, right = offsets[pair], offsets[pair + 1]
        position = left + np.searchsorted(times[left:right], query_times[i], side="left") - 1
        if position < left:
            continue
        if author_window and blocks[position] < query_starts[i]:
            continue
        has[i] = 1
        recency[i] = np.log1p((query_times[i] - times[position]) / 3_600_000.0)
        ema[i] = states[position]
    return has, recency, ema


def _pair_index(frame: pl.DataFrame, entity: str, state: np.ndarray | None = None) -> tuple:
    """Index a frame sorted by (user, entity, time) for fast lookups: unique keys, their row offsets, times, block ids
    and (optionally) states. Returns the arrays passed to _lookup_pair_state.
    """
    users = frame["user_id"].to_numpy().astype(np.int64)
    entities = frame[entity].to_numpy().astype(np.int64)
    row_keys = (users << 32) + entities
    starts = np.r_[0, np.flatnonzero(row_keys[1:] != row_keys[:-1]) + 1].astype(np.int64)
    if not len(frame):
        starts = np.empty(0, dtype=np.int64)
    keys = row_keys[starts]
    offsets = np.r_[starts, len(frame)].astype(np.int64)
    return (keys, offsets, frame["time_ms"].to_numpy().astype(np.int64),
            frame["_block_id"].to_numpy().astype(np.int64),
            np.zeros(len(frame), dtype=np.float32) if state is None else state)


class PairHistoryState:
    """One immutable index for all candidate queries in a user shard."""

    def __init__(self, canonical: pl.DataFrame):
        """Build the category history (EMA of long views per user and level-1 category) and the author history from the
        timeline, and the start of each block's author window.
        """
        timeline = _add_block_ids(_make_row_signals(canonical))
        category = (timeline.filter(pl.col("i_cat_level1_id") > 0)
            .group_by(["_block_id", "user_id", "time_ms", "i_cat_level1_id"])
            .agg(pl.col("_sig_long_view").mean().alias("_pair_signal"))
            .sort(["user_id", "i_cat_level1_id", "time_ms"]))
        post = _post_pair_ema(category["user_id"].to_numpy().astype(np.int64),
            category["i_cat_level1_id"].to_numpy().astype(np.int64),
            category["_pair_signal"].to_numpy().astype(np.float64), features.HISTORY_ALPHA)
        self.category = _pair_index(category, "i_cat_level1_id", post)
        authors = (timeline.filter(pl.col("i_author_id") > 0)
            .select(["_block_id", "user_id", "time_ms", "i_author_id"])
            .unique(["_block_id", "i_author_id"])
            .sort(["user_id", "i_author_id", "time_ms"]))
        self.author = _pair_index(authors, "i_author_id")
        blocks = timeline.group_by("_block_id").agg(
            pl.col("user_id").first(), pl.len().alias("_block_row_count")).sort("_block_id")
        self.window_start = compute_author_window_start_blocks(
            blocks["user_id"].to_numpy().astype(np.int64),
            blocks["_block_row_count"].to_numpy().astype(np.int64),
            features.AUTHOR_WINDOW_RECOMMENDATIONS)

    def query(self, contexts: pl.DataFrame, candidates: pl.DataFrame, repeated: np.ndarray) -> dict[str, np.ndarray]:
        """Return the pair-history features of each candidate (category EMA, author history flags and recency) as of its
        context's request time.
        """
        users = candidates["user_id"].to_numpy().astype(np.int64)
        times = candidates["time_ms"].to_numpy().astype(np.int64)
        starts = self.window_start[contexts["_block_id"].to_numpy()[repeated]]
        cat = candidates["i_cat_level1_id"].to_numpy().astype(np.int64)
        author = candidates["i_author_id"].to_numpy().astype(np.int64)
        cat_has, cat_recency, cat_ema = _lookup_pair_state(users, cat, times, starts, *self.category, False)
        author_has, author_recency, _ = _lookup_pair_state(users, author, times, starts, *self.author, True)
        probability = contexts.select(eu.BELIEF_PROBABILITY_COLUMNS).to_numpy()[repeated]
        selected = probability[np.arange(len(cat)), cat]
        known = probability[:, 1:]
        belief_rank = 1 + (known > selected[:, None]).sum(axis=1) + 0.5 * ((known == selected[:, None]).sum(axis=1) - 1)
        return {"hist_user_cat1_ema_long_view": cat_ema,
                "hist_has_cat1_history": cat_has, "hist_cat1_recency": cat_recency,
                "hist_has_author_history": author_has, "hist_author_recency": author_recency,
                "belief_category_rank": belief_rank.astype(np.float32)}


def draw_candidate_ids(logged: np.ndarray, exposure_ids: np.ndarray, pool: np.ndarray,
                       total_candidates: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-exposure RNG makes candidates and ties independent of shard/batch order."""
    if not 2 <= total_candidates <= len(pool):
        raise ValueError("Candidate count must lie between 2 and the pool size")
    positions = np.searchsorted(pool, logged)
    if not np.array_equal(pool[positions], logged):
        raise AssertionError("A logged video is not in the candidate pool")
    ids = np.empty((len(logged), total_candidates), dtype=np.int64)
    tie_keys = np.empty_like(ids, dtype=np.float64)
    ids[:, 0] = logged
    for i in range(len(logged)):
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(exposure_ids[i]), 0]))
        alternatives = rng.choice(len(pool) - 1, total_candidates - 1, replace=False)
        alternatives += alternatives >= positions[i]
        ids[i, 1:] = pool[alternatives]
        tie_keys[i] = np.random.default_rng(np.random.SeedSequence([seed, int(exposure_ids[i]), 1])).random(total_candidates)
    return ids, tie_keys


def make_candidates(contexts: pl.DataFrame, pool: pl.DataFrame, pair_state: PairHistoryState,
                    total_candidates: int, seed: int, feature_columns: list[str]) -> tuple[pl.DataFrame, np.ndarray, float]:
    """Build candidate rows for each context: the logged video plus sampled catalog videos, each with the context's
    features and its own video and pair-history features.

    Returns:
        (candidate feature frame, tie-breaking keys, largest feature difference for the logged candidate).
    """
    pool = pool.sort("video_id")
    pool_ids = pool["video_id"].to_numpy()
    ids, tie_keys = draw_candidate_ids(contexts["video_id"].to_numpy(),
        contexts["source_row_index"].to_numpy(), pool_ids, total_candidates, seed)
    repeated = np.repeat(np.arange(contexts.height), total_candidates)
    candidates = contexts[repeated]
    positions = np.searchsorted(pool_ids, ids.ravel())
    item_columns = [name for name in pool.columns if name.startswith("i_")]
    candidates = candidates.with_columns(pl.Series("video_id", ids.ravel()),
        *[pl.Series(name, pool[name].to_numpy()[positions]) for name in item_columns])
    candidates = candidates.with_columns(*[pl.Series(name, values) for name, values in pair_state.query(contexts, candidates, repeated).items()])
    actual = candidates[np.arange(contexts.height) * total_candidates]
    error = _assert_features_equal(actual, contexts, feature_columns, "Cloud original-candidate features")
    return candidates.select(feature_columns), tie_keys, error


def _models(project_root: Path, output_root: Path, device_request: str) -> tuple:
    """Load (once per process) the EU and engagement models, their contracts and the device."""
    key = f"{project_root}:{device_request}"
    if key not in _MODEL_CACHE:
        config = ranking.RankingConfig(project_root, "full", output_root, device_request=device_request)
        resources = ranking.load_contracts(config)
        if device_request == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("This full worker requires a CUDA GPU")
        torch.set_float32_matmul_precision("highest")
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
        model_objects = ranking.load_models(config, resources)
        _MODEL_CACHE[key] = (resources, *model_objects)
    return _MODEL_CACHE[key]


def score_candidates(frame: pl.DataFrame, model_objects: tuple, batch_rows: int = 65_536) -> np.ndarray:
    """Use the existing exact normalization, encoders, models and head weights."""
    resources, eu_model, engagement_model, device, _ = model_objects
    table = frame.to_arrow()
    zeros = pa.array(np.zeros(frame.height, dtype=np.float32))
    table = table.append_column("EU", zeros)
    for name in engagement.TARGET_COLUMNS + engagement.MASK_COLUMNS:
        table = table.append_column(name, zeros)
    score = np.empty((frame.height, 3), dtype=np.float64)
    weights = np.asarray([resources["head_weights"]["weights_on_raw_probabilities"][h] for h in engagement.TARGET_COLUMNS])
    with torch.inference_mode():
        for start in range(0, frame.height, batch_rows):
            stop = min(start + batch_rows, frame.height)
            chosen = np.arange(start, stop, dtype=np.int64)
            eb = eu._model_batch(table, chosen, resources["eu_spec"]["feature_contract"], resources["eu_statistics"])
            mb = engagement._batch_from_table(table, chosen, resources["engagement_spec"]["feature_contract"], resources["engagement_statistics"])
            out = eu_model(**ranking._move_model_inputs(eb, device)).cpu().numpy()
            prob = torch.sigmoid(engagement_model(**ranking._move_model_inputs(mb, device))).cpu().numpy()
            score[start:stop, 0] = out * resources["eu_statistics"]["target_scale"] + resources["eu_statistics"]["target_center"]
            score[start:stop, 1] = prob[:, engagement.TARGET_COLUMNS.index("y_complete")]
            score[start:stop, 2] = prob.astype(np.float64) @ weights + resources["head_weights"]["score_intercept"]
    if not np.isfinite(score).all():
        raise AssertionError("A candidate score is nonfinite")
    return score


def process_shard(project_root: Path, shard_index: int, total_shards: int, output_root: Path,
                  total_candidates: int = 200, seed: int = 20261104, batch_contexts: int = 256,
                  device_request: str = "cuda", lower_user: int | None = None,
                  upper_user: int | None = None, max_contexts: int = 0) -> dict[str, Any]:
    """Score all known-category random exposures in one complete-user range."""
    started = time.time()
    project_root, output_root = Path(project_root), Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    if lower_user is None or upper_user is None:
        manifest = json.loads((output_root / "experiment_contract.json").read_text())
        shard = manifest["shards"][shard_index]
        lower_user, upper_user = int(shard["lower_user"]), int(shard["upper_user"])
    if not 0 <= shard_index < total_shards or batch_contexts < 1 or lower_user > upper_user:
        raise ValueError("Invalid shard specification")
    rank_root = output_root / "rank_parts"
    audit_root = output_root / "part_audits"
    rank_root.mkdir(exist_ok=True)
    audit_root.mkdir(exist_ok=True)
    part_path = rank_root / f"part-{shard_index:04d}.parquet"
    audit_path = audit_root / f"part-{shard_index:04d}.json"
    signature = {"code_version": CODE_VERSION, "shard_index": shard_index,
        "total_shards": total_shards, "lower_user": lower_user, "upper_user": upper_user,
        "total_candidates": total_candidates, "seed": seed, "max_contexts": max_contexts,
        "device_request": device_request}
    if part_path.exists() and audit_path.exists():
        prior = json.loads(audit_path.read_text())
        if prior.get("signature") == signature and prior.get("status") == "complete":
            return {**prior, "reused": True}
    print(f"Shard {shard_index}: users {lower_user}..{upper_user}; preparing original contexts", flush=True)
    config = features.PostRandomFeatureConfig(project_root, "full", output_root)
    all_random = pl.read_parquet(config.random_static_path)
    item_columns = [c for c in all_random.columns if c.startswith("i_")]
    pool = all_random.select(["video_id", *item_columns]).unique("video_id").filter(pl.col("i_cat_level1_id") > 0).sort("video_id")
    selected = all_random.filter(pl.col("user_id").is_between(lower_user, upper_user) & (pl.col("i_cat_level1_id") > 0)).sort("source_row_index")
    if max_contexts:
        selected = selected.head(max_contexts)
    del all_random
    if selected.is_empty():
        raise ValueError("The requested user range contains no eligible random observations")
    if not (selected["is_rand"] == 1).all() or selected["source_kind"].unique().to_list() != ["random"]:
        raise AssertionError("Evaluation contexts must all be random exposures")
    for outcome in OUTCOMES:
        if selected[outcome].null_count() or not selected[outcome].is_in([0, 1]).all() or not (selected[f"mask_{outcome}"] == 1).all():
            raise AssertionError(f"Invalid outcome label: {outcome}")
    selected = selected.with_columns(pl.col("source_row_index").alias("context_id"))
    lookup = features.VideoHistoryLookup(config)
    canonical, canonical_audit = features.load_canonical_timeline(config, lower_user, upper_user, lookup)
    if max_contexts:
        canonical = canonical.filter(pl.col("user_id").is_in(selected["user_id"].unique()))
    contexts, context_audit = features.construct_target_history_and_belief(canonical, selected)
    contexts = contexts.sort("source_row_index")
    arrays, _ = construct_context_arrays(contexts["time_ms"].to_numpy(), contexts["tab"].to_numpy())
    contexts = contexts.with_columns(*[pl.Series(name, values) for name, values in arrays.items()])
    feature_gold_audit = {"overlap_rows": 0, "maximum_absolute_difference": None}
    feature_gold_path = project_root / "validation" / "feature_gold.parquet"
    if feature_gold_path.is_file():
        feature_contract = features.load_model_feature_contract(config)
        gold_columns = features.model_feature_columns(feature_contract)
        golden = pl.read_parquet(feature_gold_path)
        overlap = contexts.select(["source_file", "source_row_index", *gold_columns]).join(
            golden.select(["source_file", "source_row_index", *gold_columns]),
            on=["source_file", "source_row_index"], how="inner", validate="1:1", suffix="_gold")
        if overlap.height:
            reference = overlap.select([pl.col(name + "_gold").alias(name) for name in gold_columns])
            error = _assert_features_equal(overlap, reference, gold_columns, "Cloud vs stored feature gold")
            feature_gold_audit = {"overlap_rows": overlap.height, "maximum_absolute_difference": error}
    pair_state = PairHistoryState(canonical)
    del canonical, lookup
    gc.collect()
    models = _models(project_root, output_root, device_request)
    feature_columns = eu._feature_columns(models[0]["eu_spec"]["feature_contract"])
    rank_arrays, actual_scores = [], []
    max_feature_error = 0.0
    for start in range(0, contexts.height, batch_contexts):
        batch = contexts.slice(start, batch_contexts)
        candidates, tie_keys, error = make_candidates(batch, pool, pair_state, total_candidates, seed, feature_columns)
        max_feature_error = max(max_feature_error, error)
        scores = score_candidates(candidates, models).reshape(batch.height, total_candidates, 3)
        ranks = _logged_candidate_ranks(scores, tie_keys)
        rank_arrays.append(ranks.astype(np.int32))
        actual_scores.append(scores[:, 0].copy())
        if start % (16 * batch_contexts) == 0:
            print(f"Shard {shard_index}: scored {min(start+batch.height,contexts.height):,}/{contexts.height:,} contexts", flush=True)
    ranks = np.concatenate(rank_arrays)
    if np.any((ranks < 1) | (ranks > total_candidates)):
        raise AssertionError("Original-video ranks are out of range")
    keep = ["context_id", "source_file", "source_row_index", "user_id", "video_id", "time_ms", "date", "hourmin", *OUTCOMES]
    result = contexts.select(keep).with_columns(*[pl.Series(name, ranks[:, j]) for j, name in enumerate(RANK_COLUMNS)])
    score_gold_audit = {"overlap_rows": 0, "maximum_absolute_difference": None}
    score_gold_path = project_root / "validation" / "score_gold.parquet"
    if score_gold_path.is_file():
        score_names = ["pred_eu", "pred_y_complete", "pred_video_score"]
        original_score = np.concatenate(actual_scores)
        recomputed = contexts.select(["source_file", "source_row_index"]).with_columns(
            *[pl.Series(name, original_score[:, j]) for j, name in enumerate(score_names)])
        overlap = recomputed.join(pl.read_parquet(score_gold_path).select(
            ["source_file", "source_row_index", *score_names]),
            on=["source_file", "source_row_index"], how="inner", validate="1:1", suffix="_gold")
        if overlap.height:
            current = overlap.select(score_names).to_numpy()
            reference = overlap.select([name + "_gold" for name in score_names]).to_numpy()
            differences = np.max(np.abs(current - reference), axis=0)
            if not np.allclose(current, reference, atol=2e-5, rtol=1e-5):
                raise AssertionError(f"GPU/frozen-score gold mismatch: {dict(zip(score_names, differences.tolist()))}")
            score_gold_audit = {"overlap_rows": overlap.height,
                "maximum_absolute_difference": dict(zip(score_names, differences.tolist()))}
    temporary = part_path.with_suffix(".building.parquet")
    result.write_parquet(temporary, compression="snappy")
    temporary.replace(part_path)
    device = models[3]
    audit = {"status": "complete", "signature": signature, "rows": result.height,
        "users": result["user_id"].n_unique(), "candidate_rows_scored": result.height * total_candidates,
        "outcome_events": {name: int(result[name].sum()) for name in OUTCOMES},
        "nonpositive_play_rows": contexts.filter(~(pl.col("play_time_ms") > 0).fill_null(False)).height,
        "original_candidate_max_feature_difference": max_feature_error,
        "feature_gold": feature_gold_audit, "score_gold": score_gold_audit,
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "checkpoints": models[4], "candidate_seed": seed,
        "rng_definition": "Per source_row_index SeedSequence([seed, exposure_id, channel]); channel 0 candidates, 1 ties",
        "rank_path": str(part_path), "canonicalization": canonical_audit,
        "context_history": context_audit, "seconds": time.time() - started, "reused": False}
    features.atomic_json(audit_path, audit)
    print(f"Shard {shard_index}: complete {result.height:,} contexts in {audit['seconds']:.1f}s", flush=True)
    return audit
