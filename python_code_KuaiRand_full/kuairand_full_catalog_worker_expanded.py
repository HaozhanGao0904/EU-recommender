"""Full-catalog scoring at each random-log context with the expanded-sample EU predictor (structural features).

Same context and counterfactual candidate construction as kuairand_full_catalog_worker (13d). Differences:
  * only users with a structural estimate (the expanded sample) are scored;
  * one ranker: the expanded EU MLP; its three structural inputs are set per candidate:
      s_mu_hat, s_sigma_hat = the user's normalized utility mean / spread for the candidate's level-1 category,
      s_v_hat              = the candidate video's effect from all pre-period structural plays (0 if none).
Ties use the 13d SplitMix64 keys (same seed), so ranks are comparable with the 13d 11f ranks.
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import torch

import kuairand_eu_mlp as eu
import kuairand_post_random_eu_features as features
from kuairand_best_of_k_candidate_features import _assert_features_equal
from kuairand_best_of_k_evaluation import _logged_candidate_ranks
from kuairand_full_catalog_worker import KEYS, OUTCOMES, _model_row_validity, _sha256, make_full_candidates
from kuairand_preperiod_context import construct_context_arrays
from kuairand_topq_cloud_worker import PairHistoryState

EXTRA = ["s_mu_hat", "s_sigma_hat", "s_v_hat"]
KNOWN = 38
_CACHE: dict[str, Any] = {}


class StructuralLookup:
    """Look up each (user, category) pair's structural utility mean and scale, and each video's structural effect."""

    def __init__(self, mu_path: Path, video_path: Path):
        """Load the complete user x 38-category utility table and the per-video effects."""
        p = pd.read_parquet(mu_path, columns=["user_id", "category_index", "mu_hat", "sigma_hat"]).sort_values(["user_id", "category_index"])
        self.users = p["user_id"].to_numpy(np.int64)[::KNOWN]
        if len(p) != KNOWN * len(self.users) or not np.array_equal(p["category_index"].to_numpy().reshape(-1, KNOWN), np.tile(np.arange(KNOWN), (len(self.users), 1))):
            raise AssertionError("utility table is not a complete user x 38-category grid")
        self.mu = p["mu_hat"].to_numpy(np.float32).reshape(-1, KNOWN)
        self.sigma = p["sigma_hat"].to_numpy(np.float32).reshape(-1, KNOWN)
        v = pd.read_parquet(video_path, columns=["video_id", "v_hat_all"]).sort_values("video_id")
        self.vid = v["video_id"].to_numpy(np.int64)
        self.v = v["v_hat_all"].to_numpy(np.float32)

    def values(self, users: np.ndarray, dense_category: np.ndarray, videos: np.ndarray) -> dict[str, np.ndarray]:
        """Return the structural features s_mu_hat, s_sigma_hat and s_v_hat for (user, dense category, video) triples.
        """
        u = np.searchsorted(self.users, users)
        if np.any(u >= len(self.users)) or not np.array_equal(self.users[np.minimum(u, len(self.users) - 1)], users):
            raise AssertionError("a scored user has no structural estimate")
        c = np.asarray(dense_category, dtype=np.int64) - 1
        if np.any((c < 0) | (c >= KNOWN)):
            raise AssertionError("candidate category outside the 38 known categories")
        j = np.searchsorted(self.vid, videos)
        hit = (j < len(self.vid)) & (self.vid[np.minimum(j, len(self.vid) - 1)] == videos)
        v = np.where(hit, self.v[np.minimum(j, len(self.vid) - 1)], 0.0).astype(np.float32)
        return {"s_mu_hat": self.mu[u, c], "s_sigma_hat": self.sigma[u, c], "s_v_hat": v}


def _load(model_dir: Path, mu_path: Path, video_path: Path, model_sha256: str):
    """Load (once per process) the expanded-sample EU model, its spec and statistics, and the structural lookup,
    checking the checkpoint's SHA-256.
    """
    key = f"{model_dir}:{model_sha256}"
    if key not in _CACHE:
        if _sha256(model_dir / "best_model.pt") != model_sha256:
            raise AssertionError("Staged expanded EU checkpoint differs from the trained one")
        spec = json.loads((model_dir / "model_spec.json").read_text())
        stats = json.loads((model_dir / "training_statistics.json").read_text())
        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = False
        model = eu.EURegressor(spec["feature_contract"], tuple(spec["architecture"]["hidden_sizes"]),
                               float(spec["architecture"]["dropout_after_each_hidden_layer"]))
        ckpt = torch.load(model_dir / "best_model.pt", map_location="cpu", weights_only=False)
        if ckpt["training_fingerprint"] != spec["training_fingerprint"]:
            raise AssertionError("checkpoint/specification mismatch")
        model.load_state_dict(ckpt["state_dict"])
        model.eval().to(device)
        _CACHE[key] = (spec["feature_contract"], stats, model, device, StructuralLookup(mu_path, video_path))
    return _CACHE[key]


def _score(frame: pl.DataFrame, contract: dict, stats: dict, model, device, batch_rows: int = 131_072) -> np.ndarray:
    """Return the model's EU score for every row of a candidate frame, in batches."""
    table = frame.to_arrow().append_column("EU", pa.array(np.zeros(frame.height, dtype=np.float32)))
    out = np.empty(frame.height, dtype=np.float64)
    with torch.inference_mode():
        for start in range(0, frame.height, batch_rows):
            chosen = np.arange(start, min(start + batch_rows, frame.height), dtype=np.int64)
            b = eu._model_batch(table, chosen, contract, stats)
            pred = model(*(b[k].to(device, non_blocking=True) for k in ["continuous", "binary", "one_hot", "embedding"]))
            out[chosen] = pred.float().cpu().numpy() * stats["target_scale"] + stats["target_center"]
    if not np.isfinite(out).all():
        raise AssertionError("A candidate score is nonfinite")
    return out


def process_shard(project_root: Path, output_root: Path, shard: dict, model_dir: Path, model_sha256: str,
                  mu_path: Path, video_path: Path, covered_users: np.ndarray, batch_contexts: int = 16,
                  seed: int = 20261104, max_contexts: int = 0) -> dict[str, Any]:
    """Score every catalog video in every covered random-log context of one shard and write the logged video's ranks
    (EU and completion) with its outcomes. Returns the shard audit.
    """
    started = time.time()
    shard_index, lower_user, upper_user = int(shard["shard_index"]), int(shard["lower_user"]), int(shard["upper_user"])
    for name in ["rank_parts", "part_audits", "excluded_parts"]:
        (output_root / name).mkdir(parents=True, exist_ok=True)
    part_path = output_root / "rank_parts" / f"part-{shard_index:04d}.parquet"
    audit_path = output_root / "part_audits" / f"part-{shard_index:04d}.json"
    if part_path.exists() and audit_path.exists() and not max_contexts:
        prior = json.loads(audit_path.read_text())
        if prior.get("status") == "complete":
            return {**prior, "reused": True}
    contract, stats, model, device, lookup_s = _load(model_dir, mu_path, video_path, model_sha256)
    feature_columns = eu._feature_columns(contract)
    base_columns = [c for c in feature_columns if c not in EXTRA]
    feature_config = features.PostRandomFeatureConfig(project_root, "full", output_root)
    raw = pl.read_parquet(feature_config.random_static_path)
    pool = pl.read_parquet(project_root / "validation/candidate_pool.parquet").sort("video_id")
    if pool["video_id"].n_unique() != pool.height or not (pool["i_cat_level1_id"] > 0).all():
        raise AssertionError("Candidate catalog must have unique IDs and known level-1 categories")
    selected = raw.filter(pl.col("user_id").is_between(lower_user, upper_user) & (pl.col("i_cat_level1_id") > 0)
                          & pl.col("user_id").is_in([int(u) for u in covered_users])).sort("source_row_index")
    if max_contexts:
        selected = selected.head(max_contexts)
    del raw
    if selected.is_empty():
        raise ValueError("No covered random contexts in this user range")
    if not (selected["is_rand"] == 1).all():
        raise AssertionError("Only random exposures may be evaluation contexts")
    for outcome in OUTCOMES:
        if selected[outcome].null_count() or not (selected[f"mask_{outcome}"] == 1).all():
            raise AssertionError(f"Invalid outcome label: {outcome}")
    source_rows = selected.height
    selected = selected.with_columns(pl.col("source_row_index").alias("context_id"))
    vlookup = features.VideoHistoryLookup(feature_config)
    canonical, canonical_audit = features.load_canonical_timeline(feature_config, lower_user, upper_user, vlookup)
    if max_contexts:  # as in 13d: only the pilot trims the timeline
        canonical = canonical.filter(pl.col("user_id").is_in(selected["user_id"].unique().to_list()))
    contexts, context_audit = features.construct_target_history_and_belief(canonical, selected)
    contexts = contexts.sort("source_row_index")
    arrays, _ = construct_context_arrays(contexts["time_ms"].to_numpy(), contexts["tab"].to_numpy())
    contexts = contexts.with_columns(*[pl.Series(name, value) for name, value in arrays.items()])
    logged_extra = lookup_s.values(contexts["user_id"].to_numpy().astype(np.int64), contexts["i_cat_level1_id"].to_numpy(),
                                   contexts["video_id"].to_numpy().astype(np.int64))
    contexts = contexts.with_columns(*[pl.Series(k, v) for k, v in logged_extra.items()])
    valid, reasons = _model_row_validity(contexts, contract)
    excluded = contexts.filter(pl.Series(~valid)).select([*KEYS, "user_id", "video_id", "time_ms"]).with_columns(
        pl.Series("exclusion_reason", reasons[~valid], dtype=pl.String))
    excluded.write_parquet(output_root / "excluded_parts" / f"part-{shard_index:04d}.parquet")
    contexts = contexts.filter(pl.Series(valid))
    feature_gold_audit = {"overlap_rows": 0, "maximum_absolute_difference": None}
    gold_path = project_root / "validation/feature_gold.parquet"
    if gold_path.is_file():
        golden = pl.read_parquet(gold_path)
        overlap = contexts.select([*KEYS, *base_columns]).join(golden.select([*KEYS, *base_columns]), on=KEYS, how="inner", validate="1:1", suffix="_gold")
        if overlap.height:
            ref = overlap.select([pl.col(n + "_gold").alias(n) for n in base_columns])
            feature_gold_audit = {"overlap_rows": overlap.height,
                                  "maximum_absolute_difference": _assert_features_equal(overlap, ref, base_columns, "Stored original-feature gold")}
    pair_state = PairHistoryState(canonical)
    del canonical, vlookup
    gc.collect()
    pre_seconds = time.time() - started
    pool_ids = pool["video_id"].to_numpy()
    ranks, logged_scores, feat_s, score_s, max_err = [], [], 0.0, 0.0, 0.0
    for start in range(0, contexts.height, batch_contexts):
        batch = contexts.slice(start, batch_contexts)
        tick = time.time()
        cand, ties, err = make_full_candidates(batch, pool, pair_state, feature_columns, seed)
        max_err = max(max_err, err)
        logged = batch["video_id"].to_numpy()
        pos = np.searchsorted(pool_ids, logged)
        ids = np.broadcast_to(pool_ids, (batch.height, len(pool_ids))).copy()
        ids[np.arange(batch.height), pos] = pool_ids[0]
        ids[:, 0] = logged
        users = np.repeat(batch["user_id"].to_numpy().astype(np.int64), len(pool_ids))
        vals = lookup_s.values(users, cand["i_cat_level1_id"].to_numpy(), ids.ravel())
        cand = cand.with_columns(*[pl.Series(k, v) for k, v in vals.items()])
        feat_s += time.time() - tick
        tick = time.time()
        sc = _score(cand, contract, stats, model, device).reshape(batch.height, len(pool_ids))
        r = _logged_candidate_ranks(sc[:, :, None], ties)[:, 0]
        score_s += time.time() - tick
        ranks.append(r.astype(np.int32))
        logged_scores.append(sc[:, 0].copy())
        if start % (32 * batch_contexts) == 0:
            print(f"Shard {shard_index}: {min(start + batch.height, contexts.height):,}/{contexts.height:,} contexts", flush=True)
    ranks, logged_scores = np.concatenate(ranks), np.concatenate(logged_scores)
    if np.any((ranks < 1) | (ranks > pool.height)):
        raise AssertionError("Invalid catalog ranks")
    keep = ["context_id", *KEYS, "user_id", "video_id", "time_ms", "date", "hourmin", *OUTCOMES, *EXTRA]
    result = contexts.select(keep).with_columns(pl.Series("rank_eu_expanded", ranks), pl.Series("pred_eu_expanded", logged_scores))
    if not max_contexts:
        tmp = part_path.with_suffix(".building.parquet")
        result.write_parquet(tmp, compression="snappy")
        tmp.replace(part_path)
    audit = {"status": "complete" if not max_contexts else "pilot", "shard": shard, "rows": result.height,
             "covered_source_rows": source_rows, "excluded_rows": excluded.height, "users": result["user_id"].n_unique(),
             "total_candidates": pool.height, "outcome_events": {n: int(result[n].sum()) for n in OUTCOMES},
             "original_candidate_max_feature_difference": max_err, "feature_gold": feature_gold_audit,
             "canonicalization": canonical_audit, "context_history": context_audit,
             "preprocessing_seconds": pre_seconds, "candidate_feature_seconds": feat_s, "scoring_seconds": score_s,
             "seconds": time.time() - started, "gpu": torch.cuda.get_device_name(device), "model_sha256": model_sha256,
             "logged_structural_feature_means": {k: float(np.mean(result[k].to_numpy())) for k in EXTRA}}
    if not max_contexts:
        features.atomic_json(audit_path, audit)
    return audit
