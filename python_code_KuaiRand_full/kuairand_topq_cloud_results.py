"""Validate parallel rank shards and compute the full-data Top-q comparison.

This module never loads a recommender or candidate score array. It consumes
the compact logged-video ranks produced by the GPU workers and reuses the
existing paired user-bootstrap estimator for all four observed outcomes.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import polars as pl

from kuairand_best_of_k_evaluation import evaluate_top_q_from_ranks


OUTCOMES = {
    "is_like": "Like",
    "is_hate": "Hate (dislike)",
    "is_follow": "Follow",
    "is_forward": "Share",
}
RANK_COLUMNS = ["rank_eu", "rank_completion", "rank_video_score"]
SOURCE_KEYS = ["source_file", "source_row_index"]
REQUIRED_COLUMNS = SOURCE_KEYS + ["user_id", "video_id", "time_ms", *OUTCOMES, *RANK_COLUMNS]


def _write_json(path: Path, value: dict[str, Any]) -> None:
    """Write a dict as indented JSON through a temporary file."""
    temporary = path.with_name(path.name + ".building")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def _rank_shards(output_root: Path, expected_shards: int | Sequence[int]) -> list[Path]:
    """Return the rank-part paths in shard order, checking that exactly the expected shard ids are present, once each.
    """
    expected = list(range(expected_shards)) if isinstance(expected_shards, int) else list(expected_shards)
    if not expected or len(expected) != len(set(expected)):
        raise ValueError("Expected shard ids must be nonempty and unique")
    by_id: dict[int, Path] = {}
    for path in sorted((output_root / "rank_parts").glob("part-*.parquet")):
        match = re.fullmatch(r"part-(\d+)\.parquet", path.name)
        if match is None:
            raise AssertionError(f"Unrecognized rank-part filename: {path.name}")
        shard_id = int(match.group(1))
        if shard_id in by_id:
            raise AssertionError(f"Duplicate numeric rank shard id: {shard_id}")
        by_id[shard_id] = path
    missing = sorted(set(expected) - by_id.keys())
    unexpected = sorted(by_id.keys() - set(expected))
    if missing or unexpected:
        raise AssertionError(f"Rank shard set is incomplete or stale: missing={missing}, unexpected={unexpected}")
    return [by_id[shard_id] for shard_id in sorted(expected)]


def aggregate_rank_parts(
    output_root: Path,
    expected_shards: int | Sequence[int],
    expected_rows: int = 1_184_031,
    total_candidates: int = 200,
    q_percentages: tuple[float, ...] = (0.5, 1, 2, 5, 10, 20),
    seed: int = 20261106,
    bootstrap_draws: int = 1000,
    expected_users: int | None = None,
    source_cohort_path: Path | None = None,
) -> dict[str, Any]:
    """Merge complete user shards, validate them, and save four outcome results.

    Input files are ``rank_parts/part-<numeric-id>.parquet``. The original
    source-row ids need not be dense. They remain intact, while ``context_id``
    is assigned after a deterministic source-row sort for the stats helper.
    All outcomes use the same rows, ranks, seed, and user-bootstrap draws.
    """
    started = time.time()
    output_root = Path(output_root).resolve()
    paths = _rank_shards(output_root, expected_shards)
    print(f"Validating {len(paths)} completed GPU rank shards ...", flush=True)
    score_names = ["pred_eu", "pred_y_complete", "pred_video_score"]
    score_presence = []
    for path in paths:
        missing = set(REQUIRED_COLUMNS) - pl.read_parquet_schema(path).keys()
        if missing:
            raise AssertionError(f"Rank shard {path.name} lacks columns: {sorted(missing)}")
        score_presence.append([name in pl.read_parquet_schema(path) for name in score_names])
    if any(any(present) for present in score_presence) and not all(all(present) for present in score_presence):
        raise AssertionError("Logged score columns are inconsistent across rank shards")
    saved_scores = score_names if all(all(present) for present in score_presence) else []
    frame = pl.scan_parquet(paths).select(REQUIRED_COLUMNS + saved_scores).collect().sort(SOURCE_KEYS)
    if saved_scores and not np.isfinite(frame.select(saved_scores).to_numpy()).all():
        raise AssertionError("Logged model scores must be finite")
    if frame.height != expected_rows:
        raise AssertionError(f"Merged ranks contain {frame.height:,} rows; expected {expected_rows:,}")
    if frame.select(pl.struct(SOURCE_KEYS).n_unique()).item() != frame.height:
        raise AssertionError("GPU shards duplicate source exposure keys")
    nulls = frame.select([pl.col(name).null_count().alias(name) for name in REQUIRED_COLUMNS]).row(0, named=True)
    if any(nulls.values()):
        raise AssertionError(f"Merged rank inputs contain missing values: {nulls}")
    if frame["source_file"].unique().to_list() != ["log_random_4_22_to_5_08_27k.csv"]:
        raise AssertionError("Evaluation rows must come exclusively from the random log")
    for outcome in OUTCOMES:
        if not frame[outcome].is_in([0, 1]).all():
            raise AssertionError(f"Observed outcome must be binary: {outcome}")
    ranks = frame.select(RANK_COLUMNS).to_numpy()
    if not np.isfinite(ranks).all() or not np.equal(ranks, np.rint(ranks)).all() or np.any((ranks < 1) | (ranks > total_candidates)):
        raise AssertionError("GPU workers returned invalid logged-video ranks")
    users = frame["user_id"].n_unique()
    if expected_users is not None and users != expected_users:
        raise AssertionError(f"Merged ranks contain {users:,} users; expected {expected_users:,}")
    source_audit: dict[str, Any] = {"source_labels_verified": False}
    if source_cohort_path is not None:
        source_cohort_path = Path(source_cohort_path).resolve()
        source_columns = SOURCE_KEYS + ["user_id", "video_id", "time_ms", *OUTCOMES]
        scan = pl.scan_parquet(source_cohort_path)
        if "i_cat_level1_id" in scan.collect_schema():
            scan = scan.filter(pl.col("i_cat_level1_id") > 0)
        expected = scan.select(source_columns).collect().sort(SOURCE_KEYS)
        if expected.height != expected_rows or expected["user_id"].n_unique() != users:
            raise AssertionError("GPU rank population differs from the fixed known-category random cohort")
        for column in source_columns:
            if not np.array_equal(frame[column].to_numpy(), expected[column].to_numpy()):
                raise AssertionError(f"GPU ranks disagree with the source exposure rows for {column}")
        source_audit = {
            "source_labels_verified": True,
            "source_cohort_path": str(source_cohort_path),
            "source_cohort_size_bytes": source_cohort_path.stat().st_size,
            "source_cohort_mtime_ns": source_cohort_path.stat().st_mtime_ns,
            "source_cohort_filter": "i_cat_level1_id > 0 when the supplied table contains this column",
            "exact_source_columns_verified": source_columns,
        }
    sample = frame.with_row_index("context_id")
    sample.write_parquet(output_root / "logged_video_ranks.parquet")
    contract_path = output_root / "experiment_contract.json"
    contract = json.loads(contract_path.read_text()) if contract_path.is_file() else {}
    destination = output_root / "engagement_outcomes"
    destination.mkdir(parents=True, exist_ok=True)
    tables: dict[str, list[pl.DataFrame]] = {name: [] for name in ["policy_values", "pairwise_differences", "rank_diagnostics"]}
    cases: dict[str, Any] = {}
    baseline_rows = []
    from kuairand_best_of_k_ope import plot_top_q_results

    for outcome, label in OUTCOMES.items():
        print(f"Paired user bootstrap: {label}, {sample.height:,} impressions ...", flush=True)
        result = evaluate_top_q_from_ranks(
            sample, ranks, total_candidates=total_candidates,
            q_percentages=q_percentages, outcome=outcome, seed=seed,
            bootstrap_draws=bootstrap_draws,
        )
        case_root = destination / outcome
        case_root.mkdir(exist_ok=True)
        for name in tables:
            result[name].write_csv(case_root / f"{name}.csv")
            tables[name].append(result[name])
        zero_event_groups = result["policy_values"].filter(pl.col("selected_events") == 0).select(["q_percent", "ranker", "selected_rows"]).to_dicts()
        case = {
            "status": "complete", "outcome": outcome, "label": label,
            "lower_is_better": outcome == "is_hate", "evaluation": result["summary"],
            "source_rank_path": str(output_root / "logged_video_ranks.parquet"),
            "statistics_recomputed": True, "models_scored_in_aggregation": False,
            "zero_event_groups": zero_event_groups,
            "zero_event_warning": "Zero observed events can produce a degenerate ordinary-bootstrap interval; this is not certainty about the true probability.",
        }
        _write_json(case_root / "run_summary.json", case)
        case["figures"] = plot_top_q_results(case_root, outcome=outcome)
        _write_json(case_root / "run_summary.json", case)
        cases[outcome] = case
        baseline_rows.append({
            "outcome": outcome, "outcome_label": label,
            "lower_is_better": outcome == "is_hate", "events": int(sample[outcome].sum()),
            "random_value_percent": result["summary"]["random_value_percent"],
            "random_ci95_percent_low": result["summary"]["random_ci95_percent_low"],
            "random_ci95_percent_high": result["summary"]["random_ci95_percent_high"],
        })
    for name, frames in tables.items():
        combined = pl.concat(frames, how="diagonal_relaxed")
        combined.write_csv(destination / f"{name}.csv")
        combined.write_csv(output_root / f"{name}.csv")
    pl.DataFrame(baseline_rows).write_csv(destination / "outcome_summary.csv")
    pl.DataFrame(baseline_rows).write_csv(output_root / "outcome_summary.csv")
    cohort = {
        "sample_rows": sample.height, "sample_users": users,
        "source_files": frame["source_file"].unique().to_list(),
        "unique_source_exposure_keys": sample.height,
        "source_row_min": int(sample["source_row_index"].min()),
        "source_row_max": int(sample["source_row_index"].max()),
        "time_min_ms": int(sample["time_ms"].min()),
        "time_max_ms": int(sample["time_ms"].max()),
        "source_key_duplicates": 0, "missing_required_values": 0,
        "retained_rows_identical_across_all_outcomes": True,
        "logged_prediction_columns": saved_scores,
        "outcome_events": {outcome: int(sample[outcome].sum()) for outcome in OUTCOMES},
        **source_audit,
    }
    _write_json(output_root / "cohort_diagnostics.json", cohort)
    summary = {
        "status": "complete", "backend": f"Modal {str(contract.get('compute_device', 'gpu')).upper()} workers with CPU statistics aggregation",
        "output_root": str(output_root), "source_output_root": str(output_root),
        "sample_rows": sample.height, "sample_users": users,
        "total_candidates": total_candidates, "q_percentages": list(q_percentages),
        "expected_shards": len(paths), "rank_part_paths": [str(path) for path in paths],
        "source_rank_path": str(output_root / "logged_video_ranks.parquet"),
        "source_contract": contract, "cohort_diagnostics": cohort,
        "outcomes": cases, "same_user_bootstrap_draws_across_outcomes": True,
        "bootstrap_draws": bootstrap_draws, "bootstrap_seed": seed + 1,
        "pointwise_comparisons": len(OUTCOMES) * len(q_percentages) * 3,
        "interval_scope": "Unadjusted pointwise 95% user-bootstrap intervals, not simultaneous bands",
        "interpretation_status": "Top-q SNIPS conditional on a matching uniform exposure pool; actual logging eligibility remains unverified",
        "models_scored_in_aggregation": False,
        "elapsed_statistics_seconds": time.time() - started,
    }
    _write_json(destination / "run_summary.json", summary)
    _write_json(output_root / "run_summary.json", summary)
    (destination / "_SUCCESS").write_text("complete\n")
    (output_root / "_SUCCESS").write_text("complete\n")
    print(f"Full-data Top-q results complete in {summary['elapsed_statistics_seconds']:.1f}s", flush=True)
    return summary
