"""Candidate-set OPE of frozen rankers under a stated logging assumption.

Evaluation rows come only from the randomized log, without response filtering.
Historical records are read only to reconstruct recommendation-time features.
The global-uniform assumption is documented, not claimed empirically verified.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import torch

import kuairand_eu_mlp as eu
import kuairand_multitask_mlp as engagement
import kuairand_post_random_rank_predictions as ranking


OUTPUT_NAME = "kuairand_best_of_20_ope_v1"
CODE_VERSION = 1
SCORE_NAMES = ["EU", "Completion", "Video score"]
SOCIAL_OUTCOMES = ["is_like", "is_follow", "is_forward", "is_comment", "is_profile_enter", "is_hate"]


def _json(path: Path, data: dict[str, Any]) -> None:
    """Write a dict as indented JSON."""
    path.write_text(json.dumps(data, indent=2) + "\n")


def _draw_candidates(logged: np.ndarray, pool: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Uniform distinct alternatives, excluding the logged video at column zero."""
    if not 1 <= k <= len(pool):
        raise ValueError("K must be between one and the pool size")
    rng = np.random.default_rng(seed)
    ids = np.empty((len(logged), k), dtype=np.int64)
    ids[:, 0] = logged
    for column in range(1, k):
        selected = pool[rng.integers(0, len(pool), len(logged))]
        duplicate = (selected[:, None] == ids[:, :column]).any(axis=1)
        while duplicate.any():
            selected[duplicate] = pool[rng.integers(0, len(pool), int(duplicate.sum()))]
            duplicate = (selected[:, None] == ids[:, :column]).any(axis=1)
        ids[:, column] = selected
    if np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0):
        raise AssertionError("A candidate set contains duplicate videos")
    return ids


def _load_sample(project_root: Path, n: int, seed: int) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    """Load the random log, draw a sample of eligible contexts and the fixed known-category candidate pool.

    Returns:
        (sample, candidate pool, audit of the sampling).
    """
    path = project_root / "processed_data_KuaiRand/kuairand_post_random_static_features.parquet"
    raw = pl.read_parquet(path)
    if raw.height != 1_186_059 or not (raw["is_rand"] == 1).all():
        raise AssertionError("Expected the full 1,186,059-row random log")
    if raw["source_kind"].unique().to_list() != ["random"]:
        raise AssertionError("Evaluation source must be random-only")
    for column in SOCIAL_OUTCOMES:
        if raw[column].null_count() or not raw[column].is_in([0, 1]).all():
            raise AssertionError(f"Invalid observed outcome: {column}")
        if not (raw[f"mask_{column}"] == 1).all():
            raise AssertionError(f"Missing outcome labels: {column}")
    item_columns = [column for column in raw.columns if column.startswith("i_")]
    item_uniques = raw.group_by("video_id").agg([pl.col(c).n_unique().alias(c) for c in item_columns])
    if any(item_uniques[c].max() != 1 for c in item_columns):
        raise AssertionError("A supposedly static item feature changes within video")
    pool = raw.select(["video_id", *item_columns]).unique("video_id").sort("video_id")
    full_pool = pool.height
    pool = pool.filter(pl.col("i_cat_level1_id") > 0)
    population = raw.filter(pl.col("video_id").is_in(pool["video_id"].implode()))
    if population.height != 1_184_031 or pool.height != 7_571:
        raise AssertionError("The fixed known-category action pool changed")
    if n > population.height or n < 1:
        raise ValueError("Requested sample size exceeds the eligible random population")
    rng = np.random.default_rng(seed)
    selected = rng.choice(population.height, n, replace=False)
    sample = population[selected].with_row_index("context_id")
    counts = raw.group_by("user_id").len()["len"].to_numpy().astype(np.float64)
    video_counts = raw.group_by("video_id").len()["len"].to_numpy()
    observed_repeats = raw.height - raw.select(pl.struct(["user_id", "video_id"]).n_unique()).item()
    expected_repeats = float(np.sum(counts + full_pool * np.expm1(counts * np.log1p(-1.0 / full_pool))))
    audit = {
        "raw_random_rows": raw.height,
        "raw_random_users": raw["user_id"].n_unique(),
        "raw_pool_videos": full_pool,
        "known_category_pool_videos": pool.height,
        "known_category_random_rows": population.height,
        "excluded_unknown_category_videos": full_pool - pool.height,
        "excluded_unknown_category_rows": raw.height - population.height,
        "population_nonpositive_play_rows": population.filter(~(pl.col("play_time_ms") > 0).fill_null(False)).height,
        "sample_rows": n,
        "sample_users": sample["user_id"].n_unique(),
        "sample_nonpositive_play_rows": sample.filter(~(pl.col("play_time_ms") > 0).fill_null(False)).height,
        "response_based_filters": [],
        "raw_like_rate": float(raw["is_like"].mean()),
        "sample_like_events": int(sample["is_like"].sum()),
        "uniform_logging_diagnostics": {
            "mean_exposures_per_video": float(video_counts.mean()),
            "sd_exposures_per_video": float(video_counts.std(ddof=1)),
            "minimum_exposures_per_video": int(video_counts.min()),
            "maximum_exposures_per_video": int(video_counts.max()),
            "sd_expected_under_iid_uniform": float(np.sqrt(raw.height / full_pool * (1 - 1 / full_pool))),
            "observed_repeated_user_video_rows": observed_repeats,
            "expected_repeated_user_video_rows_under_iid_uniform": expected_repeats,
            "global_uniform_logging_verified": False,
            "interpretation": "Conditional illustration: user-specific eligibility, changing availability, or release filtering may violate the simple global-uniform logging assumption; actual propensities are not provided.",
            "paper": "https://hexiangnan.github.io/papers/cikm22-kuairand.pdf",
        },
    }
    return sample, pool, audit


def _score_parts(project_root: Path, parts: list[str], output_root: Path, n: int, k: int) -> tuple[np.ndarray, dict[str, Any]]:
    """Score the prepared candidate parts with the EU and engagement models on CPU; returns the score array
    (contexts x candidates x rankers) and a scoring summary.
    """
    config = ranking.RankingConfig(project_root=project_root, run_mode="full", output_root=output_root, device_request="cpu", inference_batch_size=32768)
    resources = ranking.load_contracts(config)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    models = ranking.load_models(config, resources)
    eu_model, engagement_model, device, checkpoints = models
    scores = np.full((n, k, 3), np.nan, dtype=np.float64)
    score_root = output_root / "score_parts"
    score_root.mkdir(exist_ok=True)
    score_columns = ["pred_eu", "pred_y_complete", "pred_video_score"]
    feature_columns = eu._feature_columns(resources["eu_spec"]["feature_contract"])
    weights = np.asarray([resources["head_weights"]["weights_on_raw_probabilities"][h] for h in engagement.TARGET_COLUMNS])
    for index, part in enumerate(parts):
        part_path = Path(part)
        saved = score_root / part_path.name
        if saved.is_file():
            predicted = pl.read_parquet(saved)
        else:
            frame = pl.read_parquet(part_path, columns=["context_id", "candidate_index", "video_id", *feature_columns])
            table = frame.to_arrow()
            zeros = pa.array(np.zeros(frame.height, dtype=np.float32))
            table = table.append_column("EU", zeros)
            for column in engagement.TARGET_COLUMNS + engagement.MASK_COLUMNS:
                table = table.append_column(column, zeros)
            values = np.empty((frame.height, 3), dtype=np.float64)
            with torch.inference_mode():
                for start in range(0, frame.height, config.inference_batch_size):
                    stop = min(frame.height, start + config.inference_batch_size)
                    chosen = np.arange(start, stop, dtype=np.int64)
                    eb = eu._model_batch(table, chosen, resources["eu_spec"]["feature_contract"], resources["eu_statistics"])
                    mb = engagement._batch_from_table(table, chosen, resources["engagement_spec"]["feature_contract"], resources["engagement_statistics"])
                    out_eu = eu_model(**ranking._move_model_inputs(eb, device)).cpu().numpy()
                    prob = torch.sigmoid(engagement_model(**ranking._move_model_inputs(mb, device))).cpu().numpy()
                    values[start:stop, 0] = out_eu * resources["eu_statistics"]["target_scale"] + resources["eu_statistics"]["target_center"]
                    values[start:stop, 1] = prob[:, engagement.TARGET_COLUMNS.index("y_complete")]
                    values[start:stop, 2] = prob.astype(np.float64) @ weights + resources["head_weights"]["score_intercept"]
            predicted = frame.select(["context_id", "candidate_index", "video_id"]).with_columns([pl.Series(c, values[:, j]) for j, c in enumerate(score_columns)])
            predicted.write_parquet(saved)
        context = predicted["context_id"].to_numpy()
        candidate = predicted["candidate_index"].to_numpy()
        if np.isfinite(scores[context, candidate]).any():
            raise AssertionError("Duplicated scored candidate positions")
        scores[context, candidate] = predicted.select(score_columns).to_numpy()
        print(f"Scored candidate part {index + 1}/{len(parts)} ({predicted.height:,} rows)", flush=True)
    if not np.isfinite(scores).all():
        raise AssertionError("Some candidate scores are missing or nonfinite")
    return scores, {"checkpoints": checkpoints, "device": str(device), "all_candidate_scores_finite": True}


def _check_original_scores(project_root: Path, sample: pl.DataFrame, scores: np.ndarray) -> dict[str, Any]:
    """Check that the logged candidates' scores reproduce the stored Notebook 13 predictions; returns the differences.
    """
    paths = sorted((project_root / "processed_data_KuaiRand/kuairand_post_random_rank_predictions_v1/parts").glob("part-*.parquet"))
    cols = ["pred_eu", "pred_y_complete", "pred_video_score"]
    old = pl.scan_parquet(paths).select(["source_file", "source_row_index", *cols]).collect()
    comparison = sample.select(["context_id", "source_file", "source_row_index"]).join(old, on=["source_file", "source_row_index"], how="inner", validate="1:1")
    actual = scores[comparison["context_id"].to_numpy(), 0]
    saved = comparison.select(cols).to_numpy()
    differences = np.max(np.abs(actual - saved), axis=0)
    if not np.allclose(actual, saved, atol=1e-4, rtol=1e-5):
        raise AssertionError(f"Logged-candidate scores do not reproduce Notebook 13: {differences}")
    return {"overlap_rows": comparison.height, "maximum_absolute_difference": dict(zip(cols, differences.tolist()))}


def run_analysis(project_root: Path, sample_size: int = 100_000, k: int = 20, seed: int = 20261104, bootstrap_draws: int = 1000, output_name: str = OUTPUT_NAME) -> dict[str, Any]:
    """Run the best-of-k candidate-set OPE end to end (sample, candidates, scoring, evaluation) and write its summary.
    """
    from kuairand_best_of_k_candidate_features import prepare_candidates
    from kuairand_best_of_k_evaluation import evaluate, run_contract_tests

    start = time.time()
    project_root = Path(project_root).resolve()
    output_root = project_root / "processed_data_KuaiRand" / output_name
    output_root.mkdir(parents=True, exist_ok=True)
    source_path = project_root / "processed_data_KuaiRand/kuairand_post_random_static_features.parquet"
    contract = {"code_version": CODE_VERSION, "sample_size": sample_size, "k": k, "seed": seed, "bootstrap_draws": bootstrap_draws, "source_size": source_path.stat().st_size, "source_mtime_ns": source_path.stat().st_mtime_ns}
    contract_path = output_root / "experiment_contract.json"
    if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
        raise ValueError("Output contains a different experiment; choose a different output_name")
    _json(contract_path, contract)
    if (output_root / "_SUCCESS").is_file():
        summary = json.loads((output_root / "run_summary.json").read_text())
        print(f"Reusing the completed Best-of-{k} experiment in {output_root}", flush=True)
        return summary
    print(f"Sampling {sample_size:,} random exposures before observing responses ...", flush=True)
    sample, pool, audit = _load_sample(project_root, sample_size, seed)
    candidate_ids = _draw_candidates(sample["video_id"].to_numpy(), pool["video_id"].to_numpy(), k, seed + 1)
    sample.write_parquet(output_root / "sample_rows.parquet")
    pool.write_parquet(output_root / "candidate_pool.parquet")
    np.save(output_root / "candidate_video_ids.npy", candidate_ids)
    fingerprint = hashlib.sha256(candidate_ids.tobytes() + sample["source_row_index"].to_numpy().tobytes()).hexdigest()[:16]
    print("Reconstructing existing recommendation-time histories; this may take several minutes ...", flush=True)
    feature_summary = prepare_candidates(project_root, sample, pool, candidate_ids, output_root)
    parts = feature_summary["parts"]
    scores, scoring = _score_parts(project_root, parts, output_root, sample_size, k)
    np.save(output_root / "candidate_scores.npy", scores)
    original_check = _check_original_scores(project_root, sample, scores)
    print("Calculating paired user-cluster bootstrap intervals ...", flush=True)
    evaluation = evaluate(sample, scores, seed=seed + 2, bootstrap_draws=bootstrap_draws)
    for name in ["policy_values", "pairwise_differences", "winner_diagnostics", "outcome_summary"]:
        evaluation[name].write_csv(output_root / f"{name}.csv")
    summary = {"status": "complete", "interpretation_status": "Conditional illustration; global uniform logging not empirically established", "output_root": str(output_root), "contract": contract, "fingerprint": fingerprint, "sample_audit": audit, "feature_summary": feature_summary, "scoring": scoring, "original_score_reproduction": original_check, "evaluation": evaluation["summary"], "contract_tests": run_contract_tests(), "elapsed_seconds": time.time() - start}
    _json(output_root / "run_summary.json", summary)
    (output_root / "_SUCCESS").write_text("complete\n")
    print(f"Completed Best-of-{k} in {summary['elapsed_seconds']:.1f} seconds", flush=True)
    return summary


def plot_top_q_results(output_root: Path, outcome: str = "is_like") -> dict[str, str]:
    """Plot an observed engagement rate and its three paired differences."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_root = Path(output_root)
    values = pl.read_csv(output_root / "policy_values.csv")
    differences = pl.read_csv(output_root / "pairwise_differences.csv")
    summary = json.loads((output_root / "run_summary.json").read_text())
    baseline = summary["evaluation"]["random_value_percent"]
    total_candidates = int(summary["evaluation"]["total_candidates"])
    label, tag, lower_is_better = {
        "is_like": ("Like", "like", False),
        "is_hate": ("Hate (dislike)", "hate", True),
        "is_follow": ("Follow", "follow", False),
        "is_forward": ("Share", "share", False),
    }[outcome]
    direction = "lower is better" if lower_is_better else "higher is better"
    event_column = "selected_events" if "selected_events" in values.columns else "selected_likes"
    zero_event_note = "Zero observed events can produce a zero-width bootstrap interval; this is not certainty." if (values[event_column] == 0).any() else ""
    q = sorted(values["q_percent"].unique().to_list())
    colors = ["#2563eb", "#d97706", "#059669"]
    paths: dict[str, str] = {}
    with plt.rc_context({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(figsize=(9, 5))
        for ranker, color in zip(SCORE_NAMES, colors):
            rows = values.filter(pl.col("ranker") == ranker).sort("q_percent")
            x = rows["q_percent"].to_numpy()
            ax.plot(x, rows["policy_value_percent"].to_numpy(), marker="o", color=color, label=ranker)
            ax.fill_between(x, rows["ci95_percent_low"].to_numpy(), rows["ci95_percent_high"].to_numpy(), color=color, alpha=0.12)
        ax.axhline(baseline, color="#64748b", linestyle="--", label=f"Random reference ({baseline:.3f}%)")
        ax.set(xlabel=f"Top q% of each {total_candidates}-video candidate set", ylabel=f"Estimated {tag} rate (%)", title=f"Top-q {label.lower()} rate ({direction})")
        ax.set_xticks(q, [f"{x:g}%" for x in q])
        if len(q) > 1 and min(np.diff(q)) < 1:
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=10)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False)
        rate_caption = "Shading: pointwise 95% user-bootstrap intervals; conditional on uniform logging."
        if zero_event_note:
            rate_caption += "\n" + zero_event_note
        fig.text(0.5, 0.01, rate_caption, ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.08 if zero_event_note else 0.04, 1, 1))
        for suffix in ["png", "pdf"]:
            path = output_root / f"top_q_{tag}_rates.{suffix}"
            fig.savefig(path, dpi=220)
            paths[f"{tag}_rates_{suffix}"] = str(path)
        plt.close(fig)
        pairs = ["EU - Completion", "EU - Video score", "Completion - Video score"]
        fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
        for ax, pair, color in zip(axes, pairs, colors):
            rows = differences.filter(pl.col("comparison") == pair).sort("q_percent")
            x = rows["q_percent"].to_numpy()
            point = rows["difference_pp"].to_numpy()
            ax.plot(x, point, color=color, marker="o", label=pair)
            ax.fill_between(x, rows["ci95_pp_low"].to_numpy(), rows["ci95_pp_high"].to_numpy(), color=color, alpha=0.18)
            ax.axhline(0, color="#64748b", linestyle="--", linewidth=1)
            ax.set_title(pair, loc="left", fontsize=11)
            ax.set_ylabel("Difference (pp)")
            ax.grid(axis="y", alpha=0.2)
        axes[-1].set_xlabel(f"Top q% of each {total_candidates}-video candidate set")
        axes[-1].set_xticks(q, [f"{x:g}%" for x in q])
        if len(q) > 1 and min(np.diff(q)) < 1:
            plt.setp(axes[-1].get_xticklabels(), rotation=45, ha="right", fontsize=10)
        fig.suptitle(f"Paired differences in estimated {tag} probability", y=0.995)
        difference_note = "Negative favors the first recommender." if lower_is_better else "Positive favors the first recommender."
        difference_caption = f"Pointwise 95% user-bootstrap intervals; no multiplicity adjustment. {difference_note}"
        if zero_event_note:
            difference_caption += "\n" + zero_event_note
        fig.text(0.5, 0.01, difference_caption, ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.08 if zero_event_note else 0.04, 1, 0.97))
        for suffix in ["png", "pdf"]:
            path = output_root / f"top_q_pairwise_differences.{suffix}"
            fig.savefig(path, dpi=220)
            paths[f"pairwise_differences_{suffix}"] = str(path)
        plt.close(fig)
    return paths


def run_top_q_additional_outcomes(
    project_root: Path,
    outcomes: tuple[str, ...] = ("is_hate", "is_follow", "is_forward"),
    output_name: str = "kuairand_top_q_ope_100_candidates_v1",
) -> dict[str, Any]:
    """Recompute only statistics using saved ranks; never construct or score candidates."""
    from kuairand_best_of_k_evaluation import evaluate_top_q_from_ranks

    root = Path(project_root).resolve() / "processed_data_KuaiRand" / output_name
    if not (root / "_SUCCESS").is_file():
        raise FileNotFoundError("Run the candidate-scoring experiment before statistics-only analysis")
    base = json.loads((root / "run_summary.json").read_text())
    sample = pl.read_parquet(root / "sample_rows.parquet")
    rank_path = root / "logged_video_ranks.parquet"
    saved = pl.read_parquet(rank_path)
    keys = ["context_id", "user_id", "video_id", "is_like"]
    if not sample.select(keys).equals(saved.select(keys)):
        raise AssertionError("Saved ranks do not align exactly with the sampled observations")
    ranks = saved.select(["rank_eu", "rank_completion", "rank_video_score"]).to_numpy()
    labels = {"is_like": "Like", "is_hate": "Hate (dislike)", "is_follow": "Follow", "is_forward": "Share"}
    if len(set(outcomes)) != len(outcomes) or any(x not in labels or x == "is_like" for x in outcomes):
        raise ValueError("Choose distinct additional outcomes from is_hate, is_follow, and is_forward")
    destination = root / "engagement_outcomes"
    destination.mkdir(exist_ok=True)
    table_names = ["policy_values", "pairwise_differences", "rank_diagnostics"]
    combined = {name: [] for name in table_names}
    cases: dict[str, Any] = {}
    baseline_rows = []
    for name in table_names:
        frame = pl.read_csv(root / f"{name}.csv").with_columns(
            pl.lit("is_like").alias("outcome"),
            pl.lit("Likes").alias("outcome_label"),
            pl.lit(False).alias("lower_is_better"),
        )
        if "selected_likes" in frame.columns:
            frame = frame.with_columns(pl.col("selected_likes").alias("selected_events"))
        combined[name].append(frame)
    cases["is_like"] = {
        "outcome": "is_like", "label": labels["is_like"], "lower_is_better": False,
        "evaluation": base["evaluation"], "figures": base["figures"],
        "statistics_recomputed": False,
    }
    baseline_rows.append({"outcome": "is_like", "outcome_label": labels["is_like"], "lower_is_better": False, "events": int(sample["is_like"].sum()), "random_value_percent": base["evaluation"]["random_value_percent"], "random_ci95_percent_low": base["evaluation"]["random_ci95_percent_low"], "random_ci95_percent_high": base["evaluation"]["random_ci95_percent_high"]})
    for outcome in outcomes:
        if sample[outcome].null_count() or not sample[outcome].is_in([0, 1]).all() or not (sample[f"mask_{outcome}"] == 1).all():
            raise AssertionError(f"Observed labels must be complete and binary: {outcome}")
        print(f"Statistics only: {labels[outcome]} using the existing saved ranks ...", flush=True)
        result = evaluate_top_q_from_ranks(
            sample, ranks,
            total_candidates=base["contract"]["total_candidates"],
            q_percentages=tuple(base["contract"]["q_percentages"]),
            outcome=outcome,
            seed=base["evaluation"]["seed"],
            bootstrap_draws=base["evaluation"]["bootstrap_draws"],
        )
        case_root = destination / outcome
        case_root.mkdir(exist_ok=True)
        for name in table_names:
            result[name].write_csv(case_root / f"{name}.csv")
            combined[name].append(result[name])
        case = {
            "status": "complete", "outcome": outcome, "label": labels[outcome],
            "lower_is_better": outcome == "is_hate", "evaluation": result["summary"],
            "source_rank_path": str(rank_path), "statistics_recomputed": True,
            "models_scored": False, "ranks_recomputed": False,
        }
        _json(case_root / "run_summary.json", case)
        case["figures"] = plot_top_q_results(case_root, outcome=outcome)
        _json(case_root / "run_summary.json", case)
        cases[outcome] = case
        baseline_rows.append({"outcome": outcome, "outcome_label": labels[outcome], "lower_is_better": outcome == "is_hate", "events": int(sample[outcome].sum()), "random_value_percent": result["summary"]["random_value_percent"], "random_ci95_percent_low": result["summary"]["random_ci95_percent_low"], "random_ci95_percent_high": result["summary"]["random_ci95_percent_high"]})
    for name, frames in combined.items():
        pl.concat(frames, how="diagonal_relaxed").write_csv(destination / f"{name}.csv")
    pl.DataFrame(baseline_rows).write_csv(destination / "outcome_summary.csv")
    summary = {
        "status": "complete", "output_root": str(destination), "source_output_root": str(root),
        "sample_rows": sample.height, "sample_users": sample["user_id"].n_unique(),
        "source_rank_path": str(rank_path), "models_scored": False, "ranks_recomputed": False,
        "same_user_bootstrap_draws_across_outcomes": True, "outcomes": cases,
        "pointwise_comparisons": len(cases) * len(base["contract"]["q_percentages"]) * 3,
    }
    _json(destination / "run_summary.json", summary)
    (destination / "_SUCCESS").write_text("complete\n")
    print("Completed additional engagements; candidate scores and ranks were reused unchanged.", flush=True)
    return summary


def run_top_q_analysis(
    project_root: Path,
    sample_size: int = 100_000,
    extra_candidates: int = 99,
    q_percentages: tuple[float, ...] = (1, 2, 5, 10, 20),
    seed: int = 20261104,
    bootstrap_draws: int = 1000,
    output_name: str = "kuairand_top_q_ope_100_candidates_v1",
) -> dict[str, Any]:
    """Run the requested Top-q SNIPS comparison; preserve the earlier Best20 run."""
    from kuairand_best_of_k_candidate_features import prepare_candidates
    from kuairand_best_of_k_evaluation import evaluate_top_q, run_top_q_contract_tests

    start = time.time()
    project_root = Path(project_root).resolve()
    output_root = project_root / "processed_data_KuaiRand" / output_name
    output_root.mkdir(parents=True, exist_ok=True)
    total_candidates = extra_candidates + 1
    qs = np.asarray(q_percentages, dtype=float)
    top_counts = qs * total_candidates / 100
    if qs.ndim != 1 or not len(qs) or not np.isfinite(qs).all() or len(np.unique(qs)) != len(qs) or extra_candidates < 1 or not np.allclose(top_counts, np.round(top_counts), rtol=0, atol=1e-10) or np.any(top_counts < 1) or np.any(top_counts > total_candidates):
        raise ValueError("Every q must correspond to a positive integer number of top candidate positions")
    source = project_root / "processed_data_KuaiRand/kuairand_post_random_static_features.parquet"
    contract = {"code_version": 1, "method": "top_q_snips", "sample_size": sample_size, "extra_candidates": extra_candidates, "total_candidates": total_candidates, "q_percentages": qs.tolist(), "seed": seed, "bootstrap_draws": bootstrap_draws, "source_size": source.stat().st_size, "source_mtime_ns": source.stat().st_mtime_ns}
    contract_path = output_root / "experiment_contract.json"
    if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
        raise ValueError("Output contains a different experiment; choose another output_name")
    _json(contract_path, contract)
    if (output_root / "_SUCCESS").is_file():
        summary = json.loads((output_root / "run_summary.json").read_text())
        if not all(Path(path).is_file() for path in summary.get("figures", {}).values()) or not summary.get("figures"):
            summary["figures"] = plot_top_q_results(output_root)
            _json(output_root / "run_summary.json", summary)
        print(f"Reusing the completed Top-q experiment in {output_root}", flush=True)
        return summary
    print(f"Sampling {sample_size:,} random impressions, {extra_candidates} extra videos per context ...", flush=True)
    sample, pool, audit = _load_sample(project_root, sample_size, seed)
    candidate_ids = _draw_candidates(sample["video_id"].to_numpy(), pool["video_id"].to_numpy(), total_candidates, seed + 1)
    sample.write_parquet(output_root / "sample_rows.parquet")
    pool.write_parquet(output_root / "candidate_pool.parquet")
    np.save(output_root / "candidate_video_ids.npy", candidate_ids)
    previous = project_root / "processed_data_KuaiRand" / OUTPUT_NAME
    reuse_root = None
    if (previous / "_SUCCESS").is_file():
        previous_contract = json.loads((previous / "experiment_contract.json").read_text())
        if all(previous_contract.get(key) == contract[key] for key in ["sample_size", "seed", "source_size", "source_mtime_ns"]):
            reuse_root = previous
    print("Preparing candidate features using the existing historical-feature code ...", flush=True)
    feature_summary = prepare_candidates(project_root, sample, pool, candidate_ids, output_root, reuse_context_root=reuse_root)
    scores, scoring = _score_parts(project_root, feature_summary["parts"], output_root, sample_size, total_candidates)
    np.save(output_root / "candidate_scores.npy", scores)
    original_check = _check_original_scores(project_root, sample, scores)
    print("Calculating Top-q ratios and paired user-bootstrap intervals ...", flush=True)
    evaluation = evaluate_top_q(sample, scores, q_percentages=q_percentages, seed=seed + 2, bootstrap_draws=bootstrap_draws)
    for name in ["policy_values", "pairwise_differences", "rank_diagnostics"]:
        evaluation[name].write_csv(output_root / f"{name}.csv")
    ranks = sample.select(["context_id", "user_id", "video_id", "is_like"]).with_columns([pl.Series(name, evaluation["logged_ranks"][:, j]) for j, name in enumerate(["rank_eu", "rank_completion", "rank_video_score"])])
    ranks.write_parquet(output_root / "logged_video_ranks.parquet")
    summary = {"status": "complete", "interpretation_status": "Top-q SNIPS estimates conditional on uniform logging; the assumption is not empirically established", "output_root": str(output_root), "contract": contract, "sample_audit": audit, "feature_summary": feature_summary, "scoring": scoring, "original_score_reproduction": original_check, "evaluation": evaluation["summary"], "contract_tests": run_top_q_contract_tests(), "elapsed_seconds": time.time() - start}
    _json(output_root / "run_summary.json", summary)
    summary["figures"] = plot_top_q_results(output_root)
    _json(output_root / "run_summary.json", summary)
    (output_root / "_SUCCESS").write_text("complete\n")
    print(f"Completed Top-q SNIPS in {summary['elapsed_seconds']:.1f} seconds", flush=True)
    return summary


if __name__ == "__main__":
    run_top_q_analysis(Path(__file__).resolve().parent.parent)
