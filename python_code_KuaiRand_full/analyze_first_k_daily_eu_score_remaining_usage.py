"""First-K daily EU/score landmark regressions for K in {30, 50, 100}."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_ROOT = PROJECT_ROOT / "processed_data_KuaiRand"
SCORE_ROOT = PROCESSED_ROOT / "kuairand_structural_eu_apr08_21_v2"
EU_ROOT = PROCESSED_ROOT / "kuairand_structural_eu_em_canonical_v3"
TARGET_PATH = PROCESSED_ROOT / "kuairand_pretraining_targets.parquet"
SCORE_GLOB = str(SCORE_ROOT / "eu_recommender_scores" / "*.parquet")
EU_GLOB = str(EU_ROOT / "eu_labels" / "*.parquet")

OUTPUT_ROOT = PROCESSED_ROOT / "kuairand_first_k_daily_eu_score_usage_v1"
PANEL_PATH = OUTPUT_ROOT / "first_k_daily_landmark_panel.parquet"
COEFFICIENT_PATH = OUTPUT_ROOT / "first_k_daily_eu_score_twfe.csv"
SUMMARY_PATH = OUTPUT_ROOT / "run_summary.json"

K_VALUES = (30, 50, 100)
ANALYSIS_START = 20220409
ANALYSIS_END = 20220421


def build_daily_timestamp_blocks() -> pl.DataFrame:
    """Join every scored recommendation with its EU label and date, and collapse each user's day into timestamp blocks.

    Each block carries its time, row count, summed EU, recommender score and completion, and the cumulative number of
    recommendations so far that day.
    """
    scores = pl.scan_parquet(SCORE_GLOB).select(
        pl.col("static_row_index").cast(pl.Int64),
        pl.col("source_row_index").cast(pl.Int64),
        pl.col("user_id").cast(pl.Int32),
        pl.col("video_id").cast(pl.Int32),
        pl.col("time_ms").cast(pl.Int64),
        pl.col("toy_recommender_score").cast(pl.Float64).alias("score"),
    )
    targets = pl.scan_parquet(TARGET_PATH).select(
        pl.col("source_row_index").cast(pl.Int64),
        pl.col("user_id").cast(pl.Int32),
        pl.col("video_id").cast(pl.Int32),
        pl.col("time_ms").cast(pl.Int64),
        pl.col("date").cast(pl.Int32),
        pl.col("hourmin").cast(pl.Int32),
        pl.col("play_time_ms").cast(pl.Float64),
        pl.col("duration_ms").cast(pl.Float64),
    )
    eu = pl.scan_parquet(EU_GLOB).select(
        pl.col("static_row_index").cast(pl.Int64),
        pl.col("EU").cast(pl.Float64),
    )
    rows = (
        scores.join(
            targets,
            on=["source_row_index", "user_id", "video_id", "time_ms"],
            how="left",
        )
        .filter(pl.col("date").is_between(ANALYSIS_START, ANALYSIS_END))
        .join(eu, on="static_row_index", how="left")
    )
    blocks = (
        rows.group_by(["user_id", "date", "time_ms"])
        .agg(
            pl.len().cast(pl.Int64).alias("block_recommendations"),
            pl.col("hourmin").drop_nulls().mode().first().alias("hourmin"),
            pl.when(pl.col("play_time_ms").is_finite() & (pl.col("play_time_ms") >= 0))
            .then(pl.col("play_time_ms"))
            .otherwise(0.0)
            .sum()
            .alias("block_play_time_ms"),
            (
                pl.col("play_time_ms").is_finite()
                & (pl.col("play_time_ms") > 0)
                & pl.col("duration_ms").is_finite()
                & (pl.col("duration_ms") > 0)
            )
            .sum()
            .cast(pl.Int64)
            .alias("block_positive_watch_recommendations"),
            pl.when(pl.col("duration_ms").is_finite() & (pl.col("duration_ms") > 0))
            .then(pl.col("duration_ms"))
            .otherwise(0.0)
            .sum()
            .alias("block_duration_sum_ms"),
            (pl.col("duration_ms").is_finite() & (pl.col("duration_ms") > 0))
            .sum()
            .cast(pl.Int64)
            .alias("block_duration_rows"),
            pl.col("score").sum().alias("block_score_sum"),
            pl.col("score").is_finite().sum().cast(pl.Int64).alias("block_score_rows"),
            pl.col("EU").fill_null(0.0).sum().alias("block_eu_sum"),
            pl.col("EU").is_not_null().sum().cast(pl.Int64).alias("block_eu_rows"),
        )
        .sort(["user_id", "date", "time_ms"])
        .with_columns(
            pl.col("block_recommendations")
            .cum_sum()
            .over(["user_id", "date"])
            .alias("cumulative_recommendations")
        )
        .collect(engine="streaming")
    )
    if blocks.get_column("date").null_count():
        raise AssertionError("Some scored recommendations failed to map to a date")
    if int(blocks.get_column("block_score_rows").sum()) != int(
        blocks.get_column("block_recommendations").sum()
    ):
        raise AssertionError("Some recommendation scores are missing or nonfinite")
    return blocks


def build_landmark_panel(blocks: pl.DataFrame, k: int) -> pl.DataFrame:
    """Build the first-K panel: one row per user-day that reaches K recommendations.

    Early exposures are means over the first K recommendations (EU, recommender score, completion); the outcome is
    the play time that day after the cutoff block. Also records the cutoff hour and the controls.
    """
    has_completion = {
        "block_completion_sum",
        "block_completion_rows",
    }.issubset(blocks.columns)
    cutoffs = (
        blocks.filter(pl.col("cumulative_recommendations") >= k)
        .group_by(["user_id", "date"], maintain_order=True)
        .agg(
            pl.col("time_ms").first().alias("cutoff_time_ms"),
            pl.col("hourmin").first().alias("cutoff_hourmin"),
            pl.col("cumulative_recommendations").first().alias("actual_early_recommendations"),
        )
    )
    joined = blocks.join(cutoffs, on=["user_id", "date"], how="inner", validate="m:1")
    aggregations: list[pl.Expr] = [
            pl.col("cutoff_time_ms").first(),
            pl.col("cutoff_hourmin").first(),
            pl.col("actual_early_recommendations").first(),
            pl.when(pl.col("time_ms") <= pl.col("cutoff_time_ms"))
            .then(pl.col("block_score_sum"))
            .otherwise(0.0)
            .sum()
            .alias("early_score_sum"),
            pl.when(pl.col("time_ms") <= pl.col("cutoff_time_ms"))
            .then(pl.col("block_score_rows"))
            .otherwise(0)
            .sum()
            .alias("early_score_rows"),
            pl.when(pl.col("time_ms") <= pl.col("cutoff_time_ms"))
            .then(pl.col("block_eu_sum"))
            .otherwise(0.0)
            .sum()
            .alias("early_eu_sum"),
            pl.when(pl.col("time_ms") <= pl.col("cutoff_time_ms"))
            .then(pl.col("block_eu_rows"))
            .otherwise(0)
            .sum()
            .alias("early_eu_rows"),
            pl.when(pl.col("time_ms") <= pl.col("cutoff_time_ms"))
            .then(pl.col("block_duration_sum_ms"))
            .otherwise(0.0)
            .sum()
            .alias("early_duration_sum_ms"),
            pl.when(pl.col("time_ms") <= pl.col("cutoff_time_ms"))
            .then(pl.col("block_duration_rows"))
            .otherwise(0)
            .sum()
            .alias("early_duration_rows"),
            pl.when(pl.col("time_ms") > pl.col("cutoff_time_ms"))
            .then(pl.col("block_play_time_ms"))
            .otherwise(0.0)
            .sum()
            .alias("remaining_play_time_ms"),
            pl.when(pl.col("time_ms") > pl.col("cutoff_time_ms"))
            .then(pl.col("block_recommendations"))
            .otherwise(0)
            .sum()
            .alias("remaining_recommendations"),
            pl.when(pl.col("time_ms") > pl.col("cutoff_time_ms"))
            .then(pl.col("block_positive_watch_recommendations"))
            .otherwise(0)
            .sum()
            .alias("remaining_positive_watch_recommendations"),
    ]
    if has_completion:
        aggregations.extend(
            [
                pl.when(pl.col("time_ms") <= pl.col("cutoff_time_ms"))
                .then(pl.col("block_completion_sum"))
                .otherwise(0.0)
                .sum()
                .alias("early_completion_sum"),
                pl.when(pl.col("time_ms") <= pl.col("cutoff_time_ms"))
                .then(pl.col("block_completion_rows"))
                .otherwise(0)
                .sum()
                .alias("early_completion_rows"),
            ]
        )
    panel = (
        joined.group_by(["user_id", "date"])
        .agg(aggregations)
        .with_columns(pl.lit(k).cast(pl.Int32).alias("K"))
        .with_columns(
            pl.when(pl.col("early_eu_rows") > 0)
            .then(pl.col("early_eu_sum") / pl.col("early_eu_rows"))
            .otherwise(None)
            .alias("early_mean_eu"),
            (pl.col("early_score_sum") / pl.col("early_score_rows")).alias("early_mean_score"),
            (
                pl.col("early_duration_sum_ms")
                / pl.col("early_duration_rows")
                / 1000.0
            ).alias("early_mean_video_length_seconds"),
            (pl.col("remaining_play_time_ms") / 60_000.0).alias("remaining_play_minutes"),
            (pl.col("cutoff_hourmin") // 100).cast(pl.Int16).alias("cutoff_hour"),
        )
        .with_columns(
            pl.col("remaining_play_minutes").log1p().alias("log1p_remaining_play_minutes"),
            pl.col("remaining_positive_watch_recommendations")
            .cast(pl.Float64)
            .log1p()
            .alias("log1p_remaining_positive_watch_recommendations"),
            pl.col("early_mean_video_length_seconds")
            .log1p()
            .alias("log1p_early_mean_video_length"),
            pl.col("actual_early_recommendations")
            .cast(pl.Float64)
            .log1p()
            .alias("log1p_actual_early_recommendations"),
        )
        .sort(["user_id", "date"])
    )
    if has_completion:
        panel = panel.with_columns(
            (
                pl.col("early_completion_sum")
                / pl.col("early_completion_rows")
            ).alias("early_mean_completion")
        )
    if panel.get_column("cutoff_hour").min() < 0 or panel.get_column("cutoff_hour").max() > 23:
        raise AssertionError("Invalid cutoff hour")
    return panel


def subtract_group_means(values: np.ndarray, codes: np.ndarray) -> None:
    """Subtract the mean of each group (given by integer codes) from every column of `values`, in place."""
    counts = np.bincount(codes).astype(float)
    for column in range(values.shape[1]):
        sums = np.bincount(codes, weights=values[:, column], minlength=len(counts))
        values[:, column] -= (sums / counts)[codes]


def max_group_mean(values: np.ndarray, codes: np.ndarray) -> float:
    """Return the largest absolute group mean over all columns; 0 means the columns are demeaned within every group."""
    counts = np.bincount(codes).astype(float)
    maximum = 0.0
    for column in range(values.shape[1]):
        sums = np.bincount(codes, weights=values[:, column], minlength=len(counts))
        maximum = max(maximum, float(np.max(np.abs(sums / counts))))
    return maximum


def absorb_three_way(
    values: np.ndarray,
    code_sets: list[np.ndarray],
    tolerance: float = 1e-11,
    max_iterations: int = 10_000,
) -> tuple[np.ndarray, int, float]:
    """Remove three sets of fixed effects by alternating projections until every group mean is below `tolerance`.

    Returns:
        (residualized values, iterations used, final maximum group mean).
    """
    residual = np.asarray(values, dtype=float).copy()
    for iteration in range(1, max_iterations + 1):
        for codes in code_sets:
            subtract_group_means(residual, codes)
        error = max(max_group_mean(residual, codes) for codes in code_sets)
        if error <= tolerance:
            return residual, iteration, error
    raise RuntimeError(f"Three-way absorption failed to converge: {error:.3e}")


def prune_singletons(frame: pd.DataFrame) -> pd.DataFrame:
    """Repeatedly drop rows whose user, date or cutoff hour appears only once, until none is left."""
    out = frame.copy()
    while True:
        user_count = out.groupby("user_id", observed=True)["user_id"].transform("size")
        date_count = out.groupby("date", observed=True)["date"].transform("size")
        hour_count = out.groupby("cutoff_hour", observed=True)["cutoff_hour"].transform("size")
        keep = (user_count >= 2) & (date_count >= 2) & (hour_count >= 2)
        if bool(keep.all()):
            return out
        out = out.loc[keep].copy()


def fit_model(
    panel: pl.DataFrame,
    exposure: str,
    k: int,
    minimum_eu_labels: int,
    outcome: str = "log1p_remaining_play_minutes",
) -> dict[str, object]:
    """Regress the outcome on one standardized early exposure with user, date and cutoff-hour fixed effects.

    Controls are the early mean video length and the number of early recommendations. Only user-days with at least
    `minimum_eu_labels` EU labels enter. Standard errors are clustered by user. Returns the estimate and fit details.
    """
    controls = [
        "log1p_early_mean_video_length",
        "log1p_actual_early_recommendations",
    ]
    columns = ["user_id", "date", "cutoff_hour", outcome, exposure, *controls]
    work = (
        panel.filter(pl.col("early_eu_rows") >= minimum_eu_labels)
        .select(columns)
        .drop_nulls()
        .to_pandas()
    )
    numeric = [outcome, exposure, *controls]
    work = work.loc[np.isfinite(work[numeric].to_numpy(float)).all(axis=1)].copy()
    work = prune_singletons(work)

    user_codes, users = pd.factorize(work["user_id"], sort=True)
    date_codes, dates = pd.factorize(work["date"], sort=True)
    hour_codes, hours = pd.factorize(work["cutoff_hour"], sort=True)
    design_columns = [exposure, *controls]
    matrix = work[[outcome, *design_columns]].to_numpy(float)
    residualized, iterations, absorption_error = absorb_three_way(
        matrix,
        [user_codes.astype(int), date_codes.astype(int), hour_codes.astype(int)],
    )
    y = residualized[:, 0]
    x = residualized[:, 1:]
    xtx = x.T @ x
    condition_number = float(np.linalg.cond(xtx))
    xtx_inverse = np.linalg.inv(xtx)
    coefficients = xtx_inverse @ (x.T @ y)
    regression_residual = y - x @ coefficients

    n, n_regressors = x.shape
    n_users = len(users)
    absorbed_rank = n_users + len(dates) + len(hours) - 2
    residual_df = n - n_regressors - absorbed_rank
    cluster_scores = np.empty((n_users, n_regressors), dtype=float)
    for column in range(n_regressors):
        cluster_scores[:, column] = np.bincount(
            user_codes,
            weights=x[:, column] * regression_residual,
            minlength=n_users,
        )
    meat = cluster_scores.T @ cluster_scores
    cr1 = (n_users / (n_users - 1.0)) * ((n - 1.0) / residual_df)
    covariance = cr1 * xtx_inverse @ meat @ xtx_inverse
    standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    beta = float(coefficients[0])
    standard_error = float(standard_errors[0])
    t_statistic = beta / standard_error
    p_value = float(2.0 * stats.t.sf(abs(t_statistic), df=n_users - 1))
    critical_value = float(stats.t.ppf(0.975, df=n_users - 1))
    within_sd = float(np.std(residualized[:, 1], ddof=1))
    pooled_sd = float(work[exposure].std(ddof=1))

    return {
        "K": k,
        "outcome": outcome,
        "exposure": exposure,
        "minimum_early_eu_labels": minimum_eu_labels,
        "n_observations": n,
        "n_users": n_users,
        "n_dates": len(dates),
        "n_cutoff_hours": len(hours),
        "coefficient": beta,
        "clustered_se": standard_error,
        "t_statistic": t_statistic,
        "p_value": p_value,
        "ci95_low": beta - critical_value * standard_error,
        "ci95_high": beta + critical_value * standard_error,
        "pooled_exposure_sd": pooled_sd,
        "within_fe_exposure_sd": within_sd,
        "one_within_sd_log_effect": beta * within_sd,
        "one_within_sd_percent_effect": 100.0 * np.expm1(beta * within_sd),
        "within_r_squared": float(
            1.0 - (regression_residual @ regression_residual) / (y @ y)
        ),
        "absorption_iterations": iterations,
        "absorption_error": absorption_error,
        "xtx_condition_number": condition_number,
        "controls": ",".join(controls),
        "fixed_effects": "user_id,date,cutoff_hour",
        "cluster": "user_id",
    }


def main() -> None:
    """Build the panels for every K, fit each exposure and outcome, and write the panel and coefficient tables."""
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    print("Building daily timestamp blocks ...")
    blocks = build_daily_timestamp_blocks()
    print("Building K-specific landmark panels ...")
    panels = [build_landmark_panel(blocks, k) for k in K_VALUES]
    combined = pl.concat(panels, how="vertical_relaxed")
    combined.write_parquet(PANEL_PATH, compression="zstd")

    coefficient_rows: list[dict[str, object]] = []
    for panel, k in zip(panels, K_VALUES, strict=True):
        for minimum_labels in (1, 10):
            for exposure in ("early_mean_eu", "early_mean_score"):
                print(f"Fitting K={k}, min EU labels={minimum_labels}, {exposure} ...")
                coefficient_rows.append(
                    fit_model(panel, exposure, k, minimum_labels)
                )
    coefficients = pd.DataFrame(coefficient_rows)
    coefficients.to_csv(COEFFICIENT_PATH, index=False)

    panel_summaries = []
    for panel, k in zip(panels, K_VALUES, strict=True):
        panel_summaries.append(
            panel.select(
                pl.lit(k).alias("K"),
                pl.len().alias("user_days_reaching_K"),
                pl.col("user_id").n_unique().alias("users"),
                pl.col("early_eu_rows").mean().alias("mean_early_eu_labels"),
                pl.col("early_eu_rows").median().alias("median_early_eu_labels"),
                (pl.col("early_eu_rows") == 0).mean().alias("share_zero_early_eu_labels"),
                pl.col("actual_early_recommendations").mean().alias("mean_actual_early_recommendations"),
                pl.col("remaining_play_minutes").mean().alias("mean_remaining_play_minutes"),
                pl.col("remaining_play_minutes").median().alias("median_remaining_play_minutes"),
            ).to_dicts()[0]
        )
    summary = {
        "status": "complete",
        "K_values": list(K_VALUES),
        "date_range": [ANALYSIS_START, ANALYSIS_END],
        "exposure_window": "all complete timestamp blocks through the block containing recommendation K",
        "outcome": "log1p remaining same-calendar-day play minutes after the cutoff block",
        "exposures": ["early mean EU among labeled rows", "early mean score over all early rows"],
        "controls": [
            "log1p first-window mean video length in seconds",
            "log1p actual first-window recommendation count",
        ],
        "fixed_effects": ["user_id", "raw calendar date", "cutoff clock hour"],
        "cluster": "user_id",
        "panel_summaries": panel_summaries,
        "artifacts": {
            "panel": str(PANEL_PATH),
            "coefficients": str(COEFFICIENT_PATH),
        },
        "interpretation_warning": (
            "Landmark ordering removes direct same-day aggregation simultaneity, but reaching K, "
            "EU-label availability, and time-varying user demand remain nonrandom."
        ),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, default=str) + "\n")

    print("\nPanel summaries")
    print(pl.DataFrame(panel_summaries))
    print("\nExposure results")
    print(
        coefficients[
            [
                "K",
                "minimum_early_eu_labels",
                "exposure",
                "n_observations",
                "coefficient",
                "clustered_se",
                "t_statistic",
                "p_value",
                "one_within_sd_percent_effect",
                "within_r_squared",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved outputs under {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
