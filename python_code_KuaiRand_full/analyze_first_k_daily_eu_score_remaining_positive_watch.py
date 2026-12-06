"""First-K EU/completion/score regressions for remaining positive watches.

Retains the separate regressions and adds same-sample joint and nested within-R2
comparisons for EU versus completion plus score.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats

from analyze_first_k_daily_eu_score_remaining_usage import (
    ANALYSIS_END,
    ANALYSIS_START,
    K_VALUES,
    TARGET_PATH,
    absorb_three_way,
    build_daily_timestamp_blocks as build_base_daily_timestamp_blocks,
    build_landmark_panel,
    fit_model,
    prune_singletons,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = (
    PROJECT_ROOT
    / "processed_data_KuaiRand"
    / "kuairand_first_k_daily_eu_completion_score_positive_watch_v2"
)
PANEL_PATH = OUTPUT_ROOT / "first_k_daily_eu_completion_score_positive_watch_panel.parquet"
COEFFICIENT_PATH = OUTPUT_ROOT / "first_k_daily_eu_completion_score_positive_watch_twfe.csv"
JOINT_COEFFICIENT_PATH = (
    OUTPUT_ROOT
    / "first_k_daily_eu_completion_score_positive_watch_joint_standardized_twfe.csv"
)
NESTED_COMPARISON_PATH = (
    OUTPUT_ROOT
    / "first_k_daily_eu_completion_score_positive_watch_nested_comparisons.csv"
)
SUMMARY_PATH = OUTPUT_ROOT / "run_summary.json"
OUTCOME = "log1p_remaining_positive_watch_recommendations"
EXPOSURES = (
    "early_mean_eu",
    "early_mean_completion",
    "early_mean_score",
)
CONTROLS = (
    "log1p_early_mean_video_length",
    "log1p_actual_early_recommendations",
)
COMPLETION_GLOB = str(
    PROJECT_ROOT
    / "processed_data_KuaiRand"
    / "kuairand_preperiod_completion_predictions_v1"
    / "parts"
    / "*.parquet"
)
SCORE_GLOB = str(
    PROJECT_ROOT
    / "processed_data_KuaiRand"
    / "kuairand_structural_eu_apr08_21_v2"
    / "eu_recommender_scores"
    / "*.parquet"
)


def add_completion_to_daily_blocks(blocks: pl.DataFrame) -> pl.DataFrame:
    """Add each daily timestamp block's summed predicted completion and its number of predictions, checking that every
    recommendation has a prediction.
    """
    score_keys = pl.scan_parquet(SCORE_GLOB).select(
        pl.col("static_row_index").cast(pl.Int64),
        pl.col("source_row_index").cast(pl.Int64),
        pl.col("user_id").cast(pl.Int32),
        pl.col("video_id").cast(pl.Int32),
        pl.col("time_ms").cast(pl.Int64),
    )
    target_dates = (
        pl.scan_parquet(TARGET_PATH)
        .select(
            pl.col("source_row_index").cast(pl.Int64),
            pl.col("user_id").cast(pl.Int32),
            pl.col("video_id").cast(pl.Int32),
            pl.col("time_ms").cast(pl.Int64),
            pl.col("date").cast(pl.Int32),
        )
        .unique()
    )
    completion = pl.scan_parquet(COMPLETION_GLOB).select(
        pl.col("static_row_index").cast(pl.Int64),
        pl.col("pred_y_complete").cast(pl.Float64),
    )
    completion_blocks = (
        score_keys.join(
            completion,
            on="static_row_index",
            how="inner",
            validate="1:1",
        )
        .join(
            target_dates,
            on=["source_row_index", "user_id", "video_id", "time_ms"],
            how="left",
            validate="m:1",
        )
        .filter(pl.col("date").is_between(ANALYSIS_START, ANALYSIS_END))
        .group_by(["user_id", "date", "time_ms"])
        .agg(
            pl.col("pred_y_complete").sum().alias("block_completion_sum"),
            pl.col("pred_y_complete")
            .is_finite()
            .sum()
            .cast(pl.Int64)
            .alias("block_completion_rows"),
        )
        .collect(engine="streaming")
    )
    augmented = blocks.join(
        completion_blocks,
        on=["user_id", "date", "time_ms"],
        how="left",
        validate="1:1",
    )
    if augmented.get_column("block_completion_sum").null_count():
        raise AssertionError("A daily timestamp block lacks completion predictions")
    if int(augmented.get_column("block_completion_rows").sum()) != int(
        augmented.get_column("block_recommendations").sum()
    ):
        raise AssertionError("Completion predictions do not cover every recommendation")
    return augmented


def _clustered_ols(
    y: np.ndarray,
    x: np.ndarray,
    user_codes: np.ndarray,
    *,
    n_users: int,
    n_dates: int,
    n_hours: int,
) -> dict[str, np.ndarray | float]:
    """Fit absorbed OLS with the same user-cluster correction as the separate models."""

    xtx_inverse = np.linalg.pinv(x.T @ x)
    coefficients = xtx_inverse @ (x.T @ y)
    errors = y - x @ coefficients

    n, n_regressors = x.shape
    cluster_scores = np.empty((n_users, n_regressors), dtype=float)
    for column in range(n_regressors):
        cluster_scores[:, column] = np.bincount(
            user_codes,
            weights=x[:, column] * errors,
            minlength=n_users,
        )
    meat = cluster_scores.T @ cluster_scores
    absorbed_rank = n_users + n_dates + n_hours - 2
    residual_df = n - n_regressors - absorbed_rank
    if n_users <= 1 or residual_df <= 0:
        raise ValueError("Insufficient residual degrees of freedom for clustered covariance")
    cr1 = (n_users / (n_users - 1.0)) * ((n - 1.0) / residual_df)
    covariance = cr1 * xtx_inverse @ meat @ xtx_inverse
    standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))

    sse = float(errors @ errors)
    sst = float(y @ y)
    return {
        "coefficients": coefficients,
        "standard_errors": standard_errors,
        "covariance": covariance,
        "sse": sse,
        "sst": sst,
        "within_r_squared": float(1.0 - sse / sst) if sst > 0 else np.nan,
    }


def fit_joint_and_nested_models(
    panel: pl.DataFrame,
    k: int,
    minimum_eu_labels: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Fit the joint model and identical-sample nested within-R-squared comparisons."""

    columns = [
        "user_id",
        "date",
        "cutoff_hour",
        OUTCOME,
        *EXPOSURES,
        *CONTROLS,
    ]
    work = (
        panel.filter(pl.col("early_eu_rows") >= minimum_eu_labels)
        .select(columns)
        .drop_nulls()
        .to_pandas()
    )
    numeric = [OUTCOME, *EXPOSURES, *CONTROLS]
    finite_mask = np.isfinite(work[numeric].to_numpy(dtype=float)).all(axis=1)
    work = prune_singletons(work.loc[finite_mask].copy())

    user_codes, users = pd.factorize(work["user_id"], sort=True)
    date_codes, dates = pd.factorize(work["date"], sort=True)
    hour_codes, hours = pd.factorize(work["cutoff_hour"], sort=True)
    matrix = work[[OUTCOME, *EXPOSURES, *CONTROLS]].to_numpy(dtype=float)
    residualized, iterations, absorption_error = absorb_three_way(
        matrix,
        [
            user_codes.astype(int),
            date_codes.astype(int),
            hour_codes.astype(int),
        ],
    )
    y = residualized[:, 0]
    exposure_values = residualized[:, 1 : 1 + len(EXPOSURES)]
    control_values = residualized[:, 1 + len(EXPOSURES) :]
    exposure_sds = exposure_values.std(axis=0, ddof=1)
    if np.any(~np.isfinite(exposure_sds)) or np.any(exposure_sds <= 0):
        raise ValueError(f"A joint exposure has zero/nonfinite within-FE SD for K={k}")
    standardized_exposures = exposure_values / exposure_sds

    def design(selected_exposure_indices: list[int]) -> np.ndarray:
        """Return the design matrix: the chosen standardized exposures followed by the controls."""
        selected = standardized_exposures[:, selected_exposure_indices]
        if selected.ndim == 1:
            selected = selected[:, None]
        return np.column_stack([selected, control_values])

    exposure_index = {name: index for index, name in enumerate(EXPOSURES)}
    eu_index = exposure_index["early_mean_eu"]
    completion_index = exposure_index["early_mean_completion"]
    score_index = exposure_index["early_mean_score"]
    model_indices = {
        "eu_only": [eu_index],
        "completion_plus_score": [completion_index, score_index],
        "eu_plus_completion_plus_score": [eu_index, completion_index, score_index],
    }
    fit_kwargs = {
        "user_codes": user_codes.astype(int),
        "n_users": len(users),
        "n_dates": len(dates),
        "n_hours": len(hours),
    }
    fitted = {
        name: _clustered_ols(y, design(indices), **fit_kwargs)
        for name, indices in model_indices.items()
    }
    joint = fitted["eu_plus_completion_plus_score"]
    joint_coefficients = np.asarray(joint["coefficients"])
    joint_standard_errors = np.asarray(joint["standard_errors"])
    joint_covariance = np.asarray(joint["covariance"])

    coefficient_rows: list[dict[str, object]] = []
    critical_value = float(stats.t.ppf(0.975, df=len(users) - 1))
    for index, exposure in enumerate(EXPOSURES):
        beta = float(joint_coefficients[index])
        standard_error = float(joint_standard_errors[index])
        t_statistic = beta / standard_error if standard_error > 0 else np.nan
        p_value = (
            float(2.0 * stats.t.sf(abs(t_statistic), df=len(users) - 1))
            if np.isfinite(t_statistic)
            else np.nan
        )
        coefficient_rows.append(
            {
                "K": k,
                "outcome": OUTCOME,
                "exposure": exposure,
                "minimum_early_eu_labels": minimum_eu_labels,
                "n_observations": len(work),
                "n_users": len(users),
                "n_dates": len(dates),
                "n_cutoff_hours": len(hours),
                "coefficient_per_within_fe_sd": beta,
                "clustered_se": standard_error,
                "t_statistic": t_statistic,
                "p_value": p_value,
                "ci95_low": beta - critical_value * standard_error,
                "ci95_high": beta + critical_value * standard_error,
                "within_fe_exposure_sd": float(exposure_sds[index]),
                "one_within_sd_percent_effect": float(100.0 * np.expm1(beta)),
                "joint_within_r_squared": joint["within_r_squared"],
                "absorption_iterations": iterations,
                "absorption_error": absorption_error,
                "controls": ",".join(CONTROLS),
                "fixed_effects": "user_id,date,cutoff_hour",
                "cluster": "user_id",
                "model": "eu_plus_completion_plus_score",
            }
        )

    comparisons = (
        (
            "add_eu_to_completion_plus_score",
            "completion_plus_score",
            [eu_index],
        ),
        (
            "add_completion_plus_score_to_eu",
            "eu_only",
            [completion_index, score_index],
        ),
    )
    nested_rows: list[dict[str, object]] = []
    full = fitted["eu_plus_completion_plus_score"]
    for comparison, reduced_name, added_indices in comparisons:
        reduced = fitted[reduced_name]
        sse_reduced = float(reduced["sse"])
        sse_full = float(full["sse"])
        added_coefficients = joint_coefficients[added_indices]
        added_covariance = joint_covariance[np.ix_(added_indices, added_indices)]
        wald_statistic = float(
            added_coefficients
            @ np.linalg.pinv(added_covariance)
            @ added_coefficients
        )
        wald_df = len(added_indices)
        nested_rows.append(
            {
                "K": k,
                "outcome": OUTCOME,
                "minimum_early_eu_labels": minimum_eu_labels,
                "comparison": comparison,
                "reduced_model": reduced_name,
                "full_model": "eu_plus_completion_plus_score",
                "n_observations": len(work),
                "n_users": len(users),
                "within_r_squared_reduced": reduced["within_r_squared"],
                "within_r_squared_full": full["within_r_squared"],
                "delta_within_r_squared": float(
                    full["within_r_squared"] - reduced["within_r_squared"]
                ),
                "partial_within_r_squared": float(
                    (sse_reduced - sse_full) / sse_reduced
                ),
                "cluster_wald_statistic": wald_statistic,
                "cluster_wald_df": wald_df,
                "cluster_wald_p_value": float(stats.chi2.sf(wald_statistic, wald_df)),
                "sse_reduced": sse_reduced,
                "sse_full": sse_full,
                "controls": ",".join(CONTROLS),
                "fixed_effects": "user_id,date,cutoff_hour",
            }
        )
    return coefficient_rows, nested_rows


def main() -> None:
    """Build the first-K panels (K = 30, 50, 100), fit the joint and nested three-way fixed-effects regressions for each,
    and write the panel, coefficients and comparisons.
    """
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    print("Building daily timestamp blocks ...")
    blocks = add_completion_to_daily_blocks(build_base_daily_timestamp_blocks())
    print("Building K-specific landmark panels ...")
    panels = [build_landmark_panel(blocks, k) for k in K_VALUES]
    combined = pl.concat(panels, how="vertical_relaxed")
    combined.write_parquet(PANEL_PATH, compression="zstd")

    coefficient_rows: list[dict[str, object]] = []
    for panel, k in zip(panels, K_VALUES, strict=True):
        for minimum_labels in (1, 10):
            for exposure in (
                "early_mean_eu",
                "early_mean_completion",
                "early_mean_score",
            ):
                print(f"Fitting K={k}, min EU labels={minimum_labels}, {exposure} ...")
                coefficient_rows.append(
                    fit_model(
                        panel,
                        exposure,
                        k,
                        minimum_labels,
                        outcome=OUTCOME,
                    )
                )
    coefficients = pd.DataFrame(coefficient_rows)
    coefficients.to_csv(COEFFICIENT_PATH, index=False)

    joint_rows: list[dict[str, object]] = []
    nested_rows: list[dict[str, object]] = []
    for panel, k in zip(panels, K_VALUES, strict=True):
        for minimum_labels in (1, 10):
            print(f"Fitting joint and nested models for K={k}, min EU labels={minimum_labels} ...")
            group_joint, group_nested = fit_joint_and_nested_models(
                panel,
                k,
                minimum_labels,
            )
            joint_rows.extend(group_joint)
            nested_rows.extend(group_nested)
    joint_coefficients = pd.DataFrame(joint_rows)
    nested_comparisons = pd.DataFrame(nested_rows)
    joint_coefficients.to_csv(JOINT_COEFFICIENT_PATH, index=False)
    nested_comparisons.to_csv(NESTED_COMPARISON_PATH, index=False)

    panel_summaries = []
    for panel, k in zip(panels, K_VALUES, strict=True):
        panel_summaries.append(
            panel.select(
                pl.lit(k).alias("K"),
                pl.len().alias("user_days_reaching_K"),
                pl.col("user_id").n_unique().alias("users"),
                pl.col("early_eu_rows").mean().alias("mean_early_eu_labels"),
                pl.col("remaining_positive_watch_recommendations")
                .mean()
                .alias("mean_remaining_positive_watch_recommendations"),
                pl.col("remaining_positive_watch_recommendations")
                .median()
                .alias("median_remaining_positive_watch_recommendations"),
                (pl.col("remaining_positive_watch_recommendations") == 0)
                .mean()
                .alias("share_zero_remaining_positive_watch_recommendations"),
            ).to_dicts()[0]
        )

    summary = {
        "status": "complete",
        "K_values": list(K_VALUES),
        "date_range": [ANALYSIS_START, ANALYSIS_END],
        "exposure_window": (
            "all complete timestamp blocks through the block containing recommendation K"
        ),
        "outcome": (
            "log1p count of remaining same-calendar-day recommendation impressions "
            "with play_time_ms > 0 and valid positive duration_ms, after the cutoff block"
        ),
        "exposures": [
            "early mean EU among labeled rows",
            "early mean frozen predicted-completion probability over all early rows",
            "early mean score over all early rows",
        ],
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
            "joint_standardized_coefficients": str(JOINT_COEFFICIENT_PATH),
            "nested_comparisons": str(NESTED_COMPARISON_PATH),
        },
        "joint_model_contract": {
            "models": [
                "EU plus existing controls and fixed effects",
                "completion plus score plus existing controls and fixed effects",
                "EU plus completion plus score plus existing controls and fixed effects",
            ],
            "exposure_standardization": (
                "one standard deviation after absorbing user, date, and cutoff-hour fixed effects"
            ),
            "sample": (
                "one identical complete-case sample within each K and minimum-EU-label group"
            ),
            "fit_metric": "within R-squared",
            "nested_comparisons": [
                "EU added to completion plus score",
                "completion plus score added to EU",
            ],
        },
        "interpretation_warning": (
            "The outcome measures continued positive-play impressions, but positive play can "
            "include very short or autoplay exposure. Reaching K, EU-label availability, and "
            "time-varying user demand remain nonrandom."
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
    print("\nJoint standardized regression")
    print(
        joint_coefficients[
            [
                "K",
                "minimum_early_eu_labels",
                "exposure",
                "n_observations",
                "coefficient_per_within_fe_sd",
                "clustered_se",
                "p_value",
                "one_within_sd_percent_effect",
                "joint_within_r_squared",
            ]
        ].to_string(index=False)
    )
    print("\nNested within-R-squared comparisons")
    print(
        nested_comparisons[
            [
                "K",
                "minimum_early_eu_labels",
                "comparison",
                "within_r_squared_reduced",
                "within_r_squared_full",
                "delta_within_r_squared",
                "partial_within_r_squared",
                "cluster_wald_p_value",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved outputs under {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
