"""Compare completed-session EU, completion, and score as return predictors.

All three exposures are finalized at the end of a structural session. Outcomes are
the gap to the user's next session and return within 1, 6, or 24 hours. The
comparison uses the same sessions, user fixed effects, local-date-by-end-hour fixed
effects, and user-clustered standard errors.

The original one-exposure-at-a-time specifications are retained. The script also
estimates a joint model with all three exposures standardized by their
within-fixed-effect standard deviations. Nested comparisons quantify incremental
within R-squared from adding EU to completion plus score, and the reverse
contribution from adding completion plus score to EU.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze_early_eu_behavioral_response import (  # noqa: E402
    PROCESSED_ROOT,
    SESSION_MAP_PATH,
    build_block_table,
    fit_twfe,
    prune_twfe_singletons,
    residualize_two_way,
)


OUTPUT_ROOT = PROCESSED_ROOT / "kuairand_full_session_eu_completion_score_return_v2"
PANEL_PATH = OUTPUT_ROOT / "full_session_eu_completion_score_return_panel.parquet"
COEFFICIENT_PATH = OUTPUT_ROOT / "full_session_eu_completion_score_return_twfe.csv"
JOINT_COEFFICIENT_PATH = (
    OUTPUT_ROOT / "full_session_eu_completion_score_return_joint_standardized_twfe.csv"
)
NESTED_COMPARISON_PATH = (
    OUTPUT_ROOT / "full_session_eu_completion_score_return_nested_comparisons.csv"
)
SUMMARY_PATH = OUTPUT_ROOT / "run_summary.json"
COMPLETION_GLOB = str(
    PROCESSED_ROOT
    / "kuairand_preperiod_completion_predictions_v1"
    / "parts"
    / "*.parquet"
)
SCORE_GLOB = str(
    PROCESSED_ROOT
    / "kuairand_structural_eu_apr08_21_v2"
    / "eu_recommender_scores"
    / "*.parquet"
)


def add_completion_to_blocks(blocks: pl.DataFrame) -> pl.DataFrame:
    """Attach frozen completion-head sums to the authoritative session blocks."""

    score_keys = pl.scan_parquet(SCORE_GLOB).select(
        pl.col("static_row_index").cast(pl.Int64),
        pl.col("user_id").cast(pl.Int32),
        pl.col("time_ms").cast(pl.Int64),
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
        .group_by(["user_id", "time_ms"])
        .agg(
            pl.col("pred_y_complete").sum().alias("completion_sum"),
            pl.col("pred_y_complete")
            .is_finite()
            .sum()
            .cast(pl.Int64)
            .alias("completion_rows"),
        )
        .collect(engine="streaming")
    )
    augmented = blocks.join(
        completion_blocks,
        on=["user_id", "time_ms"],
        how="left",
        validate="1:1",
    )
    if augmented.get_column("completion_sum").null_count():
        raise AssertionError("A session timestamp block lacks completion predictions")
    if int(augmented.get_column("completion_rows").sum()) != int(
        augmented.get_column("recommendation_rows").sum()
    ):
        raise AssertionError("Completion predictions do not cover every recommendation")
    return augmented


def validate_block_mapping(blocks: pl.DataFrame) -> dict[str, int]:
    """Check the timestamp blocks against the stored session map (session keys, start and end times, row counts) and
    that every block has finite completion predictions. Returns counts of what was checked.
    """
    stored_map = pl.read_parquet(SESSION_MAP_PATH).select(
        pl.col("user_id").cast(pl.Int32),
        pl.col("session_ordinal").cast(pl.Int64),
        pl.col("session_start_ms").cast(pl.Int64).alias("expected_start_ms"),
        pl.col("session_end_ms").cast(pl.Int64).alias("expected_end_ms"),
        pl.col("recommendation_rows").cast(pl.Int64),
        pl.col("timestamp_blocks").cast(pl.Int64),
    )
    mapped_sessions = blocks.select(
        "user_id", "session_ordinal", "session_start_ms", "session_end_ms"
    ).unique()
    mismatches = (
        mapped_sessions.join(
            stored_map.select(
                "user_id", "session_ordinal", "expected_start_ms", "expected_end_ms"
            ),
            on=["user_id", "session_ordinal"],
            how="left",
            validate="1:1",
        )
        .filter(
            pl.col("expected_start_ms").is_null()
            | (pl.col("session_start_ms") != pl.col("expected_start_ms"))
            | (pl.col("session_end_ms") != pl.col("expected_end_ms"))
        )
        .height
    )
    observed = {
        "sessions": mapped_sessions.height,
        "users": blocks.get_column("user_id").n_unique(),
        "timestamp_blocks": blocks.height,
        "recommendation_rows": int(blocks.get_column("recommendation_rows").sum()),
        "score_rows": int(blocks.get_column("score_rows").sum()),
        "completion_rows": int(blocks.get_column("completion_rows").sum()),
        "session_key_mismatches": mismatches,
    }
    expected = stored_map.select(
        pl.len().alias("sessions"),
        pl.col("user_id").n_unique().alias("users"),
        pl.col("timestamp_blocks").sum().alias("timestamp_blocks"),
        pl.col("recommendation_rows").sum().alias("recommendation_rows"),
    ).to_dicts()[0]
    for key in ("sessions", "users", "timestamp_blocks", "recommendation_rows"):
        if int(observed[key]) != int(expected[key]):
            raise AssertionError(f"Block mapping mismatch for {key}")
    if observed["score_rows"] != observed["recommendation_rows"]:
        raise AssertionError("Some recommendation scores are missing or nonfinite")
    if observed["completion_rows"] != observed["recommendation_rows"]:
        raise AssertionError("Some completion predictions are missing or nonfinite")
    if mismatches:
        raise AssertionError(f"Found {mismatches} exact session-key mismatches")
    return {key: int(value) for key, value in observed.items()}


def build_session_panel(blocks: pl.DataFrame) -> pl.DataFrame:
    """Build one row per session: mean EU, mean predicted completion and mean recommender score of its recommendations,
    the controls, and the return outcomes (next session within 1, 6 and 24 hours; log gap to the next session).
    """
    sessions = (
        blocks.sort(["user_id", "session_ordinal", "time_ms"])
        .group_by(["user_id", "session_ordinal"], maintain_order=True)
        .agg(
            pl.col("session_start_ms").first(),
            pl.col("session_end_ms").first(),
            pl.col("recommendation_rows").sum().alias("session_recommendations"),
            pl.col("play_time_ms").sum().alias("session_play_time_ms"),
            pl.col("score_sum").sum().alias("session_score_sum"),
            pl.col("score_rows").sum().alias("session_score_rows"),
            pl.col("completion_sum").sum().alias("session_completion_sum"),
            pl.col("completion_rows").sum().alias("session_completion_rows"),
            pl.col("eu_sum").sum().alias("session_eu_sum"),
            pl.col("eu_labeled_rows").sum().alias("session_eu_labeled_rows"),
            pl.len().alias("session_timestamp_blocks"),
        )
        .sort(["user_id", "session_start_ms"])
        .with_columns(
            pl.col("session_start_ms").shift(-1).over("user_id").alias("next_session_start_ms")
        )
        .with_columns(
            pl.when(pl.col("session_eu_labeled_rows") > 0)
            .then(pl.col("session_eu_sum") / pl.col("session_eu_labeled_rows"))
            .otherwise(None)
            .alias("full_session_mean_eu"),
            (pl.col("session_score_sum") / pl.col("session_score_rows"))
            .alias("full_session_mean_score"),
            (pl.col("session_completion_sum") / pl.col("session_completion_rows"))
            .alias("full_session_mean_completion"),
            (pl.col("session_eu_labeled_rows") / pl.col("session_recommendations"))
            .alias("eu_label_coverage"),
            (pl.col("session_play_time_ms") / 60_000.0).alias("session_play_minutes"),
            ((pl.col("next_session_start_ms") - pl.col("session_end_ms")) / 60_000.0)
            .alias("next_session_gap_minutes"),
            (
                pl.from_epoch("session_end_ms", time_unit="ms")
                + pl.duration(hours=8)
            ).alias("local_session_end"),
        )
        .with_columns(
            pl.col("local_session_end").dt.strftime("%Y-%m-%d-%H").alias("exposure_date"),
            pl.col("session_recommendations")
            .cast(pl.Float64)
            .log1p()
            .alias("log1p_session_recommendations"),
            pl.col("session_play_minutes").log1p().alias("log1p_session_play_minutes"),
            pl.col("next_session_gap_minutes")
            .clip(lower_bound=0.0)
            .log1p()
            .alias("log1p_next_session_gap_minutes"),
        )
    )

    observation_end_ms = int(sessions.get_column("session_end_ms").max())
    return_expressions: list[pl.Expr] = []
    for horizon_hours in (1, 6, 24):
        horizon_ms = horizon_hours * 60 * 60 * 1000
        return_expressions.append(
            pl.when(
                pl.col("next_session_start_ms").is_not_null()
                & (pl.col("next_session_start_ms") - pl.col("session_end_ms") <= horizon_ms)
            )
            .then(1.0)
            .when(
                pl.col("next_session_start_ms").is_not_null()
                & (pl.col("next_session_start_ms") - pl.col("session_end_ms") > horizon_ms)
            )
            .then(0.0)
            .when(pl.col("session_end_ms") <= observation_end_ms - horizon_ms)
            .then(0.0)
            .otherwise(None)
            .alias(f"return_within_{horizon_hours}h")
        )
    return sessions.with_columns(return_expressions)


def _clustered_ols(
    y: np.ndarray,
    x: np.ndarray,
    user_codes: np.ndarray,
) -> dict[str, np.ndarray | float]:
    """Fit absorbed OLS with user-clustered covariance and within-fit statistics."""

    xtx_inverse = np.linalg.pinv(x.T @ x)
    coefficients = xtx_inverse @ (x.T @ y)
    errors = y - x @ coefficients

    unique_users = np.unique(user_codes)
    meat = np.zeros((x.shape[1], x.shape[1]), dtype=float)
    for cluster in unique_users:
        mask = user_codes == cluster
        score = x[mask].T @ errors[mask]
        meat += np.outer(score, score)
    covariance = xtx_inverse @ meat @ xtx_inverse
    n = len(y)
    g = len(unique_users)
    k = x.shape[1]
    if g > 1 and n > k:
        covariance *= (g / (g - 1)) * ((n - 1) / (n - k))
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


def fit_joint_and_nested_twfe(
    panel: pl.DataFrame,
    outcome: str,
    exposures: list[str],
    controls: list[str],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Fit the joint model and two prespecified identical-sample nested comparisons."""

    columns = ["user_id", "exposure_date", outcome, *exposures, *controls]
    frame = panel.select(columns).drop_nulls().to_pandas()
    numeric = [outcome, *exposures, *controls]
    finite_mask = np.isfinite(frame[numeric].to_numpy(dtype=float)).all(axis=1)
    frame = prune_twfe_singletons(frame.loc[finite_mask].copy())

    user_codes, unique_users = pd.factorize(frame["user_id"], sort=True)
    date_codes, unique_date_hours = pd.factorize(frame["exposure_date"], sort=True)
    matrix = frame[[outcome, *exposures, *controls]].to_numpy(dtype=float)
    residualized, iterations, max_change = residualize_two_way(
        matrix,
        user_codes.astype(int),
        date_codes.astype(int),
    )
    y = residualized[:, 0]
    exposure_values = residualized[:, 1 : 1 + len(exposures)]
    control_values = residualized[:, 1 + len(exposures) :]
    exposure_sds = exposure_values.std(axis=0, ddof=1)
    if np.any(~np.isfinite(exposure_sds)) or np.any(exposure_sds <= 0):
        raise ValueError(f"A joint exposure has zero/nonfinite within-FE SD for {outcome}")
    standardized_exposures = exposure_values / exposure_sds

    user_codes_int = user_codes.astype(int)

    def design(selected_exposure_indices: list[int]) -> np.ndarray:
        """Return the design matrix: the chosen standardized exposures followed by the controls."""
        selected = standardized_exposures[:, selected_exposure_indices]
        if selected.ndim == 1:
            selected = selected[:, None]
        return np.column_stack([selected, control_values])

    exposure_index = {name: index for index, name in enumerate(exposures)}
    eu_index = exposure_index["full_session_mean_eu"]
    completion_index = exposure_index["full_session_mean_completion"]
    score_index = exposure_index["full_session_mean_score"]
    model_indices = {
        "eu_only": [eu_index],
        "completion_plus_score": [completion_index, score_index],
        "eu_plus_completion_plus_score": [eu_index, completion_index, score_index],
    }
    fitted = {
        name: _clustered_ols(y, design(indices), user_codes_int)
        for name, indices in model_indices.items()
    }
    joint = fitted["eu_plus_completion_plus_score"]
    joint_coefficients = np.asarray(joint["coefficients"])
    joint_standard_errors = np.asarray(joint["standard_errors"])
    joint_covariance = np.asarray(joint["covariance"])

    coefficient_rows: list[dict[str, object]] = []
    for index, exposure in enumerate(exposures):
        beta = float(joint_coefficients[index])
        se = float(joint_standard_errors[index])
        z_value = beta / se if se > 0 else np.nan
        p_value = (
            float(2.0 * stats.norm.sf(abs(z_value)))
            if np.isfinite(z_value)
            else np.nan
        )
        if outcome.startswith("return_within_"):
            standardized_effect = 100.0 * beta
            standardized_effect_unit = f"percentage_points_per_1_within_fe_sd_{exposure}"
        elif outcome.startswith("log1p_"):
            standardized_effect = 100.0 * np.expm1(beta)
            standardized_effect_unit = (
                f"percent_change_in_1plus_outcome_per_1_within_fe_sd_{exposure}"
            )
        else:
            standardized_effect = beta
            standardized_effect_unit = f"outcome_units_per_1_within_fe_sd_{exposure}"
        coefficient_rows.append(
            {
                "outcome": outcome,
                "exposure": exposure,
                "controls": ",".join(controls),
                "n_observations": len(frame),
                "n_users": len(unique_users),
                "n_date_hours": len(unique_date_hours),
                "coefficient_per_within_fe_sd": beta,
                "clustered_se": se,
                "z_value": z_value,
                "p_value": p_value,
                "ci95_low": beta - 1.96 * se,
                "ci95_high": beta + 1.96 * se,
                "within_fe_exposure_sd": float(exposure_sds[index]),
                "standardized_effect": float(standardized_effect),
                "standardized_effect_unit": standardized_effect_unit,
                "joint_within_r_squared": joint["within_r_squared"],
                "absorption_iterations": iterations,
                "absorption_max_change": max_change,
                "model": "Joint adjusted user + local date-hour FE",
            }
        )

    comparisons = [
        (
            "add_eu_to_completion_plus_score",
            "completion_plus_score",
            "eu_plus_completion_plus_score",
            [eu_index],
        ),
        (
            "add_completion_plus_score_to_eu",
            "eu_only",
            "eu_plus_completion_plus_score",
            [completion_index, score_index],
        ),
    ]
    nested_rows: list[dict[str, object]] = []
    for comparison, reduced_name, full_name, added_indices in comparisons:
        reduced = fitted[reduced_name]
        full = fitted[full_name]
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
                "outcome": outcome,
                "comparison": comparison,
                "reduced_model": reduced_name,
                "full_model": full_name,
                "n_observations": len(frame),
                "n_users": len(unique_users),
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
                "controls": ",".join(controls),
                "fixed_effects": "user_id,local_session_end_date_hour",
            }
        )
    return coefficient_rows, nested_rows


def main() -> None:
    """Build and validate the session panel, fit the joint and nested two-way fixed-effects regressions for every
    outcome, and write the panel, coefficients and comparisons.
    """
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    print("Building and validating the full-session panel ...")
    blocks = add_completion_to_blocks(build_block_table())
    mapping_validation = validate_block_mapping(blocks)
    panel = build_session_panel(blocks)
    if panel.height != mapping_validation["sessions"]:
        raise AssertionError("Session aggregation changed the number of sessions")
    if float(panel.get_column("next_session_gap_minutes").drop_nulls().min()) <= 10.0:
        raise AssertionError("Next-session gap violates the upstream >10-minute rule")
    panel.write_parquet(PANEL_PATH, compression="zstd")

    comparison_panel = panel.filter(
        pl.col("full_session_mean_eu").is_not_null()
        & pl.col("full_session_mean_completion").is_not_null()
        & pl.col("full_session_mean_score").is_not_null()
    )
    exposures = [
        "full_session_mean_eu",
        "full_session_mean_completion",
        "full_session_mean_score",
    ]
    outcomes = [
        "log1p_next_session_gap_minutes",
        "return_within_1h",
        "return_within_6h",
        "return_within_24h",
    ]
    adjusted_controls = [
        "log1p_session_recommendations",
        "log1p_session_play_minutes",
        "eu_label_coverage",
    ]
    coefficient_rows: list[dict[str, object]] = []
    for exposure in exposures:
        for outcome in outcomes:
            base = fit_twfe(comparison_panel, outcome, exposure=exposure)
            base["model"] = "User + local date-hour FE"
            coefficient_rows.append(base)
            adjusted = fit_twfe(
                comparison_panel,
                outcome,
                exposure=exposure,
                controls=adjusted_controls,
            )
            adjusted["model"] = "Adjusted user + local date-hour FE"
            coefficient_rows.append(adjusted)
    coefficients = pd.DataFrame(coefficient_rows)
    coefficients.to_csv(COEFFICIENT_PATH, index=False)

    joint_rows: list[dict[str, object]] = []
    nested_rows: list[dict[str, object]] = []
    for outcome in outcomes:
        outcome_joint, outcome_nested = fit_joint_and_nested_twfe(
            comparison_panel,
            outcome,
            exposures=exposures,
            controls=adjusted_controls,
        )
        joint_rows.extend(outcome_joint)
        nested_rows.extend(outcome_nested)
    joint_coefficients = pd.DataFrame(joint_rows)
    nested_comparisons = pd.DataFrame(nested_rows)
    joint_coefficients.to_csv(JOINT_COEFFICIENT_PATH, index=False)
    nested_comparisons.to_csv(NESTED_COMPARISON_PATH, index=False)

    summary = {
        "status": "complete",
        "mapping_validation": mapping_validation,
        "all_sessions": panel.height,
        "comparison_sessions_with_mean_eu": comparison_panel.height,
        "comparison_users": comparison_panel.get_column("user_id").n_unique(),
        "fixed_effects": ["user_id", "local session-end date-by-hour"],
        "cluster": "user_id",
        "mean_eu_definition": "unweighted mean EU over all EU-labeled recommendations in the completed session",
        "mean_completion_definition": "unweighted mean frozen predicted-completion probability over all recommendations in the completed session",
        "mean_score_definition": "unweighted mean structural score over all recommendations in the completed session",
        "adjusted_controls": adjusted_controls,
        "exposure_summaries": comparison_panel.select(
            pl.col("full_session_mean_eu").mean().alias("mean_eu"),
            pl.col("full_session_mean_eu").std().alias("sd_eu"),
            pl.col("full_session_mean_score").mean().alias("mean_score"),
            pl.col("full_session_mean_score").std().alias("sd_score"),
            pl.col("full_session_mean_completion").mean().alias("mean_completion"),
            pl.col("full_session_mean_completion").std().alias("sd_completion"),
            pl.corr("full_session_mean_eu", "full_session_mean_score").alias("eu_score_correlation"),
            pl.corr("full_session_mean_eu", "full_session_mean_completion").alias("eu_completion_correlation"),
            pl.corr("full_session_mean_completion", "full_session_mean_score").alias("completion_score_correlation"),
            pl.col("eu_label_coverage").mean().alias("mean_eu_label_coverage"),
        ).to_dicts()[0],
        "outcome_baselines": comparison_panel.select(
            pl.col("next_session_gap_minutes").mean(),
            pl.col("next_session_gap_minutes").median().alias("median_next_session_gap_minutes"),
            pl.col("return_within_1h").mean(),
            pl.col("return_within_6h").mean(),
            pl.col("return_within_24h").mean(),
        ).to_dicts()[0],
        "artifacts": {
            "session_panel": str(PANEL_PATH),
            "coefficients": str(COEFFICIENT_PATH),
            "joint_standardized_coefficients": str(JOINT_COEFFICIENT_PATH),
            "nested_comparisons": str(NESTED_COMPARISON_PATH),
        },
        "joint_model_contract": {
            "exposures": exposures,
            "exposure_standardization": (
                "one standard deviation after absorbing user and local date-hour fixed effects"
            ),
            "controls": adjusted_controls,
            "nested_comparisons": [
                "EU added to completion plus score",
                "completion plus score added to EU",
            ],
            "fit_metric": "within R-squared on an identical outcome-specific sample",
        },
        "interpretation_warning": (
            "Completed-session exposures precede next-session outcomes, but endogenous "
            "session stopping and nonrandom recommendation composition prevent causal interpretation."
        ),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, default=str) + "\n")

    print("\nExposure summaries")
    print(json.dumps(summary["exposure_summaries"], indent=2, default=str))
    print("\nOutcome baselines")
    print(json.dumps(summary["outcome_baselines"], indent=2, default=str))
    print("\nRegression comparison")
    print(
        coefficients[
            [
                "exposure",
                "outcome",
                "model",
                "n_observations",
                "coefficient_exposure",
                "clustered_se",
                "p_value",
                "standardized_effect",
                "standardized_effect_unit",
            ]
        ].to_string(index=False)
    )
    print("\nJoint standardized regression")
    print(
        joint_coefficients[
            [
                "outcome",
                "exposure",
                "n_observations",
                "coefficient_per_within_fe_sd",
                "clustered_se",
                "p_value",
                "standardized_effect",
                "standardized_effect_unit",
                "joint_within_r_squared",
            ]
        ].to_string(index=False)
    )
    print("\nNested within-R-squared comparisons")
    print(
        nested_comparisons[
            [
                "outcome",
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
