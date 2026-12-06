"""Analyze whether early-session expected utility predicts subsequent behavior.

The primary exposure is mean canonical EU among labeled interactions during the
first ``FIRST_BLOCKS`` distinct recommendation timestamps of each post-burn-in
structural session. Sessions without an EU label in that early window are excluded
from regressions. EU yield and label coverage are retained as diagnostics.

All outcomes occur after the exposure window:

* remaining play minutes in the current session;
* remaining recommendations in the current session;
* the gap to the next session;
* return within 1, 6, and 24 hours; and
* total app usage on the next calendar day.

The script reports raw correlations and user/date two-way fixed-effect regressions
with standard errors clustered by user.  These are predictive associations rather
than causal estimates.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_ROOT = PROJECT_ROOT / "processed_data_KuaiRand"
STRUCTURAL_ROOT = PROCESSED_ROOT / "kuairand_structural_eu_estimation_v1"
SCORE_ROOT = PROCESSED_ROOT / "kuairand_structural_eu_apr08_21_v2"
CANONICAL_ROOT = PROCESSED_ROOT / "kuairand_structural_eu_em_canonical_v3"
DAILY_ROOT = PROCESSED_ROOT / "kuairand_daily_eu_usage_twfe_v1"
OUTPUT_ROOT = Path(
    os.getenv(
        "KUAIRAND_EARLY_EU_RESPONSE_OUTPUT_DIR",
        str(PROCESSED_ROOT / "kuairand_early_eu_behavioral_response_v1"),
    )
)

FIRST_BLOCKS = int(os.getenv("KUAIRAND_EARLY_EU_BLOCKS", "3"))
if FIRST_BLOCKS < 1:
    raise ValueError("KUAIRAND_EARLY_EU_BLOCKS must be at least 1")

SESSION_MAP_PATH = STRUCTURAL_ROOT / "base_session_to_meta_session.parquet"
SCORES_GLOB = str(SCORE_ROOT / "eu_recommender_scores" / "*.parquet")
EU_GLOB = str(CANONICAL_ROOT / "eu_labels" / "*.parquet")
TARGET_PATH = PROCESSED_ROOT / "kuairand_pretraining_targets.parquet"
DAILY_PANEL_PATH = DAILY_ROOT / "daily_user_eu_usage_panel.parquet"

SESSION_PANEL_PATH = OUTPUT_ROOT / "early_eu_session_response_panel.parquet"
COEFFICIENT_PATH = OUTPUT_ROOT / "early_eu_behavioral_response_twfe.csv"
CORRELATION_PATH = OUTPUT_ROOT / "early_eu_behavioral_response_correlations.csv"
SUMMARY_PATH = OUTPUT_ROOT / "early_eu_behavioral_response_summary.json"


def require(path_or_glob: Path | str, label: str) -> None:
    """Raise FileNotFoundError if a path (or, for a glob pattern, every match) is missing."""
    value = str(path_or_glob)
    if "*" in value:
        if not list(Path(value).parent.glob(Path(value).name)):
            raise FileNotFoundError(f"Missing {label}: {value}")
    elif not Path(value).exists():
        raise FileNotFoundError(f"Missing {label}: {value}")


def build_block_table() -> pl.DataFrame:
    """Map every post-burn-in recommendation to a session and timestamp block."""

    sessions = (
        pl.scan_parquet(SESSION_MAP_PATH)
        .select(
            pl.col("user_id").cast(pl.Int32),
            pl.col("session_ordinal").cast(pl.Int64).alias("mapped_session_ordinal"),
            pl.col("session_start_ms").cast(pl.Int64).alias("mapped_session_start_ms"),
            pl.col("session_end_ms").cast(pl.Int64).alias("mapped_session_end_ms"),
            pl.col("recommendation_rows").cast(pl.Int64).alias("stored_recommendation_rows"),
            pl.col("timestamp_blocks").cast(pl.Int64).alias("stored_timestamp_blocks"),
        )
        .sort(["user_id", "mapped_session_start_ms"])
    )

    scores = (
        pl.scan_parquet(SCORES_GLOB)
        .select(
            pl.col("static_row_index").cast(pl.Int64),
            pl.col("source_row_index").cast(pl.Int64),
            pl.col("user_id").cast(pl.Int32),
            pl.col("video_id").cast(pl.Int32),
            pl.col("time_ms").cast(pl.Int64),
            pl.col("toy_recommender_score").cast(pl.Float64).alias("score"),
        )
        .sort(["user_id", "time_ms"])
    )

    target = pl.scan_parquet(TARGET_PATH).select(
        pl.col("source_row_index").cast(pl.Int64),
        pl.col("user_id").cast(pl.Int32),
        pl.col("video_id").cast(pl.Int32),
        pl.col("time_ms").cast(pl.Int64),
        pl.col("date").cast(pl.Int32),
        pl.col("play_time_ms").cast(pl.Float64),
    )

    eu = pl.scan_parquet(EU_GLOB).select(
        pl.col("static_row_index").cast(pl.Int64),
        pl.col("EU").cast(pl.Float64),
    )

    assigned = (
        scores.join_asof(
            sessions,
            left_on="time_ms",
            right_on="mapped_session_start_ms",
            by="user_id",
            strategy="backward",
            check_sortedness=False,
        )
        .filter(
            pl.col("mapped_session_ordinal").is_not_null()
            & (pl.col("time_ms") <= pl.col("mapped_session_end_ms"))
        )
        .join(
            target,
            on=["source_row_index", "user_id", "video_id", "time_ms"],
            how="left",
        )
        .join(eu, on="static_row_index", how="left")
    )

    block_table = (
        assigned.group_by(
            [
                "user_id",
                "mapped_session_ordinal",
                "time_ms",
            ]
        )
        .agg(
            pl.col("mapped_session_start_ms").first(),
            pl.col("mapped_session_end_ms").first(),
            pl.col("stored_recommendation_rows").first(),
            pl.col("stored_timestamp_blocks").first(),
            pl.len().cast(pl.Int64).alias("recommendation_rows"),
            pl.col("date").drop_nulls().mode().first().alias("date"),
            pl.col("date").drop_nulls().n_unique().alias("date_values"),
            pl.when(pl.col("play_time_ms").is_finite() & (pl.col("play_time_ms") >= 0))
            .then(pl.col("play_time_ms"))
            .otherwise(0.0)
            .sum()
            .alias("play_time_ms"),
            pl.when(pl.col("score").is_finite())
            .then(pl.col("score"))
            .otherwise(0.0)
            .sum()
            .alias("score_sum"),
            pl.col("score").is_finite().sum().cast(pl.Int64).alias("score_rows"),
            pl.col("EU").fill_null(0.0).sum().alias("eu_sum"),
            pl.col("EU").is_not_null().sum().cast(pl.Int64).alias("eu_labeled_rows"),
        )
        .sort(["user_id", "mapped_session_ordinal", "time_ms"])
        .collect(engine="streaming")
        .rename(
            {
                # Polars 1.32's streaming as-of/group-by plan emits these two
                # right-side fields in the opposite order. The exact key check
                # in main() verifies this correction against the stored map.
                "mapped_session_ordinal": "session_start_ms",
                "mapped_session_start_ms": "session_ordinal",
                "mapped_session_end_ms": "session_end_ms",
            }
        )
    )
    return block_table


def build_session_panel(block_table: pl.DataFrame) -> pl.DataFrame:
    """Build one row per session: the mean EU and score of its first blocks (the early exposure) and later behavior.

    Later behavior includes remaining recommendations, play time and engagement in the session, and returns to the app.
    """
    ranked = block_table.with_columns(
        pl.col("time_ms")
        .rank(method="ordinal")
        .over(["user_id", "session_ordinal"])
        .cast(pl.Int64)
        .alias("block_rank")
    )

    session_panel = (
        ranked.group_by(["user_id", "session_ordinal"], maintain_order=True)
        .agg(
            pl.col("session_start_ms").first(),
            pl.col("session_end_ms").first(),
            pl.col("stored_recommendation_rows").first(),
            pl.col("stored_timestamp_blocks").first(),
            pl.len().cast(pl.Int64).alias("observed_timestamp_blocks"),
            pl.col("recommendation_rows").sum().alias("observed_recommendation_rows"),
            pl.when(pl.col("block_rank") <= FIRST_BLOCKS)
            .then(pl.col("recommendation_rows"))
            .otherwise(0)
            .sum()
            .alias("early_recommendation_rows"),
            pl.when(pl.col("block_rank") <= FIRST_BLOCKS)
            .then(pl.col("play_time_ms"))
            .otherwise(0.0)
            .sum()
            .alias("early_play_time_ms"),
            pl.when(pl.col("block_rank") <= FIRST_BLOCKS)
            .then(pl.col("eu_sum"))
            .otherwise(0.0)
            .sum()
            .alias("early_eu_sum"),
            pl.when(pl.col("block_rank") <= FIRST_BLOCKS)
            .then(pl.col("eu_labeled_rows"))
            .otherwise(0)
            .sum()
            .alias("early_eu_labeled_rows"),
            pl.when(pl.col("block_rank") <= FIRST_BLOCKS)
            .then(pl.col("time_ms"))
            .otherwise(None)
            .max()
            .alias("early_window_end_ms"),
            pl.when(pl.col("block_rank") <= FIRST_BLOCKS)
            .then(pl.col("date"))
            .otherwise(None)
            .drop_nulls()
            .last()
            .alias("exposure_date_int"),
            pl.when(pl.col("block_rank") > FIRST_BLOCKS)
            .then(pl.col("recommendation_rows"))
            .otherwise(0)
            .sum()
            .alias("remaining_recommendations"),
            pl.when(pl.col("block_rank") > FIRST_BLOCKS)
            .then(pl.col("play_time_ms"))
            .otherwise(0.0)
            .sum()
            .alias("remaining_play_time_ms"),
        )
        .sort(["user_id", "session_start_ms"])
        .with_columns(
            pl.col("session_start_ms").shift(-1).over("user_id").alias("next_session_start_ms"),
            pl.col("session_end_ms").shift(1).over("user_id").alias("previous_session_end_ms"),
        )
        .filter(pl.col("observed_timestamp_blocks") >= FIRST_BLOCKS)
        .with_columns(
            (pl.col("early_eu_sum") / pl.col("early_recommendation_rows"))
            .alias("early_eu_yield"),
            pl.when(pl.col("early_eu_labeled_rows") > 0)
            .then(pl.col("early_eu_sum") / pl.col("early_eu_labeled_rows"))
            .otherwise(None)
            .alias("early_mean_eu"),
            (pl.col("early_eu_labeled_rows") / pl.col("early_recommendation_rows"))
            .alias("early_eu_coverage"),
            (pl.col("early_play_time_ms") / 60_000.0).alias("early_play_minutes"),
            (pl.col("remaining_play_time_ms") / 60_000.0).alias("remaining_play_minutes"),
            ((pl.col("session_end_ms") - pl.col("early_window_end_ms")) / 60_000.0)
            .clip(lower_bound=0.0)
            .alias("remaining_session_wall_minutes"),
            ((pl.col("next_session_start_ms") - pl.col("session_end_ms")) / 60_000.0)
            .alias("next_session_gap_minutes"),
            ((pl.col("session_start_ms") - pl.col("previous_session_end_ms")) / 60_000.0)
            .alias("previous_session_gap_minutes"),
            pl.col("exposure_date_int")
            .cast(pl.Utf8)
            .str.strptime(pl.Date, format="%Y%m%d")
            .alias("exposure_date"),
        )
    )

    observation_end_ms = int(block_table.select(pl.col("session_end_ms").max()).item())
    return_columns: list[pl.Expr] = []
    for horizon_hours in (1, 6, 24):
        horizon_ms = horizon_hours * 60 * 60 * 1000
        return_columns.append(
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
    session_panel = session_panel.with_columns(return_columns)

    daily = pl.read_parquet(DAILY_PANEL_PATH).select(
        pl.col("user_id").cast(pl.Int32),
        pl.col("date").cast(pl.Date),
        pl.col("usage_minutes").cast(pl.Float64).alias("daily_usage_minutes"),
    )
    next_day_usage = daily.select(
        "user_id",
        (pl.col("date") - pl.duration(days=1)).alias("exposure_date"),
        pl.col("daily_usage_minutes").alias("next_day_usage_minutes"),
    )
    prior_day_usage = daily.select(
        "user_id",
        (pl.col("date") + pl.duration(days=1)).alias("exposure_date"),
        pl.col("daily_usage_minutes").alias("prior_day_usage_minutes"),
    )
    return (
        session_panel.join(next_day_usage, on=["user_id", "exposure_date"], how="left")
        .join(prior_day_usage, on=["user_id", "exposure_date"], how="left")
        .with_columns(
            pl.col("early_recommendation_rows")
            .cast(pl.Float64)
            .log1p()
            .alias("log1p_early_recommendations"),
            pl.col("early_play_minutes").log1p().alias("log1p_early_play_minutes"),
            (
                2.0
                * np.pi
                * ((pl.col("early_window_end_ms") / 1000.0) % 86_400.0)
                / 86_400.0
            )
            .sin()
            .alias("early_end_time_sin"),
            (
                2.0
                * np.pi
                * ((pl.col("early_window_end_ms") / 1000.0) % 86_400.0)
                / 86_400.0
            )
            .cos()
            .alias("early_end_time_cos"),
            pl.col("remaining_recommendations")
            .cast(pl.Float64)
            .log1p()
            .alias("log1p_remaining_recommendations"),
            pl.col("remaining_play_minutes").log1p().alias("log1p_remaining_play_minutes"),
            pl.col("next_session_gap_minutes")
            .clip(lower_bound=0.0)
            .log1p()
            .alias("log1p_next_session_gap_minutes"),
            pl.col("next_day_usage_minutes").log1p().alias("log1p_next_day_usage_minutes"),
            pl.col("prior_day_usage_minutes").log1p().alias("log1p_prior_day_usage_minutes"),
        )
    )


def prune_twfe_singletons(frame: pd.DataFrame) -> pd.DataFrame:
    """Repeatedly drop rows whose user or date appears only once, until none is left."""
    out = frame.copy()
    while True:
        user_counts = out.groupby("user_id", observed=True)["user_id"].transform("size")
        date_counts = out.groupby("exposure_date", observed=True)["exposure_date"].transform("size")
        keep = (user_counts >= 2) & (date_counts >= 2)
        if bool(keep.all()):
            return out
        out = out.loc[keep].copy()


def residualize_two_way(
    values: np.ndarray,
    user_codes: np.ndarray,
    date_codes: np.ndarray,
    tolerance: float = 1e-11,
    max_iterations: int = 10_000,
) -> tuple[np.ndarray, int, float]:
    """Remove user and date fixed effects from the columns of `values` by alternating projections.

    Returns:
        (residualized values, iterations used, last maximum change).
    """
    residual = np.asarray(values, dtype=float).copy()
    if residual.ndim == 1:
        residual = residual[:, None]
    n_users = int(user_codes.max()) + 1
    n_dates = int(date_codes.max()) + 1
    user_counts = np.bincount(user_codes, minlength=n_users).astype(float)
    date_counts = np.bincount(date_codes, minlength=n_dates).astype(float)
    max_change = np.inf
    for iteration in range(1, max_iterations + 1):
        previous = residual.copy()
        for column in range(residual.shape[1]):
            user_sums = np.bincount(user_codes, weights=residual[:, column], minlength=n_users)
            residual[:, column] -= (user_sums / user_counts)[user_codes]
        for column in range(residual.shape[1]):
            date_sums = np.bincount(date_codes, weights=residual[:, column], minlength=n_dates)
            residual[:, column] -= (date_sums / date_counts)[date_codes]
        max_change = float(np.max(np.abs(residual - previous)))
        if max_change < tolerance:
            return residual, iteration, max_change
    raise RuntimeError(f"Two-way absorption failed to converge; max_change={max_change:.3e}")


def fit_twfe(
    panel: pl.DataFrame,
    outcome: str,
    exposure: str = "early_mean_eu",
    controls: list[str] | None = None,
) -> dict[str, object]:
    """Regress an outcome on the standardized early exposure with user and date fixed effects (and optional controls).

    Standard errors are clustered by user. Returns the estimate, standard error and fit details.
    """
    controls = controls or []
    columns = ["user_id", "exposure_date", exposure, outcome, *controls]
    frame = panel.select(columns).drop_nulls().to_pandas()
    numeric = [exposure, outcome, *controls]
    finite_mask = np.isfinite(frame[numeric].to_numpy(dtype=float)).all(axis=1)
    frame = prune_twfe_singletons(frame.loc[finite_mask].copy())

    user_codes, unique_users = pd.factorize(frame["user_id"], sort=True)
    date_codes, unique_dates = pd.factorize(frame["exposure_date"], sort=True)
    design_columns = [exposure, *controls]
    matrix = frame[[outcome, *design_columns]].to_numpy(dtype=float)
    residualized, iterations, max_change = residualize_two_way(
        matrix, user_codes.astype(int), date_codes.astype(int)
    )
    y = residualized[:, 0]
    x = residualized[:, 1:]
    xtx_inverse = np.linalg.pinv(x.T @ x)
    coefficients = xtx_inverse @ (x.T @ y)
    errors = y - x @ coefficients

    meat = np.zeros((x.shape[1], x.shape[1]), dtype=float)
    for cluster in range(len(unique_users)):
        mask = user_codes == cluster
        score = x[mask].T @ errors[mask]
        meat += np.outer(score, score)
    covariance = xtx_inverse @ meat @ xtx_inverse
    n = len(frame)
    g = len(unique_users)
    k = x.shape[1]
    if g > 1 and n > k:
        covariance *= (g / (g - 1)) * ((n - 1) / (n - k))
    standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))

    beta = float(coefficients[0])
    se = float(standard_errors[0])
    z_value = beta / se if se > 0 else np.nan
    p_value = float(2.0 * stats.norm.sf(abs(z_value))) if np.isfinite(z_value) else np.nan
    exposure_sd = float(frame[exposure].std(ddof=1))

    if outcome.startswith("return_within_"):
        standardized_effect = 100.0 * beta * exposure_sd
        standardized_effect_unit = f"percentage_points_per_1sd_{exposure}"
    elif outcome.startswith("log1p_"):
        standardized_effect = 100.0 * np.expm1(beta * exposure_sd)
        standardized_effect_unit = f"percent_change_in_1plus_outcome_per_1sd_{exposure}"
    else:
        standardized_effect = beta * exposure_sd
        standardized_effect_unit = f"outcome_units_per_1sd_{exposure}"

    return {
        "outcome": outcome,
        "exposure": exposure,
        "controls": ",".join(controls) if controls else "none",
        "n_observations": n,
        "n_users": g,
        "n_dates": len(unique_dates),
        "coefficient_exposure": beta,
        "clustered_se": se,
        "z_value": z_value,
        "p_value": p_value,
        "ci95_low": beta - 1.96 * se,
        "ci95_high": beta + 1.96 * se,
        "exposure_sd": exposure_sd,
        "standardized_effect": standardized_effect,
        "standardized_effect_unit": standardized_effect_unit,
        "absorption_iterations": iterations,
        "absorption_max_change": max_change,
    }


def pearson_result(
    panel: pl.DataFrame,
    outcome: str,
    exposure: str = "early_mean_eu",
) -> dict[str, object]:
    """Return the Pearson correlation between the exposure and the outcome over rows where both are finite."""
    frame = (
        panel.select(exposure, outcome)
        .drop_nulls()
        .filter(
            pl.col(exposure).is_finite()
            & pl.col(outcome).is_finite()
        )
        .to_pandas()
    )
    correlation, p_value = stats.pearsonr(frame[exposure], frame[outcome])
    return {
        "outcome": outcome,
        "exposure": exposure,
        "n_observations": len(frame),
        "pearson_correlation": float(correlation),
        "p_value": float(p_value),
    }


def main() -> None:
    """Check the inputs, build the session panel, check the session mapping, fit every outcome and write the results."""
    for path, label in (
        (SESSION_MAP_PATH, "session map"),
        (SCORES_GLOB, "recommendation score shards"),
        (EU_GLOB, "canonical EU label shards"),
        (TARGET_PATH, "all-recommendation target table"),
        (DAILY_PANEL_PATH, "daily usage panel"),
    ):
        require(path, label)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    print(f"Building timestamp-block table with FIRST_BLOCKS={FIRST_BLOCKS} ...")
    blocks = build_block_table()
    validation = blocks.select(
        pl.len().alias("block_rows"),
        pl.col("user_id").n_unique().alias("users"),
        pl.struct(["user_id", "session_ordinal"]).n_unique().alias("sessions"),
        pl.col("recommendation_rows").sum().alias("recommendation_rows"),
        pl.col("date_values").max().alias("max_dates_per_block"),
    ).to_dicts()[0]

    stored = pl.read_parquet(SESSION_MAP_PATH).select(
        pl.len().alias("sessions"),
        pl.col("user_id").n_unique().alias("users"),
        pl.col("recommendation_rows").sum().alias("recommendation_rows"),
        pl.col("timestamp_blocks").sum().alias("block_rows"),
    ).to_dicts()[0]
    for key in ("sessions", "users", "recommendation_rows", "block_rows"):
        if int(validation[key]) != int(stored[key]):
            raise AssertionError(f"Session mapping mismatch for {key}: {validation[key]} != {stored[key]}")
    stored_session_keys = pl.read_parquet(SESSION_MAP_PATH).select(
        pl.col("user_id").cast(pl.Int32),
        pl.col("session_ordinal").cast(pl.Int64),
        pl.col("session_start_ms").cast(pl.Int64).alias("expected_session_start_ms"),
        pl.col("session_end_ms").cast(pl.Int64).alias("expected_session_end_ms"),
    )
    mapped_session_keys = blocks.select(
        "user_id", "session_ordinal", "session_start_ms", "session_end_ms"
    ).unique()
    mapping_mismatches = (
        mapped_session_keys.join(
            stored_session_keys,
            on=["user_id", "session_ordinal"],
            how="left",
            validate="1:1",
        )
        .filter(
            pl.col("expected_session_start_ms").is_null()
            | (pl.col("session_start_ms") != pl.col("expected_session_start_ms"))
            | (pl.col("session_end_ms") != pl.col("expected_session_end_ms"))
        )
        .height
    )
    if mapping_mismatches:
        raise AssertionError(f"Found {mapping_mismatches} session-key mapping mismatches")
    validation["session_key_mapping_mismatches"] = int(mapping_mismatches)
    validation["blocks_with_multiple_raw_dates"] = int(
        blocks.filter(pl.col("date_values") > 1).height
    )

    print("Aggregating the session response panel ...")
    panel = build_session_panel(blocks)
    panel.write_parquet(SESSION_PANEL_PATH, compression="zstd")

    outcomes = [
        "log1p_remaining_play_minutes",
        "log1p_remaining_recommendations",
        "log1p_next_session_gap_minutes",
        "return_within_1h",
        "return_within_6h",
        "return_within_24h",
        "log1p_next_day_usage_minutes",
    ]
    correlations = pd.DataFrame(
        [pearson_result(panel, outcome, exposure="early_mean_eu") for outcome in outcomes]
    )
    correlations.to_csv(CORRELATION_PATH, index=False)

    coefficient_rows: list[dict[str, object]] = []
    for outcome in outcomes:
        print(f"Fitting {outcome} ...")
        unadjusted = fit_twfe(panel, outcome, exposure="early_mean_eu")
        unadjusted["model"] = "User/date TWFE"
        coefficient_rows.append(unadjusted)

        adjusted_controls = [
            "log1p_early_recommendations",
            "log1p_early_play_minutes",
        ]
        if outcome in {
            "log1p_next_session_gap_minutes",
            "return_within_1h",
            "return_within_6h",
            "return_within_24h",
        }:
            adjusted_controls.extend(["early_end_time_sin", "early_end_time_cos"])
        if outcome == "log1p_next_day_usage_minutes":
            adjusted_controls.append("log1p_prior_day_usage_minutes")
        adjusted = fit_twfe(
            panel,
            outcome,
            exposure="early_mean_eu",
            controls=adjusted_controls,
        )
        adjusted["model"] = "Adjusted user/date TWFE"
        coefficient_rows.append(adjusted)
    coefficients = pd.DataFrame(coefficient_rows)
    coefficients.to_csv(COEFFICIENT_PATH, index=False)

    summary = {
        "first_timestamp_blocks": FIRST_BLOCKS,
        "exposure_definition": (
            "unweighted mean of canonical EU labels observed in the first timestamp "
            "blocks; sessions without an EU label in the early window are excluded"
        ),
        "analysis_scope": (
            "post-burn-in sessions reaching the specified number of timestamp blocks"
        ),
        "mapping_validation": {key: int(value) for key, value in validation.items()},
        "analysis_sessions": panel.height,
        "analysis_sessions_with_early_mean_eu": int(
            panel.get_column("early_mean_eu").is_not_null().sum()
        ),
        "analysis_users": panel["user_id"].n_unique(),
        "analysis_dates": panel["exposure_date"].n_unique(),
        "share_all_sessions_retained": panel.height / int(stored["sessions"]),
        "early_mean_eu": panel.select(
            pl.col("early_mean_eu").mean().alias("mean"),
            pl.col("early_mean_eu").std().alias("sd"),
            pl.col("early_mean_eu").quantile(0.01).alias("p01"),
            pl.col("early_mean_eu").quantile(0.10).alias("p10"),
            pl.col("early_mean_eu").median().alias("median"),
            pl.col("early_mean_eu").quantile(0.90).alias("p90"),
            pl.col("early_mean_eu").quantile(0.99).alias("p99"),
            pl.col("early_eu_coverage").mean().alias("mean_label_coverage"),
        ).to_dicts()[0],
        "outcome_means": panel.select(
            pl.col("remaining_play_minutes").mean(),
            pl.col("remaining_recommendations").mean(),
            pl.col("next_session_gap_minutes").mean(),
            pl.col("return_within_1h").mean(),
            pl.col("return_within_6h").mean(),
            pl.col("return_within_24h").mean(),
            pl.col("next_day_usage_minutes").mean(),
        ).to_dicts()[0],
        "files": {
            "session_panel": str(SESSION_PANEL_PATH),
            "twfe_coefficients": str(COEFFICIENT_PATH),
            "correlations": str(CORRELATION_PATH),
        },
        "interpretation_warning": (
            "These are predictive associations. Conditioning on reaching the early-window "
            "cutoff and unmeasured within-day state preclude a causal interpretation."
        ),
    }
    with SUMMARY_PATH.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, default=str)

    display_columns = [
        "outcome",
        "model",
        "controls",
        "n_observations",
        "coefficient_exposure",
        "clustered_se",
        "p_value",
        "standardized_effect",
        "standardized_effect_unit",
    ]
    print("\nRaw correlations")
    print(correlations.to_string(index=False))
    print("\nUser/date TWFE results")
    print(coefficients[display_columns].to_string(index=False))
    print(f"\nWrote outputs to {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
