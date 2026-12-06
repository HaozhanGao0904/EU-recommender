"""Predict and rank post-period random recommendations for Notebook 13.

The eligible cohort is the Notebook 12 model-ready population restricted to a
finite positive watch ratio.  Three serving-safe scores are produced:

1. predicted EU from the final Notebook 11 checkpoint;
2. predicted completion probability from the frozen Notebook 05 y_complete
   head (whose canonical target is watch ratio >= 1); and
3. the frozen Notebook 08 video/recommender score, equal to the Notebook 06
   weighted sum of all ten engagement probabilities.

Recommendations are ranked separately within each user.  All model inputs are
strictly pre-interaction features constructed by Notebook 12.  Observed
outcomes are copied only as audit columns and are never passed to either model.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import torch

import kuairand_eu_mlp as eu_mlp
import kuairand_multitask_mlp as engagement_mlp
from kuairand_post_random_eu_features import (
    atomic_json,
    file_contract,
    json_fingerprint,
    locate_project_root,
    read_json,
)


CODE_VERSION = 3
COMPLETION_HEAD = "y_complete"
COMPLETION_MODEL_TARGET = "1[watch_ratio_raw >= 1]"
STRICT_COMPLETION_AUDIT_TARGET = "1[watch_ratio_raw > 1]"
RANK_METHOD = "average"

PREDICTION_COLUMNS = [
    "pred_eu",
    *[f"pred_{target}" for target in engagement_mlp.TARGET_COLUMNS],
    "pred_video_score",
]

RANK_COLUMNS = [
    "rank_pred_eu_within_user",
    "rank_pred_completion_within_user",
    "rank_pred_video_score_within_user",
]

PERCENTILE_COLUMNS = [
    "percentile_pred_eu_within_user",
    "percentile_pred_completion_within_user",
    "percentile_pred_video_score_within_user",
]

OUTPUT_COLUMNS = [
    "source_file",
    "source_row_index",
    "user_id",
    "video_id",
    "time_ms",
    "date",
    "hourmin",
    "i_cat_level1_id",
    "i_cat_level2_id",
    "i_cat_level3_id",
    "play_time_ms",
    "duration_ms",
    "watch_ratio_raw",
    "observed_completion_wr_gt_1",
    "observed_completion_wr_ge_1",
    "eu_training_user",
    "has_preperiod_history",
    "cold_start_user",
    "eligible_random_recommendations_for_user",
    *PREDICTION_COLUMNS,
    *RANK_COLUMNS,
    *PERCENTILE_COLUMNS,
]


def _env_bool(name: str, default: bool) -> bool:
    """Read a Boolean flag from environment variable `name` (1/true/yes/y or 0/false/no/n); `default` if unset."""
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise ValueError(f"{name} must be a Boolean flag")


@dataclass(frozen=True)
class RankingConfig:
    """Settings for scoring and ranking the post-period random rows with the EU and completion models."""
    project_root: Path
    run_mode: str
    output_root: Path
    device_request: str = "auto"
    inference_batch_size: int = 65_536
    output_row_group_size: int = 250_000
    compression: str = "snappy"
    smoke_parts: int = 1
    overwrite_output: bool = False

    @property
    def processed_root(self) -> Path:
        """Folder of processed data under the project root."""
        return self.project_root / "processed_data_KuaiRand"

    @property
    def feature_root(self) -> Path:
        """Post-period random-row features built by kuairand_post_random_eu_features.py (Notebook 12)."""
        return self.processed_root / "kuairand_post_random_eu_features_v1"

    @property
    def feature_parts_root(self) -> Path:
        """Folder of the feature parts."""
        return self.feature_root / "parts"

    @property
    def eu_model_root(self) -> Path:
        """Trained EU-prediction model."""
        return self.processed_root / "kuairand_eu_prediction_mlp_v1_75epochs"

    @property
    def engagement_model_root(self) -> Path:
        """Trained multi-task engagement (completion) model."""
        return (
            self.project_root
            / "python_code_KuaiRand_full"
            / "model_outputs"
            / "kuairand_multitask_mlp_apr08_11_train_apr12_val_50epochs_v2"
        )

    @property
    def head_weights_path(self) -> Path:
        """Weights that combine the engagement heads into one video score."""
        return (
            self.processed_root
            / "kuairand_head_weights_apr13_train_apr14_validation_v1"
            / "weight_estimation_raw_probability_v1"
            / "head_weights.json"
        )

    @property
    def established_score_manifest_path(self) -> Path:
        """Manifest of the earlier structural recommender score, used to check the score definition."""
        return (
            self.processed_root
            / "kuairand_structural_eu_apr08_21_v2"
            / "eu_recommender_score_manifest.json"
        )

    @property
    def parts_root(self) -> Path:
        """Folder of output prediction parts."""
        return self.output_root / "parts"

    @property
    def audits_root(self) -> Path:
        """Folder of per-part audit JSON files."""
        return self.output_root / "part_audits"

    @property
    def contract_path(self) -> Path:
        """Prediction contract (inputs, models, fingerprint) of this run."""
        return self.output_root / "prediction_contract.json"

    @property
    def manifest_path(self) -> Path:
        """Run summary written when every part is finished."""
        return self.output_root / "run_summary.json"

    def validate(self) -> None:
        """Check the settings (run mode, sizes, device, a dedicated output folder) and that every input exists."""
        if self.run_mode not in {"full", "smoke"}:
            raise ValueError("run_mode must be full or smoke")
        if self.inference_batch_size < 1 or self.output_row_group_size < 1:
            raise ValueError("Batch and row-group sizes must be positive")
        if self.smoke_parts < 1:
            raise ValueError("smoke_parts must be positive")
        if self.device_request not in {"auto", "cpu", "mps", "cuda"}:
            raise ValueError("device_request must be auto, cpu, mps, or cuda")
        required = [
            self.feature_root / "run_summary.json",
            self.feature_root / "feature_construction_contract.json",
            self.feature_root / "_SUCCESS",
            self.eu_model_root / "model" / "model_spec.json",
            self.eu_model_root / "model" / "best_model.pt",
            self.eu_model_root / "training_statistics.json",
            self.engagement_model_root / "model_spec.json",
            self.engagement_model_root / "best_model.pt",
            self.engagement_model_root / "training_statistics.json",
            self.head_weights_path,
            self.established_score_manifest_path,
        ]
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(path)
        if not self.feature_parts_root.is_dir():
            raise FileNotFoundError(self.feature_parts_root)
        forbidden = {
            self.project_root.resolve(),
            self.processed_root.resolve(),
            Path.home().resolve(),
            Path("/").resolve(),
        }
        if self.output_root.resolve() in forbidden:
            raise ValueError("output_root must be a dedicated subdirectory")

    def public_dict(self) -> dict[str, Any]:
        """Return the settings as a JSON-serializable dict (paths as strings)."""
        value = asdict(self)
        value["project_root"] = str(self.project_root)
        value["output_root"] = str(self.output_root)
        return value


def config_from_environment() -> RankingConfig:
    """Build the configuration from KUAIRAND_13_* environment variables, with full-run defaults."""
    project_root = locate_project_root()
    run_mode = os.getenv("KUAIRAND_13_RUN_MODE", "full").strip().lower()
    default_name = (
        "kuairand_post_random_rank_predictions_v1_smoke"
        if run_mode == "smoke"
        else "kuairand_post_random_rank_predictions_v1"
    )
    config = RankingConfig(
        project_root=project_root,
        run_mode=run_mode,
        output_root=Path(
            os.getenv(
                "KUAIRAND_13_OUTPUT_ROOT",
                str(project_root / "processed_data_KuaiRand" / default_name),
            )
        ).expanduser().resolve(),
        device_request=os.getenv("KUAIRAND_13_DEVICE", "auto").strip().lower(),
        inference_batch_size=int(
            os.getenv("KUAIRAND_13_BATCH_SIZE", "65536")
        ),
        output_row_group_size=int(
            os.getenv("KUAIRAND_13_ROW_GROUP_SIZE", "250000")
        ),
        compression=os.getenv("KUAIRAND_13_COMPRESSION", "snappy"),
        smoke_parts=int(os.getenv("KUAIRAND_13_SMOKE_PARTS", "1")),
        overwrite_output=_env_bool("KUAIRAND_13_OVERWRITE", False),
    )
    config.validate()
    return config


def resolve_device(requested: str) -> torch.device:
    """Return the torch device to use: `requested` if not "auto" (checked for availability), else CUDA, MPS or CPU."""
    if requested != "auto":
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable")
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _feature_columns(contract: dict[str, Any]) -> list[str]:
    """List every input column of a feature contract once, in contract order."""
    return list(
        dict.fromkeys(
            list(contract["continuous_features"])
            + list(contract["binary_features"])
            + list(contract["one_hot_features"])
            + list(contract["embedding_features"])
        )
    )


def selected_input_parts(config: RankingConfig) -> list[Path]:
    """Return the feature parts of the finished feature run, checking its status, success marker and part list."""
    summary = read_json(config.feature_root / "run_summary.json")
    if summary.get("status") != "complete":
        raise ValueError("Notebook 12 feature run is incomplete")
    marker = (config.feature_root / "_SUCCESS").read_text().strip()
    if marker != summary["fingerprint"]:
        raise ValueError("Notebook 12 success marker is stale")
    parts = [Path(path) for path in summary["artifacts"]["parts"]]
    if len(parts) != int(summary["parts"]):
        raise AssertionError("Notebook 12 part manifest is inconsistent")
    if not all(path.is_file() for path in parts):
        raise FileNotFoundError("A Notebook 12 feature part is missing")
    if config.run_mode == "smoke":
        parts = parts[: config.smoke_parts]
    return parts


def load_contracts(
    config: RankingConfig,
    expected_eu_fingerprint: str = "f6d3c7b354aa31e3",
) -> dict[str, Any]:
    """Load the specs, training statistics and head weights of both models and check their fingerprints.

    Returns:
        A dict of these resources, used by the prediction steps.
    """
    eu_spec = read_json(config.eu_model_root / "model" / "model_spec.json")
    eu_statistics = read_json(config.eu_model_root / "training_statistics.json")
    engagement_spec = read_json(config.engagement_model_root / "model_spec.json")
    engagement_statistics = read_json(
        config.engagement_model_root / "training_statistics.json"
    )
    weights = read_json(config.head_weights_path)
    established_score_manifest = read_json(
        config.established_score_manifest_path
    )
    eu_contract = eu_spec["feature_contract"]
    engagement_contract = engagement_spec["feature_contract"]
    for family in [
        "continuous_features",
        "binary_features",
        "one_hot_features",
        "embedding_features",
        "categorical_cardinalities",
        "embedding_dimensions",
    ]:
        if eu_contract[family] != engagement_contract[family]:
            if family == "continuous_features":
                base = eu_contract[family][
                    : len(engagement_contract[family])
                ]
                if base == engagement_contract[family]:
                    continue
            raise AssertionError(
                f"EU and engagement model contracts disagree for {family}"
            )
    if _feature_columns(eu_contract)[:53] != _feature_columns(
        engagement_contract
    ):
        # Ordering by feature families, rather than a set comparison, is the
        # relevant encoder contract.  The explicit family checks above are
        # authoritative; this guard catches an unexpected future layout.
        base_set = set(_feature_columns(engagement_contract))
        if not base_set.issubset(set(_feature_columns(eu_contract))):
            raise AssertionError("EU model does not contain all engagement inputs")
    if weights["head_order"] != engagement_mlp.TARGET_COLUMNS:
        raise AssertionError("Head-weight order does not match the model heads")
    if weights["score_formula"] != "sum_h weight_h * pred_h":
        raise AssertionError("Unexpected saved video-score formula")
    if eu_spec["training_fingerprint"] != expected_eu_fingerprint:
        raise AssertionError("Unexpected EU predictor training fingerprint")
    if engagement_spec["training_fingerprint"] != "9b6adfd1f0012270":
        raise AssertionError("Unexpected engagement predictor fingerprint")
    established_contract = established_score_manifest["score_contract"]
    if (
        established_contract["weights_on_raw_probabilities"]
        != weights["weights_on_raw_probabilities"]
        or established_contract["head_order"] != weights["head_order"]
        or established_score_manifest["upstream"]["training_fingerprint"]
        != engagement_spec["training_fingerprint"]
    ):
        raise AssertionError(
            "Saved head weights do not reproduce the established Notebook 8 score"
        )
    return {
        "eu_spec": eu_spec,
        "eu_statistics": eu_statistics,
        "engagement_spec": engagement_spec,
        "engagement_statistics": engagement_statistics,
        "head_weights": weights,
        "established_score_manifest": established_score_manifest,
    }


def prediction_contract(
    config: RankingConfig,
    resources: dict[str, Any],
    part_names: list[str],
) -> dict[str, Any]:
    """Describe the prediction run (source features, models, score definitions, parts) and add its fingerprint."""
    feature_summary = read_json(config.feature_root / "run_summary.json")
    value: dict[str, Any] = {
        "code_version": CODE_VERSION,
        "run_mode": config.run_mode,
        "source_feature_fingerprint": feature_summary["fingerprint"],
        "source_parts": part_names,
        "source_feature_artifacts": {
            "run_summary": file_contract(
                config.feature_root / "run_summary.json"
            ),
            "selected_parts": [
                file_contract(config.feature_parts_root / part_name)
                for part_name in part_names
            ],
        },
        "row_selection": (
            "Notebook 12 model-ready post-random rows with finite "
            "watch_ratio_raw > 0"
        ),
        "expected_full_rows": 1_139_408,
        "models": {
            "eu": {
                "training_fingerprint": resources["eu_spec"][
                    "training_fingerprint"
                ],
                "checkpoint": file_contract(
                    config.eu_model_root / "model" / "best_model.pt"
                ),
                "model_spec": file_contract(
                    config.eu_model_root / "model" / "model_spec.json"
                ),
                "training_statistics": file_contract(
                    config.eu_model_root / "training_statistics.json"
                ),
            },
            "engagement": {
                "training_fingerprint": resources["engagement_spec"][
                    "training_fingerprint"
                ],
                "checkpoint": file_contract(
                    config.engagement_model_root / "best_model.pt"
                ),
                "model_spec": file_contract(
                    config.engagement_model_root / "model_spec.json"
                ),
                "training_statistics": file_contract(
                    config.engagement_model_root / "training_statistics.json"
                ),
            },
        },
        "completion_prediction_target": COMPLETION_MODEL_TARGET,
        "strict_completion_audit_target": STRICT_COMPLETION_AUDIT_TARGET,
        "video_score": {
            "definition": "existing Notebook 08 toy recommender/video score",
            "formula": "sum_h weight_h * predicted_probability_h",
            "probability_standardization": False,
            "intercept": float(resources["head_weights"]["score_intercept"]),
            "head_order": resources["head_weights"]["head_order"],
            "weights": resources["head_weights"][
                "weights_on_raw_probabilities"
            ],
            "weight_artifact": file_contract(config.head_weights_path),
            "established_score_manifest": file_contract(
                config.established_score_manifest_path
            ),
        },
        "ranking": {
            "scope": "within user over all eligible post-random recommendations",
            "direction": "descending; rank 1 is highest",
            "tie_method": RANK_METHOD,
            "percentile_direction": "1 is highest and 0 is lowest",
        },
        "current_or_future_outcome_used_as_model_input": False,
        "output_columns": OUTPUT_COLUMNS,
    }
    value["fingerprint"] = json_fingerprint(value)
    return value


def load_models(
    config: RankingConfig,
    resources: dict[str, Any],
) -> tuple[
    eu_mlp.EURegressor,
    engagement_mlp.MultiHeadMLP,
    torch.device,
    dict[str, Any],
]:
    """Rebuild the EU and engagement models from their checkpoints on the chosen device, in evaluation mode.

    Returns:
        (eu_model, engagement_model, device, checkpoints).
    """
    device = resolve_device(config.device_request)
    eu_spec = resources["eu_spec"]
    eu_model = eu_mlp.EURegressor(
        eu_spec["feature_contract"],
        tuple(eu_spec["architecture"]["hidden_sizes"]),
        float(eu_spec["architecture"]["dropout_after_each_hidden_layer"]),
    )
    eu_checkpoint = torch.load(
        config.eu_model_root / "model" / "best_model.pt",
        map_location="cpu",
        weights_only=False,
    )
    if eu_checkpoint["training_fingerprint"] != eu_spec["training_fingerprint"]:
        raise AssertionError("EU checkpoint fingerprint mismatch")
    eu_model.load_state_dict(eu_checkpoint["state_dict"])

    engagement_spec = resources["engagement_spec"]
    engagement_model = engagement_mlp.MultiHeadMLP(
        engagement_spec["feature_contract"],
        tuple(engagement_spec["architecture"]["shared_hidden_layers"]),
        float(
            engagement_spec["architecture"][
                "dropout_after_each_hidden_layer"
            ]
        ),
    )
    engagement_checkpoint = torch.load(
        config.engagement_model_root / "best_model.pt",
        map_location="cpu",
        weights_only=False,
    )
    if (
        engagement_checkpoint["training_fingerprint"]
        != engagement_spec["training_fingerprint"]
    ):
        raise AssertionError("Engagement checkpoint fingerprint mismatch")
    engagement_model.load_state_dict(
        engagement_checkpoint["model_state_dict"]
    )
    eu_model.to(device).eval()
    engagement_model.to(device).eval()
    checkpoints = {
        "eu_best_epoch": int(eu_checkpoint["epoch"]),
        "engagement_best_epoch": int(
            engagement_checkpoint["best_epoch"]
        ),
    }
    return eu_model, engagement_model, device, checkpoints


def _move_model_inputs(
    batch: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    """Move the four model input tensors of a batch to `device`."""
    return {
        name: batch[name].to(device)
        for name in ["continuous", "binary", "one_hot", "embedding"]
    }


def predict_frame(
    frame: pl.DataFrame,
    config: RankingConfig,
    resources: dict[str, Any],
    eu_model: eu_mlp.EURegressor,
    engagement_model: engagement_mlp.MultiHeadMLP,
    device: torch.device,
) -> pl.DataFrame:
    """Add model predictions to a feature part: predicted EU, the engagement heads, and the combined video score.

    Only rows inside the EU-label support with a finite, positive watch ratio are accepted.
    """
    if frame.is_empty():
        raise ValueError("Cannot predict an empty feature part")
    if not (
        frame["within_eu_label_training_support"].eq(1).all()
        and frame["watch_ratio_raw"].is_finite().all()
        and (frame["watch_ratio_raw"] > 0).all()
    ):
        raise AssertionError("Prediction frame is outside the positive-WR cohort")
    table = frame.to_arrow()
    if eu_mlp.TARGET_COLUMN not in table.column_names:
        table = table.append_column(
            eu_mlp.TARGET_COLUMN,
            pa.array(np.zeros(table.num_rows, dtype=np.float32)),
        )
    n_rows = frame.height
    eu_prediction = np.empty(n_rows, dtype=np.float32)
    engagement_probability = np.empty(
        (n_rows, len(engagement_mlp.TARGET_COLUMNS)), dtype=np.float32
    )
    eu_contract = resources["eu_spec"]["feature_contract"]
    engagement_contract = resources["engagement_spec"]["feature_contract"]
    eu_statistics = resources["eu_statistics"]
    engagement_statistics = resources["engagement_statistics"]
    target_center = float(eu_statistics["target_center"])
    target_scale = float(eu_statistics["target_scale"])

    with torch.no_grad():
        for start in range(0, n_rows, config.inference_batch_size):
            stop = min(start + config.inference_batch_size, n_rows)
            positions = np.arange(start, stop, dtype=np.int64)
            eu_batch = eu_mlp._model_batch(
                table, positions, eu_contract, eu_statistics
            )
            engagement_batch = engagement_mlp._batch_from_table(
                table, positions, engagement_contract, engagement_statistics
            )
            eu_inputs = _move_model_inputs(eu_batch, device)
            engagement_inputs = _move_model_inputs(engagement_batch, device)
            standardized_eu = eu_model(**eu_inputs)
            logits = engagement_model(**engagement_inputs)
            eu_prediction[start:stop] = (
                standardized_eu.detach().cpu().numpy() * target_scale
                + target_center
            ).astype(np.float32)
            engagement_probability[start:stop] = (
                torch.sigmoid(logits).detach().cpu().numpy().astype(np.float32)
            )

    weights = np.asarray(
        [
            resources["head_weights"]["weights_on_raw_probabilities"][head]
            for head in engagement_mlp.TARGET_COLUMNS
        ],
        dtype=np.float64,
    )
    video_score = (
        engagement_probability.astype(np.float64) @ weights
        + float(resources["head_weights"]["score_intercept"])
    )
    expressions: list[pl.Series] = [
        pl.Series("pred_eu", eu_prediction, dtype=pl.Float32),
        *[
            pl.Series(
                f"pred_{target}",
                engagement_probability[:, index],
                dtype=pl.Float32,
            )
            for index, target in enumerate(engagement_mlp.TARGET_COLUMNS)
        ],
        pl.Series("pred_video_score", video_score, dtype=pl.Float64),
    ]
    return frame.with_columns(expressions)


def add_observed_audits_and_ranks(frame: pl.DataFrame) -> pl.DataFrame:
    """Add observed completion flags and, within each user, the rank and percentile of every prediction column."""
    ranked = frame.with_columns(
        [
            (pl.col("watch_ratio_raw") > 1)
            .cast(pl.Int8)
            .alias("observed_completion_wr_gt_1"),
            (pl.col("watch_ratio_raw") >= 1)
            .cast(pl.Int8)
            .alias("observed_completion_wr_ge_1"),
            pl.len()
            .over("user_id")
            .cast(pl.Int32)
            .alias("eligible_random_recommendations_for_user"),
            pl.col("pred_eu")
            .rank(method=RANK_METHOD, descending=True)
            .over("user_id")
            .cast(pl.Float32)
            .alias("rank_pred_eu_within_user"),
            pl.col("pred_y_complete")
            .rank(method=RANK_METHOD, descending=True)
            .over("user_id")
            .cast(pl.Float32)
            .alias("rank_pred_completion_within_user"),
            pl.col("pred_video_score")
            .rank(method=RANK_METHOD, descending=True)
            .over("user_id")
            .cast(pl.Float32)
            .alias("rank_pred_video_score_within_user"),
        ]
    )
    n = pl.col("eligible_random_recommendations_for_user").cast(pl.Float64)
    percentile_expressions = []
    for rank_column, percentile_column in zip(
        RANK_COLUMNS, PERCENTILE_COLUMNS
    ):
        percentile_expressions.append(
            pl.when(n > 1)
            .then((n - pl.col(rank_column)) / (n - 1))
            .otherwise(1.0)
            .cast(pl.Float32)
            .alias(percentile_column)
        )
    return ranked.with_columns(percentile_expressions)


def validate_output(
    frame: pl.DataFrame, resources: dict[str, Any]
) -> dict[str, Any]:
    """Check an output part (schema, unique row keys, finite predictions, rank ranges, completion audits).

    Returns:
        An audit dict with row counts and sums of each prediction column.
    """
    if frame.columns != OUTPUT_COLUMNS:
        raise AssertionError("Notebook 13 output schema/order is incorrect")
    if frame.select(
        pl.struct(["source_file", "source_row_index"]).n_unique()
    ).item() != frame.height:
        raise AssertionError("Output source-row keys are not unique")
    if frame.select(
        pl.struct(["user_id", "time_ms", "video_id"]).n_unique()
    ).item() != frame.height:
        raise AssertionError("Output recommendation keys are not unique")
    for column in PREDICTION_COLUMNS + RANK_COLUMNS + PERCENTILE_COLUMNS:
        if not np.isfinite(frame[column].to_numpy()).all():
            raise ValueError(f"Nonfinite prediction/rank column: {column}")
    for target in engagement_mlp.TARGET_COLUMNS:
        probability = frame[f"pred_{target}"].to_numpy()
        if np.any(probability < 0) or np.any(probability > 1):
            raise ValueError(f"Invalid predicted probability for {target}")
    head_matrix = frame.select(
        [f"pred_{target}" for target in engagement_mlp.TARGET_COLUMNS]
    ).to_numpy().astype(np.float64)
    weights = np.asarray(
        [
            resources["head_weights"]["weights_on_raw_probabilities"][target]
            for target in engagement_mlp.TARGET_COLUMNS
        ],
        dtype=np.float64,
    )
    reconstructed_video_score = (
        head_matrix @ weights
        + float(resources["head_weights"]["score_intercept"])
    )
    if not np.allclose(
        frame["pred_video_score"].to_numpy(),
        reconstructed_video_score,
        atol=1e-12,
        rtol=0,
    ):
        raise AssertionError("Video score does not match frozen head weights")
    n = frame["eligible_random_recommendations_for_user"].to_numpy()
    for rank_column in RANK_COLUMNS:
        rank = frame[rank_column].to_numpy()
        if np.any(rank < 1) or np.any(rank > n):
            raise AssertionError(f"Invalid within-user rank: {rank_column}")
        rank_sums = frame.group_by("user_id").agg(
            [
                pl.col(rank_column).sum().alias("rank_sum"),
                pl.len().cast(pl.Float64).alias("n"),
                pl.col("eligible_random_recommendations_for_user")
                .n_unique()
                .alias("n_unique_saved_count"),
            ]
        )
        if (
            rank_sums["n_unique_saved_count"].max() != 1
            or not np.allclose(
                rank_sums["rank_sum"].to_numpy(),
                (
                    rank_sums["n"].to_numpy()
                    * (rank_sums["n"].to_numpy() + 1)
                    / 2
                ),
                atol=1e-4,
                rtol=0,
            )
        ):
            raise AssertionError(
                f"Within-user ranks are incomplete for {rank_column}"
            )
    for percentile_column in PERCENTILE_COLUMNS:
        percentile = frame[percentile_column].to_numpy()
        if np.any(percentile < 0) or np.any(percentile > 1):
            raise AssertionError(
                f"Invalid within-user percentile: {percentile_column}"
            )
    strict = (frame["watch_ratio_raw"] > 1).cast(pl.Int8)
    canonical = (frame["watch_ratio_raw"] >= 1).cast(pl.Int8)
    if not frame["observed_completion_wr_gt_1"].equals(strict):
        raise AssertionError("Strict observed completion audit is incorrect")
    if not frame["observed_completion_wr_ge_1"].equals(canonical):
        raise AssertionError("Canonical observed completion audit is incorrect")
    summary: dict[str, Any] = {
        "rows": frame.height,
        "users": frame["user_id"].n_unique(),
        "strict_observed_completion_rows": int(strict.sum()),
        "canonical_observed_completion_rows": int(canonical.sum()),
    }
    for column in ["pred_eu", "pred_y_complete", "pred_video_score"]:
        values = frame[column].to_numpy().astype(np.float64)
        summary[column] = {
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "sum": float(values.sum()),
            "sum_squares": float(np.square(values).sum()),
        }
    return summary


def _write_parquet_atomic(
    frame: pl.DataFrame,
    path: Path,
    config: RankingConfig,
) -> None:
    """Write a polars frame to Parquet through a temporary file and check its row count before renaming."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".building.{os.getpid()}")
    frame.write_parquet(
        temporary,
        compression=config.compression,
        row_group_size=config.output_row_group_size,
        statistics=True,
    )
    if pq.ParquetFile(temporary).metadata.num_rows != frame.height:
        raise AssertionError("Temporary Notebook 13 part has wrong row count")
    os.replace(temporary, path)


def process_part(
    source_path: Path,
    config: RankingConfig,
    contract: dict[str, Any],
    resources: dict[str, Any],
    eu_model: eu_mlp.EURegressor,
    engagement_model: engagement_mlp.MultiHeadMLP,
    device: torch.device,
) -> tuple[dict[str, Any], set[int]]:
    """Predict, rank, validate and write one feature part; reuse it when its audit matches the contract.

    Returns:
        The part's audit and the set of its user ids.
    """
    started = time.time()
    output_path = config.parts_root / source_path.name
    audit_path = config.audits_root / source_path.name.replace(
        ".parquet", ".json"
    )
    source = pl.read_parquet(source_path).filter(
        pl.col("within_eu_label_training_support") == 1
    )
    expected_canonical_completion = (
        source["watch_ratio_raw"] >= 1
    ).cast(pl.Int8)
    if not source["y_complete"].cast(pl.Int8).equals(
        expected_canonical_completion
    ):
        raise AssertionError(
            "Notebook 12 y_complete does not equal 1[watch_ratio_raw >= 1]"
        )
    users = set(source["user_id"].unique().to_list())
    if output_path.is_file() and audit_path.is_file():
        audit = read_json(audit_path)
        parquet = pq.ParquetFile(output_path)
        if (
            audit.get("fingerprint") == contract["fingerprint"]
            and parquet.metadata.num_rows == source.height
            and parquet.schema_arrow.names == OUTPUT_COLUMNS
        ):
            audit["reused"] = True
            return audit, users

    predicted = predict_frame(
        source,
        config,
        resources,
        eu_model,
        engagement_model,
        device,
    )
    output = (
        add_observed_audits_and_ranks(predicted)
        .select(OUTPUT_COLUMNS)
        .sort(["source_file", "source_row_index"])
    )
    validation = validate_output(output, resources)
    _write_parquet_atomic(output, output_path, config)
    audit: dict[str, Any] = {
        "fingerprint": contract["fingerprint"],
        "source": str(source_path),
        "output": str(output_path),
        "input_notebook12_rows": pq.ParquetFile(source_path).metadata.num_rows,
        "eligible_positive_watch_ratio_rows": source.height,
        "validation": validation,
        "size_mib": output_path.stat().st_size / 2**20,
        "seconds": time.time() - started,
        "reused": False,
    }
    atomic_json(audit_path, audit)
    return audit, users


def _aggregate_prediction_summary(
    audits: list[dict[str, Any]], column: str
) -> dict[str, float]:
    """Combine per-part sums of a prediction column into its overall row count, mean and standard deviation."""
    rows = sum(audit["validation"]["rows"] for audit in audits)
    values = [audit["validation"][column] for audit in audits]
    total = sum(item["sum"] for item in values)
    total_squares = sum(item["sum_squares"] for item in values)
    mean = total / rows
    variance = max(0.0, total_squares / rows - mean * mean)
    return {
        "minimum": min(item["minimum"] for item in values),
        "mean": mean,
        "standard_deviation": variance**0.5,
        "maximum": max(item["maximum"] for item in values),
    }


def _reusable_summary(
    config: RankingConfig, fingerprint: str
) -> dict[str, Any] | None:
    """Return the saved run summary if it is complete, matches the fingerprint and all its parts exist; otherwise None.
    """
    if not config.manifest_path.is_file():
        return None
    summary = read_json(config.manifest_path)
    if (
        summary.get("status") == "complete"
        and summary.get("fingerprint") == fingerprint
        and all(Path(path).is_file() for path in summary["artifacts"]["parts"])
    ):
        summary["reused_complete_run"] = True
        return summary
    return None


def run_contract_tests() -> dict[str, str]:
    """Check the completion-audit and within-user percentile rules on a small hand-made frame."""
    test = pl.DataFrame(
        {
            "user_id": [1, 1, 1, 2],
            "pred_eu": [0.8, 0.8, 0.1, 0.4],
            "pred_y_complete": [0.2, 0.9, 0.5, 0.4],
            "pred_video_score": [-2.0, 1.0, 0.0, 3.0],
            "watch_ratio_raw": [2.0, 1.0, 0.5, 1.5],
        }
    )
    ranked = add_observed_audits_and_ranks(test)
    if ranked["rank_pred_eu_within_user"].to_list() != [1.5, 1.5, 3.0, 1.0]:
        raise AssertionError("Average-tie EU ranking contract failed")
    if ranked["rank_pred_completion_within_user"].to_list() != [3.0, 1.0, 2.0, 1.0]:
        raise AssertionError("Completion ranking contract failed")
    if ranked["rank_pred_video_score_within_user"].to_list() != [3.0, 1.0, 2.0, 1.0]:
        raise AssertionError("Video-score ranking contract failed")
    if ranked["observed_completion_wr_gt_1"].to_list() != [1, 0, 0, 1]:
        raise AssertionError("Strict completion audit contract failed")
    if ranked["observed_completion_wr_ge_1"].to_list() != [1, 1, 0, 1]:
        raise AssertionError("Canonical completion audit contract failed")
    if ranked["percentile_pred_eu_within_user"].to_list() != [0.75, 0.75, 0.0, 1.0]:
        raise AssertionError("Within-user percentile contract failed")
    return {
        "descending_rank_one_is_highest": "passed",
        "average_tie_ranking": "passed",
        "within_user_ranking": "passed",
        "strict_and_canonical_completion_audits": "passed",
    }


def run_pipeline(config: RankingConfig) -> dict[str, Any]:
    """Run the full ranking pipeline over all feature parts and write the contract, parts, audits and run summary."""
    started = time.time()
    config.validate()
    input_parts = selected_input_parts(config)
    resources = load_contracts(config)
    contract = prediction_contract(
        config, resources, [path.name for path in input_parts]
    )
    fingerprint = contract["fingerprint"]
    reusable = _reusable_summary(config, fingerprint)
    if reusable is not None and not config.overwrite_output:
        return reusable
    if config.output_root.exists() and config.overwrite_output:
        shutil.rmtree(config.output_root)
    if (
        config.output_root.exists()
        and not config.contract_path.is_file()
        and any(config.output_root.iterdir())
    ):
        raise RuntimeError(
            "Output root is nonempty without a Notebook 13 contract"
        )
    if config.contract_path.is_file():
        existing = read_json(config.contract_path)
        if existing.get("fingerprint") != fingerprint:
            raise RuntimeError(
                "Output root belongs to a different Notebook 13 contract"
            )
    config.parts_root.mkdir(parents=True, exist_ok=True)
    config.audits_root.mkdir(parents=True, exist_ok=True)
    atomic_json(config.contract_path, contract)
    tests = run_contract_tests()
    eu_model, engagement_model, device, checkpoints = load_models(
        config, resources
    )

    audits: list[dict[str, Any]] = []
    seen_users: set[int] = set()
    for index, source_path in enumerate(input_parts, start=1):
        print(
            f"Notebook 13: part {index}/{len(input_parts)} "
            f"({source_path.name})",
            flush=True,
        )
        audit, users = process_part(
            source_path,
            config,
            contract,
            resources,
            eu_model,
            engagement_model,
            device,
        )
        overlap = seen_users.intersection(users)
        if overlap:
            raise AssertionError(
                f"Users span Notebook 12 parts: {sorted(overlap)[:5]}"
            )
        seen_users.update(users)
        audits.append(audit)

    output_parts = [str(config.parts_root / path.name) for path in input_parts]
    rows = sum(pq.ParquetFile(path).metadata.num_rows for path in output_parts)
    users = sum(audit["validation"]["users"] for audit in audits)
    strict_completion_rows = sum(
        audit["validation"]["strict_observed_completion_rows"]
        for audit in audits
    )
    canonical_completion_rows = sum(
        audit["validation"]["canonical_observed_completion_rows"]
        for audit in audits
    )
    if config.run_mode == "full":
        if rows != 1_139_408 or users != 27_226:
            raise AssertionError("Full positive-watch-ratio cohort drifted")
        if strict_completion_rows != 38_034:
            raise AssertionError("Strict observed completion count drifted")
        if canonical_completion_rows != 38_038:
            raise AssertionError("Canonical observed completion count drifted")

    summary: dict[str, Any] = {
        "status": "complete",
        "fingerprint": fingerprint,
        "config": config.public_dict(),
        "device": str(device),
        "checkpoints": checkpoints,
        "contract_tests": tests,
        "eligible_positive_watch_ratio_rows": rows,
        "users": users,
        "parts": len(output_parts),
        "strict_observed_completion_rows": strict_completion_rows,
        "canonical_observed_completion_rows": canonical_completion_rows,
        "watch_ratio_exactly_one_rows": (
            canonical_completion_rows - strict_completion_rows
        ),
        "completion_prediction_target": COMPLETION_MODEL_TARGET,
        "video_score_formula": contract["video_score"]["formula"],
        "ranking_scope": contract["ranking"],
        "prediction_summaries": {
            column: _aggregate_prediction_summary(audits, column)
            for column in ["pred_eu", "pred_y_complete", "pred_video_score"]
        },
        "part_audits": audits,
        "artifacts": {
            "parts_directory": str(config.parts_root),
            "parts": output_parts,
            "prediction_contract": str(config.contract_path),
            "run_summary": str(config.manifest_path),
        },
        "seconds": time.time() - started,
    }
    atomic_json(config.manifest_path, summary)
    (config.output_root / "_SUCCESS").write_text(fingerprint + "\n")
    return summary


__all__ = [
    "RankingConfig",
    "config_from_environment",
    "load_contracts",
    "prediction_contract",
    "run_contract_tests",
    "run_pipeline",
    "selected_input_parts",
]
