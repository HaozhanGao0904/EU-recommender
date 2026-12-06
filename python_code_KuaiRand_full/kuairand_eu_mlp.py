"""Train a serving-safe MLP to predict structural expected utility.

The implementation deliberately reuses the engagement model's FeatureEncoder
and a configurable MLP trunk, defaulting to 256-128-64. Only the augmented belief
inputs and the scalar linear regression head differ. All joins are audited
against immutable row keys, and every fitted preprocessing statistic is learned
from roles 0--3.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn

from kuairand_multitask_mlp import FeatureEncoder


TRAIN_ROLE_CODES = (0, 1, 2, 3)
VALIDATION_ROLE_CODES = (4,)
TEST_ROLE_CODES = (5,)
ALL_ROLE_CODES = TRAIN_ROLE_CODES + VALIDATION_ROLE_CODES + TEST_ROLE_CODES
BELIEF_CATEGORY_COUNT = 39
KNOWN_CATEGORY_COUNT = 38
BELIEF_PROBABILITY_COLUMNS = tuple(
    f"belief_p_{category:02d}" for category in range(BELIEF_CATEGORY_COUNT)
)
BELIEF_DERIVED_COLUMNS = (
    "belief_category_rank",
    "belief_entropy",
)
BELIEF_FEATURE_COLUMNS = BELIEF_PROBABILITY_COLUMNS + BELIEF_DERIVED_COLUMNS
TARGET_COLUMN = "EU"
PREDICTION_COLUMN = "predicted_EU"
KEY_COLUMNS = (
    "static_row_index",
    "source_file",
    "source_row_index",
    "user_id",
    "video_id",
    "time_ms",
)
STRUCTURAL_KEY_COLUMNS = (
    "session_role_code",
    "base_session_ordinal",
    "meta_session_index",
)


def locate_project_root() -> Path:
    """Return the project root: the first of the working directory and its parents that holds both
    python_code_KuaiRand_full/ and processed_data_KuaiRand/.
    """
    origin = Path.cwd().resolve()
    for candidate in (origin, *origin.parents):
        if (
            (candidate / "python_code_KuaiRand_full").is_dir()
            and (candidate / "processed_data_KuaiRand").is_dir()
        ):
            return candidate
    raise FileNotFoundError("Could not locate the RecSys Research project root")


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON file into a dict."""
    return json.loads(path.read_text())


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    """Write a dict as indented JSON through a temporary file, so a crash never leaves a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True))
    os.replace(temporary, path)


def atomic_torch_save(path: Path, value: dict[str, Any]) -> None:
    """Save a dict with torch.save through a temporary file, so a crash never leaves a partial checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    """Write a DataFrame as CSV (without the index) through a temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def json_fingerprint(value: dict[str, Any]) -> str:
    """Return the first 16 hex digits of the SHA-256 of a dict's canonical JSON, used to detect stale outputs."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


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
class EUMLPConfig:
    """Settings of the EU-prediction MLP run (paths, network size, optimization, early stopping, smoke-test limits).

    Input locations are derived properties of `project_root`; output locations are derived from `output_root`.
    """
    project_root: Path
    run_mode: str
    output_root: Path
    run_preparation: bool = True
    run_training: bool = True
    run_prediction_export: bool = True
    overwrite_output: bool = False
    hidden_sizes: tuple[int, ...] = (256, 128, 64)
    dropout: float = 0.10
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    gradient_clip_norm: float = 5.0
    training_batch_size: int = 16_384
    evaluation_batch_size: int = 65_536
    read_batch_rows: int = 250_000
    maximum_epochs: int = 50
    early_stopping_patience: int = 5
    early_stopping_minimum_improvement: float = 1e-5
    random_seed: int = 20260724
    device_request: str = "auto"
    parquet_compression: str = "snappy"
    output_row_group_size: int = 250_000
    part_limit: int = 0
    smoke_rows_per_role_per_part: int = 0

    @property
    def processed_root(self) -> Path:
        """Folder of processed data under the project root."""
        return self.project_root / "processed_data_KuaiRand"

    @property
    def engagement_dataset_root(self) -> Path:
        """Prepared pre-period feature dataset shared with the completion model (Notebook 05)."""
        return self.processed_root / "kuairand_pretraining_mlp_dataset_v1"

    @property
    def engagement_model_root(self) -> Path:
        """Trained completion model whose feature contract and encoder this model reuses."""
        return (
            self.project_root
            / "python_code_KuaiRand_full"
            / "model_outputs"
            / "kuairand_multitask_mlp_apr08_11_train_apr12_val_50epochs_v2"
        )

    @property
    def belief_root(self) -> Path:
        """Category-belief outputs (K = 2000 last interactions) that supply the belief features."""
        return (
            self.processed_root
            / "kuairand_category_beliefs_apr08_21_lastk_v2"
            / "k_2000"
        )

    @property
    def structural_eu_root(self) -> Path:
        """Structural EU labels used as the regression target."""
        return self.processed_root / "kuairand_structural_eu_em_canonical_v3"

    @property
    def prepared_parts_root(self) -> Path:
        """Folder of prepared training parts (features, beliefs and target joined)."""
        return self.output_root / "prepared_parts"

    @property
    def preparation_manifest_path(self) -> Path:
        """Manifest written when data preparation finishes."""
        return self.output_root / "preparation_manifest.json"

    @property
    def feature_contract_path(self) -> Path:
        """Feature contract (completion-model features plus belief features)."""
        return self.output_root / "feature_contract.json"

    @property
    def training_statistics_path(self) -> Path:
        """Standardization statistics fitted on the training role."""
        return self.output_root / "training_statistics.json"

    @property
    def model_root(self) -> Path:
        """Folder of the trained model and its training history."""
        return self.output_root / "model"

    @property
    def checkpoint_path(self) -> Path:
        """Checkpoint with the best validation loss."""
        return self.model_root / "best_model.pt"

    @property
    def history_path(self) -> Path:
        """Per-epoch training and validation metrics."""
        return self.model_root / "training_history.csv"

    @property
    def model_spec_path(self) -> Path:
        """Architecture, feature contract and fingerprints of the trained model."""
        return self.model_root / "model_spec.json"

    @property
    def training_summary_path(self) -> Path:
        """Summary of the finished training run."""
        return self.model_root / "run_summary.json"

    @property
    def prediction_parts_root(self) -> Path:
        """Folder of exported EU predictions, one file per data part."""
        return self.output_root / "predictions"

    @property
    def prediction_manifest_path(self) -> Path:
        """Manifest written when the prediction export finishes."""
        return self.output_root / "prediction_manifest.json"

    def validate(self) -> None:
        """Raise ValueError if any setting is out of range (run mode, layer widths, dropout, batch sizes, epochs, limits).
        """
        if self.run_mode not in {"smoke", "full"}:
            raise ValueError("run_mode must be 'smoke' or 'full'")
        if not self.hidden_sizes or any(
            not isinstance(width, int) or isinstance(width, bool) or width < 1
            for width in self.hidden_sizes
        ):
            raise ValueError("Hidden layers must have positive integer widths")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must lie in [0, 1)")
        if min(self.training_batch_size, self.evaluation_batch_size) < 1:
            raise ValueError("Batch sizes must be positive")
        if self.maximum_epochs < 1 or self.early_stopping_patience < 1:
            raise ValueError("Epoch and patience controls must be positive")
        if self.early_stopping_minimum_improvement < 0:
            raise ValueError("Early-stopping improvement cannot be negative")
        if self.part_limit < 0 or self.smoke_rows_per_role_per_part < 0:
            raise ValueError("Part and smoke-row limits cannot be negative")

    def public_dict(self) -> dict[str, Any]:
        """Return the settings as a JSON-serializable dict (paths as strings)."""
        result = asdict(self)
        result["project_root"] = str(self.project_root)
        result["output_root"] = str(self.output_root)
        return result


def config_from_environment() -> EUMLPConfig:
    """Build the run configuration from KUAIRAND_11_* environment variables, with full-run defaults."""
    project_root = locate_project_root()
    run_mode = os.getenv("KUAIRAND_11_RUN_MODE", "full").strip().lower()
    default_output = (
        project_root
        / "processed_data_KuaiRand"
        / (
            "kuairand_eu_prediction_mlp_v1_smoke"
            if run_mode == "smoke"
            else "kuairand_eu_prediction_mlp_v1_75epochs"
        )
    )
    output_root = Path(os.getenv("KUAIRAND_11_OUTPUT_ROOT", str(default_output)))
    config = EUMLPConfig(
        project_root=project_root,
        run_mode=run_mode,
        output_root=output_root,
        run_preparation=_env_bool("KUAIRAND_11_PREPARE", True),
        run_training=_env_bool("KUAIRAND_11_TRAIN", True),
        run_prediction_export=_env_bool("KUAIRAND_11_EXPORT", True),
        overwrite_output=_env_bool("KUAIRAND_11_OVERWRITE", False),
        training_batch_size=int(
            os.getenv(
                "KUAIRAND_11_BATCH_SIZE",
                "2048" if run_mode == "smoke" else "16384",
            )
        ),
        evaluation_batch_size=int(
            os.getenv(
                "KUAIRAND_11_VALIDATION_BATCH_SIZE",
                "8192" if run_mode == "smoke" else "65536",
            )
        ),
        maximum_epochs=int(
            os.getenv(
                "KUAIRAND_11_MAX_EPOCHS",
                "2" if run_mode == "smoke" else "75",
            )
        ),
        part_limit=int(
            os.getenv(
                "KUAIRAND_11_PART_LIMIT",
                "2" if run_mode == "smoke" else "0",
            )
        ),
        smoke_rows_per_role_per_part=int(
            os.getenv(
                "KUAIRAND_11_SMOKE_ROWS_PER_ROLE_PER_PART",
                "2000" if run_mode == "smoke" else "0",
            )
        ),
        device_request=os.getenv("KUAIRAND_11_DEVICE", "auto"),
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


def _source_contract(config: EUMLPConfig) -> dict[str, Any]:
    """Collect fingerprints and counts of every input (features, completion model, beliefs, EU labels) and check them.
    """
    engagement_manifest = read_json(
        config.engagement_dataset_root / "dataset_manifest.json"
    )
    engagement_model_spec = read_json(
        config.engagement_model_root / "model_spec.json"
    )
    belief_summary = read_json(config.belief_root / "run_summary.json")
    eu_manifest = read_json(
        config.structural_eu_root / "structural_eu_output_manifest.json"
    )
    if engagement_manifest.get("status") != "complete":
        raise ValueError("Engagement feature dataset is incomplete")
    if belief_summary.get("status") != "complete":
        raise ValueError("Belief dataset is incomplete")
    if eu_manifest.get("status") != "complete":
        raise ValueError("Structural EU labels are incomplete")
    if int(belief_summary["window_k"]) != 2000:
        raise ValueError("Notebook 11 requires the K=2000 belief vector")
    return {
        "engagement_dataset_fingerprint": engagement_manifest["fingerprint"],
        "engagement_model_training_fingerprint": engagement_model_spec[
            "training_fingerprint"
        ],
        "belief_fingerprint": belief_summary["fingerprint"],
        "eu_estimation_fingerprint": eu_manifest["em_estimation_fingerprint"],
        "eu_rows": int(eu_manifest["eu_rows"]),
    }


def _selected_part_names(config: EUMLPConfig) -> list[str]:
    """Return the data-part names present in all three inputs (features, beliefs, EU labels), limited in smoke runs."""
    engagement_manifest = read_json(
        config.engagement_dataset_root / "dataset_manifest.json"
    )
    names = list(engagement_manifest["part_names"])
    eu_names = sorted(
        path.name for path in (config.structural_eu_root / "eu_labels").glob("part-*.parquet")
    )
    belief_names = sorted(
        path.name
        for path in (config.belief_root / "eu_session_beliefs").glob("part-*.parquet")
    )
    if sorted(names) != eu_names or sorted(names) != belief_names:
        raise ValueError("Feature, belief, and EU partition names do not agree")
    if config.part_limit:
        names = names[: config.part_limit]
    if not names:
        raise ValueError("No source parts selected")
    return names


def augmented_feature_contract(config: EUMLPConfig) -> dict[str, Any]:
    """Return the completion model's feature contract extended with the category-belief features.

    The encoder input grows from the completion model's dimension to 293 (94 logical features); both are asserted.
    """
    model_spec = read_json(config.engagement_model_root / "model_spec.json")
    base = json.loads(json.dumps(model_spec["feature_contract"]))
    original_dimension = int(base["encoder_output_dimension"])
    base["continuous_features"] = list(base["continuous_features"]) + list(
        BELIEF_FEATURE_COLUMNS
    )
    base["normalized_continuous_features"] = list(
        base["normalized_continuous_features"]
    ) + list(BELIEF_FEATURE_COLUMNS)
    base["belief_probability_features"] = list(BELIEF_PROBABILITY_COLUMNS)
    base["belief_derived_features"] = list(BELIEF_DERIVED_COLUMNS)
    base["belief_window_k"] = 2000
    base["belief_timing"] = "pre-session; current session excluded"
    base["belief_rank_definition"] = (
        "descending average rank among 38 known categories; 1 is highest"
    )
    base["belief_entropy_definition"] = (
        "Shannon entropy of renormalized known-category probabilities divided by log(38)"
    )
    base["logical_feature_count"] = int(base["logical_feature_count"]) + len(
        BELIEF_FEATURE_COLUMNS
    )
    base["encoder_output_dimension"] = original_dimension + len(
        BELIEF_FEATURE_COLUMNS
    )
    base["target"] = TARGET_COLUMN
    base["train_role_codes"] = list(TRAIN_ROLE_CODES)
    base["validation_role_codes"] = list(VALIDATION_ROLE_CODES)
    base["test_role_codes"] = list(TEST_ROLE_CODES)
    forbidden = {
        "log_watch_ratio",
        "posterior_high_state_probability",
        "eu_if_low_state",
        "eu_if_high_state",
        "mu_hat",
        "sigma_hat",
        "tau_hat",
        "measurement_mean_state0",
        "measurement_mean_state1",
    }
    used = set(base["continuous_features"])
    used.update(base["binary_features"])
    used.update(base["one_hot_features"])
    used.update(base["embedding_features"])
    overlap = forbidden & used
    if overlap:
        raise AssertionError(f"Ex-post structural features entered the contract: {overlap}")
    if int(base["logical_feature_count"]) != 94:
        raise AssertionError("Expected 94 Notebook 11 logical features")
    if int(base["encoder_output_dimension"]) != 293:
        raise AssertionError("Expected Notebook 11 encoder dimension 293")
    return base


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


def _preparation_contract(
    config: EUMLPConfig,
    part_names: list[str],
    feature_contract: dict[str, Any],
) -> dict[str, Any]:
    """Describe the prepared data (inputs, parts, feature contract, row rule) and fingerprint it, to detect stale outputs.
    """
    contract = {
        "code_version": 1,
        "run_mode": config.run_mode,
        "sources": _source_contract(config),
        "part_names": part_names,
        "feature_contract_fingerprint": json_fingerprint(feature_contract),
        "row_selection": (
            "exact rows carrying Notebook 10b EU labels: post-burn-in, positive play, "
            "valid positive watch ratio, and known level-1 category"
        ),
        "belief_join": ["user_id", "base_session_ordinal=session_ordinal"],
        "training_roles": list(TRAIN_ROLE_CODES),
        "validation_roles": list(VALIDATION_ROLE_CODES),
        "test_roles": list(TEST_ROLE_CODES),
        "smoke_rows_per_role_per_part": config.smoke_rows_per_role_per_part,
    }
    contract["fingerprint"] = json_fingerprint(contract)
    return contract


def _load_belief_matrix(path: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Load one part's category beliefs and reshape them to one row per (user, session).

    Returns:
        The (user_id, session_ordinal) keys, the belief probabilities (sessions x categories), the rank of each
        category, and the entropy of each belief vector.
    """
    belief = pd.read_parquet(
        path,
        columns=[
            "user_id",
            "session_ordinal",
            "dense_category_index",
            "belief_prob",
        ],
    ).sort_values(["user_id", "session_ordinal", "dense_category_index"])
    if len(belief) % BELIEF_CATEGORY_COUNT:
        raise AssertionError(f"Belief rows in {path.name} do not form 39-vectors")
    category = belief["dense_category_index"].to_numpy(np.int16).reshape(
        -1, BELIEF_CATEGORY_COUNT
    )
    expected = np.arange(BELIEF_CATEGORY_COUNT, dtype=np.int16)
    if not np.all(category == expected[None, :]):
        raise AssertionError(f"Belief categories in {path.name} are incomplete or unordered")
    probability = belief["belief_prob"].to_numpy(np.float64).reshape(
        -1, BELIEF_CATEGORY_COUNT
    )
    if not np.isfinite(probability).all() or (probability <= 0).any():
        raise AssertionError(f"Belief probabilities in {path.name} are invalid")
    if np.max(np.abs(probability.sum(axis=1) - 1.0)) > 1e-8:
        raise AssertionError(f"Belief vectors in {path.name} do not sum to one")
    sessions = belief.iloc[::BELIEF_CATEGORY_COUNT][
        ["user_id", "session_ordinal"]
    ].reset_index(drop=True)
    sessions["belief_row_index"] = np.arange(len(sessions), dtype=np.int32)
    known = probability[:, 1:]
    known_probability = known / known.sum(axis=1, keepdims=True)
    entropy = -np.sum(
        known_probability * np.log(known_probability), axis=1
    ) / math.log(KNOWN_CATEGORY_COUNT)
    ranks = (
        pd.DataFrame(known)
        .rank(axis=1, method="average", ascending=False)
        .to_numpy(np.float32)
    )
    return sessions, probability.astype(np.float32), ranks, entropy.astype(np.float32)


def _align_feature_rows(
    feature: pd.DataFrame,
    eu: pd.DataFrame,
    part_name: str,
) -> pd.DataFrame:
    """Reorder the feature rows of one part so that they line up one-to-one with its EU-label rows (by static_row_index).
    """
    source_index = feature["static_row_index"].to_numpy(np.int64)
    if len(np.unique(source_index)) != len(source_index):
        raise AssertionError(f"Feature static_row_index is not unique in {part_name}")
    if np.any(np.diff(source_index) < 0):
        order = np.argsort(source_index, kind="stable")
        feature = feature.iloc[order].reset_index(drop=True)
        source_index = feature["static_row_index"].to_numpy(np.int64)
    target_index = eu["static_row_index"].to_numpy(np.int64)
    position = np.searchsorted(source_index, target_index)
    safe = np.minimum(position, len(source_index) - 1)
    if len(source_index) == 0 or np.any(position >= len(source_index)) or not np.array_equal(
        source_index[safe], target_index
    ):
        raise AssertionError(f"EU rows do not align to engagement features in {part_name}")
    aligned = feature.iloc[position].reset_index(drop=True)
    for key in KEY_COLUMNS:
        left = aligned[key].to_numpy()
        right = eu[key].to_numpy()
        if not np.array_equal(left, right):
            raise AssertionError(f"Feature/EU alignment failed for {key} in {part_name}")
    return aligned


def _smoke_select(frame: pd.DataFrame, rows_per_role: int) -> pd.DataFrame:
    """Keep the first `rows_per_role` rows of each session role (all rows if `rows_per_role` <= 0)."""
    if rows_per_role <= 0:
        return frame
    selected = (
        frame.groupby("session_role_code", sort=True, group_keys=False)
        .head(rows_per_role)
        .index
    )
    return frame.loc[selected].sort_index().reset_index(drop=True)


def _prepare_one_part(
    config: EUMLPConfig,
    part_name: str,
    feature_contract: dict[str, Any],
) -> dict[str, Any]:
    """Join features, session beliefs and the EU target for one part, check them, and write the prepared part.

    Returns:
        A dict with the part's row counts by role and its preparation time.
    """
    started = time.time()
    feature_columns = [
        feature
        for feature in _feature_columns(feature_contract)
        if feature not in BELIEF_FEATURE_COLUMNS
    ]
    eu_path = config.structural_eu_root / "eu_labels" / part_name
    feature_path = config.engagement_dataset_root / "parts" / part_name
    belief_path = config.belief_root / "eu_session_beliefs" / part_name
    eu = pd.read_parquet(
        eu_path,
        columns=list(KEY_COLUMNS)
        + list(STRUCTURAL_KEY_COLUMNS)
        + ["dense_category_index", TARGET_COLUMN],
    )
    feature = pd.read_parquet(
        feature_path,
        columns=list(KEY_COLUMNS) + feature_columns,
    )
    aligned = _align_feature_rows(feature, eu, part_name)
    if not np.array_equal(
        aligned["i_cat_level1_id"].to_numpy(np.int16),
        eu["dense_category_index"].to_numpy(np.int16),
    ):
        raise AssertionError(f"Level-1 category alignment failed in {part_name}")

    sessions, probability, ranks, entropy = _load_belief_matrix(belief_path)
    row_session = eu[["user_id", "base_session_ordinal"]].rename(
        columns={"base_session_ordinal": "session_ordinal"}
    )
    mapped = row_session.merge(
        sessions,
        on=["user_id", "session_ordinal"],
        how="left",
        validate="many_to_one",
        sort=False,
    )
    if mapped["belief_row_index"].isna().any():
        raise AssertionError(f"A structural row lacks a pre-session belief in {part_name}")
    belief_index = mapped["belief_row_index"].to_numpy(np.int64)
    row_probability = probability[belief_index]
    category_index = eu["dense_category_index"].to_numpy(np.int64) - 1
    if np.any(
        (category_index < 0)
        | (category_index >= KNOWN_CATEGORY_COUNT)
    ):
        raise AssertionError(f"Unknown structural category entered {part_name}")
    row_rank = ranks[belief_index, category_index]
    row_entropy = entropy[belief_index]

    output = aligned[list(KEY_COLUMNS) + feature_columns].copy()
    for column in STRUCTURAL_KEY_COLUMNS:
        output[column] = eu[column].to_numpy()
    output[TARGET_COLUMN] = eu[TARGET_COLUMN].to_numpy(np.float32)
    for column_index, column in enumerate(BELIEF_PROBABILITY_COLUMNS):
        output[column] = row_probability[:, column_index]
    output["belief_category_rank"] = row_rank
    output["belief_entropy"] = row_entropy
    output = _smoke_select(output, config.smoke_rows_per_role_per_part)
    if not np.isfinite(output[TARGET_COLUMN].to_numpy(np.float64)).all():
        raise AssertionError(f"Nonfinite EU target in {part_name}")
    if not np.isfinite(output[list(BELIEF_FEATURE_COLUMNS)].to_numpy(np.float64)).all():
        raise AssertionError(f"Nonfinite belief feature in {part_name}")

    destination = config.prepared_parts_root / part_name
    temporary = destination.with_suffix(".building.parquet")
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(
        temporary,
        index=False,
        compression=config.parquet_compression,
        row_group_size=config.output_row_group_size,
    )
    os.replace(temporary, destination)
    role_counts = {
        str(role): int((output["session_role_code"] == role).sum())
        for role in ALL_ROLE_CODES
    }
    return {
        "part_name": part_name,
        "rows": int(len(output)),
        "rows_by_role": role_counts,
        "users": int(output["user_id"].nunique()),
        "seconds": time.time() - started,
        "size_bytes": destination.stat().st_size,
    }


def _load_valid_preparation(
    config: EUMLPConfig,
    expected_contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load the preparation manifest, checking that it is complete, current and that every prepared part exists."""
    if not config.preparation_manifest_path.exists():
        raise FileNotFoundError(config.preparation_manifest_path)
    manifest = read_json(config.preparation_manifest_path)
    if manifest.get("status") != "complete":
        raise ValueError("Notebook 11 preparation manifest is incomplete")
    if expected_contract is not None and manifest.get("preparation_fingerprint") != expected_contract.get("fingerprint"):
        raise ValueError("Notebook 11 prepared data are stale for the current contract")
    missing = [
        name
        for name in manifest["part_names"]
        if not (config.prepared_parts_root / name).exists()
    ]
    if missing:
        raise FileNotFoundError(f"Prepared parts are missing: {missing}")
    return manifest


def prepare_eu_prediction_data(config: EUMLPConfig) -> dict[str, Any]:
    """Prepare all parts (or reuse a current preparation) and write the feature contract and preparation manifest."""
    config.validate()
    part_names = _selected_part_names(config)
    feature_contract = augmented_feature_contract(config)
    contract = _preparation_contract(config, part_names, feature_contract)
    if config.preparation_manifest_path.exists() and not config.overwrite_output:
        return _load_valid_preparation(config, contract)
    if config.output_root.exists() and config.overwrite_output:
        shutil.rmtree(config.output_root)
    elif config.output_root.exists() and any(config.output_root.iterdir()):
        raise FileExistsError(
            f"Incomplete or incompatible Notebook 11 output exists: {config.output_root}. "
            "Set KUAIRAND_11_OVERWRITE=1 only if it is safe to replace."
        )
    config.output_root.mkdir(parents=True, exist_ok=True)
    atomic_json(config.feature_contract_path, feature_contract)
    started = time.time()
    parts = [
        _prepare_one_part(config, part_name, feature_contract)
        for part_name in part_names
    ]
    rows_by_role = {
        str(role): sum(part["rows_by_role"][str(role)] for part in parts)
        for role in ALL_ROLE_CODES
    }
    total_rows = sum(part["rows"] for part in parts)
    if config.run_mode == "full" and total_rows != contract["sources"]["eu_rows"]:
        raise AssertionError(
            f"Prepared {total_rows} rows but the EU manifest records "
            f"{contract['sources']['eu_rows']}"
        )
    manifest = {
        "status": "complete",
        "run_mode": config.run_mode,
        "preparation_fingerprint": contract["fingerprint"],
        "feature_contract_fingerprint": contract["feature_contract_fingerprint"],
        "source_contract": contract["sources"],
        "part_names": part_names,
        "parts": parts,
        "rows": int(total_rows),
        "rows_by_role": rows_by_role,
        "training_rows": int(sum(rows_by_role[str(role)] for role in TRAIN_ROLE_CODES)),
        "validation_rows": int(sum(rows_by_role[str(role)] for role in VALIDATION_ROLE_CODES)),
        "test_rows": int(sum(rows_by_role[str(role)] for role in TEST_ROLE_CODES)),
        "logical_features": int(feature_contract["logical_feature_count"]),
        "encoder_output_dimension": int(feature_contract["encoder_output_dimension"]),
        "seconds": time.time() - started,
        "contract": contract,
    }
    if min(
        manifest["training_rows"],
        manifest["validation_rows"],
        manifest["test_rows"],
    ) <= 0:
        raise AssertionError("Training, validation, and test roles must all be populated")
    atomic_json(config.preparation_manifest_path, manifest)
    return manifest


class StreamingMoments:
    """Running mean and standard deviation of feature columns, accumulated batch by batch."""

    def __init__(self, dimension: int):
        """Start empty sums for `dimension` columns."""
        self.count = 0
        self.total = np.zeros(dimension, dtype=np.float64)
        self.total_square = np.zeros(dimension, dtype=np.float64)

    def update(self, values: np.ndarray) -> None:
        """Add a batch of rows (1-D input is treated as one column); nonfinite values raise ValueError."""
        values = np.asarray(values, dtype=np.float64)
        if values.ndim == 1:
            values = values[:, None]
        if values.shape[1] != len(self.total):
            raise ValueError("Streaming moment dimension mismatch")
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite value entered training statistics")
        self.count += len(values)
        self.total += values.sum(axis=0)
        self.total_square += np.square(values).sum(axis=0)

    def finalize(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the mean and standard deviation of each column; scales below 1e-6 are set to 1."""
        if self.count <= 0:
            raise ValueError("No rows entered training statistics")
        mean = self.total / self.count
        variance = np.maximum(self.total_square / self.count - np.square(mean), 0.0)
        scale = np.sqrt(variance)
        scale = np.where(scale > 1e-6, scale, 1.0)
        return mean, scale


def fit_training_statistics(
    config: EUMLPConfig,
    preparation_manifest: dict[str, Any],
    feature_contract: dict[str, Any],
) -> dict[str, Any]:
    """Fit centers and scales of the continuous features and of the EU target on the training role.

    Reuses the saved statistics when their fingerprints match the current preparation.
    """
    if config.training_statistics_path.exists():
        existing = read_json(config.training_statistics_path)
        if (
            existing.get("preparation_fingerprint")
            == preparation_manifest["preparation_fingerprint"]
            and existing.get("feature_contract_fingerprint")
            == preparation_manifest["feature_contract_fingerprint"]
        ):
            return existing
        raise ValueError("Existing Notebook 11 training statistics are stale")
    belief_moments = StreamingMoments(len(BELIEF_FEATURE_COLUMNS))
    target_moments = StreamingMoments(1)
    scan_columns = ["session_role_code", TARGET_COLUMN] + list(
        BELIEF_FEATURE_COLUMNS
    )
    for part_name in preparation_manifest["part_names"]:
        parquet = pq.ParquetFile(config.prepared_parts_root / part_name)
        for batch in parquet.iter_batches(
            batch_size=config.read_batch_rows,
            columns=scan_columns,
        ):
            role = batch.column("session_role_code").to_numpy(zero_copy_only=False)
            selected = np.isin(role, TRAIN_ROLE_CODES)
            if not selected.any():
                continue
            belief = np.column_stack(
                [
                    batch.column(column).to_numpy(zero_copy_only=False)[selected]
                    for column in BELIEF_FEATURE_COLUMNS
                ]
            )
            target = batch.column(TARGET_COLUMN).to_numpy(zero_copy_only=False)[
                selected
            ]
            belief_moments.update(belief)
            target_moments.update(target)
    belief_center, belief_scale = belief_moments.finalize()
    target_center, target_scale = target_moments.finalize()

    engagement_spec = read_json(config.engagement_model_root / "model_spec.json")
    base_center = engagement_spec["normalization"]["center"]
    base_scale = engagement_spec["normalization"]["scale"]
    continuous_center: dict[str, float] = {}
    continuous_scale: dict[str, float] = {}
    for feature in feature_contract["continuous_features"]:
        if feature in BELIEF_FEATURE_COLUMNS:
            index = BELIEF_FEATURE_COLUMNS.index(feature)
            continuous_center[feature] = float(belief_center[index])
            continuous_scale[feature] = float(belief_scale[index])
        elif feature in feature_contract["passthrough_continuous_features"]:
            continuous_center[feature] = 0.0
            continuous_scale[feature] = 1.0
        else:
            continuous_center[feature] = float(base_center[feature])
            continuous_scale[feature] = float(base_scale[feature])
    statistics = {
        "status": "complete",
        "preparation_fingerprint": preparation_manifest["preparation_fingerprint"],
        "feature_contract_fingerprint": preparation_manifest[
            "feature_contract_fingerprint"
        ],
        "fit_role_codes": list(TRAIN_ROLE_CODES),
        "fit_rows": int(belief_moments.count),
        "continuous_center": continuous_center,
        "continuous_scale": continuous_scale,
        "base_engagement_normalization_reused": True,
        "new_belief_features_fit_on_roles_0_3": True,
        "target_center": float(target_center[0]),
        "target_scale": float(target_scale[0]),
    }
    if statistics["fit_rows"] != preparation_manifest["training_rows"]:
        raise AssertionError("Training-statistic row count does not match preparation")
    atomic_json(config.training_statistics_path, statistics)
    return statistics


def _numpy_column(
    batch: pa.RecordBatch,
    column: str,
    dtype: np.dtype,
) -> np.ndarray:
    """Return one column of an Arrow record batch as a NumPy array of the given dtype (object dtype is rejected)."""
    values = batch.column(column).to_numpy(zero_copy_only=False)
    result = np.asarray(values, dtype=dtype)
    if result.dtype == object:
        raise ValueError(f"Unexpected object input for {column}")
    return result


def _model_batch(
    batch: pa.RecordBatch,
    positions: np.ndarray,
    contract: dict[str, Any],
    statistics: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Build model tensors (standardized continuous, binary, one-hot, embedding indices, standardized target) for chosen rows.
    """
    continuous_features = contract["continuous_features"]
    continuous = np.column_stack(
        [
            _numpy_column(batch, feature, np.float32)[positions]
            for feature in continuous_features
        ]
    ).astype(np.float32, copy=False)
    center = np.asarray(
        [statistics["continuous_center"][feature] for feature in continuous_features],
        dtype=np.float32,
    )
    scale = np.asarray(
        [statistics["continuous_scale"][feature] for feature in continuous_features],
        dtype=np.float32,
    )
    continuous = (continuous - center) / scale
    if not np.isfinite(continuous).all():
        raise ValueError("Nonfinite normalized continuous input")
    binary = np.column_stack(
        [
            _numpy_column(batch, feature, np.float32)[positions]
            for feature in contract["binary_features"]
        ]
    ).astype(np.float32, copy=False)
    if not np.isin(binary, [0.0, 1.0]).all():
        raise ValueError("A binary feature left {0, 1}")
    one_hot = np.column_stack(
        [
            _numpy_column(batch, feature, np.int64)[positions]
            for feature in contract["one_hot_features"]
        ]
    )
    embedding = np.column_stack(
        [
            _numpy_column(batch, feature, np.int64)[positions]
            for feature in contract["embedding_features"]
        ]
    )
    for column_index, feature in enumerate(contract["one_hot_features"]):
        cardinality = int(contract["categorical_cardinalities"][feature])
        values = one_hot[:, column_index]
        if np.any((values < 0) | (values >= cardinality)):
            raise ValueError(f"Out-of-range one-hot category for {feature}")
    for column_index, feature in enumerate(contract["embedding_features"]):
        cardinality = int(contract["categorical_cardinalities"][feature])
        values = embedding[:, column_index]
        if np.any((values < 0) | (values >= cardinality)):
            raise ValueError(f"Out-of-range embedding category for {feature}")
    target_raw = _numpy_column(batch, TARGET_COLUMN, np.float32)[positions]
    target = (
        target_raw - float(statistics["target_center"])
    ) / float(statistics["target_scale"])
    if not np.isfinite(target).all():
        raise ValueError("Nonfinite standardized EU target")
    return {
        "continuous": torch.from_numpy(continuous),
        "binary": torch.from_numpy(binary),
        "one_hot": torch.from_numpy(one_hot),
        "embedding": torch.from_numpy(embedding),
        "target": torch.from_numpy(target.astype(np.float32, copy=False)),
        "target_raw": torch.from_numpy(target_raw.astype(np.float32, copy=False)),
    }


def iter_eu_batches(
    config: EUMLPConfig,
    preparation_manifest: dict[str, Any],
    contract: dict[str, Any],
    statistics: dict[str, Any],
    role_codes: Iterable[int],
    *,
    training: bool,
    epoch: int = 0,
) -> Iterable[dict[str, torch.Tensor]]:
    """Yield model batches for the given session roles, part by part.

    In training, parts and rows are shuffled with a seed that depends on the epoch; otherwise the order is fixed.
    """
    role_codes = tuple(int(role) for role in role_codes)
    columns = list(
        dict.fromkeys(
            ["session_role_code", TARGET_COLUMN] + _feature_columns(contract)
        )
    )
    part_names = list(preparation_manifest["part_names"])
    rng = np.random.default_rng(config.random_seed + 1009 * epoch)
    if training:
        rng.shuffle(part_names)
    batch_size = (
        config.training_batch_size if training else config.evaluation_batch_size
    )
    for part_name in part_names:
        parquet = pq.ParquetFile(config.prepared_parts_root / part_name)
        for batch in parquet.iter_batches(
            batch_size=config.read_batch_rows,
            columns=columns,
        ):
            role = _numpy_column(batch, "session_role_code", np.int8)
            positions = np.flatnonzero(np.isin(role, role_codes))
            if training:
                rng.shuffle(positions)
            for start in range(0, len(positions), batch_size):
                chosen = positions[start : start + batch_size]
                if len(chosen):
                    yield _model_batch(batch, chosen, contract, statistics)


class EURegressor(nn.Module):
    """The engagement encoder and configurable trunk with one linear EU head."""

    def __init__(
        self,
        contract: dict[str, Any],
        hidden_sizes: tuple[int, ...] = (256, 128, 64),
        dropout: float = 0.10,
    ):
        """Build the shared feature encoder, an MLP trunk of the given widths with SiLU and dropout, and a linear output.
        """
        super().__init__()
        if not hidden_sizes or any(
            not isinstance(width, int) or isinstance(width, bool) or width < 1
            for width in hidden_sizes
        ):
            raise ValueError("Hidden layers must have positive integer widths")
        self.encoder = FeatureEncoder(contract)
        layers: list[nn.Module] = []
        input_dimension = self.encoder.output_dimension
        for hidden_dimension in hidden_sizes:
            layers.extend(
                [
                    nn.Linear(input_dimension, hidden_dimension),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                ]
            )
            input_dimension = hidden_dimension
        self.trunk = nn.Sequential(*layers)
        first_linear = self.trunk[0]
        if not isinstance(first_linear, nn.Linear):
            raise TypeError("The EU trunk must begin with a linear layer")
        unknown_column = len(contract["continuous_features"]) + len(
            contract["binary_features"]
        )
        with torch.no_grad():
            for cardinality in self.encoder.one_hot_cardinalities:
                first_linear.weight[:, unknown_column].zero_()
                unknown_column += cardinality
        self.output = nn.Linear(hidden_sizes[-1], 1)
        with torch.no_grad():
            self.output.bias.zero_()

    def forward(
        self,
        continuous: torch.Tensor,
        binary: torch.Tensor,
        one_hot: torch.Tensor,
        embedding: torch.Tensor,
    ) -> torch.Tensor:
        """Return the predicted standardized EU for each row of a batch."""
        encoded = self.encoder(continuous, binary, one_hot, embedding)
        hidden = self.trunk(encoded)
        return self.output(hidden).squeeze(1)


def _move_batch(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Move every tensor of a batch to `device`."""
    return {
        name: tensor.to(device, non_blocking=(device.type == "cuda"))
        for name, tensor in batch.items()
    }


class RegressionAccumulator:
    """Streaming regression metrics (MSE, MAE, R², Pearson correlation) over batches."""

    def __init__(self):
        """Start all running sums at zero."""
        self.rows = 0
        self.squared_error = 0.0
        self.absolute_error = 0.0
        self.target_sum = 0.0
        self.target_square_sum = 0.0
        self.prediction_sum = 0.0
        self.prediction_square_sum = 0.0
        self.cross_sum = 0.0

    def update(self, target: np.ndarray, prediction: np.ndarray) -> None:
        """Add a batch of targets and predictions to the running sums."""
        target = np.asarray(target, dtype=np.float64)
        prediction = np.asarray(prediction, dtype=np.float64)
        if len(target) != len(prediction):
            raise ValueError("Target and prediction lengths disagree")
        if not np.isfinite(target).all() or not np.isfinite(prediction).all():
            raise ValueError("Nonfinite regression result")
        residual = prediction - target
        self.rows += len(target)
        self.squared_error += float(np.square(residual).sum())
        self.absolute_error += float(np.abs(residual).sum())
        self.target_sum += float(target.sum())
        self.target_square_sum += float(np.square(target).sum())
        self.prediction_sum += float(prediction.sum())
        self.prediction_square_sum += float(np.square(prediction).sum())
        self.cross_sum += float((target * prediction).sum())

    def summary(self) -> dict[str, float | int]:
        """Return rows, MSE, RMSE, MAE, R² and Pearson correlation of everything added so far."""
        if self.rows <= 0:
            raise ValueError("No rows entered regression metrics")
        n = float(self.rows)
        mse = self.squared_error / n
        target_mean = self.target_sum / n
        prediction_mean = self.prediction_sum / n
        target_ss = self.target_square_sum - n * target_mean**2
        prediction_ss = self.prediction_square_sum - n * prediction_mean**2
        covariance_sum = self.cross_sum - n * target_mean * prediction_mean
        denominator = math.sqrt(max(target_ss * prediction_ss, 0.0))
        pearson = covariance_sum / denominator if denominator > 0 else float("nan")
        r2 = 1.0 - self.squared_error / target_ss if target_ss > 0 else float("nan")
        return {
            "rows": self.rows,
            "mse": mse,
            "rmse": math.sqrt(mse),
            "mae": self.absolute_error / n,
            "r2": r2,
            "pearson": pearson,
            "target_mean": target_mean,
            "prediction_mean": prediction_mean,
        }


@torch.no_grad()
def evaluate_model(
    model: EURegressor,
    config: EUMLPConfig,
    preparation_manifest: dict[str, Any],
    contract: dict[str, Any],
    statistics: dict[str, Any],
    role_codes: Iterable[int],
    device: torch.device,
) -> dict[str, float | int]:
    """Evaluate the model on the given session roles; metrics are on the original (unstandardized) EU scale."""
    model.eval()
    accumulator = RegressionAccumulator()
    target_center = float(statistics["target_center"])
    target_scale = float(statistics["target_scale"])
    for batch in iter_eu_batches(
        config,
        preparation_manifest,
        contract,
        statistics,
        role_codes,
        training=False,
    ):
        moved = _move_batch(batch, device)
        prediction_standardized = model(
            moved["continuous"],
            moved["binary"],
            moved["one_hot"],
            moved["embedding"],
        )
        prediction = (
            prediction_standardized.detach().cpu().numpy() * target_scale
            + target_center
        )
        accumulator.update(batch["target_raw"].numpy(), prediction)
    return accumulator.summary()


def _model_spec(
    config: EUMLPConfig,
    preparation_manifest: dict[str, Any],
    feature_contract: dict[str, Any],
    statistics: dict[str, Any],
) -> dict[str, Any]:
    """Describe the model (architecture, feature contract, statistics, training settings) with a training fingerprint.
    """
    value = {
        "model_class": "EURegressor",
        "architecture": {
            "encoder": "exact Notebook 05 FeatureEncoder",
            "encoded_input_dimension": feature_contract[
                "encoder_output_dimension"
            ],
            "hidden_sizes": list(config.hidden_sizes),
            "activation": "SiLU",
            "dropout_after_each_hidden_layer": config.dropout,
            "output": "one unconstrained linear scalar in standardized EU units",
        },
        "feature_contract": feature_contract,
        "normalization": statistics,
        "loss": "unweighted interaction-level mean squared error on standardized EU",
        "optimizer": {
            "name": "AdamW",
            "learning_rate": config.learning_rate,
            "weight_decay": config.weight_decay,
            "gradient_clip_norm": config.gradient_clip_norm,
        },
        "partition": {
            "train_role_codes": list(TRAIN_ROLE_CODES),
            "validation_role_codes": list(VALIDATION_ROLE_CODES),
            "test_role_codes": list(TEST_ROLE_CODES),
        },
        "early_stopping": {
            "monitor": "validation standardized-EU MSE",
            "maximum_epochs": config.maximum_epochs,
            "patience": config.early_stopping_patience,
            "minimum_improvement": config.early_stopping_minimum_improvement,
        },
        "preparation_fingerprint": preparation_manifest[
            "preparation_fingerprint"
        ],
        "feature_contract_fingerprint": preparation_manifest[
            "feature_contract_fingerprint"
        ],
    }
    value["training_fingerprint"] = json_fingerprint(value)
    return value


def _load_trained_model(
    config: EUMLPConfig,
    model_spec: dict[str, Any],
    device: torch.device,
) -> tuple[EURegressor, dict[str, Any]]:
    """Load the best checkpoint and rebuild the model, checking that it matches the current training fingerprint."""
    checkpoint = torch.load(config.checkpoint_path, map_location=device, weights_only=False)
    if checkpoint.get("training_fingerprint") != model_spec["training_fingerprint"]:
        raise ValueError("EU checkpoint does not match the current training contract")
    model = EURegressor(
        model_spec["feature_contract"],
        tuple(model_spec["architecture"]["hidden_sizes"]),
        float(model_spec["architecture"]["dropout_after_each_hidden_layer"]),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    return model, checkpoint


def train_eu_model(
    config: EUMLPConfig,
    preparation_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Train the EU regressor with AdamW and early stopping on validation MSE, saving the best checkpoint.

    Reuses a finished run with the same training fingerprint. Writes the training history, model spec and summary.
    """
    feature_contract = read_json(config.feature_contract_path)
    statistics = fit_training_statistics(
        config, preparation_manifest, feature_contract
    )
    model_spec = _model_spec(
        config, preparation_manifest, feature_contract, statistics
    )
    if config.training_summary_path.exists() and config.checkpoint_path.exists():
        existing = read_json(config.training_summary_path)
        if existing.get("training_fingerprint") == model_spec["training_fingerprint"]:
            return existing
        raise ValueError("Existing EU model is stale for the current training contract")
    config.model_root.mkdir(parents=True, exist_ok=True)
    atomic_json(config.model_spec_path, model_spec)
    random.seed(config.random_seed)
    np.random.seed(config.random_seed)
    torch.manual_seed(config.random_seed)
    device = resolve_device(config.device_request)
    model = EURegressor(
        feature_contract,
        config.hidden_sizes,
        config.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    best_validation_mse = math.inf
    stale_epochs = 0
    history: list[dict[str, Any]] = []
    started = time.time()
    for epoch in range(1, config.maximum_epochs + 1):
        model.train()
        train_rows = 0
        train_squared_error = 0.0
        for batch in iter_eu_batches(
            config,
            preparation_manifest,
            feature_contract,
            statistics,
            TRAIN_ROLE_CODES,
            training=True,
            epoch=epoch,
        ):
            moved = _move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(
                moved["continuous"],
                moved["binary"],
                moved["one_hot"],
                moved["embedding"],
            )
            loss = torch.mean(torch.square(prediction - moved["target"]))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite EU training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
            optimizer.step()
            count = len(batch["target"])
            train_rows += count
            train_squared_error += float(loss.detach().cpu()) * count
        validation = evaluate_model(
            model,
            config,
            preparation_manifest,
            feature_contract,
            statistics,
            VALIDATION_ROLE_CODES,
            device,
        )
        validation_standardized_mse = float(validation["mse"]) / float(
            statistics["target_scale"]
        ) ** 2
        improved = (
            validation_standardized_mse
            < best_validation_mse - config.early_stopping_minimum_improvement
        )
        if improved:
            best_validation_mse = validation_standardized_mse
            stale_epochs = 0
            atomic_torch_save(
                config.checkpoint_path,
                {
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "validation_standardized_mse": validation_standardized_mse,
                    "validation_metrics_raw_eu": validation,
                    "training_fingerprint": model_spec["training_fingerprint"],
                    "preparation_fingerprint": preparation_manifest[
                        "preparation_fingerprint"
                    ],
                },
            )
        else:
            stale_epochs += 1
        history.append(
            {
                "epoch": epoch,
                "train_rows": train_rows,
                "train_standardized_mse": train_squared_error / train_rows,
                "validation_rows": validation["rows"],
                "validation_standardized_mse": validation_standardized_mse,
                "validation_mse": validation["mse"],
                "validation_rmse": validation["rmse"],
                "validation_mae": validation["mae"],
                "validation_r2": validation["r2"],
                "validation_pearson": validation["pearson"],
                "improved": improved,
                "stale_epochs": stale_epochs,
                "seconds_elapsed": time.time() - started,
            }
        )
        atomic_csv(config.history_path, pd.DataFrame(history))
        print(history[-1])
        if stale_epochs >= config.early_stopping_patience:
            break
    if not config.checkpoint_path.exists():
        raise RuntimeError("EU training did not save a checkpoint")
    best_model, checkpoint = _load_trained_model(config, model_spec, device)
    validation = evaluate_model(
        best_model,
        config,
        preparation_manifest,
        feature_contract,
        statistics,
        VALIDATION_ROLE_CODES,
        device,
    )
    test = evaluate_model(
        best_model,
        config,
        preparation_manifest,
        feature_contract,
        statistics,
        TEST_ROLE_CODES,
        device,
    )
    summary = {
        "status": "complete",
        "run_mode": config.run_mode,
        "training_fingerprint": model_spec["training_fingerprint"],
        "preparation_fingerprint": preparation_manifest[
            "preparation_fingerprint"
        ],
        "device": str(device),
        "epochs_run": len(history),
        "best_epoch": int(checkpoint["epoch"]),
        "early_stopped": len(history) < config.maximum_epochs,
        "training_rows": preparation_manifest["training_rows"],
        "validation_rows": preparation_manifest["validation_rows"],
        "test_rows": preparation_manifest["test_rows"],
        "validation_metrics": validation,
        "test_metrics": test,
        "parameter_count": int(sum(parameter.numel() for parameter in best_model.parameters())),
        "embedding_parameter_count": int(
            sum(parameter.numel() for parameter in best_model.encoder.embeddings.parameters())
        ),
        "seconds": time.time() - started,
        "config": config.public_dict(),
        "artifacts": {
            "checkpoint": str(config.checkpoint_path.resolve()),
            "training_history": str(config.history_path.resolve()),
            "model_spec": str(config.model_spec_path.resolve()),
            "training_statistics": str(config.training_statistics_path.resolve()),
        },
    }
    atomic_json(config.training_summary_path, summary)
    return summary


@torch.no_grad()
def export_eu_predictions(
    config: EUMLPConfig,
    preparation_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Write the trained model's EU prediction for every prepared row, part by part, with a completion manifest."""
    if config.prediction_manifest_path.exists():
        existing = read_json(config.prediction_manifest_path)
        if existing.get("status") == "complete":
            return existing
    feature_contract = read_json(config.feature_contract_path)
    statistics = read_json(config.training_statistics_path)
    model_spec = read_json(config.model_spec_path)
    device = resolve_device(config.device_request)
    model, checkpoint = _load_trained_model(config, model_spec, device)
    model.eval()
    config.prediction_parts_root.mkdir(parents=True, exist_ok=True)
    input_columns = list(
        dict.fromkeys(
            list(KEY_COLUMNS)
            + list(STRUCTURAL_KEY_COLUMNS)
            + [TARGET_COLUMN]
            + _feature_columns(feature_contract)
        )
    )
    output_key_columns = list(KEY_COLUMNS) + list(STRUCTURAL_KEY_COLUMNS)
    accumulators = {role: RegressionAccumulator() for role in ALL_ROLE_CODES}
    started = time.time()
    total_rows = 0
    part_summaries: list[dict[str, Any]] = []
    target_center = float(statistics["target_center"])
    target_scale = float(statistics["target_scale"])
    for part_name in preparation_manifest["part_names"]:
        source = pq.ParquetFile(config.prepared_parts_root / part_name)
        destination = config.prediction_parts_root / part_name
        temporary = destination.with_suffix(".building.parquet")
        writer: pq.ParquetWriter | None = None
        part_rows = 0
        try:
            for batch in source.iter_batches(
                batch_size=config.evaluation_batch_size,
                columns=input_columns,
            ):
                positions = np.arange(batch.num_rows, dtype=np.int64)
                model_batch = _model_batch(
                    batch, positions, feature_contract, statistics
                )
                moved = _move_batch(model_batch, device)
                prediction_standardized = model(
                    moved["continuous"],
                    moved["binary"],
                    moved["one_hot"],
                    moved["embedding"],
                )
                prediction = (
                    prediction_standardized.detach().cpu().numpy() * target_scale
                    + target_center
                ).astype(np.float32)
                target = model_batch["target_raw"].numpy()
                role = _numpy_column(batch, "session_role_code", np.int8)
                for role_code in ALL_ROLE_CODES:
                    selected = role == role_code
                    if selected.any():
                        accumulators[role_code].update(
                            target[selected], prediction[selected]
                        )
                arrays: dict[str, Any] = {
                    column: batch.column(column) for column in output_key_columns
                }
                arrays[TARGET_COLUMN] = pa.array(target, type=pa.float32())
                arrays[PREDICTION_COLUMN] = pa.array(prediction, type=pa.float32())
                output = pa.table(arrays)
                if writer is None:
                    writer = pq.ParquetWriter(
                        temporary,
                        output.schema,
                        compression=config.parquet_compression,
                    )
                writer.write_table(
                    output, row_group_size=config.output_row_group_size
                )
                part_rows += len(output)
        finally:
            if writer is not None:
                writer.close()
        if part_rows <= 0:
            raise AssertionError(f"No predictions written for {part_name}")
        os.replace(temporary, destination)
        total_rows += part_rows
        part_summaries.append(
            {
                "part_name": part_name,
                "rows": part_rows,
                "size_bytes": destination.stat().st_size,
            }
        )
    if total_rows != preparation_manifest["rows"]:
        raise AssertionError("Prediction export row count does not match preparation")
    metrics = {
        str(role): accumulators[role].summary() for role in ALL_ROLE_CODES
    }
    manifest = {
        "status": "complete",
        "run_mode": config.run_mode,
        "training_fingerprint": model_spec["training_fingerprint"],
        "preparation_fingerprint": preparation_manifest[
            "preparation_fingerprint"
        ],
        "best_epoch": int(checkpoint["epoch"]),
        "rows": total_rows,
        "parts": part_summaries,
        "metrics_by_role": metrics,
        "target": TARGET_COLUMN,
        "prediction": PREDICTION_COLUMN,
        "seconds": time.time() - started,
        "prediction_parts_root": str(config.prediction_parts_root.resolve()),
    }
    atomic_json(config.prediction_manifest_path, manifest)
    return manifest


def run_pipeline(config: EUMLPConfig) -> dict[str, Any]:
    """Run the enabled stages in order (preparation, training, prediction export) and return their manifests."""
    config.validate()
    if config.run_preparation:
        preparation = prepare_eu_prediction_data(config)
    else:
        part_names = _selected_part_names(config)
        contract = _preparation_contract(
            config, part_names, augmented_feature_contract(config)
        )
        preparation = _load_valid_preparation(config, contract)
    result: dict[str, Any] = {"preparation": preparation}
    if config.run_training:
        result["training"] = train_eu_model(config, preparation)
    elif config.training_summary_path.exists():
        result["training"] = read_json(config.training_summary_path)
    if config.run_prediction_export:
        if not config.checkpoint_path.exists():
            raise FileNotFoundError(
                "A trained EU checkpoint is required before prediction export"
            )
        result["predictions"] = export_eu_predictions(config, preparation)
    elif config.prediction_manifest_path.exists():
        result["predictions"] = read_json(config.prediction_manifest_path)
    return result
