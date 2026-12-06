"""Memory-bounded KuaiRand multi-head MLP training.

Reference copy of Notebook 05's implementation cell (cell 6), with docstrings added. baselines/train_baseline_mlp.py
executes the cell from the notebook itself; this file is for reading.

This notebook uses the implementation below to:

1. create a reusable canonical training cache by aligning Notebook 02 static
   rows with Notebook 03 history parts and Notebook 04 context parts;
2. compute train-only normalization and target-prevalence statistics;
3. train a three-hidden-layer MLP with masked, equally weighted binary heads;
4. stop early on chronological validation loss; and
5. save a self-contained best checkpoint and audit artifacts.

The module trains only on role 0 and uses only role 1 for early stopping.
Roles 2-6 remain inaccessible to the optimizer and validation selector.
Complete sessions are assigned by their final-block timestamp in UTC+8.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import time
from typing import Any, Iterator

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch import nn
import torch.nn.functional as F


CODE_VERSION = 4
LOCAL_TIMEZONE_OFFSET_HOURS = 8
LOCAL_TIMEZONE = timezone(timedelta(hours=LOCAL_TIMEZONE_OFFSET_HOURS))


def _local_datetime_ms(value: str) -> int:
    """Convert an ISO local date-time string (Beijing time) to Unix milliseconds."""
    local = datetime.fromisoformat(value).replace(tzinfo=LOCAL_TIMEZONE)
    return int(local.timestamp() * 1000)


MLP_TRAIN_END_MS = _local_datetime_ms(MLP_TRAIN_END_LOCAL)
MLP_VALIDATION_END_MS = _local_datetime_ms(MLP_VALIDATION_END_LOCAL)
HEAD_WEIGHT_END_MS = _local_datetime_ms(HEAD_WEIGHT_END_LOCAL)
HEAD_WEIGHT_VALIDATION_END_MS = _local_datetime_ms(HEAD_WEIGHT_VALIDATION_END_LOCAL)
SELECTIVITY_VALIDATION_END_MS = _local_datetime_ms(SELECTIVITY_VALIDATION_END_LOCAL)
CAUSAL_END_MS = _local_datetime_ms(CAUSAL_END_LOCAL)
RANDOM_VALIDATION_END_MS = _local_datetime_ms(RANDOM_VALIDATION_END_LOCAL)
SESSION_GAP_MS = int(SESSION_GAP_MINUTES * 60_000)
PARTITION_ROLE_NAMES = [
    "mlp_train_apr08_11",
    "mlp_validation_apr12",
    "head_weight_train_apr13",
    "head_weight_validation_apr14",
    "selectivity_validation_apr15",
    "causal_apr16_21",
    "random_validation_apr22_may08",
]
PARTITION_BOUNDARIES_MS = np.asarray(
    [
        MLP_TRAIN_END_MS,
        MLP_VALIDATION_END_MS,
        HEAD_WEIGHT_END_MS,
        HEAD_WEIGHT_VALIDATION_END_MS,
        SELECTIVITY_VALIDATION_END_MS,
        CAUSAL_END_MS,
        RANDOM_VALIDATION_END_MS,
    ],
    dtype=np.int64,
)

TARGET_COLUMNS = [
    "y_complete",
    "y_long_view",
    "y_rewatch",
    "y_short_view",
    "is_like",
    "is_follow",
    "is_comment",
    "is_forward",
    "is_profile_enter",
    "is_hate",
]
MASK_COLUMNS = [f"mask_{target}" for target in TARGET_COLUMNS]

EXCLUDED_DIRECT_ID_FEATURES = {
    "i_author_id",
    "i_music_id",
}

ROW_KEY_COLUMNS = [
    "static_row_index",
    "source_file",
    "source_row_index",
    "user_id",
    "video_id",
    "time_ms",
]


@dataclass(frozen=True)
class TrainingConfig:
    """Settings of the Notebook 05 completion model: inputs, session-level partition by date, network, optimization,
    early stopping and metrics.
    """
    static_input_path: Path
    static_schema_path: Path
    preprocessing_summary_path: Path
    history_output_dir: Path
    context_output_dir: Path
    dataset_dir: Path
    partition_dir: Path
    output_dir: Path
    session_gap_ms: int = SESSION_GAP_MS
    mlp_train_end_ms: int = MLP_TRAIN_END_MS
    mlp_validation_end_ms: int = MLP_VALIDATION_END_MS
    head_weight_end_ms: int = HEAD_WEIGHT_END_MS
    head_weight_validation_end_ms: int = HEAD_WEIGHT_VALIDATION_END_MS
    selectivity_validation_end_ms: int = SELECTIVITY_VALIDATION_END_MS
    causal_end_ms: int = CAUSAL_END_MS
    random_validation_end_ms: int = RANDOM_VALIDATION_END_MS
    hidden_sizes: tuple[int, int, int] = HIDDEN_SIZES
    dropout: float = DROPOUT
    embedding_dim_cap: int = EMBEDDING_DIM_CAP
    embedding_dim_min: int = EMBEDDING_DIM_MIN
    batch_size: int = BATCH_SIZE
    validation_batch_size: int = VALIDATION_BATCH_SIZE
    read_batch_rows: int = READ_BATCH_ROWS
    static_scan_batch_rows: int = STATIC_SCAN_BATCH_ROWS
    output_row_group_rows: int = OUTPUT_ROW_GROUP_ROWS
    max_epochs: int = MAX_EPOCHS
    early_stopping_patience: int = EARLY_STOPPING_PATIENCE
    early_stopping_min_delta: float = EARLY_STOPPING_MIN_DELTA
    learning_rate: float = LEARNING_RATE
    weight_decay: float = WEIGHT_DECAY
    gradient_clip_norm: float = GRADIENT_CLIP_NORM
    random_seed: int = RANDOM_SEED
    device: str = DEVICE
    compression: str = COMPRESSION
    metric_bins: int = METRIC_BINS
    calibration_bins: int = CALIBRATION_BINS
    sample_parts: int = SAMPLE_PARTS
    sample_rows_per_part: int = SAMPLE_ROWS_PER_PART
    max_train_rows_per_epoch: int = MAX_TRAIN_ROWS_PER_EPOCH
    max_validation_rows: int = MAX_VALIDATION_ROWS

    def validate(self) -> None:
        """Check that every input file exists and that the partition, training, sampling and metric settings are in range.
        """
        required_files = [
            self.static_input_path,
            self.static_schema_path,
            self.preprocessing_summary_path,
            self.history_output_dir / "history_schema.json",
            self.history_output_dir / "run_summary.json",
            self.context_output_dir / "context_schema.json",
            self.context_output_dir / "run_summary.json",
        ]
        for path in required_files:
            if not path.is_file():
                raise FileNotFoundError(path)
        for directory in [
            self.history_output_dir / "parts",
            self.context_output_dir / "parts",
        ]:
            if not directory.is_dir():
                raise FileNotFoundError(directory)
        partition_boundaries = [
            self.mlp_train_end_ms,
            self.mlp_validation_end_ms,
            self.head_weight_end_ms,
            self.head_weight_validation_end_ms,
            self.selectivity_validation_end_ms,
            self.causal_end_ms,
            self.random_validation_end_ms,
        ]
        if partition_boundaries != sorted(partition_boundaries) or len(
            set(partition_boundaries)
        ) != len(partition_boundaries):
            raise ValueError("Partition boundaries must be strictly increasing")
        if self.session_gap_ms <= 0:
            raise ValueError("session_gap_ms must be positive")
        if len(self.hidden_sizes) != 3 or any(x < 1 for x in self.hidden_sizes):
            raise ValueError("hidden_sizes must contain exactly three positive values")
        if not (0 <= self.dropout < 1):
            raise ValueError("dropout must be in [0, 1)")
        if self.embedding_dim_cap < self.embedding_dim_min:
            raise ValueError("embedding_dim_cap cannot be below embedding_dim_min")
        if self.batch_size < 1 or self.validation_batch_size < 1:
            raise ValueError("batch sizes must be positive")
        if self.read_batch_rows < max(self.batch_size, self.validation_batch_size):
            raise ValueError("read_batch_rows must be at least the largest model batch")
        if self.static_scan_batch_rows < 1 or self.output_row_group_rows < 1:
            raise ValueError("streaming batch and row-group sizes must be positive")
        if self.max_epochs < 1:
            raise ValueError("max_epochs must be positive")
        if self.early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be positive")
        if self.early_stopping_min_delta < 0:
            raise ValueError("early_stopping_min_delta cannot be negative")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("optimizer settings are invalid")
        if self.sample_parts < 0 or self.sample_rows_per_part < 0:
            raise ValueError("sample controls cannot be negative")
        if self.max_train_rows_per_epoch < 0 or self.max_validation_rows < 0:
            raise ValueError("row caps cannot be negative")
        if self.metric_bins < 32 or self.calibration_bins < 2:
            raise ValueError("metric bin counts are too small")


def json_ready_config(config: TrainingConfig) -> dict[str, Any]:
    """Return the configuration as a JSON-serializable dict, plus the code version and the partition dates."""
    payload = asdict(config)
    for key, value in list(payload.items()):
        if isinstance(value, Path):
            payload[key] = str(value)
        elif isinstance(value, tuple):
            payload[key] = list(value)
    payload["code_version"] = CODE_VERSION
    payload["partition_contract"] = {
        "timezone": "UTC+8",
        "session_gap_rule": "new session iff consecutive block gap > 10 minutes",
        "assignment_rule": "assign each complete session by its final block",
        "roles": {
            "0": "MLP fit: April 8-11",
            "1": "MLP validation/early stopping: April 12",
            "2": "head-weight fit: April 13",
            "3": "head-weight validation: April 14",
            "4": "selectivity-model validation: April 15",
            "5": "causal regression: April 16-21",
            "6": "external random-recommendation validation: April 22-May 8",
        },
    }
    return payload


def _read_json(path: Path) -> dict[str, Any]:
    """Read a UTF-8 JSON file into a dict."""
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a dict as indented JSON through a temporary file, so a crash never leaves a partial file."""
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _file_signature(path: Path) -> dict[str, Any]:
    """Describe a file by resolved path, size and modification time (used in fingerprints)."""
    resolved = path.resolve()
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def default_embedding_dim(
    cardinality: int,
    *,
    minimum: int = 4,
    cap: int = 32,
) -> int:
    """Embedding size for a categorical feature: round(sqrt(cardinality)), clipped to [minimum, cap]."""
    if cardinality < 1:
        raise ValueError("cardinality must be positive")
    return min(cap, max(minimum, int(round(math.sqrt(cardinality)))))


def load_feature_contract(config: TrainingConfig) -> dict[str, Any]:
    """Assemble the model's feature contract from the static, history and context schemas (Notebooks 02-04).

    The contract lists the continuous, binary, one-hot and embedding inputs (53 logical features), their
    cardinalities and embedding sizes, and the encoder's output dimension.
    """
    config.validate()
    static = _read_json(config.static_schema_path)
    preprocessing = _read_json(config.preprocessing_summary_path)
    history = _read_json(config.history_output_dir / "history_schema.json")
    context = _read_json(config.context_output_dir / "context_schema.json")

    static_numeric = list(static["numeric_features"])
    static_binary = list(static["binary_features"])
    static_categorical = list(static["categorical_features"])
    static_one_hot = list(static["one_hot_from_index_features"])
    source_static_embedding = list(static["embedding_features"])
    history_float = list(history["float_features"])
    history_binary = list(history["binary_features"])
    history_integer = list(history["integer_features"])
    context_features = list(context["context_feature_columns_in_order"])

    if sorted(static_one_hot + source_static_embedding) != sorted(
        static_categorical
    ):
        raise ValueError("Static categorical encoding groups are incomplete")
    if not EXCLUDED_DIRECT_ID_FEATURES.issubset(source_static_embedding):
        raise ValueError(
            "The expected direct author/music ID features are absent from "
            "the Notebook 02 embedding contract"
        )
    static_embedding = [
        feature
        for feature in source_static_embedding
        if feature not in EXCLUDED_DIRECT_ID_FEATURES
    ]
    static_model_features = [
        feature
        for feature in static["feature_columns_in_order"]
        if feature not in EXCLUDED_DIRECT_ID_FEATURES
    ]
    if context_features != [
        "ctx_time_sin",
        "ctx_time_cos",
        "ctx_is_weekend",
        "ctx_tab",
    ]:
        raise ValueError("Unexpected Notebook 04 context contract")

    normalized_continuous = [
        *static_numeric,
        *history_float,
        *history_integer,
    ]
    passthrough_continuous = ["ctx_time_sin", "ctx_time_cos"]
    continuous = normalized_continuous + passthrough_continuous
    binary = [*static_binary, *history_binary, "ctx_is_weekend"]
    one_hot = [*static_one_hot, "ctx_tab"]
    embedding = static_embedding

    used_static_categorical = [*static_one_hot, *static_embedding]
    static_cardinality = {
        key: int(value)
        for key, value in preprocessing[
            "categorical_cardinality_including_unknown"
        ].items()
        if key in used_static_categorical
    }
    cardinalities = {
        **{
            feature: static_cardinality[feature]
            for feature in used_static_categorical
        },
        "ctx_tab": int(
            context["tab_encoding"]["cardinality_including_unknown"]
        ),
    }
    embedding_dims = {
        feature: default_embedding_dim(
            cardinalities[feature],
            minimum=config.embedding_dim_min,
            cap=config.embedding_dim_cap,
        )
        for feature in embedding
    }

    all_features = continuous + binary + one_hot + embedding
    if len(all_features) != len(set(all_features)):
        raise ValueError("A feature appears in more than one model-input group")
    if len(all_features) != 53:
        raise ValueError(f"Expected 53 logical features; found {len(all_features)}")
    expected = set(static_model_features)
    expected.update(history["history_feature_columns_in_order"])
    expected.update(context_features)
    if set(all_features) != expected:
        raise ValueError("Model-input groups do not match Notebooks 02-04")

    contract = {
        "logical_feature_count": 53,
        "targets": TARGET_COLUMNS,
        "masks": MASK_COLUMNS,
        "continuous_features": continuous,
        "normalized_continuous_features": normalized_continuous,
        "passthrough_continuous_features": passthrough_continuous,
        "binary_features": binary,
        "one_hot_features": one_hot,
        "embedding_features": embedding,
        "categorical_cardinalities": cardinalities,
        "embedding_dimensions": embedding_dims,
        "static_feature_columns": static_model_features,
        "history_feature_columns": list(
            history["history_feature_columns_in_order"]
        ),
        "context_feature_columns": context_features,
        "row_key_columns": ROW_KEY_COLUMNS,
        "excluded_direct_id_features": sorted(EXCLUDED_DIRECT_ID_FEATURES),
        "unknown_category_index": 0,
        "embedding_dimension_rule": (
            f"min({config.embedding_dim_cap}, "
            f"max({config.embedding_dim_min}, round(sqrt(cardinality))))"
        ),
    }
    contract["one_hot_expanded_dimension"] = int(
        sum(cardinalities[feature] for feature in one_hot)
    )
    contract["embedding_expanded_dimension"] = int(
        sum(embedding_dims.values())
    )
    contract["encoder_output_dimension"] = int(
        len(continuous)
        + len(binary)
        + contract["one_hot_expanded_dimension"]
        + contract["embedding_expanded_dimension"]
    )
    return contract


def _selected_part_paths(config: TrainingConfig) -> tuple[list[Path], list[Path]]:
    """Return the matching history and context part files (limited to `sample_parts` when set)."""
    history = sorted((config.history_output_dir / "parts").glob("part-*.parquet"))
    context = sorted((config.context_output_dir / "parts").glob("part-*.parquet"))
    if not history or not context:
        raise FileNotFoundError("History or context part files are missing")
    if [path.name for path in history] != [path.name for path in context]:
        raise ValueError("History and context part names differ")
    if config.sample_parts:
        history = history[: config.sample_parts]
        context = context[: config.sample_parts]
    return history, context


def _dataset_fingerprint(
    config: TrainingConfig,
    contract: dict[str, Any],
    history_parts: list[Path],
    context_parts: list[Path],
) -> str:
    """Hash the inputs, contract, parts and settings that define the training dataset."""
    payload = {
        "code_version": CODE_VERSION,
        "static_input": _file_signature(config.static_input_path),
        "static_schema": _file_signature(config.static_schema_path),
        "preprocessing_summary": _file_signature(
            config.preprocessing_summary_path
        ),
        "history_summary": _file_signature(
            config.history_output_dir / "run_summary.json"
        ),
        "context_summary": _file_signature(
            config.context_output_dir / "run_summary.json"
        ),
        "history_parts": [
            {
                "name": path.name,
                "rows": int(pq.ParquetFile(path).metadata.num_rows),
            }
            for path in history_parts
        ],
        "context_parts": [
            {
                "name": path.name,
                "rows": int(pq.ParquetFile(path).metadata.num_rows),
            }
            for path in context_parts
        ],
        "sample_rows_per_part": config.sample_rows_per_part,
        "contract": contract,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]


class _PartWriters:
    """Keep one open Parquet writer per output part and write tables to them incrementally."""

    def __init__(
        self,
        directory: Path,
        part_names: list[str],
        *,
        compression: str,
        row_group_rows: int,
    ):
        """Remember the output folder, part names and Parquet settings; writers are opened lazily."""
        self.directory = directory
        self.part_names = part_names
        self.compression = compression
        self.row_group_rows = row_group_rows
        self.writers: dict[int, pq.ParquetWriter] = {}
        self.schemas: dict[int, pa.Schema] = {}
        self.rows = [0] * len(part_names)

    def write(self, part_id: int, table: pa.Table) -> None:
        """Append a table to part `part_id`, opening its writer on first use and checking that the schema stays the same.
        """
        if table.num_rows == 0:
            return
        writer = self.writers.get(part_id)
        if writer is None:
            self.schemas[part_id] = table.schema
            writer = pq.ParquetWriter(
                self.directory / self.part_names[part_id],
                table.schema,
                compression=self.compression,
                use_dictionary=[
                    name
                    for name in ["source_file"]
                    if name in table.column_names
                ],
            )
            self.writers[part_id] = writer
        elif table.schema != self.schemas[part_id]:
            table = table.cast(self.schemas[part_id])
        writer.write_table(table, row_group_size=self.row_group_rows)
        self.rows[part_id] += table.num_rows

    def close(self) -> None:
        """Close every open writer."""
        for writer in self.writers.values():
            writer.close()
        self.writers.clear()


def _arrow_keys_equal(left: pa.Table, right: pa.Table) -> bool:
    """Compare key values while allowing Arrow-equivalent physical types.

    Notebook 02 writes ``source_file`` as ``string`` whereas Notebooks 03 and
    04 write it as ``large_string``.  Arrow's whole-table ``equals`` method
    treats that harmless physical-width difference as unequal, so compare the
    actual values column by column instead.
    """
    if left.num_rows != right.num_rows:
        return False
    for name in ROW_KEY_COLUMNS:
        left_values = left[name].combine_chunks()
        right_values = right[name].combine_chunks()
        if (
            pa.types.is_string(left_values.type)
            or pa.types.is_large_string(left_values.type)
            or pa.types.is_string(right_values.type)
            or pa.types.is_large_string(right_values.type)
        ):
            left_values = left_values.cast(pa.large_string())
            right_values = right_values.cast(pa.large_string())
        elif left_values.type != right_values.type:
            right_values = right_values.cast(left_values.type)
        if not left_values.equals(right_values):
            return False
    return True


def prepare_training_dataset(
    config: TrainingConfig,
    contract: dict[str, Any],
) -> dict[str, Any]:
    """Build or reuse row-aligned model-ready Parquet parts."""
    config.validate()
    history_parts, context_parts = _selected_part_paths(config)
    part_names = [path.name for path in history_parts]
    fingerprint = _dataset_fingerprint(
        config, contract, history_parts, context_parts
    )
    manifest_path = config.dataset_dir / "dataset_manifest.json"

    if manifest_path.is_file():
        manifest = _read_json(manifest_path)
        cached_parts = [
            config.dataset_dir / "parts" / name
            for name in manifest.get("part_names", [])
        ]
        exact_match = (
            manifest.get("status") == "complete"
            and manifest.get("fingerprint") == fingerprint
            and all(path.is_file() for path in cached_parts)
        )

        # Older versions included absolute path strings in the fingerprint.
        # A harmless path spelling change can therefore alter the fingerprint
        # even when the cache and every modeling input remain compatible.
        # Before reusing such a cache, validate its contract, source row counts,
        # part names, output schemas, and output row counts explicitly.
        expected_columns = [
            *ROW_KEY_COLUMNS,
            *contract["static_feature_columns"],
            *contract["history_feature_columns"],
            *contract["context_feature_columns"],
            *TARGET_COLUMNS,
            *MASK_COLUMNS,
        ]
        compatible_match = (
            manifest.get("status") == "complete"
            and manifest.get("feature_contract") == contract
            and manifest.get("part_names") == part_names
            and int(manifest.get("sample_parts", -1)) == config.sample_parts
            and int(manifest.get("sample_rows_per_part", -1))
            == config.sample_rows_per_part
            and manifest.get("output_columns_in_order") == expected_columns
            and int(manifest.get("source_static_rows", -1))
            == int(pq.ParquetFile(config.static_input_path).metadata.num_rows)
            and len(manifest.get("rows_by_part", [])) == len(part_names)
            and len(cached_parts) == len(part_names)
        )
        if compatible_match:
            for history_path, context_path, cached_path, cached_rows in zip(
                history_parts,
                context_parts,
                cached_parts,
                manifest["rows_by_part"],
            ):
                history_rows = int(pq.ParquetFile(history_path).metadata.num_rows)
                context_rows = int(pq.ParquetFile(context_path).metadata.num_rows)
                expected_rows = history_rows
                if config.sample_rows_per_part:
                    expected_rows = min(expected_rows, config.sample_rows_per_part)
                if (
                    context_rows != history_rows
                    or int(cached_rows) != expected_rows
                    or not cached_path.is_file()
                ):
                    compatible_match = False
                    break
                cached_file = pq.ParquetFile(cached_path)
                if (
                    int(cached_file.metadata.num_rows) != expected_rows
                    or cached_file.schema_arrow.names != expected_columns
                ):
                    compatible_match = False
                    break
        if exact_match or compatible_match:
            reuse_reason = "exact fingerprint" if exact_match else "validated compatibility"
            print(
                f"Reused model-ready cache with {manifest['rows']:,} rows "
                f"from {config.dataset_dir} ({reuse_reason})."
            )
            return manifest
        raise ValueError(
            "The MLP dataset directory contains a different or incomplete "
            "cache. Set DATASET_DIR to a new directory in the configuration cell."
        )
    if config.dataset_dir.exists():
        raise FileExistsError(
            "The MLP dataset directory exists without a reusable manifest. "
            "Set DATASET_DIR to a new directory in the configuration cell."
        )

    started = time()
    source = pq.ParquetFile(config.static_input_path)
    static_columns = [
        *ROW_KEY_COLUMNS[1:],
        *contract["static_feature_columns"],
        *TARGET_COLUMNS,
        *MASK_COLUMNS,
    ]
    missing = sorted(set(static_columns) - set(source.schema_arrow.names))
    if missing:
        raise ValueError(f"Static table is missing columns: {missing}")

    source_rows = int(source.metadata.num_rows)
    row_to_part = np.full(source_rows, -1, dtype=np.int16)
    expected_rows: list[int] = []
    selected_history_indices: list[np.ndarray] = []
    for part_id, history_path in enumerate(history_parts):
        indices = (
            pq.read_table(history_path, columns=["static_row_index"])
            .column(0)
            .combine_chunks()
            .to_numpy(zero_copy_only=False)
            .astype(np.int64, copy=False)
        )
        if config.sample_rows_per_part:
            indices = indices[: config.sample_rows_per_part]
        if ((indices < 0) | (indices >= source_rows)).any():
            raise ValueError(f"Out-of-range static row in {history_path.name}")
        if (row_to_part[indices] >= 0).any():
            raise ValueError("A canonical static row belongs to multiple parts")
        row_to_part[indices] = part_id
        expected_rows.append(len(indices))
        selected_history_indices.append(indices)

    expected_total = int(sum(expected_rows))
    building = config.dataset_dir.with_name(
        config.dataset_dir.name + f".building.{fingerprint}"
    )
    if building.exists():
        raise FileExistsError(
            f"Incomplete MLP cache build exists: {building}. "
            "Inspect it or choose a new dataset directory."
        )
    static_parts_dir = building / "_static_parts"
    final_parts_dir = building / "parts"
    static_parts_dir.mkdir(parents=True)
    final_parts_dir.mkdir()
    writers = _PartWriters(
        static_parts_dir,
        part_names,
        compression=config.compression,
        row_group_rows=config.output_row_group_rows,
    )

    scanned = 0
    written = 0
    next_pct = 0
    try:
        for batch in source.iter_batches(
            columns=static_columns,
            batch_size=config.static_scan_batch_rows,
            use_threads=True,
        ):
            table = pa.Table.from_batches([batch])
            count = table.num_rows
            global_indices = np.arange(scanned, scanned + count, dtype=np.int64)
            destinations = row_to_part[global_indices]
            keep = destinations >= 0
            if keep.any():
                for part_id in np.unique(destinations[keep]):
                    positions = np.flatnonzero(destinations == part_id)
                    subset = table.take(pa.array(positions, type=pa.int64()))
                    routed = pa.Table.from_arrays(
                        [
                            pa.array(
                                global_indices[positions],
                                type=pa.int64(),
                            ),
                            *subset.columns,
                        ],
                        names=["static_row_index", *static_columns],
                    )
                    writers.write(int(part_id), routed)
                    written += routed.num_rows
            scanned += count
            percentage = int(100 * scanned / source_rows)
            if percentage >= next_pct:
                print(
                    f"[MLP cache routing] {percentage:3d}% "
                    f"({scanned:,}/{source_rows:,} static rows); "
                    f"{written:,}/{expected_total:,} canonical rows routed"
                )
                next_pct = percentage + 5
        writers.close()
    except BaseException:
        writers.close()
        raise

    if writers.rows != expected_rows:
        raise AssertionError(
            f"Routed rows by part differ: {writers.rows} != {expected_rows}"
        )

    final_columns = [
        *ROW_KEY_COLUMNS,
        *contract["static_feature_columns"],
        *contract["history_feature_columns"],
        *contract["context_feature_columns"],
        *TARGET_COLUMNS,
        *MASK_COLUMNS,
    ]
    output_sizes: list[int] = []
    for part_id, (history_path, context_path) in enumerate(
        zip(history_parts, context_parts)
    ):
        row_count = expected_rows[part_id]
        static_path = static_parts_dir / part_names[part_id]
        static_table = pq.read_table(static_path)
        history_table = pq.read_table(
            history_path,
            columns=[
                *ROW_KEY_COLUMNS,
                *contract["history_feature_columns"],
            ],
        ).slice(0, row_count)
        context_table = pq.read_table(
            context_path,
            columns=[
                *ROW_KEY_COLUMNS,
                *contract["context_feature_columns"],
            ],
        ).slice(0, row_count)

        if static_table.num_rows != row_count:
            raise AssertionError(f"Static part {part_id} has wrong row count")
        if not _arrow_keys_equal(static_table, history_table):
            raise AssertionError(
                f"Static/history keys differ in {part_names[part_id]}"
            )
        if not _arrow_keys_equal(history_table, context_table):
            raise AssertionError(
                f"History/context keys differ in {part_names[part_id]}"
            )
        if not np.array_equal(
            static_table["static_row_index"].to_numpy(),
            selected_history_indices[part_id],
        ):
            raise AssertionError("Static row order differs from history")

        final = pa.Table.from_arrays(
            [
                *[static_table[name] for name in ROW_KEY_COLUMNS],
                *[
                    static_table[name]
                    for name in contract["static_feature_columns"]
                ],
                *[
                    history_table[name]
                    for name in contract["history_feature_columns"]
                ],
                *[
                    context_table[name]
                    for name in contract["context_feature_columns"]
                ],
                *[static_table[name] for name in TARGET_COLUMNS],
                *[static_table[name] for name in MASK_COLUMNS],
            ],
            names=final_columns,
        )
        output_path = final_parts_dir / part_names[part_id]
        pq.write_table(
            final,
            output_path,
            compression=config.compression,
            row_group_size=config.output_row_group_rows,
            use_dictionary=[
                name
                for name in ["source_file", *contract["one_hot_features"]]
                if name in final.column_names
            ],
            write_statistics=True,
        )
        output_sizes.append(int(output_path.stat().st_size))
        del final, static_table, history_table, context_table
        static_path.unlink()
        print(
            f"[MLP cache merge {part_id + 1}/{len(part_names)}] "
            f"{row_count:,} aligned rows -> {part_names[part_id]}"
        )
    static_parts_dir.rmdir()

    manifest = {
        "status": "complete",
        "fingerprint": fingerprint,
        "code_version": CODE_VERSION,
        "rows": expected_total,
        "source_static_rows": source_rows,
        "part_names": part_names,
        "rows_by_part": expected_rows,
        "part_size_bytes": output_sizes,
        "output_columns_in_order": final_columns,
        "feature_contract": contract,
        "sample_parts": config.sample_parts,
        "sample_rows_per_part": config.sample_rows_per_part,
        "seconds": time() - started,
        "parts_glob": str(config.dataset_dir / "parts" / "part-*.parquet"),
    }
    _atomic_json(building / "dataset_manifest.json", manifest)
    os.replace(building, config.dataset_dir)
    print(
        f"Published model-ready cache with {expected_total:,} rows "
        f"to {config.dataset_dir}"
    )
    return manifest


def _part_paths(
    config: TrainingConfig,
    dataset_manifest: dict[str, Any],
) -> list[Path]:
    """Return the paths of the dataset's parts listed in its manifest."""
    return [
        config.dataset_dir / "parts" / name
        for name in dataset_manifest["part_names"]
    ]


def _to_numpy(
    column: pa.ChunkedArray | pa.Array,
    dtype: np.dtype | type,
    *,
    fill_null: float | int | None = None,
) -> np.ndarray:
    """Convert an Arrow column to a NumPy array of `dtype`, filling nulls with `fill_null` if given."""
    if isinstance(column, pa.ChunkedArray):
        column = column.combine_chunks()
    if fill_null is not None and column.null_count:
        column = pc.fill_null(column, fill_null)
    return np.asarray(
        column.to_numpy(zero_copy_only=False),
        dtype=dtype,
    )


def _session_partition_codes(session_end_ms: np.ndarray) -> np.ndarray:
    """Assign complete sessions by final-block time under UTC+8 boundaries."""
    return np.searchsorted(
        PARTITION_BOUNDARIES_MS,
        np.asarray(session_end_ms, dtype=np.int64),
        side="right",
    ).astype(np.uint8)


def _partition_sidecar_path(config: TrainingConfig, part_name: str) -> Path:
    """Path of the .npy file that holds the session role of every row of a dataset part."""
    return config.partition_dir / "parts" / f"{Path(part_name).stem}.npy"


def _partition_fingerprint(
    config: TrainingConfig,
    dataset_manifest: dict[str, Any],
) -> str:
    """Hash the dataset fingerprint, session gap and date boundaries that define the session partition."""
    payload = {
        "code_version": CODE_VERSION,
        "dataset_fingerprint": dataset_manifest["fingerprint"],
        "session_gap_ms": config.session_gap_ms,
        "boundaries_ms": [
            config.mlp_train_end_ms,
            config.mlp_validation_end_ms,
            config.head_weight_end_ms,
            config.head_weight_validation_end_ms,
            config.selectivity_validation_end_ms,
            config.causal_end_ms,
            config.random_validation_end_ms,
        ],
        "role_names": PARTITION_ROLE_NAMES,
        "assignment_rule": "complete session assigned by final block",
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]


def prepare_session_partitions(
    config: TrainingConfig,
    dataset_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Build one uint8 role code per model-cache row without moving rows."""
    config.validate()
    fingerprint = _partition_fingerprint(config, dataset_manifest)
    manifest_path = config.partition_dir / "partition_manifest.json"
    if manifest_path.is_file():
        manifest = _read_json(manifest_path)
        if (
            manifest.get("status") == "complete"
            and manifest.get("fingerprint") == fingerprint
            and manifest.get("dataset_fingerprint")
            == dataset_manifest["fingerprint"]
        ):
            for name, expected_rows in zip(
                dataset_manifest["part_names"],
                dataset_manifest["rows_by_part"],
            ):
                sidecar = _partition_sidecar_path(config, name)
                if not sidecar.is_file():
                    raise FileNotFoundError(sidecar)
                if len(np.load(sidecar, mmap_mode="r")) != int(expected_rows):
                    raise ValueError(f"Partition sidecar length mismatch: {name}")
            print(f"Reused complete-session partition from {config.partition_dir}")
            return manifest
        raise ValueError(
            "Existing session partition does not match the current contract; "
            "use a new PARTITION_DIR"
        )
    if config.partition_dir.exists():
        raise FileExistsError(
            f"Partition directory exists without a reusable manifest: "
            f"{config.partition_dir}"
        )

    started = time()
    building = config.partition_dir.with_name(
        config.partition_dir.name + f".building.{fingerprint}"
    )
    if building.exists():
        raise FileExistsError(
            f"Stale partition build exists; inspect it before retrying: {building}"
        )
    (building / "parts").mkdir(parents=True)

    role_count = len(PARTITION_ROLE_NAMES)
    rows_by_role = np.zeros(role_count, dtype=np.int64)
    sessions_by_role = np.zeros(role_count, dtype=np.int64)
    blocks_by_role = np.zeros(role_count, dtype=np.int64)
    sessions_crossing_boundaries = np.zeros(
        len(PARTITION_BOUNDARIES_MS), dtype=np.int64
    )
    users_total = 0
    seen_users: set[int] = set()
    part_summaries: list[dict[str, Any]] = []

    for part_number, (path, part_name, expected_rows) in enumerate(
        zip(
            _part_paths(config, dataset_manifest),
            dataset_manifest["part_names"],
            dataset_manifest["rows_by_part"],
        ),
        start=1,
    ):
        table = pq.read_table(
            path,
            columns=["user_id", "time_ms"],
            use_threads=True,
        ).combine_chunks()
        users = _to_numpy(table["user_id"], np.int64)
        times = _to_numpy(table["time_ms"], np.int64)
        row_count = len(times)
        if row_count != int(expected_rows) or row_count == 0:
            raise ValueError(f"Unexpected row count in {part_name}")

        part_users = np.unique(users)
        repeated_users = seen_users.intersection(part_users.tolist())
        if repeated_users:
            raise ValueError(
                f"Users span model-cache parts; cannot reconstruct sessions: "
                f"{sorted(repeated_users)[:5]}"
            )
        seen_users.update(part_users.tolist())

        # Cache order preserves source-row alignment, so a user's records from
        # the two raw standard-log files form separate runs. Sort logical row
        # positions by user and time, construct complete sessions, and then
        # scatter the role codes back to unchanged cache order.
        original_positions = np.arange(row_count, dtype=np.int64)
        order = np.lexsort((original_positions, times, users))
        sorted_users = users[order]
        sorted_times = times[order]
        new_user = np.empty(row_count, dtype=bool)
        new_user[0] = True
        new_user[1:] = sorted_users[1:] != sorted_users[:-1]
        if np.any((~new_user[1:]) & (sorted_times[1:] < sorted_times[:-1])):
            raise AssertionError(f"Logical user-time sort failed in {part_name}")
        user_starts = np.flatnonzero(new_user)

        new_block = new_user.copy()
        new_block[1:] |= sorted_times[1:] != sorted_times[:-1]
        new_session = new_user.copy()
        new_session[1:] |= (
            sorted_times[1:] - sorted_times[:-1]
        ) > config.session_gap_ms
        session_starts = np.flatnonzero(new_session)
        session_ends = np.r_[session_starts[1:], row_count]
        session_start_times = sorted_times[session_starts]
        session_end_times = sorted_times[session_ends - 1]
        session_codes = _session_partition_codes(session_end_times)
        if np.any(session_codes >= role_count):
            raise ValueError(
                f"{part_name} contains sessions after the defined May 8 window"
            )
        sorted_row_codes = np.repeat(
            session_codes,
            session_ends - session_starts,
        ).astype(np.uint8, copy=False)
        row_codes = np.empty(row_count, dtype=np.uint8)
        row_codes[order] = sorted_row_codes
        session_block_counts = np.add.reduceat(
            new_block.astype(np.int64),
            session_starts,
        )

        part_rows = np.bincount(row_codes, minlength=role_count)
        part_sessions = np.bincount(session_codes, minlength=role_count)
        part_blocks = np.bincount(
            session_codes,
            weights=session_block_counts,
            minlength=role_count,
        ).astype(np.int64)
        rows_by_role += part_rows
        sessions_by_role += part_sessions
        blocks_by_role += part_blocks
        users_total += len(part_users)
        for boundary_index, boundary in enumerate(PARTITION_BOUNDARIES_MS):
            sessions_crossing_boundaries[boundary_index] += int(
                ((session_start_times < boundary) & (session_end_times >= boundary)).sum()
            )

        output_path = building / "parts" / f"{Path(part_name).stem}.npy"
        with output_path.open("wb") as handle:
            np.save(handle, row_codes, allow_pickle=False)
        part_summaries.append(
            {
                "part_name": part_name,
                "rows": row_count,
                "users": len(part_users),
                "sessions": len(session_starts),
                "rows_by_role": {
                    PARTITION_ROLE_NAMES[i]: int(part_rows[i])
                    for i in range(role_count)
                },
            }
        )
        print(
            f"[session partition {part_number}/"
            f"{len(dataset_manifest['part_names'])}] {part_name}: "
            f"{row_count:,} rows, {len(session_starts):,} sessions"
        )

    if int(rows_by_role.sum()) != int(dataset_manifest["rows"]):
        raise AssertionError("Partition row counts do not cover the model cache")
    manifest = {
        "status": "complete",
        "fingerprint": fingerprint,
        "code_version": CODE_VERSION,
        "dataset_fingerprint": dataset_manifest["fingerprint"],
        "timezone": "UTC+8",
        "session_gap_ms": config.session_gap_ms,
        "session_gap_rule": "new session iff consecutive block gap > 10 minutes",
        "assignment_rule": "assign complete session by final-block timestamp",
        "boundaries_ms": PARTITION_BOUNDARIES_MS.tolist(),
        "boundaries_local": [
            MLP_TRAIN_END_LOCAL,
            MLP_VALIDATION_END_LOCAL,
            HEAD_WEIGHT_END_LOCAL,
            HEAD_WEIGHT_VALIDATION_END_LOCAL,
            SELECTIVITY_VALIDATION_END_LOCAL,
            CAUSAL_END_LOCAL,
            RANDOM_VALIDATION_END_LOCAL,
        ],
        "role_codes": {
            str(i): name for i, name in enumerate(PARTITION_ROLE_NAMES)
        },
        "rows_by_role": {
            PARTITION_ROLE_NAMES[i]: int(rows_by_role[i])
            for i in range(role_count)
        },
        "sessions_by_role": {
            PARTITION_ROLE_NAMES[i]: int(sessions_by_role[i])
            for i in range(role_count)
        },
        "blocks_by_role": {
            PARTITION_ROLE_NAMES[i]: int(blocks_by_role[i])
            for i in range(role_count)
        },
        "sessions_crossing_each_boundary": {
            boundary: int(sessions_crossing_boundaries[i])
            for i, boundary in enumerate(
                [
                    MLP_TRAIN_END_LOCAL,
                    MLP_VALIDATION_END_LOCAL,
                    HEAD_WEIGHT_END_LOCAL,
                    HEAD_WEIGHT_VALIDATION_END_LOCAL,
                    SELECTIVITY_VALIDATION_END_LOCAL,
                    CAUSAL_END_LOCAL,
                    RANDOM_VALIDATION_END_LOCAL,
                ]
            )
        },
        "users": users_total,
        "parts": part_summaries,
        "seconds": time() - started,
    }
    _atomic_json(building / "partition_manifest.json", manifest)
    os.replace(building, config.partition_dir)
    print(f"Published complete-session partition to {config.partition_dir}")
    return manifest


def compute_training_statistics(
    config: TrainingConfig,
    contract: dict[str, Any],
    dataset_manifest: dict[str, Any],
    partition_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Fit normalization on role 0; describe labels for roles 0 and 1 only."""
    statistics_path = config.partition_dir / "training_statistics.json"
    expected_identity = {
        "dataset_fingerprint": dataset_manifest["fingerprint"],
        "partition_fingerprint": partition_manifest["fingerprint"],
        "training_role_code": 0,
        "validation_role_code": 1,
        "normalized_continuous_features": contract[
            "normalized_continuous_features"
        ],
        "targets": TARGET_COLUMNS,
    }
    if statistics_path.is_file():
        statistics = _read_json(statistics_path)
        if all(
            statistics.get(key) == value
            for key, value in expected_identity.items()
        ):
            print(f"Reused training statistics from {statistics_path}")
            return statistics
        raise ValueError(
            "Existing training statistics do not match the current contract"
        )

    started = time()
    normalized = contract["normalized_continuous_features"]
    dimension = len(normalized)
    sums = np.zeros(dimension, dtype=np.float64)
    sums_sq = np.zeros(dimension, dtype=np.float64)
    train_rows = 0
    validation_rows = 0
    valid_counts = {
        "train": np.zeros(len(TARGET_COLUMNS), dtype=np.int64),
        "validation": np.zeros(len(TARGET_COLUMNS), dtype=np.int64),
    }
    positive_counts = {
        "train": np.zeros(len(TARGET_COLUMNS), dtype=np.int64),
        "validation": np.zeros(len(TARGET_COLUMNS), dtype=np.int64),
    }
    columns = [*normalized, *TARGET_COLUMNS, *MASK_COLUMNS]

    for part_number, path in enumerate(_part_paths(config, dataset_manifest), start=1):
        partition_codes = np.load(
            _partition_sidecar_path(config, path.name),
            mmap_mode="r",
        )
        parquet_file = pq.ParquetFile(path)
        if len(partition_codes) != parquet_file.metadata.num_rows:
            raise ValueError(f"Partition sidecar length mismatch: {path.name}")
        offset = 0
        for batch in parquet_file.iter_batches(
            columns=columns,
            batch_size=config.read_batch_rows,
            use_threads=True,
        ):
            table = pa.Table.from_batches([batch])
            batch_codes = np.asarray(
                partition_codes[offset : offset + len(table)], dtype=np.uint8
            )
            offset += len(table)
            train = batch_codes == 0
            validation = batch_codes == 1
            train_rows += int(train.sum())
            validation_rows += int(validation.sum())

            if train.any():
                values = np.column_stack(
                    [
                        _to_numpy(table[feature], np.float64)[train]
                        for feature in normalized
                    ]
                )
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite continuous value in training data")
                sums += values.sum(axis=0)
                sums_sq += np.square(values).sum(axis=0)

            for split_name, selection in [
                ("train", train),
                ("validation", validation),
            ]:
                if not selection.any():
                    continue
                for index, (target, mask) in enumerate(
                    zip(TARGET_COLUMNS, MASK_COLUMNS)
                ):
                    mask_values = _to_numpy(
                        table[mask], np.int8, fill_null=0
                    )[selection]
                    target_values = _to_numpy(
                        table[target], np.float32, fill_null=0
                    )[selection]
                    valid = mask_values == 1
                    valid_counts[split_name][index] += int(valid.sum())
                    positive_counts[split_name][index] += int(
                        target_values[valid].sum()
                    )
        if offset != len(partition_codes):
            raise AssertionError(f"Did not consume all role codes: {path.name}")
        print(
            f"[training statistics {part_number}/"
            f"{len(dataset_manifest['part_names'])}] "
            f"train={train_rows:,}, validation={validation_rows:,}"
        )

    if train_rows == 0 or validation_rows == 0:
        raise ValueError("Complete-session MLP partition produced an empty split")
    means = sums / train_rows
    variances = np.maximum(sums_sq / train_rows - np.square(means), 0.0)
    standard_deviations = np.sqrt(variances)
    standard_deviations[
        (~np.isfinite(standard_deviations)) | (standard_deviations < 1e-6)
    ] = 1.0

    target_statistics: dict[str, dict[str, dict[str, Any]]] = {}
    for split_name in ["train", "validation"]:
        target_statistics[split_name] = {}
        for index, target in enumerate(TARGET_COLUMNS):
            valid = int(valid_counts[split_name][index])
            positive = int(positive_counts[split_name][index])
            target_statistics[split_name][target] = {
                "valid": valid,
                "positive": positive,
                "prevalence": positive / valid if valid else None,
            }

    continuous_center = {
        feature: float(means[index])
        for index, feature in enumerate(normalized)
    }
    continuous_scale = {
        feature: float(standard_deviations[index])
        for index, feature in enumerate(normalized)
    }
    for feature in contract["passthrough_continuous_features"]:
        continuous_center[feature] = 0.0
        continuous_scale[feature] = 1.0

    statistics = {
        **expected_identity,
        "partition_contract": {
            "timezone": partition_manifest["timezone"],
            "session_gap_ms": partition_manifest["session_gap_ms"],
            "session_gap_rule": partition_manifest["session_gap_rule"],
            "assignment_rule": partition_manifest["assignment_rule"],
            "role_codes": partition_manifest["role_codes"],
            "boundaries_local": partition_manifest["boundaries_local"],
        },
        "partition_rows_by_role": partition_manifest["rows_by_role"],
        "partition_sessions_by_role": partition_manifest["sessions_by_role"],
        "train_rows": train_rows,
        "validation_rows": validation_rows,
        "train_fraction": train_rows / (train_rows + validation_rows),
        "mlp_rows_fraction_of_preperiod_cache": (
            (train_rows + validation_rows) / dataset_manifest["rows"]
        ),
        "continuous_center": continuous_center,
        "continuous_scale": continuous_scale,
        "target_statistics": target_statistics,
        "head_loss_weights": {target: 1.0 for target in TARGET_COLUMNS},
        "positive_class_weights": {
            target: 1.0 for target in TARGET_COLUMNS
        },
        "seconds": time() - started,
    }
    _atomic_json(statistics_path, statistics)
    print(
        f"Saved train-only statistics: {train_rows:,} training and "
        f"{validation_rows:,} validation rows"
    )
    return statistics


def _resolve_device(requested: str) -> torch.device:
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


def _batch_from_table(
    table: pa.Table,
    positions: np.ndarray,
    contract: dict[str, Any],
    statistics: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Build model tensors (standardized continuous, binary, one-hot and embedding inputs; targets and target masks)
    for the selected rows of a table.
    """
    continuous_features = contract["continuous_features"]
    continuous = np.column_stack(
        [
            _to_numpy(table[feature], np.float32)[positions]
            for feature in continuous_features
        ]
    ).astype(np.float32, copy=False)
    center = np.asarray(
        [
            statistics["continuous_center"][feature]
            for feature in continuous_features
        ],
        dtype=np.float32,
    )
    scale = np.asarray(
        [
            statistics["continuous_scale"][feature]
            for feature in continuous_features
        ],
        dtype=np.float32,
    )
    continuous = (continuous - center) / scale
    if not np.isfinite(continuous).all():
        raise ValueError("Nonfinite normalized continuous input")

    binary = np.column_stack(
        [
            _to_numpy(table[feature], np.float32)[positions]
            for feature in contract["binary_features"]
        ]
    ).astype(np.float32, copy=False)
    if not np.isin(binary, [0.0, 1.0]).all():
        raise ValueError("A binary input left {0, 1}")

    one_hot = np.column_stack(
        [
            _to_numpy(table[feature], np.int64)[positions]
            for feature in contract["one_hot_features"]
        ]
    )
    embedding = np.column_stack(
        [
            _to_numpy(table[feature], np.int64)[positions]
            for feature in contract["embedding_features"]
        ]
    )
    for feature_index, feature in enumerate(contract["one_hot_features"]):
        cardinality = contract["categorical_cardinalities"][feature]
        values = one_hot[:, feature_index]
        if ((values < 0) | (values >= cardinality)).any():
            raise ValueError(f"Out-of-range category for {feature}")
    for feature_index, feature in enumerate(contract["embedding_features"]):
        cardinality = contract["categorical_cardinalities"][feature]
        values = embedding[:, feature_index]
        if ((values < 0) | (values >= cardinality)).any():
            raise ValueError(f"Out-of-range category for {feature}")

    targets = np.column_stack(
        [
            _to_numpy(table[target], np.float32, fill_null=0)[positions]
            for target in TARGET_COLUMNS
        ]
    ).astype(np.float32, copy=False)
    masks = np.column_stack(
        [
            _to_numpy(table[mask], np.float32, fill_null=0)[positions]
            for mask in MASK_COLUMNS
        ]
    ).astype(np.float32, copy=False)
    if not np.isin(targets[masks == 1], [0.0, 1.0]).all():
        raise ValueError("A valid target is not binary")
    if not np.isin(masks, [0.0, 1.0]).all():
        raise ValueError("A target mask is not binary")

    return {
        "continuous": torch.from_numpy(continuous),
        "binary": torch.from_numpy(binary),
        "one_hot": torch.from_numpy(one_hot),
        "embedding": torch.from_numpy(embedding),
        "targets": torch.from_numpy(targets),
        "masks": torch.from_numpy(masks),
    }


def iter_model_batches(
    config: TrainingConfig,
    contract: dict[str, Any],
    dataset_manifest: dict[str, Any],
    statistics: dict[str, Any],
    *,
    split: str,
    epoch: int = 0,
    shuffle: bool = False,
) -> Iterator[dict[str, torch.Tensor]]:
    """Yield model batches for the train or validation role, using the session-partition sidecar of each part.

    With `shuffle`, parts and rows are shuffled with a seed that depends on the epoch; row caps apply in samples.
    """
    if split not in {"train", "validation"}:
        raise ValueError("split must be train or validation")
    batch_size = (
        config.batch_size
        if split == "train"
        else config.validation_batch_size
    )
    maximum_rows = (
        config.max_train_rows_per_epoch
        if split == "train"
        else config.max_validation_rows
    )
    columns = list(
        dict.fromkeys(
            [
                *contract["continuous_features"],
                *contract["binary_features"],
                *contract["one_hot_features"],
                *contract["embedding_features"],
                *TARGET_COLUMNS,
                *MASK_COLUMNS,
            ]
        )
    )
    rng = np.random.default_rng(config.random_seed + 104_729 * epoch)
    part_paths = _part_paths(config, dataset_manifest)
    if shuffle:
        rng.shuffle(part_paths)
    emitted = 0
    desired_role_code = 0 if split == "train" else 1

    for path in part_paths:
        parquet_file = pq.ParquetFile(path)
        partition_codes = np.load(
            _partition_sidecar_path(config, path.name),
            mmap_mode="r",
        )
        if len(partition_codes) != parquet_file.metadata.num_rows:
            raise ValueError(f"Partition sidecar length mismatch: {path.name}")
        row_group_offsets = np.zeros(
            parquet_file.metadata.num_row_groups + 1,
            dtype=np.int64,
        )
        row_group_offsets[1:] = np.cumsum(
            [
                parquet_file.metadata.row_group(i).num_rows
                for i in range(parquet_file.metadata.num_row_groups)
            ]
        )
        row_groups = np.arange(parquet_file.metadata.num_row_groups)
        if shuffle:
            rng.shuffle(row_groups)
        for row_group in row_groups:
            row_group_start = int(row_group_offsets[int(row_group)])
            row_group_rows = int(
                parquet_file.metadata.row_group(int(row_group)).num_rows
            )
            row_group_consumed = 0
            for batch in parquet_file.iter_batches(
                row_groups=[int(row_group)],
                columns=columns,
                batch_size=config.read_batch_rows,
                use_threads=True,
            ):
                table = pa.Table.from_batches([batch])
                batch_codes = np.asarray(
                    partition_codes[
                        row_group_start + row_group_consumed :
                        row_group_start + row_group_consumed + len(table)
                    ],
                    dtype=np.uint8,
                )
                row_group_consumed += len(table)
                selection = batch_codes == desired_role_code
                positions = np.flatnonzero(selection)
                if shuffle and len(positions) > 1:
                    rng.shuffle(positions)
                for start in range(0, len(positions), batch_size):
                    chosen = positions[start : start + batch_size]
                    if maximum_rows:
                        remaining = maximum_rows - emitted
                        if remaining <= 0:
                            return
                        chosen = chosen[:remaining]
                    if len(chosen) == 0:
                        continue
                    yield _batch_from_table(
                        table, chosen, contract, statistics
                    )
                    emitted += len(chosen)
                    if maximum_rows and emitted >= maximum_rows:
                        return
            if row_group_consumed != row_group_rows:
                raise AssertionError(
                    f"Did not consume row group {row_group} in {path.name}"
                )


class FeatureEncoder(nn.Module):
    """Turn the four input groups into one vector: continuous and binary values, one-hot categories and learned embeddings.
    """

    def __init__(self, contract: dict[str, Any]):
        """Create one embedding table per high-cardinality categorical feature and record the encoder's output dimension.
        """
        super().__init__()
        self.one_hot_features = list(contract["one_hot_features"])
        self.embedding_features = list(contract["embedding_features"])
        self.one_hot_cardinalities = [
            int(contract["categorical_cardinalities"][feature])
            for feature in self.one_hot_features
        ]
        self.embedding_cardinalities = [
            int(contract["categorical_cardinalities"][feature])
            for feature in self.embedding_features
        ]
        self.embedding_dimensions = [
            int(contract["embedding_dimensions"][feature])
            for feature in self.embedding_features
        ]
        self.embeddings = nn.ModuleList(
            [
                nn.Embedding(cardinality, dimension)
                for cardinality, dimension in zip(
                    self.embedding_cardinalities,
                    self.embedding_dimensions,
                )
            ]
        )
        with torch.no_grad():
            for layer in self.embeddings:
                layer.weight[0].zero_()
        self.output_dimension = int(contract["encoder_output_dimension"])

    def forward(
        self,
        continuous: torch.Tensor,
        binary: torch.Tensor,
        one_hot: torch.Tensor,
        embedding: torch.Tensor,
    ) -> torch.Tensor:
        """Concatenate the continuous, binary, one-hot and embedded inputs into one float tensor (rows x output dimension).
        """
        pieces = [continuous.float(), binary.float()]
        pieces.extend(
            F.one_hot(
                one_hot[:, index].long(),
                num_classes=cardinality,
            ).float()
            for index, cardinality in enumerate(
                self.one_hot_cardinalities
            )
        )
        pieces.extend(
            layer(embedding[:, index].long())
            for index, layer in enumerate(self.embeddings)
        )
        return torch.cat(pieces, dim=1)


class MultiHeadMLP(nn.Module):
    """Three shared hidden layers followed by ten separate binary heads."""

    def __init__(
        self,
        contract: dict[str, Any],
        hidden_sizes: tuple[int, int, int],
        dropout: float,
        head_biases: dict[str, float] | None = None,
    ):
        """Build the feature encoder, a three-layer shared trunk (SiLU, dropout) and one logit head per target.

        Head biases can be initialized to the training prevalence of each target.
        """
        super().__init__()
        if len(hidden_sizes) != 3:
            raise ValueError("MultiHeadMLP requires exactly three hidden layers")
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
            raise TypeError("The shared trunk must begin with a linear layer")
        unknown_column = len(contract["continuous_features"]) + len(
            contract["binary_features"]
        )
        with torch.no_grad():
            for cardinality in self.encoder.one_hot_cardinalities:
                first_linear.weight[:, unknown_column].zero_()
                unknown_column += cardinality
        self.heads = nn.ModuleDict(
            {
                target: nn.Linear(hidden_sizes[-1], 1)
                for target in TARGET_COLUMNS
            }
        )
        if head_biases is not None:
            with torch.no_grad():
                for target, value in head_biases.items():
                    self.heads[target].bias.fill_(float(value))

    def forward(
        self,
        continuous: torch.Tensor,
        binary: torch.Tensor,
        one_hot: torch.Tensor,
        embedding: torch.Tensor,
    ) -> torch.Tensor:
        """Return one logit per target for each row (rows x targets)."""
        encoded = self.encoder(continuous, binary, one_hot, embedding)
        hidden = self.trunk(encoded)
        return torch.cat(
            [self.heads[target](hidden) for target in TARGET_COLUMNS],
            dim=1,
        )


def masked_equal_head_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    masks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mean BCE per valid head, then an equal mean across available heads."""
    elementwise = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        reduction="none",
    )
    loss_sums = (elementwise * masks).sum(dim=0)
    valid_counts = masks.sum(dim=0)
    available = valid_counts > 0
    per_head = loss_sums / valid_counts.clamp_min(1.0)
    loss = per_head[available].mean()
    return loss, loss_sums.detach(), valid_counts.detach()


def _move_batch(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Move every tensor of a batch to `device`."""
    return {
        name: tensor.to(device, non_blocking=(device.type == "cuda"))
        for name, tensor in batch.items()
    }


def _loss_summary(
    loss_sums: np.ndarray,
    valid_counts: np.ndarray,
) -> dict[str, Any]:
    """Return the mean masked binary cross-entropy overall and per head from summed losses and valid counts."""
    per_head = np.divide(
        loss_sums,
        valid_counts,
        out=np.full_like(loss_sums, np.nan, dtype=np.float64),
        where=valid_counts > 0,
    )
    return {
        "mean_masked_bce": float(np.nanmean(per_head)),
        "bce_by_head": {
            target: (
                float(per_head[index])
                if np.isfinite(per_head[index])
                else None
            )
            for index, target in enumerate(TARGET_COLUMNS)
        },
        "valid_by_head": {
            target: int(valid_counts[index])
            for index, target in enumerate(TARGET_COLUMNS)
        },
    }


@torch.no_grad()
def evaluate_loss(
    model: MultiHeadMLP,
    config: TrainingConfig,
    contract: dict[str, Any],
    dataset_manifest: dict[str, Any],
    statistics: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Return the validation rows and masked binary cross-entropy (overall and per head) of the model."""
    model.eval()
    sums = np.zeros(len(TARGET_COLUMNS), dtype=np.float64)
    counts = np.zeros(len(TARGET_COLUMNS), dtype=np.float64)
    rows = 0
    for batch in iter_model_batches(
        config,
        contract,
        dataset_manifest,
        statistics,
        split="validation",
    ):
        moved = _move_batch(batch, device)
        logits = model(
            moved["continuous"],
            moved["binary"],
            moved["one_hot"],
            moved["embedding"],
        )
        _, batch_sums, batch_counts = masked_equal_head_bce(
            logits,
            moved["targets"],
            moved["masks"],
        )
        sums += batch_sums.cpu().numpy()
        counts += batch_counts.cpu().numpy()
        rows += int(logits.shape[0])
    return {"rows": rows, **_loss_summary(sums, counts)}


class StreamingBinaryMetrics:
    """Streaming metrics for each binary head: BCE, Brier score, prevalence, AUC (from score bins) and calibration bins.
    """

    def __init__(self, n_heads: int, metric_bins: int, calibration_bins: int):
        """Start empty counts and sums for `n_heads` heads with the given numbers of score and calibration bins."""
        self.n_heads = n_heads
        self.metric_bins = metric_bins
        self.calibration_bins = calibration_bins
        self.valid = np.zeros(n_heads, dtype=np.int64)
        self.positive = np.zeros(n_heads, dtype=np.int64)
        self.bce_sum = np.zeros(n_heads, dtype=np.float64)
        self.brier_sum = np.zeros(n_heads, dtype=np.float64)
        self.probability_sum = np.zeros(n_heads, dtype=np.float64)
        self.positive_hist = np.zeros(
            (n_heads, metric_bins), dtype=np.int64
        )
        self.negative_hist = np.zeros(
            (n_heads, metric_bins), dtype=np.int64
        )
        self.calibration_count = np.zeros(
            (n_heads, calibration_bins), dtype=np.int64
        )
        self.calibration_probability = np.zeros(
            (n_heads, calibration_bins), dtype=np.float64
        )
        self.calibration_positive = np.zeros(
            (n_heads, calibration_bins), dtype=np.float64
        )

    def update(
        self,
        logits: np.ndarray,
        targets: np.ndarray,
        masks: np.ndarray,
    ) -> None:
        """Add a batch of logits, targets and masks; only rows with mask 1 count for a head."""
        logits = np.asarray(logits, dtype=np.float64)
        targets = np.asarray(targets, dtype=np.float64)
        masks = np.asarray(masks, dtype=np.float64)
        probabilities = 1.0 / (
            1.0 + np.exp(-np.clip(logits, -50.0, 50.0))
        )
        for head in range(self.n_heads):
            valid = masks[:, head] == 1
            if not valid.any():
                continue
            y = targets[valid, head]
            z = logits[valid, head]
            p = probabilities[valid, head]
            n = len(y)
            self.valid[head] += n
            self.positive[head] += int(y.sum())
            self.bce_sum[head] += float(
                (np.logaddexp(0.0, z) - y * z).sum()
            )
            self.brier_sum[head] += float(np.square(p - y).sum())
            self.probability_sum[head] += float(p.sum())

            bins = np.minimum(
                (p * self.metric_bins).astype(np.int64),
                self.metric_bins - 1,
            )
            self.positive_hist[head] += np.bincount(
                bins[y == 1], minlength=self.metric_bins
            )
            self.negative_hist[head] += np.bincount(
                bins[y == 0], minlength=self.metric_bins
            )

            calibration = np.minimum(
                (p * self.calibration_bins).astype(np.int64),
                self.calibration_bins - 1,
            )
            self.calibration_count[head] += np.bincount(
                calibration, minlength=self.calibration_bins
            )
            self.calibration_probability[head] += np.bincount(
                calibration,
                weights=p,
                minlength=self.calibration_bins,
            )
            self.calibration_positive[head] += np.bincount(
                calibration,
                weights=y,
                minlength=self.calibration_bins,
            )

    def finalize(self) -> dict[str, Any]:
        """Return per-head metrics (valid rows, prevalence, BCE, Brier, AUC, calibration table) and their averages."""
        by_head: dict[str, dict[str, Any]] = {}
        head_bces: list[float] = []
        for head, target in enumerate(TARGET_COLUMNS):
            valid = int(self.valid[head])
            positives = int(self.positive[head])
            negatives = valid - positives
            if valid == 0:
                by_head[target] = {"valid": 0}
                continue
            bce = self.bce_sum[head] / valid
            head_bces.append(bce)
            result: dict[str, Any] = {
                "valid": valid,
                "positive": positives,
                "prevalence": positives / valid,
                "mean_prediction": self.probability_sum[head] / valid,
                "bce": bce,
                "brier": self.brier_sum[head] / valid,
            }

            if positives > 0 and negatives > 0:
                tp = np.cumsum(self.positive_hist[head, ::-1])
                fp = np.cumsum(self.negative_hist[head, ::-1])
                tpr = np.concatenate([[0.0], tp / positives])
                fpr = np.concatenate([[0.0], fp / negatives])
                result["roc_auc_approx"] = float(np.trapezoid(tpr, fpr))
                precision = tp / np.maximum(tp + fp, 1)
                recall = tp / positives
                recall_previous = np.concatenate([[0.0], recall[:-1]])
                result["average_precision_approx"] = float(
                    np.sum((recall - recall_previous) * precision)
                )
            else:
                result["roc_auc_approx"] = None
                result["average_precision_approx"] = None

            counts = self.calibration_count[head]
            occupied = counts > 0
            observed = np.divide(
                self.calibration_positive[head],
                counts,
                out=np.zeros_like(self.calibration_positive[head]),
                where=occupied,
            )
            predicted = np.divide(
                self.calibration_probability[head],
                counts,
                out=np.zeros_like(self.calibration_probability[head]),
                where=occupied,
            )
            result["expected_calibration_error"] = float(
                np.sum(
                    counts[occupied]
                    / valid
                    * np.abs(observed[occupied] - predicted[occupied])
                )
            )
            by_head[target] = result
        return {
            "mean_masked_bce": float(np.mean(head_bces)),
            "metric_method": (
                f"ROC-AUC and average precision use "
                f"{self.metric_bins} probability bins"
            ),
            "calibration_bins": self.calibration_bins,
            "by_head": by_head,
        }


@torch.no_grad()
def evaluate_detailed(
    model: MultiHeadMLP,
    config: TrainingConfig,
    contract: dict[str, Any],
    dataset_manifest: dict[str, Any],
    statistics: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Return detailed validation metrics of the model for every head (see StreamingBinaryMetrics)."""
    model.eval()
    accumulator = StreamingBinaryMetrics(
        len(TARGET_COLUMNS),
        config.metric_bins,
        config.calibration_bins,
    )
    rows = 0
    for batch in iter_model_batches(
        config,
        contract,
        dataset_manifest,
        statistics,
        split="validation",
    ):
        moved = _move_batch(batch, device)
        logits = model(
            moved["continuous"],
            moved["binary"],
            moved["one_hot"],
            moved["embedding"],
        )
        accumulator.update(
            logits.detach().cpu().numpy(),
            moved["targets"].detach().cpu().numpy(),
            moved["masks"].detach().cpu().numpy(),
        )
        rows += int(logits.shape[0])
    return {"rows": rows, **accumulator.finalize()}


def _head_biases(statistics: dict[str, Any]) -> dict[str, float]:
    """Return each head's initial bias: the logit of its training prevalence (clipped to [1e-6, 1 - 1e-6])."""
    result: dict[str, float] = {}
    for target in TARGET_COLUMNS:
        prevalence = statistics["target_statistics"]["train"][target][
            "prevalence"
        ]
        if prevalence is None:
            raise ValueError(f"No valid training labels for {target}")
        probability = float(np.clip(prevalence, 1e-6, 1 - 1e-6))
        result[target] = math.log(probability / (1.0 - probability))
    return result


def _model_spec(
    config: TrainingConfig,
    contract: dict[str, Any],
    statistics: dict[str, Any],
) -> dict[str, Any]:
    """Describe the model (architecture, targets, feature contract, partition, standardization) for model_spec.json."""
    return {
        "model_class": "MultiHeadMLP",
        "architecture": {
            "shared_hidden_layers": list(config.hidden_sizes),
            "activation": "SiLU",
            "dropout_after_each_hidden_layer": config.dropout,
            "separate_binary_output_heads": TARGET_COLUMNS,
        },
        "feature_contract": contract,
        "normalization": {
            "fit_scope": (
                "role 0 complete sessions ending before 2022-04-12 00:00:00 UTC+8"
            ),
            "center": statistics["continuous_center"],
            "scale": statistics["continuous_scale"],
        },
        "loss": {
            "within_head": "unweighted masked BCEWithLogits",
            "across_heads": "equal mean of per-head valid-label mean BCE",
            "positive_class_weights": {
                target: 1.0 for target in TARGET_COLUMNS
            },
            "head_weights": {target: 1.0 for target in TARGET_COLUMNS},
        },
        "head_bias_initialization": {
            "rule": "logit of training prevalence",
            "values": _head_biases(statistics),
        },
        "partition": {
            "timezone": "UTC+8",
            "session_definition": (
                "new session iff the gap between consecutive timestamp blocks "
                "for one user is strictly greater than 10 minutes"
            ),
            "assignment_rule": "assign every complete session by its final block",
            "roles": {
                "0": "MLP fit: April 8-11",
                "1": "MLP validation and early stopping: April 12",
                "2": "head-weight fit: April 13",
                "3": "head-weight validation: April 14",
                "4": "selectivity-model validation: April 15",
                "5": "causal regression: April 16-21",
                "6": "external EU validation: April 22-May 8 random recommendations",
            },
            "boundaries_ms": [
                config.mlp_train_end_ms,
                config.mlp_validation_end_ms,
                config.head_weight_end_ms,
                config.head_weight_validation_end_ms,
                config.selectivity_validation_end_ms,
                config.causal_end_ms,
                config.random_validation_end_ms,
            ],
            "mlp_accessible_role_codes": [0, 1],
            "optimizer_accessible_role_codes": [0],
        },
        "early_stopping": {
            "monitor": "validation mean masked BCE across ten equal-weight heads",
            "patience_epochs": config.early_stopping_patience,
            "minimum_improvement": config.early_stopping_min_delta,
            "maximum_epochs": config.max_epochs,
        },
    }


def _training_fingerprint(
    config: TrainingConfig,
    contract: dict[str, Any],
    dataset_manifest: dict[str, Any],
    statistics: dict[str, Any],
) -> str:
    """Hash the configuration, dataset, contract and statistics that define a training run."""
    payload = {
        "code_version": CODE_VERSION,
        "config": json_ready_config(config),
        "dataset_fingerprint": dataset_manifest["fingerprint"],
        "contract": contract,
        "statistics_identity": {
            "partition_fingerprint": statistics["partition_fingerprint"],
            "training_role_code": statistics["training_role_code"],
            "validation_role_code": statistics["validation_role_code"],
            "train_rows": statistics["train_rows"],
            "validation_rows": statistics["validation_rows"],
        },
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    """Save with torch.save through a temporary file, so a crash never leaves a partial checkpoint."""
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _write_history(
    path: Path,
    history: list[dict[str, Any]],
) -> None:
    """Write the per-epoch history rows to CSV through a temporary file (nothing if empty)."""
    if not history:
        return
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    columns = list(history[0])
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(history)
    os.replace(temporary, path)


def _flatten_epoch_row(
    epoch: int,
    seconds: float,
    train: dict[str, Any],
    validation: dict[str, Any],
    *,
    improved: bool,
    epochs_without_improvement: int,
) -> dict[str, Any]:
    """Return one flat history row for an epoch: time, row counts, train and validation losses (overall and per head),
    whether validation improved and the epochs since the last improvement.
    """
    row: dict[str, Any] = {
        "epoch": epoch,
        "seconds": seconds,
        "train_rows": train["rows"],
        "validation_rows": validation["rows"],
        "train_mean_masked_bce": train["mean_masked_bce"],
        "validation_mean_masked_bce": validation["mean_masked_bce"],
        "improved": int(improved),
        "epochs_without_improvement": epochs_without_improvement,
    }
    for target in TARGET_COLUMNS:
        row[f"train_bce_{target}"] = train["bce_by_head"][target]
        row[f"validation_bce_{target}"] = validation["bce_by_head"][target]
    return row


def train_one_epoch(
    model: MultiHeadMLP,
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig,
    contract: dict[str, Any],
    dataset_manifest: dict[str, Any],
    statistics: dict[str, Any],
    device: torch.device,
    epoch: int,
) -> dict[str, Any]:
    """Train the model for one epoch with AdamW (mixed precision on CUDA) and return the training loss summary."""
    model.train()
    sums = np.zeros(len(TARGET_COLUMNS), dtype=np.float64)
    counts = np.zeros(len(TARGET_COLUMNS), dtype=np.float64)
    rows = 0
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for batch in iter_model_batches(
        config,
        contract,
        dataset_manifest,
        statistics,
        split="train",
        epoch=epoch,
        shuffle=True,
    ):
        moved = _move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        autocast_context = (
            torch.amp.autocast("cuda", dtype=torch.float16)
            if use_amp
            else nullcontext()
        )
        with autocast_context:
            logits = model(
                moved["continuous"],
                moved["binary"],
                moved["one_hot"],
                moved["embedding"],
            )
            loss, batch_sums, batch_counts = masked_equal_head_bce(
                logits,
                moved["targets"],
                moved["masks"],
            )
        scaler.scale(loss).backward()
        if config.gradient_clip_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                config.gradient_clip_norm,
            )
        scaler.step(optimizer)
        scaler.update()

        sums += batch_sums.cpu().numpy()
        counts += batch_counts.cpu().numpy()
        rows += int(logits.shape[0])
    return {"rows": rows, **_loss_summary(sums, counts)}


def train_multitask_mlp(
    config: TrainingConfig,
    contract: dict[str, Any],
    dataset_manifest: dict[str, Any],
    statistics: dict[str, Any],
) -> dict[str, Any]:
    """Train with early stopping and publish a best validation checkpoint."""
    config.validate()
    fingerprint = _training_fingerprint(
        config, contract, dataset_manifest, statistics
    )
    summary_path = config.output_dir / "run_summary.json"
    if summary_path.is_file():
        summary = _read_json(summary_path)
        if (
            summary.get("status") == "complete"
            and summary.get("fingerprint") == fingerprint
            and (config.output_dir / "best_model.pt").is_file()
        ):
            print(f"Reused completed MLP run from {config.output_dir}")
            return summary
        raise ValueError(
            "The MLP output directory contains a different or incomplete run. "
            "Set RUN_NAME to a new value in the configuration cell."
        )
    if config.output_dir.exists():
        raise FileExistsError(
            "The MLP output directory exists without a reusable summary. "
            "Set RUN_NAME to a new value in the configuration cell."
        )

    started = time()
    random.seed(config.random_seed)
    np.random.seed(config.random_seed)
    torch.manual_seed(config.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.random_seed)
    torch.set_float32_matmul_precision("high")
    device = _resolve_device(config.device)

    building = config.output_dir.with_name(
        config.output_dir.name + f".building.{fingerprint}"
    )
    if building.exists():
        raise FileExistsError(
            f"Incomplete MLP training directory exists: {building}"
        )
    building.mkdir(parents=True)
    checkpoint_path = building / "best_model.pt"
    history_path = building / "training_history.csv"

    model_spec = _model_spec(config, contract, statistics)
    model = MultiHeadMLP(
        contract,
        config.hidden_sizes,
        config.dropout,
        _head_biases(statistics),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    parameter_count = int(sum(p.numel() for p in model.parameters()))
    embedding_parameter_count = int(
        sum(p.numel() for p in model.encoder.embeddings.parameters())
    )
    print(
        json.dumps(
            {
                "device": str(device),
                "parameters": parameter_count,
                "embedding_parameters": embedding_parameter_count,
                "encoder_output_dimension": model.encoder.output_dimension,
                "hidden_sizes": config.hidden_sizes,
                "train_rows": statistics["train_rows"],
                "validation_rows": statistics["validation_rows"],
                "maximum_epochs": config.max_epochs,
                "early_stopping_patience": (
                    config.early_stopping_patience
                ),
            },
            indent=2,
        )
    )

    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    early_stopped = False
    history: list[dict[str, Any]] = []

    for epoch in range(1, config.max_epochs + 1):
        epoch_started = time()
        train_metrics = train_one_epoch(
            model,
            optimizer,
            config,
            contract,
            dataset_manifest,
            statistics,
            device,
            epoch,
        )
        validation_metrics = evaluate_loss(
            model,
            config,
            contract,
            dataset_manifest,
            statistics,
            device,
        )
        current = float(validation_metrics["mean_masked_bce"])
        improved = (
            current
            < best_validation_loss - config.early_stopping_min_delta
        )
        if improved:
            best_validation_loss = current
            best_epoch = epoch
            epochs_without_improvement = 0
            _atomic_torch_save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_spec": model_spec,
                    "dataset_fingerprint": dataset_manifest["fingerprint"],
                    "training_fingerprint": fingerprint,
                    "best_epoch": best_epoch,
                    "best_validation_mean_masked_bce": (
                        best_validation_loss
                    ),
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1

        row = _flatten_epoch_row(
            epoch,
            time() - epoch_started,
            train_metrics,
            validation_metrics,
            improved=improved,
            epochs_without_improvement=epochs_without_improvement,
        )
        history.append(row)
        _write_history(history_path, history)
        print(json.dumps(row))

        if (
            epochs_without_improvement
            >= config.early_stopping_patience
        ):
            early_stopped = True
            print(
                f"Early stopping at epoch {epoch}; best epoch was "
                f"{best_epoch} with validation loss "
                f"{best_validation_loss:.8f}"
            )
            break

    if best_epoch == 0 or not checkpoint_path.is_file():
        raise RuntimeError("Training did not publish a best checkpoint")
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    detailed_validation = evaluate_detailed(
        model,
        config,
        contract,
        dataset_manifest,
        statistics,
        device,
    )

    model_spec.update(
        {
            "parameter_count": parameter_count,
            "embedding_parameter_count": embedding_parameter_count,
            "device_used": str(device),
            "dataset_fingerprint": dataset_manifest["fingerprint"],
            "training_fingerprint": fingerprint,
        }
    )
    validation_payload = {
        "best_epoch": best_epoch,
        "best_validation_mean_masked_bce": best_validation_loss,
        "detailed_validation": detailed_validation,
    }
    _atomic_json(building / "model_spec.json", model_spec)
    _atomic_json(
        building / "training_statistics.json",
        statistics,
    )
    _atomic_json(
        building / "validation_metrics.json",
        validation_payload,
    )

    summary = {
        "status": "complete",
        "fingerprint": fingerprint,
        "code_version": CODE_VERSION,
        "device": str(device),
        "epochs_run": len(history),
        "early_stopped": early_stopped,
        "best_epoch": best_epoch,
        "best_validation_mean_masked_bce": best_validation_loss,
        "train_rows_per_epoch": history[-1]["train_rows"],
        "validation_rows": history[-1]["validation_rows"],
        "parameter_count": parameter_count,
        "embedding_parameter_count": embedding_parameter_count,
        "dataset_fingerprint": dataset_manifest["fingerprint"],
        "config": json_ready_config(config),
        "seconds": time() - started,
        "artifacts": {
            "checkpoint": str(config.output_dir / "best_model.pt"),
            "training_history": str(
                config.output_dir / "training_history.csv"
            ),
            "model_spec": str(config.output_dir / "model_spec.json"),
            "training_statistics": str(
                config.output_dir / "training_statistics.json"
            ),
            "validation_metrics": str(
                config.output_dir / "validation_metrics.json"
            ),
        },
    }
    _atomic_json(building / "run_summary.json", summary)
    os.replace(building, config.output_dir)
    print(
        f"Published best epoch {best_epoch} to {config.output_dir}; "
        f"validation masked BCE={best_validation_loss:.8f}"
    )
    return summary


def run_contract_tests() -> dict[str, str]:
    """Check fixed rules of the training setup (partition dates, excluded id features, embedding sizes, encoder layout).
    """
    assert PARTITION_BOUNDARIES_MS.tolist() == [
        1_649_692_800_000,
        1_649_779_200_000,
        1_649_865_600_000,
        1_649_952_000_000,
        1_650_038_400_000,
        1_650_556_800_000,
        1_652_025_600_000,
    ]
    boundary_probe = np.asarray(
        [
            MLP_TRAIN_END_MS - 1,
            MLP_TRAIN_END_MS,
            MLP_VALIDATION_END_MS - 1,
            MLP_VALIDATION_END_MS,
            HEAD_WEIGHT_END_MS - 1,
            HEAD_WEIGHT_END_MS,
            HEAD_WEIGHT_VALIDATION_END_MS - 1,
            HEAD_WEIGHT_VALIDATION_END_MS,
            SELECTIVITY_VALIDATION_END_MS - 1,
            SELECTIVITY_VALIDATION_END_MS,
            CAUSAL_END_MS - 1,
            CAUSAL_END_MS,
            RANDOM_VALIDATION_END_MS - 1,
        ],
        dtype=np.int64,
    )
    assert _session_partition_codes(boundary_probe).tolist() == [
        0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6
    ]
    assert EXCLUDED_DIRECT_ID_FEATURES == {
        "i_author_id",
        "i_music_id",
    }
    assert default_embedding_dim(3, minimum=4, cap=32) == 4
    assert default_embedding_dim(545, minimum=4, cap=32) == 23
    assert default_embedding_dim(4_000_000, minimum=4, cap=32) == 32

    logits = torch.tensor(
        [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        dtype=torch.float32,
    )
    targets = torch.tensor(
        [[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        dtype=torch.float32,
    )
    masks = torch.tensor(
        [[1.0, 1.0], [1.0, 0.0], [1.0, 0.0]],
        dtype=torch.float32,
    )
    loss, sums, counts = masked_equal_head_bce(logits, targets, masks)
    expected = math.log(2.0)
    assert np.isclose(float(loss), expected)
    assert np.allclose(sums.numpy(), [3 * expected, expected])
    assert np.allclose(counts.numpy(), [3, 1])

    synthetic_contract = {
        "continuous_features": ["continuous_1", "continuous_2"],
        "binary_features": ["binary_1"],
        "one_hot_features": ["low"],
        "embedding_features": ["high"],
        "categorical_cardinalities": {"low": 3, "high": 5},
        "embedding_dimensions": {"high": 4},
        "encoder_output_dimension": 2 + 1 + 3 + 4,
    }
    model = MultiHeadMLP(
        synthetic_contract,
        (8, 6, 4),
        0.0,
        {target: 0.0 for target in TARGET_COLUMNS},
    )
    output = model(
        torch.zeros((5, 2)),
        torch.zeros((5, 1)),
        torch.zeros((5, 1), dtype=torch.int64),
        torch.zeros((5, 1), dtype=torch.int64),
    )
    assert output.shape == (5, len(TARGET_COLUMNS))
    linear_layers = [
        layer for layer in model.trunk if isinstance(layer, nn.Linear)
    ]
    assert len(linear_layers) == 3
    assert all(
        torch.count_nonzero(layer.weight[0]).item() == 0
        for layer in model.encoder.embeddings
    )
    assert torch.count_nonzero(linear_layers[0].weight[:, 3]).item() == 0
    return {
        "complete_session_partition": "passed",
        "embedding_dimension_rule": "passed",
        "masked_equal_head_loss": "passed",
        "three_hidden_layers_and_ten_heads": "passed",
        "direct_author_and_music_ids_excluded": "passed",
        "neutral_unknown_initialization": "passed",
    }


import pandas as pd
from IPython.display import display

pd.set_option("display.max_columns", 100)
print(f"PyTorch version: {torch.__version__}")
print("Notebook 05 is self-contained; no project-local Python module is imported.")
