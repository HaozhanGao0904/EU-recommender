"""Construct canonical KuaiRand pre-period context features.

Notebook 05 calls :func:`run_preperiod_context`.  The builder scans the
Notebook 02 eligible-user static table once and retains exactly the canonical
``static_row_index`` values published by Notebook 03.  Context parts use the
same shard names and row order as the corresponding history parts.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import time
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq


CODE_VERSION = 1
UTC_OFFSET_HOURS = 8
UTC_OFFSET_MS = UTC_OFFSET_HOURS * 3_600_000
MILLISECONDS_PER_DAY = 86_400_000
MINUTES_PER_DAY = 1_440

TAB_RAW_VOCABULARY = list(range(14))
TAB_UNKNOWN_INDEX = 0
TAB_CARDINALITY_INCLUDING_UNKNOWN = len(TAB_RAW_VOCABULARY) + 1

ROW_KEY_COLUMNS = [
    "static_row_index",
    "source_file",
    "source_row_index",
    "user_id",
    "video_id",
    "time_ms",
]

CONTEXT_FEATURES = [
    "ctx_time_sin",
    "ctx_time_cos",
    "ctx_is_weekend",
    "ctx_tab",
]

OUTPUT_COLUMNS = ROW_KEY_COLUMNS + CONTEXT_FEATURES
STATIC_SCAN_COLUMNS = [
    "source_file",
    "source_row_index",
    "user_id",
    "video_id",
    "time_ms",
    "tab",
]


@dataclass(frozen=True)
class ContextConfig:
    """Settings of the context features (static input, history parts to align with, sampling, output format)."""
    static_input_path: Path
    history_output_dir: Path
    output_dir: Path
    sample_shards: int = 0
    input_batch_rows: int = 1_000_000
    output_row_group_rows: int = 250_000
    compression: str = "snappy"

    def validate(self) -> None:
        """Check that the inputs and the finished history run exist and that the sizes are valid."""
        if not self.static_input_path.is_file():
            raise FileNotFoundError(self.static_input_path)
        history_parts = self.history_output_dir / "parts"
        if not history_parts.is_dir():
            raise FileNotFoundError(history_parts)
        if not (self.history_output_dir / "run_summary.json").is_file():
            raise FileNotFoundError(
                self.history_output_dir / "run_summary.json"
            )
        if self.sample_shards < 0:
            raise ValueError("sample_shards cannot be negative")
        if self.input_batch_rows < 1:
            raise ValueError("input_batch_rows must be positive")
        if self.output_row_group_rows < 1:
            raise ValueError("output_row_group_rows must be positive")


def locate_project_root(start: Path | None = None) -> Path:
    """Return the first of `start` (or the working directory) and its parents that holds KuaiRand-27K/data."""
    origin = (start or Path.cwd()).resolve()
    for candidate in [origin, *origin.parents]:
        if (candidate / "KuaiRand-27K" / "data").is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not locate a project root containing KuaiRand-27K/data."
    )


def config_from_environment(
    project_root: Path | None = None,
) -> ContextConfig:
    """Build the context configuration from KUAIRAND_CONTEXT_* environment variables, with the project's default paths.
    """
    root = (project_root or locate_project_root()).resolve()
    processed = root / "processed_data_KuaiRand"
    return ContextConfig(
        static_input_path=Path(
            os.getenv(
                "KUAIRAND_CONTEXT_STATIC_INPUT",
                str(
                    processed
                    / "kuairand_pretraining_static_features_eligible_users.parquet"
                ),
            )
        ).expanduser().resolve(),
        history_output_dir=Path(
            os.getenv(
                "KUAIRAND_CONTEXT_HISTORY_DIR",
                str(
                    processed
                    / "kuairand_pretraining_history_features_v2"
                ),
            )
        ).expanduser().resolve(),
        output_dir=Path(
            os.getenv(
                "KUAIRAND_CONTEXT_OUTPUT_DIR",
                str(
                    processed
                    / "kuairand_pretraining_context_features_v1"
                ),
            )
        ).expanduser().resolve(),
        sample_shards=int(
            os.getenv("KUAIRAND_CONTEXT_SAMPLE_SHARDS", "0")
        ),
        input_batch_rows=int(
            os.getenv("KUAIRAND_CONTEXT_INPUT_BATCH_ROWS", "1000000")
        ),
        output_row_group_rows=int(
            os.getenv("KUAIRAND_CONTEXT_ROW_GROUP_ROWS", "250000")
        ),
        compression=os.getenv(
            "KUAIRAND_CONTEXT_COMPRESSION", "snappy"
        ),
    )


def _json_ready_config(config: ContextConfig) -> dict[str, Any]:
    """Return the configuration as a JSON-serializable dict, plus the code version."""
    payload = asdict(config)
    for key, value in list(payload.items()):
        if isinstance(value, Path):
            payload[key] = str(value)
    payload["code_version"] = CODE_VERSION
    return payload


def _selected_history_parts(config: ContextConfig) -> list[Path]:
    """Return the history part files to follow (the first `sample_shards` of them when sampling)."""
    paths = sorted(
        (config.history_output_dir / "parts").glob("part-*.parquet")
    )
    if not paths:
        raise FileNotFoundError(
            f"No history parts in {config.history_output_dir / 'parts'}"
        )
    if config.sample_shards:
        paths = paths[: config.sample_shards]
    return paths


def _fingerprint(
    config: ContextConfig,
    history_parts: list[Path],
) -> str:
    """Hash the static input, the history run and the settings that define a context run."""
    static_stat = config.static_input_path.stat()
    history_summary = json.loads(
        (config.history_output_dir / "run_summary.json").read_text(
            encoding="utf-8"
        )
    )
    payload = {
        "code_version": CODE_VERSION,
        "static_path": str(config.static_input_path),
        "static_size": static_stat.st_size,
        "static_mtime_ns": static_stat.st_mtime_ns,
        "history_fingerprint": history_summary["config"]["fingerprint"],
        "history_parts": [
            {
                "name": path.name,
                "rows": pq.ParquetFile(path).metadata.num_rows,
            }
            for path in history_parts
        ],
        "row_key_columns": ROW_KEY_COLUMNS,
        "context_features": CONTEXT_FEATURES,
        "timezone_rule": "fixed UTC+8 from time_ms",
        "tab_raw_vocabulary": TAB_RAW_VOCABULARY,
        "tab_unknown_index": TAB_UNKNOWN_INDEX,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]


def encode_tab(raw_tab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encode raw tab values 0--13 as 1--14; everything else maps to 0."""
    values = np.asarray(raw_tab, dtype=np.float64)
    rounded = np.rint(np.nan_to_num(values, nan=-1.0))
    valid = (
        np.isfinite(values)
        & np.isclose(values, rounded, rtol=0, atol=1e-6)
        & (rounded >= TAB_RAW_VOCABULARY[0])
        & (rounded <= TAB_RAW_VOCABULARY[-1])
    )
    encoded = np.zeros(len(values), dtype=np.int8)
    encoded[valid] = rounded[valid].astype(np.int8) + 1
    return encoded, valid


def construct_context_arrays(
    times_ms: np.ndarray,
    raw_tab: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Create exact local-time and tab context arrays."""
    times = np.asarray(times_ms, dtype=np.int64)
    local_ms = times + UTC_OFFSET_MS
    local_minutes = np.floor_divide(
        local_ms, 60_000
    ) % MINUTES_PER_DAY
    angle = (
        2.0
        * math.pi
        * local_minutes.astype(np.float64)
        / MINUTES_PER_DAY
    )
    local_days = np.floor_divide(local_ms, MILLISECONDS_PER_DAY)
    # 1970-01-01 was Thursday. With Monday=0, Thursday is 3.
    weekday = (local_days + 3) % 7
    tab, valid_tab = encode_tab(raw_tab)
    return (
        {
            "ctx_time_sin": np.sin(angle).astype(np.float32),
            "ctx_time_cos": np.cos(angle).astype(np.float32),
            "ctx_is_weekend": (weekday >= 5).astype(np.int8),
            "ctx_tab": tab,
        },
        {
            "invalid_or_unknown_tab_rows": int((~valid_tab).sum()),
            "weekend_rows": int((weekday >= 5).sum()),
        },
    )


class _PartWriters:
    """Keep one Parquet writer per output part (named like the history parts) and write tables to them incrementally."""

    def __init__(
        self,
        parts_dir: Path,
        part_names: list[str],
        *,
        compression: str,
        row_group_rows: int,
    ):
        """Remember the output folder, part names and Parquet settings; writers are opened lazily."""
        self.parts_dir = parts_dir
        self.part_names = part_names
        self.compression = compression
        self.row_group_rows = row_group_rows
        self.writers: dict[str, pq.ParquetWriter] = {}
        self.schemas: dict[str, pa.Schema] = {}

    def write(self, part_name: str, table: pa.Table) -> None:
        """Append a table to part `part_name`, opening its writer on first use and checking that the schema stays the same.
        """
        if table.num_rows == 0:
            return
        writer = self.writers.get(part_name)
        if writer is None:
            schema = table.schema
            self.schemas[part_name] = schema
            writer = pq.ParquetWriter(
                self.parts_dir / part_name,
                schema,
                compression=self.compression,
                use_dictionary=["source_file", "ctx_tab"],
            )
            self.writers[part_name] = writer
        elif table.schema != self.schemas[part_name]:
            table = table.cast(self.schemas[part_name])
        writer.write_table(
            table, row_group_size=self.row_group_rows
        )

    def close(self) -> None:
        """Close every open writer."""
        for writer in self.writers.values():
            writer.close()
        self.writers.clear()


def _load_canonical_row_map(
    source_rows: int,
    history_parts: list[Path],
) -> tuple[np.ndarray, list[int], list[str]]:
    """Map every static row index to the history part that holds it, so context rows go to the matching part.

    Returns:
        (row-to-part array with -1 for rows in no part, expected rows per part, part names).
    """
    row_to_part = np.full(source_rows, -1, dtype=np.int16)
    expected_rows: list[int] = []
    part_names = [path.name for path in history_parts]
    for part_index, path in enumerate(history_parts):
        indices = (
            pq.read_table(path, columns=["static_row_index"])
            .column("static_row_index")
            .combine_chunks()
            .to_numpy(zero_copy_only=False)
            .astype(np.int64, copy=False)
        )
        if (
            len(indices)
            and (indices.min() < 0 or indices.max() >= source_rows)
        ):
            raise ValueError(
                f"{path.name} contains out-of-range static_row_index"
            )
        if np.any(row_to_part[indices] != -1):
            raise AssertionError(
                "A canonical static row occurs in more than one history part"
            )
        row_to_part[indices] = part_index
        expected_rows.append(len(indices))
    return row_to_part, expected_rows, part_names


def _validate_completed_parts(
    history_parts: list[Path],
    context_parts_dir: Path,
    expected_rows: list[int],
) -> dict[str, Any]:
    """Check every context part against its history part (row counts and order) and the feature ranges (tab index,
    cyclic time features on the unit circle). Returns an audit dict.
    """
    total_rows = 0
    for history_path, rows in zip(history_parts, expected_rows):
        context_path = context_parts_dir / history_path.name
        if not context_path.is_file():
            raise FileNotFoundError(context_path)
        context_file = pq.ParquetFile(context_path)
        if context_file.metadata.num_rows != rows:
            raise AssertionError(
                f"{context_path.name} has an incorrect row count"
            )
        if context_file.schema_arrow.names != OUTPUT_COLUMNS:
            raise AssertionError(
                f"{context_path.name} has an incorrect schema"
            )
        history_keys = pl.read_parquet(
            history_path, columns=ROW_KEY_COLUMNS
        )
        context = pl.read_parquet(context_path)
        if not history_keys.equals(context.select(ROW_KEY_COLUMNS)):
            raise AssertionError(
                f"{context_path.name} is not row-aligned with history"
            )
        if (
            context.select(
                [
                    pl.col("ctx_time_sin").is_finite().all(),
                    pl.col("ctx_time_cos").is_finite().all(),
                ]
            ).row(0)
            != (True, True)
        ):
            raise ValueError("Nonfinite cyclic context feature")
        if not context["ctx_is_weekend"].is_in([0, 1]).all():
            raise ValueError("Invalid weekend indicator")
        if (
            (context["ctx_tab"] < 0).any()
            or (
                context["ctx_tab"]
                >= TAB_CARDINALITY_INCLUDING_UNKNOWN
            ).any()
        ):
            raise ValueError("Invalid ctx_tab index")
        unit_circle_error = context.select(
            (
                (
                    pl.col("ctx_time_sin").cast(pl.Float64) ** 2
                    + pl.col("ctx_time_cos").cast(pl.Float64) ** 2
                    - 1.0
                )
                .abs()
                .max()
            )
        ).item()
        if unit_circle_error > 2e-7:
            raise AssertionError("Cyclic time features left the unit circle")
        total_rows += context.height
    return {
        "rows": total_rows,
        "parts": len(history_parts),
        "row_aligned_with_history": True,
        "feature_domains_valid": True,
    }


def run_contract_tests() -> dict[str, str]:
    """Check the local-time context rules (weekday, hour, cyclic encodings) on fixed timestamps."""
    midnight_saturday = int(
        datetime(
            2022, 4, 8, 16, 0, tzinfo=timezone.utc
        ).timestamp()
        * 1000
    )
    noon_monday = int(
        datetime(
            2022, 4, 11, 4, 0, tzinfo=timezone.utc
        ).timestamp()
        * 1000
    )
    arrays, audit = construct_context_arrays(
        np.array([midnight_saturday, noon_monday], dtype=np.int64),
        np.array([0.0, 13.0]),
    )
    assert np.allclose(arrays["ctx_time_sin"], [0.0, 0.0], atol=1e-7)
    assert np.allclose(arrays["ctx_time_cos"], [1.0, -1.0], atol=1e-7)
    assert arrays["ctx_is_weekend"].tolist() == [1, 0]
    assert arrays["ctx_tab"].tolist() == [1, 14]
    invalid, valid = encode_tab(
        np.array([14.0, np.nan, 1.5, -1.0])
    )
    assert invalid.tolist() == [0, 0, 0, 0]
    assert not valid.any()
    assert audit["invalid_or_unknown_tab_rows"] == 0
    return {
        "fixed_utc_plus_8_time": "passed",
        "cyclic_midnight_and_noon": "passed",
        "weekend_boundary": "passed",
        "tab_vocabulary_and_unknown": "passed",
    }


def run_preperiod_context(config: ContextConfig) -> dict[str, Any]:
    """Construct context parts aligned exactly with Notebook 03 histories."""
    config.validate()
    started = time()
    history_parts = _selected_history_parts(config)
    fingerprint = _fingerprint(config, history_parts)
    summary_path = config.output_dir / "run_summary.json"
    expected_output_paths = [
        config.output_dir / "parts" / path.name
        for path in history_parts
    ]
    if summary_path.is_file():
        prior = json.loads(summary_path.read_text(encoding="utf-8"))
        if (
            prior.get("status") == "complete"
            and prior.get("fingerprint") == fingerprint
            and all(path.is_file() for path in expected_output_paths)
        ):
            print(
                f"Reused {len(history_parts)} completed context parts "
                f"containing {prior['written_rows']:,} rows"
            )
            return prior
        raise ValueError(
            "The context output directory contains a different or incomplete "
            "configuration. Choose a new KUAIRAND_CONTEXT_OUTPUT_DIR."
        )
    if config.output_dir.exists():
        raise FileExistsError(
            "The context output directory already exists without a reusable "
            "summary. Choose a new KUAIRAND_CONTEXT_OUTPUT_DIR."
        )

    source_file = pq.ParquetFile(config.static_input_path)
    missing = sorted(
        set(STATIC_SCAN_COLUMNS) - set(source_file.schema_arrow.names)
    )
    if missing:
        raise ValueError(f"Static input is missing columns: {missing}")
    source_rows = source_file.metadata.num_rows
    (
        row_to_part,
        expected_rows,
        part_names,
    ) = _load_canonical_row_map(source_rows, history_parts)
    expected_total = sum(expected_rows)

    building = config.output_dir.with_name(
        config.output_dir.name + f".building.{os.getpid()}"
    )
    parts_dir = building / "parts"
    parts_dir.mkdir(parents=True, exist_ok=False)
    writers = _PartWriters(
        parts_dir,
        part_names,
        compression=config.compression,
        row_group_rows=config.output_row_group_rows,
    )
    rows_by_part = [0] * len(history_parts)
    scanned = 0
    written = 0
    invalid_tab_rows = 0
    weekend_rows = 0
    next_pct = 0
    try:
        for batch in source_file.iter_batches(
            columns=STATIC_SCAN_COLUMNS,
            batch_size=config.input_batch_rows,
            use_threads=True,
        ):
            table = pa.Table.from_batches([batch])
            batch_rows = table.num_rows
            global_indices = np.arange(
                scanned, scanned + batch_rows, dtype=np.int64
            )
            part_ids = row_to_part[global_indices]
            scanned += batch_rows
            keep = part_ids >= 0
            if keep.any():
                for part_id in np.unique(part_ids[keep]):
                    positions = np.flatnonzero(part_ids == part_id)
                    subset = table.take(
                        pa.array(positions, type=pa.int64())
                    )
                    arrays, audit = construct_context_arrays(
                        subset["time_ms"]
                        .combine_chunks()
                        .to_numpy(zero_copy_only=False),
                        subset["tab"]
                        .combine_chunks()
                        .to_numpy(zero_copy_only=False),
                    )
                    result = pa.Table.from_arrays(
                        [
                            pa.array(
                                global_indices[positions],
                                type=pa.int64(),
                            ),
                            subset["source_file"],
                            subset["source_row_index"],
                            subset["user_id"],
                            subset["video_id"],
                            subset["time_ms"],
                            pa.array(
                                arrays["ctx_time_sin"],
                                type=pa.float32(),
                            ),
                            pa.array(
                                arrays["ctx_time_cos"],
                                type=pa.float32(),
                            ),
                            pa.array(
                                arrays["ctx_is_weekend"],
                                type=pa.int8(),
                            ),
                            pa.array(
                                arrays["ctx_tab"],
                                type=pa.int8(),
                            ),
                        ],
                        names=OUTPUT_COLUMNS,
                    )
                    writers.write(part_names[int(part_id)], result)
                    count = result.num_rows
                    rows_by_part[int(part_id)] += count
                    written += count
                    invalid_tab_rows += audit[
                        "invalid_or_unknown_tab_rows"
                    ]
                    weekend_rows += audit["weekend_rows"]
            percentage = int(100 * scanned / source_rows)
            if percentage >= next_pct:
                print(
                    f"[context] {percentage:3d}% "
                    f"({scanned:,}/{source_rows:,} source rows); "
                    f"{written:,}/{expected_total:,} canonical rows written"
                )
                next_pct = percentage + 5
        writers.close()
    except BaseException:
        writers.close()
        raise

    if rows_by_part != expected_rows:
        raise AssertionError(
            f"Context rows by part do not match history: "
            f"{rows_by_part} != {expected_rows}"
        )
    validation = _validate_completed_parts(
        history_parts, parts_dir, expected_rows
    )
    if validation["rows"] != expected_total:
        raise AssertionError("Validated context row count is incorrect")

    history_summary = json.loads(
        (config.history_output_dir / "run_summary.json").read_text(
            encoding="utf-8"
        )
    )
    schema_payload = {
        "dataset": "KuaiRand-27K",
        "period": "April 8-21 pre-randomization only",
        "code_version": CODE_VERSION,
        "row_key_columns": ROW_KEY_COLUMNS,
        "context_feature_columns_in_order": CONTEXT_FEATURES,
        "time_source": "time_ms",
        "time_zone": "fixed UTC+8 (China Standard Time)",
        "time_cycle": "minute of local day",
        "weekend_definition": "local Saturday or Sunday",
        "tab_encoding": {
            "raw_vocabulary": TAB_RAW_VOCABULARY,
            "encoded_indices": "raw tab + 1",
            "unknown_index": TAB_UNKNOWN_INDEX,
            "cardinality_including_unknown": (
                TAB_CARDINALITY_INCLUDING_UNKNOWN
            ),
        },
        "aligned_history_fingerprint": history_summary["config"][
            "fingerprint"
        ],
        "parts_glob": str(config.output_dir / "parts" / "part-*.parquet"),
    }
    (building / "context_schema.json").write_text(
        json.dumps(schema_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    config_payload = {
        **_json_ready_config(config),
        "fingerprint": fingerprint,
        "history_fingerprint": history_summary["config"]["fingerprint"],
        "selected_part_names": part_names,
        "expected_rows": expected_total,
    }
    (building / "context_config.json").write_text(
        json.dumps(config_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    summary = {
        "status": "complete",
        "fingerprint": fingerprint,
        "config": config_payload,
        "source_rows_scanned": source_rows,
        "expected_rows": expected_total,
        "written_rows": written,
        "part_count": len(history_parts),
        "rows_by_part": rows_by_part,
        "invalid_or_unknown_tab_rows": invalid_tab_rows,
        "weekend_rows": weekend_rows,
        "weekend_fraction": weekend_rows / written,
        "validation": validation,
        "seconds": time() - started,
        "parts_glob": str(config.output_dir / "parts" / "part-*.parquet"),
    }
    (building / "run_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(building, config.output_dir)
    print(
        f"PASS: wrote {written:,} canonical context rows in "
        f"{summary['seconds']:.1f} seconds"
    )
    return summary


__all__ = [
    "CONTEXT_FEATURES",
    "ContextConfig",
    "OUTPUT_COLUMNS",
    "ROW_KEY_COLUMNS",
    "TAB_CARDINALITY_INCLUDING_UNKNOWN",
    "TAB_RAW_VOCABULARY",
    "config_from_environment",
    "construct_context_arrays",
    "encode_tab",
    "locate_project_root",
    "run_contract_tests",
    "run_preperiod_context",
]
