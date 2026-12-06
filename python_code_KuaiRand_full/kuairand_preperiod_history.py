"""Memory-bounded KuaiRand pre-period history construction.

The public entry point is :func:`run_preperiod_history`.  The implementation is
kept in a regular Python module so Notebook 03 stays readable and the expensive
logic can be smoke-tested without manually executing notebook cells.

Only the eligible-user April 8--21 static-feature table is accepted as input.
Nothing in this module reads the April 22--May 8 target or feature tables.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from time import time
from typing import Any

import numba as nb
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq


CODE_VERSION = 2

RECOMMENDATION_KEY_COLUMNS = ["user_id", "time_ms", "video_id"]

# A repeated recommendation key is safe to collapse only when every value that
# can change a history state agrees. Provenance columns are deliberately
# excluded because duplicate copies naturally have different source rows.
CANONICAL_EVENT_COLUMNS = [
    "play_time_ms",
    "duration_ms",
    "y_complete",
    "y_long_view",
    "y_rewatch",
    "y_short_view",
    "mask_y_complete",
    "mask_y_rewatch",
    "mask_y_short_view",
    "is_like",
    "is_follow",
    "is_comment",
    "is_forward",
    "is_profile_enter",
    "i_author_id",
    "i_cat_level1_id",
    "i_cat_level2_id",
]

USER_EMA_FEATURES = [
    "hist_ema_any_watch",
    "hist_ema_watch_ratio",
    "hist_ema_complete",
    "hist_ema_long_view",
    "hist_ema_rewatch",
    "hist_ema_short_view",
    "hist_ema_active_engagement",
]

CATEGORY_FEATURES = [
    "hist_user_cat1_ema_long_view",
    "hist_has_cat1_history",
    "hist_cat1_recency",
    "hist_cat_entropy_l2",
]

AUTHOR_FEATURES = [
    "hist_has_author_history",
    "hist_author_recency",
]

SESSION_FEATURES = [
    "hist_prev_session_request_count",
    "hist_intersession_gap_hours",
]

HISTORY_FEATURES = (
    USER_EMA_FEATURES
    + CATEGORY_FEATURES
    + AUTHOR_FEATURES
    + SESSION_FEATURES
)

ROW_KEY_COLUMNS = [
    "static_row_index",
    "source_file",
    "source_row_index",
    "user_id",
    "video_id",
    "time_ms",
]

INPUT_COLUMNS = [
    "source_file",
    "source_row_index",
    "user_id",
    "video_id",
    "time_ms",
    "play_time_ms",
    "duration_ms",
    "y_complete",
    "y_long_view",
    "y_rewatch",
    "y_short_view",
    "mask_y_complete",
    "mask_y_rewatch",
    "mask_y_short_view",
    "is_like",
    "is_follow",
    "is_comment",
    "is_forward",
    "is_profile_enter",
    "i_author_id",
    "i_cat_level1_id",
    "i_cat_level2_id",
]

OUTPUT_COLUMNS = ROW_KEY_COLUMNS + HISTORY_FEATURES

FLOAT_FEATURES = [
    *USER_EMA_FEATURES,
    "hist_user_cat1_ema_long_view",
    "hist_cat1_recency",
    "hist_cat_entropy_l2",
    "hist_author_recency",
    "hist_intersession_gap_hours",
]

BINARY_FEATURES = [
    "hist_has_cat1_history",
    "hist_has_author_history",
]

INTEGER_FEATURES = ["hist_prev_session_request_count"]


@dataclass(frozen=True)
class HistoryConfig:
    """Settings of the pre-period history features (inputs, sharding, smoothing and window lengths, session gap, output).
    """
    static_input_path: Path
    eligible_users_path: Path
    output_dir: Path
    n_shards: int = 32
    sample_users: int = 0
    alpha: float = 0.1
    author_window_recommendations: int = 100
    entropy_window_blocks: int = 30
    session_gap_minutes: float = 10.0
    input_batch_rows: int = 1_000_000
    output_row_group_rows: int = 250_000
    compression: str = "snappy"
    overwrite_parts: bool = False

    @property
    def session_gap_ms(self) -> int:
        """Session gap in milliseconds."""
        return int(round(self.session_gap_minutes * 60_000))

    def validate(self) -> None:
        """Check that the inputs exist and that the counts, windows and sizes are positive."""
        if not self.static_input_path.is_file():
            raise FileNotFoundError(self.static_input_path)
        if not self.eligible_users_path.is_file():
            raise FileNotFoundError(self.eligible_users_path)
        if self.n_shards < 1:
            raise ValueError("n_shards must be positive")
        if self.sample_users < 0:
            raise ValueError("sample_users cannot be negative")
        if not (0 < self.alpha <= 1):
            raise ValueError("alpha must be in (0, 1]")
        if self.author_window_recommendations < 1:
            raise ValueError(
                "author_window_recommendations must be positive"
            )
        if self.entropy_window_blocks < 1:
            raise ValueError("entropy_window_blocks must be positive")
        if self.session_gap_ms < 1:
            raise ValueError("session_gap_minutes must be positive")
        if self.input_batch_rows < 1 or self.output_row_group_rows < 1:
            raise ValueError("batch and row-group sizes must be positive")


def locate_project_root(start: Path | None = None) -> Path:
    """Return the first of `start` (or the working directory) and its parents that holds KuaiRand-27K/data."""
    origin = (start or Path.cwd()).resolve()
    for candidate in [origin, *origin.parents]:
        if (candidate / "KuaiRand-27K" / "data").is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not locate a project root containing KuaiRand-27K/data."
    )


def config_from_environment(project_root: Path | None = None) -> HistoryConfig:
    """Build the history configuration from KUAIRAND_HISTORY_* environment variables, with the project's default paths.
    """
    root = (project_root or locate_project_root()).resolve()
    processed = root / "processed_data_KuaiRand"
    output_dir = Path(
        os.getenv(
            "KUAIRAND_HISTORY_OUTPUT_DIR",
            str(processed / "kuairand_pretraining_history_features_v2"),
        )
    ).expanduser().resolve()
    return HistoryConfig(
        static_input_path=Path(
            os.getenv(
                "KUAIRAND_HISTORY_STATIC_INPUT",
                str(
                    processed
                    / "kuairand_pretraining_static_features_eligible_users.parquet"
                ),
            )
        ).expanduser().resolve(),
        eligible_users_path=Path(
            os.getenv(
                "KUAIRAND_HISTORY_ELIGIBLE_USERS",
                str(processed / "kuairand_eligible_pretraining_users.parquet"),
            )
        ).expanduser().resolve(),
        output_dir=output_dir,
        n_shards=int(os.getenv("KUAIRAND_HISTORY_N_SHARDS", "32")),
        sample_users=int(os.getenv("KUAIRAND_HISTORY_SAMPLE_USERS", "0")),
        alpha=float(os.getenv("KUAIRAND_HISTORY_ALPHA", "0.1")),
        author_window_recommendations=int(
            os.getenv(
                "KUAIRAND_HISTORY_AUTHOR_WINDOW_RECOMMENDATIONS",
                "100",
            )
        ),
        entropy_window_blocks=int(
            os.getenv("KUAIRAND_HISTORY_ENTROPY_BLOCKS", "30")
        ),
        session_gap_minutes=float(
            os.getenv("KUAIRAND_HISTORY_SESSION_GAP_MINUTES", "10")
        ),
        input_batch_rows=int(
            os.getenv("KUAIRAND_HISTORY_INPUT_BATCH_ROWS", "1000000")
        ),
        output_row_group_rows=int(
            os.getenv("KUAIRAND_HISTORY_ROW_GROUP_ROWS", "250000")
        ),
        compression=os.getenv("KUAIRAND_HISTORY_COMPRESSION", "snappy"),
        overwrite_parts=(
            os.getenv("KUAIRAND_HISTORY_OVERWRITE_PARTS", "0") == "1"
        ),
    )


def _json_ready_config(config: HistoryConfig) -> dict[str, Any]:
    """Return the configuration as a JSON-serializable dict, plus the session gap in ms and the code version."""
    result = asdict(config)
    for key, value in list(result.items()):
        if isinstance(value, Path):
            result[key] = str(value)
    result["session_gap_ms"] = config.session_gap_ms
    result["code_version"] = CODE_VERSION
    return result


def _fingerprint(config: HistoryConfig, selected_users: pl.DataFrame) -> str:
    """Hash the input file, selected users and settings that define a history run."""
    stat = config.static_input_path.stat()
    payload = {
        "code_version": CODE_VERSION,
        "source_path": str(config.static_input_path),
        "source_size": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
        "input_columns": INPUT_COLUMNS,
        "selected_users": selected_users["user_id"].to_list(),
        "selected_user_raw_rows": selected_users[
            "pretraining_rows"
        ].to_list(),
        "selected_user_raw_blocks": selected_users[
            "n_distinct_blocks"
        ].to_list(),
        "n_shards": min(config.n_shards, selected_users.height),
        "alpha": config.alpha,
        "recommendation_key_columns": RECOMMENDATION_KEY_COLUMNS,
        "canonical_event_columns": CANONICAL_EVENT_COLUMNS,
        "duplicate_policy": (
            "collapse exact event copies; drop every copy of a "
            "conflicting key"
        ),
        "category_recency_rule": "all earlier request blocks",
        "author_window_recommendations": (
            config.author_window_recommendations
        ),
        "author_window_boundary_rule": (
            "expand backward to retain the complete boundary block"
        ),
        "entropy_window_blocks": config.entropy_window_blocks,
        "session_gap_ms": config.session_gap_ms,
        "history_features": HISTORY_FEATURES,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]


def _balanced_user_shards(
    eligible: pl.DataFrame, n_shards: int
) -> tuple[np.ndarray, pl.DataFrame, list[int]]:
    """Greedily allocate complete users to approximately equal row-count shards."""
    if eligible.is_empty():
        raise ValueError("No users selected")
    shard_count = min(n_shards, eligible.height)
    records = eligible.select(["user_id", "pretraining_rows"]).sort(
        "pretraining_rows", descending=True
    )
    heap: list[tuple[int, int]] = [(0, shard) for shard in range(shard_count)]
    heapq.heapify(heap)
    assignments: list[tuple[int, int, int]] = []
    loads = [0] * shard_count
    for user_id, row_count in records.iter_rows():
        load, shard = heapq.heappop(heap)
        user = int(user_id)
        rows = int(row_count)
        assignments.append((user, shard, rows))
        load += rows
        loads[shard] = load
        heapq.heappush(heap, (load, shard))

    assignment_df = pl.DataFrame(
        assignments,
        schema=[
            ("user_id", pl.Int64),
            ("shard_id", pl.Int32),
            ("expected_rows", pl.Int64),
        ],
        orient="row",
    ).sort("user_id")
    max_user_id = int(assignment_df["user_id"].max())
    user_to_shard = np.full(max_user_id + 1, -1, dtype=np.int16)
    user_to_shard[assignment_df["user_id"].to_numpy()] = assignment_df[
        "shard_id"
    ].to_numpy().astype(np.int16)
    return user_to_shard, assignment_df, loads


class _ArrowWriters:
    """Keep one Parquet writer per output shard and write tables to them incrementally."""

    def __init__(
        self,
        directory: Path,
        n_shards: int,
        compression: str,
        row_group_size: int,
    ):
        """Remember the output folder, shard count and Parquet settings; writers are opened lazily."""
        self.directory = directory
        self.n_shards = n_shards
        self.compression = compression
        self.row_group_size = row_group_size
        self.writers: list[pq.ParquetWriter | None] = [None] * n_shards
        self.schemas: list[pa.Schema | None] = [None] * n_shards

    def path(self, shard: int) -> Path:
        """Path of the output part for `shard`."""
        return self.directory / f"part-{shard:05d}.parquet"

    def write(self, shard: int, table: pa.Table) -> None:
        """Append a table to `shard`, opening its writer on first use and checking that the schema stays the same."""
        if table.num_rows == 0:
            return
        writer = self.writers[shard]
        if writer is None:
            self.schemas[shard] = table.schema
            writer = pq.ParquetWriter(
                self.path(shard),
                table.schema,
                compression=self.compression,
                use_dictionary=[
                    name
                    for name in [
                        "source_file",
                        "i_author_id",
                        "i_cat_level1_id",
                        "i_cat_level2_id",
                    ]
                    if name in table.column_names
                ],
            )
            self.writers[shard] = writer
        elif table.schema != self.schemas[shard]:
            table = table.cast(self.schemas[shard])
        writer.write_table(table, row_group_size=self.row_group_size)

    def close(self) -> None:
        """Close every open writer."""
        for index, writer in enumerate(self.writers):
            if writer is not None:
                writer.close()
                self.writers[index] = None


def _canonicalize_recommendations(
    frame: pl.DataFrame,
) -> tuple[pl.DataFrame, dict[str, int], pl.DataFrame]:
    """Return one deterministic row per nonconflicting recommendation key.

    Exact copies are collapsed to the row with the smallest
    ``static_row_index``. If any history-defining event value differs across
    copies, every copy of that recommendation key is removed.
    """
    required = {
        "static_row_index",
        *RECOMMENDATION_KEY_COLUMNS,
        *CANONICAL_EVENT_COLUMNS,
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(
            f"Canonicalization input is missing columns: {missing}"
        )
    if frame.select(
        [pl.col(column).null_count() for column in RECOMMENDATION_KEY_COLUMNS]
    ).row(0) != (0, 0, 0):
        raise ValueError("Recommendation keys cannot contain null values")

    key_stats = frame.group_by(RECOMMENDATION_KEY_COLUMNS).agg(
        [
            pl.len().alias("_stored_rows"),
            pl.struct(CANONICAL_EVENT_COLUMNS)
            .n_unique()
            .alias("_event_variants"),
        ]
    )
    duplicate_stats = key_stats.filter(pl.col("_stored_rows") > 1)
    conflict_stats = duplicate_stats.filter(
        pl.col("_event_variants") > 1
    )
    acceptable_keys = key_stats.filter(
        pl.col("_event_variants") == 1
    ).select(RECOMMENDATION_KEY_COLUMNS)

    static_indices = frame["static_row_index"].to_numpy()
    if len(static_indices) > 1 and np.any(
        static_indices[1:] < static_indices[:-1]
    ):
        frame = frame.sort("static_row_index")
    canonical = (
        frame.unique(
            subset=RECOMMENDATION_KEY_COLUMNS,
            keep="first",
            maintain_order=True,
        )
        .join(
            acceptable_keys,
            on=RECOMMENDATION_KEY_COLUMNS,
            how="inner",
        )
        .sort(
            ["user_id", "time_ms", "static_row_index"],
            maintain_order=True,
        )
    )
    if canonical.select(
        pl.struct(RECOMMENDATION_KEY_COLUMNS).n_unique()
    ).item() != canonical.height:
        raise AssertionError("Canonical recommendation keys are not unique")

    user_counts = (
        canonical.group_by("user_id")
        .agg(
            [
                pl.len().cast(pl.Int64).alias("canonical_rows"),
                pl.struct(["user_id", "time_ms"])
                .n_unique()
                .cast(pl.Int64)
                .alias("canonical_blocks"),
            ]
        )
        .sort("user_id")
    )
    audit = {
        "raw_rows": frame.height,
        "distinct_recommendation_keys": key_stats.height,
        "duplicate_key_groups": duplicate_stats.height,
        "excess_duplicate_rows": int(
            duplicate_stats.select(
                (pl.col("_stored_rows") - 1).sum()
            ).item()
            or 0
        ),
        "conflicting_key_groups": conflict_stats.height,
        "dropped_conflicting_rows": int(
            conflict_stats.select(pl.col("_stored_rows").sum()).item()
            or 0
        ),
        "canonical_rows": canonical.height,
    }
    return canonical, audit, user_counts


def build_input_shards(
    config: HistoryConfig,
    selected_users: pl.DataFrame,
    user_to_shard: np.ndarray,
    assignment_df: pl.DataFrame,
    fingerprint: str,
) -> tuple[
    Path,
    list[int],
    list[int],
    pl.DataFrame,
    dict[str, int],
]:
    """Create canonical, narrow, complete-user shards in bounded memory."""
    shard_count = int(assignment_df["shard_id"].max()) + 1
    shard_dir = config.output_dir / f"_input_shards_{fingerprint}"
    manifest_path = shard_dir / "manifest.json"
    user_counts_path = shard_dir / "canonical_user_counts.parquet"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_files = [
            shard_dir / f"part-{shard:05d}.parquet"
            for shard in range(shard_count)
        ]
        if (
            manifest.get("fingerprint") == fingerprint
            and all(path.is_file() for path in expected_files)
            and user_counts_path.is_file()
        ):
            row_counts = [
                int(value)
                for value in manifest["canonical_rows_by_shard"]
            ]
            block_counts = [
                int(value)
                for value in manifest["canonical_blocks_by_shard"]
            ]
            print(
                f"[input sharding] reused {shard_count} canonical shards "
                f"containing {sum(row_counts):,} rows"
            )
            return (
                shard_dir,
                row_counts,
                block_counts,
                pl.read_parquet(user_counts_path),
                manifest["canonicalization_audit"],
            )

    building = config.output_dir / (
        f"_input_shards_{fingerprint}.building.{os.getpid()}"
    )
    building.mkdir(parents=True, exist_ok=False)
    writers = _ArrowWriters(
        building,
        shard_count,
        config.compression,
        config.output_row_group_rows,
    )
    parquet_file = pq.ParquetFile(config.static_input_path)
    missing_columns = sorted(
        set(INPUT_COLUMNS) - set(parquet_file.schema_arrow.names)
    )
    if missing_columns:
        raise ValueError(
            f"Static input is missing required columns: {missing_columns}"
        )
    source_rows = parquet_file.metadata.num_rows
    raw_rows_by_shard = [0] * shard_count
    scanned = 0
    written = 0
    next_pct = 0
    try:
        for batch in parquet_file.iter_batches(
            columns=INPUT_COLUMNS,
            batch_size=config.input_batch_rows,
            use_threads=True,
        ):
            table = pa.Table.from_batches([batch])
            batch_rows = table.num_rows
            global_indices = np.arange(
                scanned, scanned + batch_rows, dtype=np.int64
            )
            scanned += batch_rows

            users = table["user_id"].combine_chunks().to_numpy(
                zero_copy_only=False
            ).astype(np.int64, copy=False)
            valid_lookup = (users >= 0) & (users < len(user_to_shard))
            shard_ids = np.full(len(users), -1, dtype=np.int16)
            shard_ids[valid_lookup] = user_to_shard[users[valid_lookup]]
            keep = shard_ids >= 0
            if keep.any():
                for shard in np.unique(shard_ids[keep]):
                    positions = np.flatnonzero(shard_ids == shard)
                    subset = table.take(pa.array(positions, type=pa.int64()))
                    subset = subset.append_column(
                        "static_row_index",
                        pa.array(global_indices[positions], type=pa.int64()),
                    )
                    # Put the durable row key first while retaining all narrow
                    # inputs.
                    subset = subset.select(
                        ["static_row_index", *INPUT_COLUMNS]
                    )
                    writers.write(int(shard), subset)
                    raw_rows_by_shard[int(shard)] += subset.num_rows
                    written += subset.num_rows

            percentage = int(100 * scanned / source_rows)
            if percentage >= next_pct:
                print(
                    f"[input sharding] {percentage:3d}% "
                    f"({scanned:,}/{source_rows:,} source rows); "
                    f"{written:,} selected rows written"
                )
                next_pct = percentage + 5
        writers.close()
    except BaseException:
        writers.close()
        raise

    raw_expected_by_shard = (
        assignment_df.group_by("shard_id")
        .agg(pl.col("expected_rows").sum())
        .sort("shard_id")["expected_rows"]
        .to_list()
    )
    if raw_rows_by_shard != raw_expected_by_shard:
        raise AssertionError(
            f"Input shard counts differ from eligibility counts: "
            f"{raw_rows_by_shard} != {raw_expected_by_shard}"
        )

    canonical_rows_by_shard: list[int] = []
    canonical_blocks_by_shard: list[int] = []
    canonical_user_counts: list[pl.DataFrame] = []
    canonical_audits: list[dict[str, int]] = []
    for shard in range(shard_count):
        path = building / f"part-{shard:05d}.parquet"
        raw_frame = pl.read_parquet(path)
        canonical, audit, user_counts = _canonicalize_recommendations(
            raw_frame
        )
        temporary = path.with_suffix(".canonical.parquet")
        canonical.write_parquet(
            temporary,
            compression=config.compression,
            row_group_size=config.output_row_group_rows,
            statistics=True,
        )
        os.replace(temporary, path)
        canonical_rows_by_shard.append(canonical.height)
        canonical_blocks_by_shard.append(
            int(user_counts["canonical_blocks"].sum())
        )
        canonical_user_counts.append(
            user_counts.with_columns(
                pl.lit(shard).cast(pl.Int32).alias("shard_id")
            )
        )
        canonical_audits.append(audit)
        print(
            f"[canonicalization {shard + 1}/{shard_count}] "
            f"{audit['raw_rows']:,} stored rows -> "
            f"{audit['canonical_rows']:,} canonical rows; "
            f"{audit['conflicting_key_groups']:,} conflicting keys dropped"
        )

    counts = pl.concat(canonical_user_counts).sort("user_id")
    if counts["user_id"].n_unique() != selected_users.height:
        raise AssertionError(
            "Canonicalization removed every row for at least one selected user"
        )
    counts.write_parquet(
        building / "canonical_user_counts.parquet",
        compression=config.compression,
    )
    audit_totals = {
        key: sum(int(audit[key]) for audit in canonical_audits)
        for key in canonical_audits[0]
    }
    manifest = {
        "status": "complete",
        "fingerprint": fingerprint,
        "source": str(config.static_input_path),
        "source_rows": source_rows,
        "raw_selected_rows": written,
        "canonical_selected_rows": sum(canonical_rows_by_shard),
        "selected_users": selected_users.height,
        "n_shards": shard_count,
        "raw_rows_by_shard": raw_rows_by_shard,
        "canonical_rows_by_shard": canonical_rows_by_shard,
        "canonical_blocks_by_shard": canonical_blocks_by_shard,
        "canonicalization_audit": audit_totals,
        "recommendation_key_columns": RECOMMENDATION_KEY_COLUMNS,
        "canonical_event_columns": CANONICAL_EVENT_COLUMNS,
        "input_columns": ["static_row_index", *INPUT_COLUMNS],
    }
    (building / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(building, shard_dir)
    print(
        f"[input sharding] published {shard_count} canonical shards "
        f"containing {sum(canonical_rows_by_shard):,} rows"
    )
    return (
        shard_dir,
        canonical_rows_by_shard,
        canonical_blocks_by_shard,
        counts,
        audit_totals,
    )


@nb.njit(cache=True, nogil=True)
def _nlogn(value: int) -> float:
    """Return n log n (0 for n <= 0); used for running entropies of category counts."""
    if value <= 0:
        return 0.0
    return value * math.log(value)


@nb.njit(cache=True, nogil=True)
def compute_block_histories(
    user_ids: np.ndarray,
    times_ms: np.ndarray,
    signals: np.ndarray,
    category_offsets: np.ndarray,
    category_ids: np.ndarray,
    category_counts: np.ndarray,
    category_cardinality: int,
    alpha: float,
    entropy_window_blocks: int,
    session_gap_ms: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute pre-block user EMAs, entropy, and prior-session histories."""
    n_blocks = len(user_ids)
    ema_output = np.zeros((n_blocks, signals.shape[1]), dtype=np.float32)
    entropy_output = np.zeros(n_blocks, dtype=np.float32)
    previous_session_count = np.zeros(n_blocks, dtype=np.int32)
    intersession_gap = np.zeros(n_blocks, dtype=np.float32)

    states = np.zeros(signals.shape[1], dtype=np.float64)
    initialized = np.zeros(signals.shape[1], dtype=np.uint8)
    rolling_counts = np.zeros(category_cardinality, dtype=np.int64)

    current_user = -1
    user_start_block = 0
    previous_time = 0
    current_session_count = 0
    prior_session_count_for_current = 0
    gap_for_current = 0.0
    rolling_total = 0
    rolling_nlogn = 0.0

    for block in range(n_blocks):
        user = int(user_ids[block])
        new_user = block == 0 or user != current_user
        if new_user:
            current_user = user
            user_start_block = block
            previous_time = int(times_ms[block])
            current_session_count = 0
            prior_session_count_for_current = 0
            gap_for_current = 0.0
            states[:] = 0.0
            initialized[:] = 0
            rolling_counts[:] = 0
            rolling_total = 0
            rolling_nlogn = 0.0
        else:
            gap_ms = int(times_ms[block]) - previous_time
            if gap_ms > session_gap_ms:
                prior_session_count_for_current = current_session_count
                gap_for_current = math.log1p(gap_ms / 3_600_000.0)
                current_session_count = 0

        for signal_index in range(signals.shape[1]):
            if initialized[signal_index]:
                ema_output[block, signal_index] = states[signal_index]

        if rolling_total > 0:
            entropy_output[block] = (
                math.log(rolling_total)
                - rolling_nlogn / rolling_total
            )
        previous_session_count[block] = prior_session_count_for_current
        intersession_gap[block] = gap_for_current

        # Update user EMAs only after emitting the current block's history.
        for signal_index in range(signals.shape[1]):
            value = signals[block, signal_index]
            if math.isfinite(value):
                if initialized[signal_index]:
                    states[signal_index] = (
                        alpha * value
                        + (1.0 - alpha) * states[signal_index]
                    )
                else:
                    states[signal_index] = value
                    initialized[signal_index] = 1

        # Add current block's valid level-2 exposure counts.
        for entry in range(
            category_offsets[block], category_offsets[block + 1]
        ):
            category = int(category_ids[entry])
            amount = int(category_counts[entry])
            old = int(rolling_counts[category])
            rolling_nlogn -= _nlogn(old)
            new = old + amount
            rolling_counts[category] = new
            rolling_nlogn += _nlogn(new)
            rolling_total += amount

        # The state for the next block contains at most the current user's
        # previous ``entropy_window_blocks`` blocks.
        user_position = block - user_start_block
        if user_position >= entropy_window_blocks:
            expired = block - entropy_window_blocks
            for entry in range(
                category_offsets[expired],
                category_offsets[expired + 1],
            ):
                category = int(category_ids[entry])
                amount = int(category_counts[entry])
                old = int(rolling_counts[category])
                rolling_nlogn -= _nlogn(old)
                new = old - amount
                rolling_counts[category] = new
                rolling_nlogn += _nlogn(new)
                rolling_total -= amount

        current_session_count += 1
        previous_time = int(times_ms[block])

    return (
        ema_output,
        entropy_output,
        previous_session_count,
        intersession_gap,
    )


@nb.njit(cache=True, nogil=True)
def compute_pre_group_ema(
    user_ids: np.ndarray,
    entity_ids: np.ndarray,
    signals: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Lagged EMA for rows sorted by ``(user_id, entity_id, block)``."""
    output = np.zeros(len(user_ids), dtype=np.float32)
    current_user = -1
    current_entity = -1
    state = 0.0
    initialized = False
    for index in range(len(user_ids)):
        user = int(user_ids[index])
        entity = int(entity_ids[index])
        if (
            index == 0
            or user != current_user
            or entity != current_entity
        ):
            current_user = user
            current_entity = entity
            state = 0.0
            initialized = False
        if initialized:
            output[index] = state
        value = signals[index]
        if math.isfinite(value):
            if initialized:
                state = alpha * value + (1.0 - alpha) * state
            else:
                state = value
                initialized = True
    return output


@nb.njit(cache=True, nogil=True)
def compute_author_window_start_blocks(
    user_ids: np.ndarray,
    block_row_counts: np.ndarray,
    window_recommendations: int,
) -> np.ndarray:
    """Earliest complete block in each pre-block recommendation window."""
    starts = np.zeros(len(user_ids), dtype=np.int64)
    current_user = -1
    left = 0
    prior_rows_in_window = 0
    for block in range(len(user_ids)):
        user = int(user_ids[block])
        if block == 0 or user != current_user:
            current_user = user
            left = block
            prior_rows_in_window = 0
        else:
            prior_rows_in_window += int(block_row_counts[block - 1])
            while (
                left < block
                and prior_rows_in_window - int(block_row_counts[left])
                >= window_recommendations
            ):
                prior_rows_in_window -= int(block_row_counts[left])
                left += 1
        starts[block] = left
    return starts


def _make_row_signals(frame: pl.DataFrame) -> pl.DataFrame:
    """Add per-row signals used by the history features: positive play, valid duration, watch ratio, completion and
    explicit actions.
    """
    positive = (
        pl.col("play_time_ms").is_finite()
        & (pl.col("play_time_ms") > 0)
    )
    valid_duration = (
        pl.col("duration_ms").is_finite()
        & (pl.col("duration_ms") > 0)
    )
    active = pl.any_horizontal(
        [
            pl.col(column).fill_null(0) == 1
            for column in [
                "is_like",
                "is_follow",
                "is_comment",
                "is_forward",
                "is_profile_enter",
            ]
        ]
    ).cast(pl.Float64)
    return frame.with_columns(
        [
            positive.cast(pl.Float64).alias("_sig_any_watch"),
            pl.when(positive & valid_duration)
            .then(
                (pl.col("play_time_ms") / pl.col("duration_ms")).clip(
                    0.0, 3.0
                )
            )
            .otherwise(None)
            .cast(pl.Float64)
            .alias("_sig_watch_ratio"),
            pl.when(
                positive
                & (pl.col("mask_y_complete") == 1)
            )
            .then(pl.col("y_complete"))
            .otherwise(None)
            .cast(pl.Float64)
            .alias("_sig_complete"),
            pl.when(positive & pl.col("y_long_view").is_not_null())
            .then(pl.col("y_long_view"))
            .otherwise(None)
            .cast(pl.Float64)
            .alias("_sig_long_view"),
            pl.when(
                positive
                & (pl.col("mask_y_rewatch") == 1)
            )
            .then(pl.col("y_rewatch"))
            .otherwise(None)
            .cast(pl.Float64)
            .alias("_sig_rewatch"),
            pl.when(
                positive
                & (pl.col("mask_y_short_view") == 1)
            )
            .then(pl.col("y_short_view"))
            .otherwise(None)
            .cast(pl.Float64)
            .alias("_sig_short_view"),
            pl.when(positive)
            .then(active)
            .otherwise(None)
            .cast(pl.Float64)
            .alias("_sig_active_engagement"),
        ]
    )


SIGNAL_COLUMNS = [
    "_sig_any_watch",
    "_sig_watch_ratio",
    "_sig_complete",
    "_sig_long_view",
    "_sig_rewatch",
    "_sig_short_view",
    "_sig_active_engagement",
]


def _add_block_ids(frame: pl.DataFrame) -> pl.DataFrame:
    """Number each user's timestamp blocks: consecutive rows with the same user and time share a block id."""
    users = frame["user_id"].to_numpy()
    times = frame["time_ms"].to_numpy()
    new_block = np.ones(frame.height, dtype=np.bool_)
    if frame.height > 1:
        new_block[1:] = (users[1:] != users[:-1]) | (
            times[1:] != times[:-1]
        )
    block_ids = np.cumsum(new_block, dtype=np.int64) - 1
    return frame.with_columns(
        pl.Series("_block_id", block_ids, dtype=pl.Int64)
    )


def _history_order_is_sorted(frame: pl.DataFrame) -> bool:
    """Return True if rows are sorted by user, time and static_row_index."""
    if frame.height < 2:
        return True
    users = frame["user_id"].to_numpy()
    times = frame["time_ms"].to_numpy()
    indices = frame["static_row_index"].to_numpy()
    return not np.any(
        (users[1:] < users[:-1])
        | (
            (users[1:] == users[:-1])
            & (
                (times[1:] < times[:-1])
                | (
                    (times[1:] == times[:-1])
                    & (indices[1:] < indices[:-1])
                )
            )
        )
    )


def _pair_history_table(
    pair_table: pl.DataFrame,
    entity_column: str,
    minimum_history_blocks: np.ndarray | None,
    *,
    include_ema: bool,
    alpha: float,
) -> pl.DataFrame:
    """For each block and entity (author or category), compute history from strictly earlier blocks only.

    Returns, per (block, entity): whether the user has seen the entity before, the recency of the last exposure and,
    with `include_ema`, exponential moving averages (smoothing `alpha`) of the entity's past signals.
    """
    if pair_table.is_empty():
        columns: dict[str, pl.Series] = {
            "_block_id": pl.Series([], dtype=pl.Int64),
            entity_column: pl.Series([], dtype=pl.Int32),
            "_has_history": pl.Series([], dtype=pl.Int8),
            "_recency": pl.Series([], dtype=pl.Float32),
        }
        if include_ema:
            columns["_pre_ema"] = pl.Series([], dtype=pl.Float32)
        return pl.DataFrame(columns)

    ordered = pair_table.sort(
        ["user_id", entity_column, "_block_id"]
    )
    users = ordered["user_id"].to_numpy().astype(np.int64, copy=False)
    entities = ordered[entity_column].to_numpy().astype(
        np.int64, copy=False
    )
    blocks = ordered["_block_id"].to_numpy().astype(np.int64, copy=False)
    times = ordered["time_ms"].to_numpy().astype(np.int64, copy=False)

    same_previous = np.zeros(len(ordered), dtype=np.bool_)
    if len(ordered) > 1:
        same_previous[1:] = (users[1:] == users[:-1]) & (
            entities[1:] == entities[:-1]
        )
    previous_blocks = np.full(len(ordered), -1, dtype=np.int64)
    previous_times = np.zeros(len(ordered), dtype=np.int64)
    previous_blocks[1:] = blocks[:-1]
    previous_times[1:] = times[:-1]
    if minimum_history_blocks is None:
        within_window = same_previous
    else:
        within_window = same_previous & (
            previous_blocks >= minimum_history_blocks[blocks]
        )
    recency = np.zeros(len(ordered), dtype=np.float32)
    valid_gap = within_window & (times >= previous_times)
    recency[valid_gap] = np.log1p(
        (times[valid_gap] - previous_times[valid_gap])
        / 3_600_000.0
    ).astype(np.float32)

    result = ordered.select(["_block_id", entity_column]).with_columns(
        [
            pl.Series(
                "_has_history",
                within_window.astype(np.int8),
                dtype=pl.Int8,
            ),
            pl.Series("_recency", recency, dtype=pl.Float32),
        ]
    )
    if include_ema:
        signals = ordered["_pair_signal"].to_numpy().astype(
            np.float64, copy=False
        )
        pre_ema = compute_pre_group_ema(
            users, entities, signals, alpha
        )
        result = result.with_columns(
            pl.Series("_pre_ema", pre_ema, dtype=pl.Float32)
        )
    return result


def _validate_history_frame(
    result: pl.DataFrame,
    expected_rows: int,
    expected_users: int,
) -> dict[str, Any]:
    """Check a finished history shard (row and user counts, unique row keys, finite values, valid ranges).

    Returns:
        An audit dict of the checks.
    """
    if result.height != expected_rows:
        raise AssertionError(
            f"History result has {result.height:,}; expected {expected_rows:,}"
        )
    if result["user_id"].n_unique() != expected_users:
        raise AssertionError("History result user count is incorrect")
    if result.select(pl.struct(["source_file", "source_row_index"]).n_unique()).item() != result.height:
        raise AssertionError("History output row keys are not unique")
    if result.select(
        pl.struct(RECOMMENDATION_KEY_COLUMNS).n_unique()
    ).item() != result.height:
        raise AssertionError(
            "History output recommendation keys are not canonical"
        )
    for feature in FLOAT_FEATURES:
        values = result[feature].to_numpy()
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite history feature: {feature}")
    for feature in BINARY_FEATURES:
        values = result[feature].to_numpy()
        if not np.isin(values, [0, 1]).all():
            raise ValueError(f"Invalid binary history feature: {feature}")
    if (result["hist_prev_session_request_count"] < 0).any():
        raise ValueError("Negative previous-session request count")

    # All user-level and session histories must be identical within a block.
    same_block_features = [
        *USER_EMA_FEATURES,
        "hist_cat_entropy_l2",
        *SESSION_FEATURES,
    ]
    block_max_unique = (
        result.group_by(["user_id", "time_ms"])
        .agg(
            [
                pl.col(feature).n_unique().alias(feature)
                for feature in same_block_features
            ]
        )
        .select(
            [
                pl.col(feature).max().alias(feature)
                for feature in same_block_features
            ]
        )
        .row(0)
    )
    if max(block_max_unique) != 1:
        raise AssertionError(
            "Rows in the same request block received different user histories"
        )

    first_blocks = (
        result.sort(["user_id", "time_ms"])
        .group_by("user_id", maintain_order=True)
        .first()
    )
    first_zero_features = [
        *USER_EMA_FEATURES,
        "hist_cat_entropy_l2",
        *SESSION_FEATURES,
    ]
    for feature in first_zero_features:
        if not np.allclose(first_blocks[feature].to_numpy(), 0):
            raise AssertionError(
                f"First observed user block is nonzero for {feature}"
            )
    return {
        "rows": result.height,
        "users": result["user_id"].n_unique(),
        "blocks": result.select(
            pl.struct(["user_id", "time_ms"]).n_unique()
        ).item(),
        "positive_watch_rows": int(
            result["_positive_watch_for_audit"].sum()
        )
        if "_positive_watch_for_audit" in result.columns
        else None,
    }


def process_history_shard(
    input_path: Path,
    output_path: Path,
    config: HistoryConfig,
    expected_rows: int,
    expected_users: int,
) -> dict[str, Any]:
    """Sort one complete-user shard and construct all fifteen histories."""
    started = time()
    frame = pl.read_parquet(input_path)
    if frame.height != expected_rows:
        raise AssertionError(
            f"{input_path.name} has {frame.height:,}; "
            f"expected {expected_rows:,}"
        )
    if frame.select(
        pl.struct(RECOMMENDATION_KEY_COLUMNS).n_unique()
    ).item() != frame.height:
        raise AssertionError(
            f"{input_path.name} contains noncanonical recommendation keys"
        )
    if not _history_order_is_sorted(frame):
        frame = frame.sort(
            ["user_id", "time_ms", "static_row_index"],
            maintain_order=True,
        )
    frame = _make_row_signals(frame)
    frame = _add_block_ids(frame)

    block_table = (
        frame.group_by("_block_id", maintain_order=True)
        .agg(
            [
                pl.col("user_id").first().alias("user_id"),
                pl.col("time_ms").first().alias("time_ms"),
                *[
                    pl.col(column).mean().alias(column)
                    for column in SIGNAL_COLUMNS
                ],
                pl.len().cast(pl.Int32).alias("_block_row_count"),
            ]
        )
    )
    n_blocks = block_table.height
    expected_block_ids = np.arange(n_blocks, dtype=np.int64)
    if not np.array_equal(
        block_table["_block_id"].to_numpy(), expected_block_ids
    ):
        raise AssertionError("Block IDs are not dense and ordered")

    category_entries = (
        frame.filter(pl.col("i_cat_level2_id") > 0)
        .group_by(["_block_id", "i_cat_level2_id"])
        .agg(pl.len().alias("_count"))
        .sort(["_block_id", "i_cat_level2_id"])
    )
    entry_blocks = category_entries["_block_id"].to_numpy().astype(
        np.int64, copy=False
    )
    entries_per_block = np.bincount(
        entry_blocks, minlength=n_blocks
    ).astype(np.int64)
    category_offsets = np.empty(n_blocks + 1, dtype=np.int64)
    category_offsets[0] = 0
    np.cumsum(entries_per_block, out=category_offsets[1:])
    category_ids = category_entries["i_cat_level2_id"].to_numpy().astype(
        np.int32, copy=False
    )
    category_counts = category_entries["_count"].to_numpy().astype(
        np.int32, copy=False
    )
    category_cardinality = (
        int(frame["i_cat_level2_id"].max()) + 1
        if frame.height
        else 1
    )

    signals = block_table.select(SIGNAL_COLUMNS).to_numpy().astype(
        np.float64, copy=False
    )
    (
        ema_output,
        entropy_output,
        previous_session_count,
        intersession_gap,
    ) = compute_block_histories(
        block_table["user_id"].to_numpy().astype(np.int64, copy=False),
        block_table["time_ms"].to_numpy().astype(np.int64, copy=False),
        signals,
        category_offsets,
        category_ids,
        category_counts,
        category_cardinality,
        config.alpha,
        config.entropy_window_blocks,
        config.session_gap_ms,
    )
    block_history = block_table.select(["_block_id"]).with_columns(
        [
            *[
                pl.Series(feature, ema_output[:, index], dtype=pl.Float32)
                for index, feature in enumerate(USER_EMA_FEATURES)
            ],
            pl.Series(
                "hist_cat_entropy_l2",
                entropy_output,
                dtype=pl.Float32,
            ),
            pl.Series(
                "hist_prev_session_request_count",
                previous_session_count,
                dtype=pl.Int32,
            ),
            pl.Series(
                "hist_intersession_gap_hours",
                intersession_gap,
                dtype=pl.Float32,
            ),
        ]
    )
    cat_pair_blocks = (
        frame.filter(pl.col("i_cat_level1_id") > 0)
        .group_by(
            [
                "_block_id",
                "user_id",
                "time_ms",
                "i_cat_level1_id",
            ]
        )
        .agg(pl.col("_sig_long_view").mean().alias("_pair_signal"))
    )
    cat_history = _pair_history_table(
        cat_pair_blocks,
        "i_cat_level1_id",
        None,
        include_ema=True,
        alpha=config.alpha,
    ).rename(
        {
            "_has_history": "hist_has_cat1_history",
            "_recency": "hist_cat1_recency",
            "_pre_ema": "hist_user_cat1_ema_long_view",
        }
    )

    author_pair_blocks = (
        frame.filter(pl.col("i_author_id") > 0)
        .select(
            ["_block_id", "user_id", "time_ms", "i_author_id"]
        )
        .unique(
            subset=["_block_id", "i_author_id"],
            maintain_order=False,
        )
    )
    author_history = _pair_history_table(
        author_pair_blocks,
        "i_author_id",
        compute_author_window_start_blocks(
            block_table["user_id"].to_numpy().astype(
                np.int64, copy=False
            ),
            block_table["_block_row_count"].to_numpy().astype(
                np.int64, copy=False
            ),
            config.author_window_recommendations,
        ),
        include_ema=False,
        alpha=config.alpha,
    ).rename(
        {
            "_has_history": "hist_has_author_history",
            "_recency": "hist_author_recency",
        }
    )

    result = (
        frame.select(
            [
                *ROW_KEY_COLUMNS,
                "_block_id",
                "i_cat_level1_id",
                "i_author_id",
            ]
        )
        .join(block_history, on="_block_id", how="left")
        .join(
            cat_history,
            on=["_block_id", "i_cat_level1_id"],
            how="left",
        )
        .join(
            author_history,
            on=["_block_id", "i_author_id"],
            how="left",
        )
        .with_columns(
            [
                pl.col("hist_user_cat1_ema_long_view")
                .fill_null(0)
                .cast(pl.Float32),
                pl.col("hist_has_cat1_history")
                .fill_null(0)
                .cast(pl.Int8),
                pl.col("hist_cat1_recency")
                .fill_null(0)
                .cast(pl.Float32),
                pl.col("hist_has_author_history")
                .fill_null(0)
                .cast(pl.Int8),
                pl.col("hist_author_recency")
                .fill_null(0)
                .cast(pl.Float32),
            ]
        )
        .select(OUTPUT_COLUMNS)
        .sort("static_row_index")
    )

    audit = _validate_history_frame(
        result, expected_rows, expected_users
    )
    temporary = output_path.with_name(
        output_path.name + f".inprogress.{os.getpid()}"
    )
    result.write_parquet(
        temporary,
        compression=config.compression,
        row_group_size=config.output_row_group_rows,
        statistics=True,
    )
    metadata = pq.ParquetFile(temporary).metadata
    if metadata.num_rows != expected_rows:
        raise AssertionError("Temporary history shard row count is incorrect")
    os.replace(temporary, output_path)
    audit.update(
        {
            "input": str(input_path),
            "output": str(output_path),
            "size_mib": output_path.stat().st_size / 2**20,
            "seconds": time() - started,
        }
    )
    return audit


def _validate_existing_part(
    path: Path, expected_rows: int
) -> dict[str, Any] | None:
    """Return the audit of an existing output part if it can be opened and has the expected rows; otherwise None."""
    if not path.is_file():
        return None
    try:
        parquet_file = pq.ParquetFile(path)
    except Exception:
        return None
    if (
        parquet_file.metadata.num_rows != expected_rows
        or parquet_file.schema_arrow.names != OUTPUT_COLUMNS
    ):
        return None
    return {
        "rows": expected_rows,
        "users": None,
        "blocks": None,
        "input": None,
        "output": str(path),
        "size_mib": path.stat().st_size / 2**20,
        "seconds": 0.0,
        "reused": True,
    }


def run_contract_tests() -> dict[str, str]:
    """Run deterministic tests for every corrected history boundary rule."""
    rows: list[dict[str, Any]] = []

    def event_row(
        static_row_index: int,
        time_ms: int,
        video_id: int,
        *,
        play_time_ms: float = 10.0,
    ) -> dict[str, Any]:
        """Return one synthetic interaction row for the contract tests."""
        return {
            "static_row_index": static_row_index,
            "source_file": f"source-{static_row_index}",
            "source_row_index": static_row_index,
            "user_id": 1,
            "video_id": video_id,
            "time_ms": time_ms,
            "play_time_ms": play_time_ms,
            "duration_ms": 20.0,
            "y_complete": 0,
            "y_long_view": 1,
            "y_rewatch": 0,
            "y_short_view": 0,
            "mask_y_complete": 1,
            "mask_y_rewatch": 1,
            "mask_y_short_view": 1,
            "is_like": 0,
            "is_follow": 0,
            "is_comment": 0,
            "is_forward": 0,
            "is_profile_enter": 0,
            "i_author_id": 11,
            "i_cat_level1_id": 7,
            "i_cat_level2_id": 9,
        }

    # One consistent duplicate key collapses; one behavior conflict disappears.
    rows.extend(
        [
            event_row(0, 100, 10),
            event_row(1, 100, 10),
            event_row(2, 200, 20, play_time_ms=4.0),
            event_row(3, 200, 20, play_time_ms=5.0),
            event_row(4, 300, 30),
        ]
    )
    canonical, duplicate_audit, _ = _canonicalize_recommendations(
        pl.DataFrame(rows)
    )
    assert canonical.height == 2
    assert canonical["static_row_index"].to_list() == [0, 4]
    assert duplicate_audit["duplicate_key_groups"] == 2
    assert duplicate_audit["conflicting_key_groups"] == 1

    # Category history remains available after more than 100 intervening blocks.
    cat_pairs = pl.DataFrame(
        {
            "_block_id": [0, 102],
            "user_id": [1, 1],
            "time_ms": [0, 102_000],
            "i_cat_level1_id": [7, 7],
            "_pair_signal": [0.25, 0.9],
        }
    )
    cat_history = _pair_history_table(
        cat_pairs,
        "i_cat_level1_id",
        None,
        include_ema=True,
        alpha=0.1,
    ).sort("_block_id")
    assert cat_history["_has_history"].to_list() == [0, 1]
    assert np.allclose(cat_history["_pre_ema"].to_numpy(), [0.0, 0.25])

    # If the 100-row boundary falls inside a block, retain the entire block.
    user_ids = np.array([1, 1, 1], dtype=np.int64)
    retained_boundary = compute_author_window_start_blocks(
        user_ids,
        np.array([3, 98, 1], dtype=np.int64),
        100,
    )
    exact_boundary = compute_author_window_start_blocks(
        user_ids,
        np.array([3, 100, 1], dtype=np.int64),
        100,
    )
    assert retained_boundary.tolist() == [0, 0, 0]
    assert exact_boundary.tolist() == [0, 0, 1]
    author_pairs = pl.DataFrame(
        {
            "_block_id": [0, 2],
            "user_id": [1, 1],
            "time_ms": [0, 2_000],
            "i_author_id": [11, 11],
        }
    )
    retained_author = _pair_history_table(
        author_pairs,
        "i_author_id",
        retained_boundary,
        include_ema=False,
        alpha=0.1,
    ).sort("_block_id")
    excluded_author = _pair_history_table(
        author_pairs,
        "i_author_id",
        exact_boundary,
        include_ema=False,
        alpha=0.1,
    ).sort("_block_id")
    assert retained_author["_has_history"].to_list() == [0, 1]
    assert excluded_author["_has_history"].to_list() == [0, 0]

    # User states are emitted before the current complete block is updated.
    user_ema, _, _, _ = compute_block_histories(
        np.array([1, 1], dtype=np.int64),
        np.array([0, 1_000], dtype=np.int64),
        np.array([[0.25], [0.9]], dtype=np.float64),
        np.array([0, 0, 0], dtype=np.int64),
        np.array([], dtype=np.int32),
        np.array([], dtype=np.int32),
        1,
        0.1,
        30,
        600_000,
    )
    assert np.allclose(user_ema[:, 0], [0.0, 0.25])

    return {
        "duplicate_policy": "passed",
        "unbounded_category_history": "passed",
        "author_100_recommendation_boundary": "passed",
        "complete_block_retention": "passed",
        "strict_pre_block_updates": "passed",
    }


def run_preperiod_history(config: HistoryConfig) -> dict[str, Any]:
    """Construct the complete eligible-user pre-period history dataset."""
    config.validate()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    started = time()

    eligible = pl.read_parquet(config.eligible_users_path).sort("user_id")
    required_eligible_columns = {
        "user_id",
        "pretraining_rows",
        "n_distinct_blocks",
        "n_distinct_positive_interactions",
    }
    if not required_eligible_columns.issubset(eligible.columns):
        raise ValueError(
            "Eligible-user artifact does not have the expected audit columns"
        )
    if config.sample_users:
        eligible = eligible.head(config.sample_users)
    raw_expected_rows = int(eligible["pretraining_rows"].sum())
    user_to_shard, assignment_df, planned_loads = _balanced_user_shards(
        eligible, config.n_shards
    )
    shard_count = len(planned_loads)
    fingerprint = _fingerprint(config, eligible)

    config_path = config.output_dir / "history_config.json"
    if config_path.is_file():
        prior = json.loads(config_path.read_text(encoding="utf-8"))
        if prior.get("fingerprint") != fingerprint:
            raise ValueError(
                "Output directory contains a different history configuration. "
                "Choose a new KUAIRAND_HISTORY_OUTPUT_DIR."
            )
    print(
        f"Selected users: {eligible.height:,}; raw stored rows: "
        f"{raw_expected_rows:,}; shards: {shard_count}"
    )
    print(
        f"Planned shard rows: min={min(planned_loads):,}, "
        f"max={max(planned_loads):,}"
    )

    (
        shard_dir,
        rows_by_shard,
        blocks_by_shard,
        canonical_user_counts,
        canonicalization_audit,
    ) = build_input_shards(
        config,
        eligible,
        user_to_shard,
        assignment_df,
        fingerprint,
    )
    expected_rows = sum(rows_by_shard)
    expected_blocks = sum(blocks_by_shard)
    assignment_output = (
        assignment_df.rename({"expected_rows": "raw_expected_rows"})
        .join(
            canonical_user_counts,
            on=["user_id", "shard_id"],
            how="left",
        )
        .with_columns(
            [
                pl.col("canonical_rows").fill_null(0),
                pl.col("canonical_blocks").fill_null(0),
            ]
        )
    )
    assignment_path = config.output_dir / "user_shard_assignment.parquet"
    assignment_output.write_parquet(
        assignment_path, compression=config.compression
    )
    current_config = {
        **_json_ready_config(config),
        "fingerprint": fingerprint,
        "selected_user_count": eligible.height,
        "raw_selected_rows": raw_expected_rows,
        "expected_rows_after_canonicalization": expected_rows,
        "expected_blocks_after_canonicalization": expected_blocks,
        "canonicalization_audit": canonicalization_audit,
        "history_features": HISTORY_FEATURES,
    }
    if config_path.is_file():
        prior = json.loads(config_path.read_text(encoding="utf-8"))
        if prior != current_config:
            raise ValueError(
                "Saved history configuration does not match the canonical "
                "input counts. Choose a new KUAIRAND_HISTORY_OUTPUT_DIR."
            )
    else:
        config_path.write_text(
            json.dumps(current_config, indent=2) + "\n",
            encoding="utf-8",
        )
    print(
        f"Canonical modeling input: {expected_rows:,} rows and "
        f"{expected_blocks:,} request blocks"
    )
    parts_dir = config.output_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    users_by_shard = (
        assignment_output.filter(pl.col("canonical_rows") > 0)
        .group_by("shard_id")
        .agg(pl.len().alias("users"))
        .sort("shard_id")["users"]
        .to_list()
    )

    results: list[dict[str, Any]] = []
    for shard in range(shard_count):
        input_path = shard_dir / f"part-{shard:05d}.parquet"
        output_path = parts_dir / f"part-{shard:05d}.parquet"
        reused = None
        if not config.overwrite_parts:
            reused = _validate_existing_part(
                output_path, rows_by_shard[shard]
            )
        if reused is not None:
            print(
                f"[history shard {shard + 1}/{shard_count}] reused "
                f"{rows_by_shard[shard]:,} rows"
            )
            results.append(reused)
            continue
        print(
            f"[history shard {shard + 1}/{shard_count}] START "
            f"{rows_by_shard[shard]:,} rows"
        )
        result = process_history_shard(
            input_path,
            output_path,
            config,
            rows_by_shard[shard],
            int(users_by_shard[shard]),
        )
        print(
            f"[history shard {shard + 1}/{shard_count}] DONE "
            f"{result['blocks']:,} blocks in {result['seconds']:.1f}s"
        )
        results.append(result)

    total_rows = sum(int(result["rows"]) for result in results)
    if total_rows != expected_rows:
        raise AssertionError(
            f"History parts contain {total_rows:,}; expected {expected_rows:,}"
        )
    part_paths = sorted(parts_dir.glob("part-*.parquet"))
    if len(part_paths) != shard_count:
        raise AssertionError("History output part count is incorrect")
    schemas = [pq.ParquetFile(path).schema_arrow for path in part_paths]
    if any(schema != schemas[0] for schema in schemas[1:]):
        raise AssertionError("History part schemas differ")
    if schemas[0].names != OUTPUT_COLUMNS:
        raise AssertionError("History output schema differs from contract")

    schema_payload = {
        "dataset": "KuaiRand-27K",
        "period": "April 8-21 pre-randomization only",
        "scope": (
            f"canonical rows belonging to the {eligible.height:,} "
            "already-selected eligible users"
        ),
        "code_version": CODE_VERSION,
        "row_key_columns": ROW_KEY_COLUMNS,
        "history_feature_columns_in_order": HISTORY_FEATURES,
        "float_features": FLOAT_FEATURES,
        "binary_features": BINARY_FEATURES,
        "integer_features": INTEGER_FEATURES,
        "block_definition": ["user_id", "time_ms"],
        "strictly_pre_block": True,
        "recommendation_key_columns": RECOMMENDATION_KEY_COLUMNS,
        "duplicate_policy": {
            "consistent_copies": (
                "keep the smallest static_row_index"
            ),
            "conflicting_copies": "drop the entire recommendation key",
            "fields_required_to_agree": CANONICAL_EVENT_COLUMNS,
        },
        "alpha": config.alpha,
        "positive_only_ema_features": USER_EMA_FEATURES[1:],
        "all_exposure_ema_features": [USER_EMA_FEATURES[0]],
        "category_exposure_history": "all earlier request blocks",
        "category_recency_reference": (
            "most recent earlier block with the same level-1 category"
        ),
        "author_window_recommendations": (
            config.author_window_recommendations
        ),
        "author_window_boundary_rule": (
            "expand backward to retain the complete boundary block"
        ),
        "entropy_window_blocks": config.entropy_window_blocks,
        "session_gap_minutes_strictly_greater_than": (
            config.session_gap_minutes
        ),
        "parts_glob": str(parts_dir / "part-*.parquet"),
    }
    (config.output_dir / "history_schema.json").write_text(
        json.dumps(schema_payload, indent=2) + "\n",
        encoding="utf-8",
    )

    summary = {
        "status": "complete",
        "config": current_config,
        "raw_selected_rows": raw_expected_rows,
        "expected_rows": expected_rows,
        "written_rows": total_rows,
        "expected_blocks": expected_blocks,
        "canonicalization_audit": canonicalization_audit,
        "part_count": shard_count,
        "part_results": results,
        "seconds": time() - started,
        "parts_glob": str(parts_dir / "part-*.parquet"),
    }
    (config.output_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(
        f"PASS: wrote {total_rows:,} pre-period rows with "
        f"{len(HISTORY_FEATURES)} block-safe history features in "
        f"{summary['seconds'] / 60:.1f} minutes"
    )
    return summary


__all__ = [
    "AUTHOR_FEATURES",
    "BINARY_FEATURES",
    "CANONICAL_EVENT_COLUMNS",
    "CATEGORY_FEATURES",
    "FLOAT_FEATURES",
    "HISTORY_FEATURES",
    "HistoryConfig",
    "INTEGER_FEATURES",
    "OUTPUT_COLUMNS",
    "ROW_KEY_COLUMNS",
    "RECOMMENDATION_KEY_COLUMNS",
    "SESSION_FEATURES",
    "USER_EMA_FEATURES",
    "config_from_environment",
    "locate_project_root",
    "process_history_shard",
    "run_contract_tests",
    "run_preperiod_history",
]
