"""Construct serving-safe Notebook 12 features for post-period random rows.

The output contains the exact 94 raw model inputs expected by the final
Notebook 11 EU predictor.  Static item/user features are taken from Notebook
02.  The fifteen history features are recomputed on the complete chronological
April 8--May 8 stream, using only earlier timestamp blocks.  Context follows
Notebook 04's fixed UTC+8 contract.  K=2000 category beliefs are measured
immediately before each session, so the current session is excluded in full.

Only released random-source rows with finite positive play and a known level-1
category are model-ready.  Positive-play unknown-category rows are retained in
an explicit exclusion artifact because their known-category belief rank is not
defined and the EU predictor was not trained on them.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numba as nb
import numpy as np
import polars as pl
import pyarrow.parquet as pq

from kuairand_eu_mlp import (
    BELIEF_CATEGORY_COUNT,
    BELIEF_FEATURE_COLUMNS,
    BELIEF_PROBABILITY_COLUMNS,
    KNOWN_CATEGORY_COUNT,
)
from kuairand_preperiod_context import construct_context_arrays
from kuairand_preperiod_history import (
    AUTHOR_FEATURES,
    BINARY_FEATURES as HISTORY_BINARY_FEATURES,
    CANONICAL_EVENT_COLUMNS,
    CATEGORY_FEATURES,
    HISTORY_FEATURES,
    INTEGER_FEATURES as HISTORY_INTEGER_FEATURES,
    RECOMMENDATION_KEY_COLUMNS,
    SIGNAL_COLUMNS,
    SESSION_FEATURES,
    USER_EMA_FEATURES,
    _add_block_ids,
    _canonicalize_recommendations,
    _make_row_signals,
    _pair_history_table,
    compute_author_window_start_blocks,
    compute_block_histories,
    run_contract_tests as run_history_contract_tests,
)


CODE_VERSION = 3
SESSION_GAP_MS = 10 * 60_000
HISTORY_ALPHA = 0.1
AUTHOR_WINDOW_RECOMMENDATIONS = 100
ENTROPY_WINDOW_BLOCKS = 30
BELIEF_WINDOW_K = 2000
BELIEF_ALPHA_PER_CATEGORY = 1.0
SOURCE_INDEX_STRIDE = 250_000_000

SOURCE_RANK = {
    "log_standard_4_08_to_4_21_27k_part1.csv": 0,
    "log_standard_4_08_to_4_21_27k_part2.csv": 1,
    "log_standard_4_22_to_5_08_27k_part1.csv": 2,
    "log_standard_4_22_to_5_08_27k_part2.csv": 3,
    "log_random_4_22_to_5_08_27k.csv": 4,
}

TIMELINE_READ_COLUMNS = [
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
]

OUTPUT_KEY_COLUMNS = [
    "source_file",
    "source_row_index",
    "user_id",
    "video_id",
    "time_ms",
]

OUTCOME_AUDIT_COLUMNS = [
    "play_time_ms",
    "duration_ms",
    "watch_ratio_raw",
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
    "mask_y_complete",
    "mask_y_long_view",
    "mask_y_rewatch",
    "mask_y_short_view",
    "mask_is_like",
    "mask_is_follow",
    "mask_is_comment",
    "mask_is_forward",
    "mask_is_profile_enter",
    "mask_is_hate",
]

AUDIT_FEATURE_COLUMNS = [
    "eu_training_user",
    "within_eu_label_training_support",
    "has_preperiod_history",
    "cold_start_user",
    "preperiod_recommendation_rows",
    "belief_effective_history_rows",
    "timeline_session_ordinal",
]


def locate_project_root() -> Path:
    """Return the project root: the first of the working directory and its parents holding KuaiRand-27K/data and
    processed_data_KuaiRand/.
    """
    origin = Path.cwd().resolve()
    for candidate in (origin, *origin.parents):
        if (
            (candidate / "KuaiRand-27K" / "data").is_dir()
            and (candidate / "processed_data_KuaiRand").is_dir()
        ):
            return candidate
    raise FileNotFoundError("Could not locate the RecSys Research project root")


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


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON file into a dict."""
    return json.loads(path.read_text())


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    """Write a dict as indented JSON through a temporary file, so a crash never leaves a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True))
    os.replace(temporary, path)


def json_fingerprint(value: dict[str, Any]) -> str:
    """Return the first 16 hex digits of the SHA-256 of a dict's canonical JSON, used to detect stale outputs."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def file_contract(path: Path) -> dict[str, Any]:
    """Describe an input file (path, size, modification time, and row count for Parquet) for the run's contract."""
    stat = path.stat()
    result: dict[str, Any] = {
        "path": str(path.resolve()),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    if path.suffix == ".parquet":
        result["rows"] = pq.ParquetFile(path).metadata.num_rows
    return result


@dataclass(frozen=True)
class PostRandomFeatureConfig:
    """Settings for building EU-model features on the post-period random log (inputs, sharding, output format)."""
    project_root: Path
    run_mode: str
    output_root: Path
    n_shards: int = 128
    smoke_users: int = 3
    output_row_group_size: int = 250_000
    compression: str = "snappy"
    overwrite_output: bool = False

    @property
    def processed_root(self) -> Path:
        """Folder of processed data under the project root."""
        return self.project_root / "processed_data_KuaiRand"

    @property
    def preperiod_targets_path(self) -> Path:
        """Cleaned pre-period interactions (April 8-21) from Notebook 01."""
        return self.processed_root / "kuairand_pretraining_targets.parquet"

    @property
    def postperiod_targets_path(self) -> Path:
        """Cleaned post-period interactions (from April 22), including the random log."""
        return self.processed_root / "kuairand_post_randomization_targets.parquet"

    @property
    def random_static_path(self) -> Path:
        """Static user and video features of the random-log rows."""
        return self.processed_root / "kuairand_post_random_static_features.parquet"

    @property
    def preprocessing_path(self) -> Path:
        """Frozen preprocessing (vocabularies and scalers) fitted on the pre-period training users."""
        return self.processed_root / "kuairand_static_preprocessing_eligible_train.pkl"

    @property
    def metadata_cache_root(self) -> Path:
        """Memory-mapped video metadata (author and category ids indexed by video id)."""
        return self.processed_root / "kuairand_video_metadata_memmap_v2"

    @property
    def eu_model_root(self) -> Path:
        """Trained EU-prediction model whose feature contract the features must follow."""
        return self.processed_root / "kuairand_eu_prediction_mlp_v1_75epochs"

    @property
    def eu_parameter_path(self) -> Path:
        """Structural utility parameters per user and category."""
        return (
            self.processed_root
            / "kuairand_structural_eu_em_canonical_v3"
            / "user_category_utility_parameters.parquet"
        )

    @property
    def parts_root(self) -> Path:
        """Folder of output feature parts, one per user shard."""
        return self.output_root / "parts"

    @property
    def audits_root(self) -> Path:
        """Folder of per-part audit JSON files."""
        return self.output_root / "part_audits"

    @property
    def exclusions_path(self) -> Path:
        """Random-log rows dropped because their video has no known level-1 category."""
        return self.output_root / "excluded_positive_unknown_category.parquet"

    @property
    def contract_path(self) -> Path:
        """Construction contract (inputs, rules and fingerprint) of this run."""
        return self.output_root / "feature_construction_contract.json"

    @property
    def manifest_path(self) -> Path:
        """Run summary written when every part is finished."""
        return self.output_root / "run_summary.json"

    def validate(self) -> None:
        """Check the settings (run mode, counts, a safe output folder) and that every input file exists."""
        if self.run_mode not in {"full", "smoke"}:
            raise ValueError("run_mode must be full or smoke")
        if self.n_shards < 1 or self.smoke_users < 1:
            raise ValueError("Shard and smoke-user counts must be positive")
        forbidden_output_roots = {
            self.project_root.resolve(),
            self.processed_root.resolve(),
            Path.home().resolve(),
            Path("/").resolve(),
        }
        if self.output_root.resolve() in forbidden_output_roots:
            raise ValueError(
                "Notebook 12 output_root must be a dedicated subdirectory"
            )
        required = [
            self.preperiod_targets_path,
            self.postperiod_targets_path,
            self.random_static_path,
            self.preprocessing_path,
            self.metadata_cache_root / "manifest.json",
            self.metadata_cache_root / "author_id.npy",
            self.metadata_cache_root / "cat_level1_id.npy",
            self.metadata_cache_root / "cat_level2_id.npy",
            self.eu_model_root / "model" / "model_spec.json",
            self.eu_model_root / "model" / "best_model.pt",
            self.eu_parameter_path,
        ]
        for path in required:
            if not path.exists():
                raise FileNotFoundError(path)

    def public_dict(self) -> dict[str, Any]:
        """Return the settings as a JSON-serializable dict (paths as strings)."""
        value = asdict(self)
        value["project_root"] = str(self.project_root)
        value["output_root"] = str(self.output_root)
        return value


def config_from_environment() -> PostRandomFeatureConfig:
    """Build the configuration from KUAIRAND_12_* environment variables, with full-run defaults."""
    project_root = locate_project_root()
    run_mode = os.getenv("KUAIRAND_12_RUN_MODE", "full").strip().lower()
    default_name = (
        "kuairand_post_random_eu_features_v1_smoke"
        if run_mode == "smoke"
        else "kuairand_post_random_eu_features_v1"
    )
    config = PostRandomFeatureConfig(
        project_root=project_root,
        run_mode=run_mode,
        output_root=Path(
            os.getenv(
                "KUAIRAND_12_OUTPUT_ROOT",
                str(project_root / "processed_data_KuaiRand" / default_name),
            )
        ).expanduser().resolve(),
        n_shards=int(os.getenv("KUAIRAND_12_N_SHARDS", "128")),
        smoke_users=int(os.getenv("KUAIRAND_12_SMOKE_USERS", "3")),
        output_row_group_size=int(
            os.getenv("KUAIRAND_12_ROW_GROUP_SIZE", "250000")
        ),
        compression=os.getenv("KUAIRAND_12_COMPRESSION", "snappy"),
        overwrite_output=_env_bool("KUAIRAND_12_OVERWRITE", False),
    )
    config.validate()
    return config


class VideoHistoryLookup:
    """Look up each video's author and categories and encode them with the frozen training vocabularies."""

    def __init__(self, config: PostRandomFeatureConfig):
        """Load the frozen vocabularies and memory-map the video metadata arrays."""
        with config.preprocessing_path.open("rb") as stream:
            preprocessing = pickle.load(stream)
        root = config.metadata_cache_root
        self.author_raw = np.load(root / "author_id.npy", mmap_mode="r")
        self.cat1_raw = np.load(root / "cat_level1_id.npy", mmap_mode="r")
        self.cat2_raw = np.load(root / "cat_level2_id.npy", mmap_mode="r")
        categorical = preprocessing["categorical"]
        self.author_vocabulary = np.asarray(
            categorical["i_author_id"]["vocabulary"], dtype=np.int64
        )
        self.cat1_vocabulary = np.asarray(
            categorical["i_cat_level1_id"]["vocabulary"], dtype=np.int64
        )
        self.cat2_vocabulary = np.asarray(
            categorical["i_cat_level2_id"]["vocabulary"], dtype=np.int64
        )
        self.catalog_size = len(self.author_raw)

    @staticmethod
    def _encode(raw: np.ndarray, vocabulary: np.ndarray) -> np.ndarray:
        """Encode raw ids as vocabulary position + 1; ids not in the vocabulary get 0."""
        raw = np.asarray(raw, dtype=np.int64)
        position = np.searchsorted(vocabulary, raw)
        safe = np.minimum(position, len(vocabulary) - 1)
        valid = (position < len(vocabulary)) & (vocabulary[safe] == raw)
        encoded = np.zeros(len(raw), dtype=np.int32)
        encoded[valid] = position[valid].astype(np.int32) + 1
        return encoded

    def attach(self, frame: pl.DataFrame) -> pl.DataFrame:
        """Add encoded author and level-1/level-2 category columns for the `video_id` column of `frame`."""
        video = frame["video_id"].to_numpy().astype(np.int64, copy=False)
        valid = (video >= 0) & (video < self.catalog_size)
        safe = np.where(valid, video, 0)
        author_raw = np.where(valid, self.author_raw[safe], -1)
        cat1_raw = np.where(valid, self.cat1_raw[safe], -1)
        cat2_raw = np.where(valid, self.cat2_raw[safe], -1)
        return frame.with_columns(
            [
                pl.Series(
                    "i_author_id",
                    self._encode(author_raw, self.author_vocabulary),
                    dtype=pl.Int32,
                ),
                pl.Series(
                    "i_cat_level1_id",
                    self._encode(cat1_raw, self.cat1_vocabulary),
                    dtype=pl.Int32,
                ),
                pl.Series(
                    "i_cat_level2_id",
                    self._encode(cat2_raw, self.cat2_vocabulary),
                    dtype=pl.Int32,
                ),
            ]
        )


def load_model_feature_contract(
    config: PostRandomFeatureConfig,
) -> dict[str, Any]:
    """Load the EU model's feature contract and check that it has 94 inputs and encoder dimension 293."""
    spec = read_json(config.eu_model_root / "model" / "model_spec.json")
    contract = spec["feature_contract"]
    if contract["logical_feature_count"] != 94:
        raise AssertionError("Notebook 12 requires the 94-feature EU model")
    if contract["encoder_output_dimension"] != 293:
        raise AssertionError("Unexpected EU encoder dimension")
    if len(model_feature_columns(contract)) != 94:
        raise AssertionError("EU model contract does not contain 94 unique inputs")
    return contract


def model_feature_columns(contract: dict[str, Any]) -> list[str]:
    """List every input column of a feature contract once, in contract order."""
    return list(
        dict.fromkeys(
            list(contract["continuous_features"])
            + list(contract["binary_features"])
            + list(contract["one_hot_features"])
            + list(contract["embedding_features"])
        )
    )


def _source_contract(config: PostRandomFeatureConfig) -> dict[str, Any]:
    """Describe every input (files, metadata cache, EU model, structural parameters) for the run's fingerprint."""
    model_spec = read_json(config.eu_model_root / "model" / "model_spec.json")
    metadata_manifest = read_json(config.metadata_cache_root / "manifest.json")
    return {
        "preperiod_targets": file_contract(config.preperiod_targets_path),
        "postperiod_targets": file_contract(config.postperiod_targets_path),
        "post_random_static": file_contract(config.random_static_path),
        "static_preprocessing": file_contract(config.preprocessing_path),
        "video_metadata": {
            "cache_version": metadata_manifest["cache_version"],
            "manifest": file_contract(
                config.metadata_cache_root / "manifest.json"
            ),
            "author_id": file_contract(
                config.metadata_cache_root / "author_id.npy"
            ),
            "cat_level1_id": file_contract(
                config.metadata_cache_root / "cat_level1_id.npy"
            ),
            "cat_level2_id": file_contract(
                config.metadata_cache_root / "cat_level2_id.npy"
            ),
        },
        "eu_training_fingerprint": model_spec["training_fingerprint"],
        "eu_feature_contract_fingerprint": json_fingerprint(
            model_spec["feature_contract"]
        ),
    }


def construction_contract(
    config: PostRandomFeatureConfig,
    feature_contract: dict[str, Any],
) -> dict[str, Any]:
    """Describe the construction (inputs, row scope, feature rules, sharding) and add its fingerprint."""
    value = {
        "code_version": CODE_VERSION,
        "run_mode": config.run_mode,
        "sources": _source_contract(config),
        "target_scope": (
            "source_kind=random, is_rand=1, finite play_time_ms>0, "
            "known frozen level-1 category"
        ),
        "target_transport_audit": (
            "within_eu_label_training_support=1 iff watch_ratio_raw is "
            "finite and positive; all requested positive-play rows remain "
            "in the feature output"
        ),
        "excluded_scope": (
            "positive-play random rows with unknown frozen level-1 category"
        ),
        "history": {
            "canonical_key": RECOMMENDATION_KEY_COLUMNS,
            "timing": "strictly prior timestamp blocks",
            "all_prior_sources_update_state": True,
            "ema_alpha": HISTORY_ALPHA,
            "author_window_recommendations": AUTHOR_WINDOW_RECOMMENDATIONS,
            "entropy_window_blocks": ENTROPY_WINDOW_BLOCKS,
            "session_gap_ms": SESSION_GAP_MS,
        },
        "belief": {
            "category_count": BELIEF_CATEGORY_COUNT,
            "window_k": BELIEF_WINDOW_K,
            "alpha_per_category": BELIEF_ALPHA_PER_CATEGORY,
            "boundary": "complete timestamp blocks are never split",
            "timing": "pre-session; current session excluded",
        },
        "context": {
            "timezone": "fixed UTC+8",
            "tab_encoding": "raw 0-13 maps to 1-14; otherwise 0",
        },
        "feature_columns": model_feature_columns(feature_contract),
        "logical_feature_count": feature_contract["logical_feature_count"],
        "encoder_output_dimension": feature_contract[
            "encoder_output_dimension"
        ],
        "n_shards_requested": config.n_shards,
        "smoke_users": config.smoke_users if config.run_mode == "smoke" else 0,
    }
    value["fingerprint"] = json_fingerprint(value)
    return value


@nb.njit(cache=True, nogil=True)
def compute_presession_beliefs_for_blocks(
    user_ids: np.ndarray,
    times_ms: np.ndarray,
    block_row_counts: np.ndarray,
    category_offsets: np.ndarray,
    category_ids: np.ndarray,
    category_counts: np.ndarray,
    target_slots: np.ndarray,
    window_k: int,
    alpha_per_category: float,
    session_gap_ms: int,
    category_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Emit beliefs only for requested blocks, before their whole session.

    The state contains complete timestamp blocks from earlier sessions only.
    The shortest suffix containing at least ``window_k`` recommendations is
    used, except that a boundary block is never split.  When fewer than K
    prior-session recommendations exist, all of them are retained.
    """
    n_targets = 0
    for slot in target_slots:
        if slot >= n_targets:
            n_targets = int(slot) + 1
    # Notebook 07 stores probabilities in float64; Notebook 11 computes rank
    # and entropy from those values before casting probability inputs to
    # float32.  Preserve that order here for exact preprocessing parity.
    output = np.empty((n_targets, category_count), dtype=np.float64)
    effective_rows = np.zeros(n_targets, dtype=np.int32)
    session_ordinals = np.zeros(n_targets, dtype=np.int32)

    counts = np.zeros(category_count, dtype=np.int64)
    current_probabilities = np.empty(category_count, dtype=np.float64)
    current_probabilities[:] = 1.0 / category_count
    current_user = -1
    session_start = 0
    left = 0
    total = 0
    session_ordinal = 0

    for block in range(len(user_ids)):
        user = int(user_ids[block])
        new_user = block == 0 or user != current_user
        if new_user:
            current_user = user
            session_start = block
            left = block
            total = 0
            session_ordinal = 0
            counts[:] = 0
            current_probabilities[:] = 1.0 / category_count
        elif int(times_ms[block]) - int(times_ms[block - 1]) > session_gap_ms:
            # The prior session becomes observable as one indivisible unit.
            for prior_block in range(session_start, block):
                total += int(block_row_counts[prior_block])
                for entry in range(
                    category_offsets[prior_block],
                    category_offsets[prior_block + 1],
                ):
                    counts[int(category_ids[entry])] += int(
                        category_counts[entry]
                    )

            # Keep the shortest complete-block suffix with at least K rows.
            # If total < K the condition never fires and all history remains.
            while (
                left < block
                and total - int(block_row_counts[left]) >= window_k
            ):
                total -= int(block_row_counts[left])
                for entry in range(
                    category_offsets[left], category_offsets[left + 1]
                ):
                    counts[int(category_ids[entry])] -= int(
                        category_counts[entry]
                    )
                left += 1

            session_start = block
            session_ordinal += 1
            denominator = total + alpha_per_category * category_count
            for category in range(category_count):
                current_probabilities[category] = (
                    counts[category] + alpha_per_category
                ) / denominator

        slot = int(target_slots[block])
        if slot >= 0:
            for category in range(category_count):
                output[slot, category] = current_probabilities[category]
            effective_rows[slot] = total
            session_ordinals[slot] = session_ordinal

    return output, effective_rows, session_ordinals


def _iter_user_ids(path: Path, batch_size: int = 2_000_000) -> Iterable[np.ndarray]:
    """Yield the user_id column of a Parquet file in batches, as int64 arrays."""
    parquet_file = pq.ParquetFile(path)
    for batch in parquet_file.iter_batches(
        columns=["user_id"], batch_size=batch_size, use_threads=True
    ):
        yield batch.column(0).to_numpy(zero_copy_only=False).astype(
            np.int64, copy=False
        )


def user_counts(path: Path, minimum_size: int = 0) -> np.ndarray:
    """Count rows per user id in a Parquet file; returns an array indexed by user id (length >= minimum_size)."""
    counts = np.zeros(max(1, minimum_size), dtype=np.int64)
    for users in _iter_user_ids(path):
        if len(users) == 0:
            continue
        needed = int(users.max()) + 1
        if needed > len(counts):
            counts = np.pad(counts, (0, needed - len(counts)))
        counts[:needed] += np.bincount(users, minlength=needed)
    return counts


def _read_filtered_users(
    path: Path,
    columns: list[str],
    lower_user: int,
    upper_user: int,
) -> pl.DataFrame:
    """Read the given columns for users in [lower_user, upper_user] from a Parquet file, as a polars DataFrame."""
    table = pq.read_table(
        path,
        columns=columns,
        filters=[
            ("user_id", ">=", int(lower_user)),
            ("user_id", "<=", int(upper_user)),
        ],
        use_threads=True,
    )
    return pl.from_arrow(table)


def _positive_play_expression() -> pl.Expr:
    """Polars expression for a finite, positive play time."""
    return pl.col("play_time_ms").is_finite() & (
        pl.col("play_time_ms") > 0
    )


def load_target_cohort(
    config: PostRandomFeatureConfig,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, int]]:
    """Load target keys and preserve positive-play unknown-category rows."""
    required = list(
        dict.fromkeys(
            OUTPUT_KEY_COLUMNS
            + [
                "source_kind",
                "is_rand",
                "play_time_ms",
                "watch_ratio_raw",
                "i_cat_level1_id",
            ]
        )
    )
    cohort = pl.read_parquet(config.random_static_path, columns=required)
    if not (
        cohort["source_kind"].eq("random").all()
        and cohort["is_rand"].eq(1).all()
    ):
        raise AssertionError("Notebook 02 random static file is not random-only")
    if cohort.select(pl.struct(["source_file", "source_row_index"]).n_unique()).item() != cohort.height:
        raise AssertionError("Random static source-row keys are not unique")

    positive = cohort.filter(_positive_play_expression())
    known = positive.filter(pl.col("i_cat_level1_id") > 0)
    excluded = positive.filter(pl.col("i_cat_level1_id") <= 0)
    within_training_support = known.filter(
        (
            pl.col("watch_ratio_raw").is_finite()
            & (pl.col("watch_ratio_raw") > 0)
        ).fill_null(False)
    ).height
    counts = {
        "all_random_rows": cohort.height,
        "positive_play_rows": positive.height,
        "model_ready_positive_known_rows": known.height,
        "excluded_positive_unknown_cat1_rows": excluded.height,
        "within_eu_label_training_support_rows": within_training_support,
        "outside_eu_label_training_support_rows": (
            known.height - within_training_support
        ),
        "model_ready_users": known["user_id"].n_unique(),
    }
    if config.run_mode == "full":
        expected = {
            "all_random_rows": 1_186_059,
            "positive_play_rows": 1_178_136,
            "model_ready_positive_known_rows": 1_176_117,
            "excluded_positive_unknown_cat1_rows": 2_019,
            "within_eu_label_training_support_rows": 1_139_408,
            "outside_eu_label_training_support_rows": 36_709,
        }
        for key, value in expected.items():
            if counts[key] != value:
                raise AssertionError(
                    f"Target cohort drift for {key}: {counts[key]:,} != {value:,}"
                )
    return known, excluded, counts


def make_user_shards(
    selected_users: np.ndarray,
    timeline_counts: np.ndarray,
    target_counts: np.ndarray,
    requested_shards: int,
) -> list[dict[str, Any]]:
    """Make contiguous, complete-user ranges balanced by timeline work."""
    users = np.sort(np.unique(selected_users.astype(np.int64, copy=False)))
    if len(users) == 0:
        raise ValueError("No model-ready post-random users were selected")
    n_shards = min(max(1, requested_shards), len(users))
    weights = timeline_counts[users]
    cumulative = np.cumsum(weights, dtype=np.int64)
    total = int(cumulative[-1])
    cut_positions = [0]
    for shard in range(1, n_shards):
        desired = total * shard / n_shards
        position = int(np.searchsorted(cumulative, desired, side="left")) + 1
        minimum = cut_positions[-1] + 1
        maximum = len(users) - (n_shards - shard)
        cut_positions.append(min(max(position, minimum), maximum))
    cut_positions.append(len(users))

    shards: list[dict[str, Any]] = []
    for shard, (start, stop) in enumerate(
        zip(cut_positions[:-1], cut_positions[1:])
    ):
        shard_users = users[start:stop]
        shards.append(
            {
                "shard": shard,
                "name": f"part-{shard:04d}.parquet",
                "lower_user": int(shard_users[0]),
                "upper_user": int(shard_users[-1]),
                "user_ids": shard_users.tolist(),
                "users": int(len(shard_users)),
                "timeline_rows_expected": int(timeline_counts[shard_users].sum()),
                "target_rows_expected": int(target_counts[shard_users].sum()),
            }
        )
    return shards


def load_canonical_timeline(
    config: PostRandomFeatureConfig,
    lower_user: int,
    upper_user: int,
    video_lookup: VideoHistoryLookup,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Load complete user histories from both periods and canonicalize them."""
    frames = [
        _read_filtered_users(
            path, TIMELINE_READ_COLUMNS, lower_user, upper_user
        )
        for path in [
            config.preperiod_targets_path,
            config.postperiod_targets_path,
        ]
    ]
    timeline = pl.concat(frames, how="vertical_relaxed")
    if timeline.is_empty():
        raise ValueError("The selected user shard has no timeline rows")
    source_files = set(timeline["source_file"].unique().to_list())
    unknown_sources = sorted(source_files - set(SOURCE_RANK))
    if unknown_sources:
        raise ValueError(f"Unmapped timeline source files: {unknown_sources}")
    timeline = timeline.with_columns(
        pl.col("source_file")
        .replace_strict(SOURCE_RANK, return_dtype=pl.Int64)
        .alias("_source_rank")
    )
    source_rank = timeline["_source_rank"].to_numpy()
    source_rows = timeline["source_row_index"].to_numpy().astype(
        np.int64, copy=False
    )
    if np.any(source_rows < 0) or np.any(source_rows >= SOURCE_INDEX_STRIDE):
        raise ValueError("source_row_index exceeds synthetic-index stride")
    timeline = timeline.with_columns(
        pl.Series(
            "static_row_index",
            source_rank * SOURCE_INDEX_STRIDE + source_rows,
            dtype=pl.Int64,
        )
    )
    if timeline["static_row_index"].n_unique() != timeline.height:
        raise AssertionError("Synthetic timeline row indices are not unique")
    timeline = video_lookup.attach(timeline)
    canonical, audit, _ = _canonicalize_recommendations(timeline)
    if canonical.is_empty():
        raise ValueError("Canonical timeline is empty")
    return canonical, audit


def _block_and_category_tables(
    frame: pl.DataFrame,
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Collapse a user's timeline into request blocks and index the category history of each block.

    Returns:
        The block table (user, time, block means) and, for the category history, the offsets, category ids and counts.
    """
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
    if not np.array_equal(
        block_table["_block_id"].to_numpy(),
        np.arange(n_blocks, dtype=np.int64),
    ):
        raise AssertionError("Timestamp block identifiers are not dense")
    category_entries = (
        frame.group_by(["_block_id", "i_cat_level1_id"])
        .agg(pl.len().cast(pl.Int32).alias("_count"))
        .sort(["_block_id", "i_cat_level1_id"])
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
    category_ids = category_entries["i_cat_level1_id"].to_numpy().astype(
        np.int32, copy=False
    )
    category_counts = category_entries["_count"].to_numpy().astype(
        np.int32, copy=False
    )
    if (
        np.any(category_ids < 0)
        or np.any(category_ids >= BELIEF_CATEGORY_COUNT)
    ):
        raise ValueError("Level-1 category index is outside the model contract")
    return block_table, category_offsets, category_ids, category_counts


def _target_block_mapping(
    canonical: pl.DataFrame,
    target_static: pl.DataFrame,
) -> pl.DataFrame:
    """Attach to each target row the timeline block it belongs to, checking that every target row is found exactly once.
    """
    mapping = canonical.select(
        [
            *RECOMMENDATION_KEY_COLUMNS,
            "_block_id",
            *[
                pl.col(column).alias(f"_timeline_{column}")
                for column in CANONICAL_EVENT_COLUMNS
            ],
        ]
    )
    target = target_static.join(
        mapping,
        on=RECOMMENDATION_KEY_COLUMNS,
        how="left",
        validate="m:1",
    )
    if target["_block_id"].null_count() != 0:
        missing = target.filter(pl.col("_block_id").is_null()).height
        raise AssertionError(
            f"{missing:,} target rows did not map to a canonical event; "
            "a conflicting or missing timeline key cannot be scored safely"
        )
    for column in CANONICAL_EVENT_COLUMNS:
        timeline_column = f"_timeline_{column}"
        mismatches = target.filter(
            ~pl.col(column).eq_missing(pl.col(timeline_column))
        ).height
        if mismatches:
            raise AssertionError(
                f"Notebook 02 and the canonical timeline disagree for "
                f"{column} on {mismatches:,} target rows"
            )
    return target


def construct_target_history_and_belief(
    canonical: pl.DataFrame,
    target_static: pl.DataFrame,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Construct leakage-safe dynamic features, emitting target rows only."""
    frame = _add_block_ids(_make_row_signals(canonical))
    target = _target_block_mapping(frame, target_static)
    block_table, belief_offsets, belief_ids, belief_counts = (
        _block_and_category_tables(frame)
    )
    n_blocks = block_table.height

    # User-level EMAs, level-2 entropy, and session histories.
    l2_entries = (
        frame.filter(pl.col("i_cat_level2_id") > 0)
        .group_by(["_block_id", "i_cat_level2_id"])
        .agg(pl.len().cast(pl.Int32).alias("_count"))
        .sort(["_block_id", "i_cat_level2_id"])
    )
    l2_block_ids = l2_entries["_block_id"].to_numpy().astype(
        np.int64, copy=False
    )
    l2_per_block = np.bincount(l2_block_ids, minlength=n_blocks).astype(
        np.int64
    )
    l2_offsets = np.empty(n_blocks + 1, dtype=np.int64)
    l2_offsets[0] = 0
    np.cumsum(l2_per_block, out=l2_offsets[1:])
    l2_ids = l2_entries["i_cat_level2_id"].to_numpy().astype(
        np.int32, copy=False
    )
    l2_counts = l2_entries["_count"].to_numpy().astype(
        np.int32, copy=False
    )
    signals = block_table.select(SIGNAL_COLUMNS).to_numpy().astype(
        np.float64, copy=False
    )
    ema, entropy_l2, previous_session_count, intersession_gap = (
        compute_block_histories(
            block_table["user_id"].to_numpy().astype(np.int64, copy=False),
            block_table["time_ms"].to_numpy().astype(np.int64, copy=False),
            signals,
            l2_offsets,
            l2_ids,
            l2_counts,
            max(1, int(frame["i_cat_level2_id"].max()) + 1),
            HISTORY_ALPHA,
            ENTROPY_WINDOW_BLOCKS,
            SESSION_GAP_MS,
        )
    )
    block_history = block_table.select("_block_id").with_columns(
        [
            *[
                pl.Series(feature, ema[:, index], dtype=pl.Float32)
                for index, feature in enumerate(USER_EMA_FEATURES)
            ],
            pl.Series("hist_cat_entropy_l2", entropy_l2, dtype=pl.Float32),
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
            ["_block_id", "user_id", "time_ms", "i_cat_level1_id"]
        )
        .agg(pl.col("_sig_long_view").mean().alias("_pair_signal"))
    )
    cat_history = _pair_history_table(
        cat_pair_blocks,
        "i_cat_level1_id",
        None,
        include_ema=True,
        alpha=HISTORY_ALPHA,
    ).rename(
        {
            "_has_history": "hist_has_cat1_history",
            "_recency": "hist_cat1_recency",
            "_pre_ema": "hist_user_cat1_ema_long_view",
        }
    )
    author_pair_blocks = (
        frame.filter(pl.col("i_author_id") > 0)
        .select(["_block_id", "user_id", "time_ms", "i_author_id"])
        .unique(subset=["_block_id", "i_author_id"])
    )
    author_window_starts = compute_author_window_start_blocks(
        block_table["user_id"].to_numpy().astype(np.int64, copy=False),
        block_table["_block_row_count"].to_numpy().astype(
            np.int64, copy=False
        ),
        AUTHOR_WINDOW_RECOMMENDATIONS,
    )
    author_history = _pair_history_table(
        author_pair_blocks,
        "i_author_id",
        author_window_starts,
        include_ema=False,
        alpha=HISTORY_ALPHA,
    ).rename(
        {
            "_has_history": "hist_has_author_history",
            "_recency": "hist_author_recency",
        }
    )

    target = (
        target.join(block_history, on="_block_id", how="left", validate="m:1")
        .join(
            cat_history,
            on=["_block_id", "i_cat_level1_id"],
            how="left",
            validate="m:1",
        )
        .join(
            author_history,
            on=["_block_id", "i_author_id"],
            how="left",
            validate="m:1",
        )
        .with_columns(
            [
                pl.col("hist_user_cat1_ema_long_view")
                .fill_null(0)
                .cast(pl.Float32),
                pl.col("hist_has_cat1_history").fill_null(0).cast(pl.Int8),
                pl.col("hist_cat1_recency").fill_null(0).cast(pl.Float32),
                pl.col("hist_has_author_history").fill_null(0).cast(pl.Int8),
                pl.col("hist_author_recency").fill_null(0).cast(pl.Float32),
            ]
        )
    )

    # One belief per target timestamp block; every row in the session sees the
    # same pre-session state, including rows in later blocks of that session.
    target_blocks = np.sort(target["_block_id"].unique().to_numpy()).astype(
        np.int64, copy=False
    )
    target_slots = np.full(n_blocks, -1, dtype=np.int64)
    target_slots[target_blocks] = np.arange(len(target_blocks), dtype=np.int64)
    probabilities, effective_rows, session_ordinals = (
        compute_presession_beliefs_for_blocks(
            block_table["user_id"].to_numpy().astype(np.int64, copy=False),
            block_table["time_ms"].to_numpy().astype(np.int64, copy=False),
            block_table["_block_row_count"].to_numpy().astype(
                np.int64, copy=False
            ),
            belief_offsets,
            belief_ids,
            belief_counts,
            target_slots,
            BELIEF_WINDOW_K,
            BELIEF_ALPHA_PER_CATEGORY,
            SESSION_GAP_MS,
            BELIEF_CATEGORY_COUNT,
        )
    )
    belief_table = pl.DataFrame(
        {"_block_id": target_blocks.astype(np.int64, copy=False)}
    ).with_columns(
        [
            *[
                pl.Series(column, probabilities[:, index], dtype=pl.Float32)
                for index, column in enumerate(BELIEF_PROBABILITY_COLUMNS)
            ],
            pl.Series(
                "belief_effective_history_rows",
                effective_rows,
                dtype=pl.Int32,
            ),
            pl.Series(
                "timeline_session_ordinal",
                session_ordinals,
                dtype=pl.Int32,
            ),
        ]
    )
    target = target.join(
        belief_table, on="_block_id", how="left", validate="m:1"
    )
    categories = target["i_cat_level1_id"].to_numpy().astype(
        np.int64, copy=False
    )
    row_belief_slots = target_slots[
        target["_block_id"].to_numpy().astype(np.int64, copy=False)
    ]
    probability_for_derived = probabilities[row_belief_slots]
    selected_probability = probability_for_derived[
        np.arange(target.height), categories
    ]
    known_probability = probability_for_derived[:, 1:]
    category_rank = 1.0 + (known_probability > selected_probability[:, None]).sum(
        axis=1
    ) + 0.5 * (
        (known_probability == selected_probability[:, None]).sum(axis=1) - 1
    )
    known_sum = known_probability.sum(axis=1, dtype=np.float64)
    normalized_known = known_probability / known_sum[:, None]
    belief_entropy = -np.sum(
        np.where(
            normalized_known > 0,
            normalized_known * np.log(normalized_known),
            0.0,
        ),
        axis=1,
    ) / math.log(KNOWN_CATEGORY_COUNT)
    target = target.with_columns(
        [
            pl.Series(
                "belief_category_rank",
                category_rank.astype(np.float32),
                dtype=pl.Float32,
            ),
            pl.Series(
                "belief_entropy",
                belief_entropy.astype(np.float32),
                dtype=pl.Float32,
            ),
        ]
    )
    audit = {
        "timeline_rows": canonical.height,
        "timeline_blocks": n_blocks,
        "target_rows": target.height,
        "target_blocks": len(target_blocks),
        "target_users": target["user_id"].n_unique(),
    }
    return target, audit


def _output_columns(feature_contract: dict[str, Any]) -> list[str]:
    """Return the columns written to each feature part: descriptive columns, keys and the model's inputs."""
    descriptive = [
        "data_period",
        "source_kind",
        "date",
        "hourmin",
        "is_rand",
        "tab",
        "i_author_id",
        "i_music_id",
    ]
    return list(
        dict.fromkeys(
            OUTPUT_KEY_COLUMNS
            + descriptive
            + OUTCOME_AUDIT_COLUMNS
            + AUDIT_FEATURE_COLUMNS
            + model_feature_columns(feature_contract)
        )
    )


def _static_read_columns(feature_contract: dict[str, Any]) -> list[str]:
    """Return the columns to read from the static random-log features."""
    descriptive = [
        "data_period",
        "source_kind",
        "date",
        "hourmin",
        "is_rand",
        "tab",
        "i_author_id",
        "i_music_id",
    ]
    return list(
        dict.fromkeys(
            OUTPUT_KEY_COLUMNS
            + descriptive
            + OUTCOME_AUDIT_COLUMNS
            + list(feature_contract["static_feature_columns"])
        )
    )


def _add_context_and_transport_flags(
    frame: pl.DataFrame,
    preperiod_counts: np.ndarray,
    eu_users: set[int],
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Add calendar and tab context features and flags for whether the user has pre-period history and EU labels.

    Returns:
        The extended frame and an audit dict of context counts.
    """
    context, context_audit = construct_context_arrays(
        frame["time_ms"].to_numpy().astype(np.int64, copy=False),
        frame["tab"].to_numpy(),
    )
    users = frame["user_id"].to_numpy().astype(np.int64, copy=False)
    safe_counts = np.zeros(len(users), dtype=np.int64)
    within = (users >= 0) & (users < len(preperiod_counts))
    safe_counts[within] = preperiod_counts[users[within]]
    training_user = np.fromiter(
        (int(user) in eu_users for user in users),
        count=len(users),
        dtype=np.bool_,
    ).astype(np.int8)
    within_training_support = (
        frame["watch_ratio_raw"].is_finite()
        & (frame["watch_ratio_raw"] > 0)
    ).fill_null(False).cast(pl.Int8)
    frame = frame.with_columns(
        [
            *[
                pl.Series(name, values)
                for name, values in context.items()
            ],
            pl.Series("eu_training_user", training_user, dtype=pl.Int8),
            within_training_support.alias(
                "within_eu_label_training_support"
            ),
            pl.Series(
                "has_preperiod_history",
                (safe_counts > 0).astype(np.int8),
                dtype=pl.Int8,
            ),
            pl.Series(
                "cold_start_user",
                (safe_counts == 0).astype(np.int8),
                dtype=pl.Int8,
            ),
            pl.Series(
                "preperiod_recommendation_rows",
                safe_counts,
                dtype=pl.Int64,
            ),
        ]
    )
    return frame, context_audit


def validate_model_ready_frame(
    frame: pl.DataFrame,
    feature_contract: dict[str, Any],
    expected_rows: int,
) -> dict[str, Any]:
    """Check a finished feature part (row count, columns, finiteness, valid ranges, belief and flag rules).

    Returns:
        An audit dict of the checks.
    """
    if frame.height != expected_rows:
        raise AssertionError(
            f"Feature part has {frame.height:,} rows; expected {expected_rows:,}"
        )
    required_columns = _output_columns(feature_contract)
    missing = sorted(set(required_columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Model-ready feature columns are missing: {missing}")
    if frame.select(
        pl.struct(["source_file", "source_row_index"]).n_unique()
    ).item() != frame.height:
        raise AssertionError("Output source-row keys are not unique")
    if not (
        frame["source_kind"].eq("random").all()
        and frame["is_rand"].eq(1).all()
        and frame["source_file"].eq("log_random_4_22_to_5_08_27k.csv").all()
    ):
        raise AssertionError("A non-random row entered the target output")
    play = frame["play_time_ms"].to_numpy()
    if not (np.isfinite(play).all() and np.all(play > 0)):
        raise AssertionError("A nonpositive or nonfinite play time entered output")
    if not np.all(frame["i_cat_level1_id"].to_numpy() > 0):
        raise AssertionError("An unknown level-1 category entered output")

    for feature in feature_contract["continuous_features"]:
        values = frame[feature].to_numpy()
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite model input: {feature}")
    for feature in feature_contract["binary_features"]:
        if not np.isin(frame[feature].to_numpy(), [0, 1]).all():
            raise ValueError(f"Invalid binary model input: {feature}")
    for feature, cardinality in feature_contract[
        "categorical_cardinalities"
    ].items():
        values = frame[feature].to_numpy()
        if not (
            np.issubdtype(values.dtype, np.integer)
            and np.all(values >= 0)
            and np.all(values < int(cardinality))
        ):
            raise ValueError(
                f"Categorical model input {feature} is outside [0,{cardinality})"
            )

    probabilities = frame.select(BELIEF_PROBABILITY_COLUMNS).to_numpy()
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=2e-6):
        raise AssertionError("Belief probabilities do not sum to one")
    ranks = frame["belief_category_rank"].to_numpy()
    if not (np.all(ranks >= 1) and np.all(ranks <= KNOWN_CATEGORY_COUNT)):
        raise AssertionError("Belief category rank is outside [1,38]")
    entropy = frame["belief_entropy"].to_numpy()
    if not (
        np.all(entropy >= -1e-6) and np.all(entropy <= 1 + 1e-6)
    ):
        raise AssertionError("Normalized belief entropy is outside [0,1]")
    categories = frame["i_cat_level1_id"].to_numpy().astype(
        np.int64, copy=False
    )
    selected = probabilities[np.arange(frame.height), categories]
    known = probabilities[:, 1:]
    expected_rank = (
        1.0
        + (known > selected[:, None]).sum(axis=1)
        + 0.5 * ((known == selected[:, None]).sum(axis=1) - 1)
    )
    if not np.allclose(ranks, expected_rank, atol=1e-6, rtol=0):
        raise AssertionError("Stored belief category rank is inconsistent")
    normalized_known = known / known.sum(axis=1, keepdims=True)
    expected_entropy = -np.sum(
        normalized_known * np.log(normalized_known), axis=1
    ) / math.log(KNOWN_CATEGORY_COUNT)
    if not np.allclose(entropy, expected_entropy, atol=2e-6, rtol=0):
        raise AssertionError("Stored belief entropy is inconsistent")

    # These features must agree for all recommendations in a timestamp block.
    block_safe = [
        *USER_EMA_FEATURES,
        "hist_cat_entropy_l2",
        *SESSION_FEATURES,
    ]
    maximum_unique = (
        frame.group_by(["user_id", "time_ms"])
        .agg([pl.col(name).n_unique().alias(name) for name in block_safe])
        .select([pl.col(name).max().alias(name) for name in block_safe])
        .row(0)
    )
    if max(maximum_unique) != 1:
        raise AssertionError("A current timestamp block received mixed history")

    # Belief state is frozen throughout a session, not merely a timestamp.
    presession_columns = [
        *BELIEF_PROBABILITY_COLUMNS,
        "belief_effective_history_rows",
    ]
    session_unique = (
        frame.group_by(["user_id", "timeline_session_ordinal"])
        .agg(
            [
                pl.col(name).n_unique().alias(name)
                for name in presession_columns
            ]
        )
        .select(
            [pl.col(name).max().alias(name) for name in presession_columns]
        )
        .row(0)
    )
    if max(session_unique) != 1:
        raise AssertionError("Belief changed inside a user session")
    if np.any(frame["belief_effective_history_rows"].to_numpy() < 0):
        raise AssertionError("Belief effective history cannot be negative")
    if not np.isin(
        frame["within_eu_label_training_support"].to_numpy(), [0, 1]
    ).all():
        raise AssertionError("Invalid EU-label support audit flag")

    return {
        "rows": frame.height,
        "users": frame["user_id"].n_unique(),
        "timestamp_blocks": frame.select(
            pl.struct(["user_id", "time_ms"]).n_unique()
        ).item(),
        "sessions": frame.select(
            pl.struct(["user_id", "timeline_session_ordinal"]).n_unique()
        ).item(),
        "eu_training_user_rows": int(frame["eu_training_user"].sum()),
        "within_eu_label_training_support_rows": int(
            frame["within_eu_label_training_support"].sum()
        ),
        "outside_eu_label_training_support_rows": int(
            frame.height
            - frame["within_eu_label_training_support"].sum()
        ),
        "cold_start_rows": int(frame["cold_start_user"].sum()),
    }


def _write_parquet_atomic(
    frame: pl.DataFrame,
    path: Path,
    config: PostRandomFeatureConfig,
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
    metadata = pq.ParquetFile(temporary).metadata
    if metadata.num_rows != frame.height:
        raise AssertionError("Temporary Parquet row count is incorrect")
    os.replace(temporary, path)


def process_shard(
    config: PostRandomFeatureConfig,
    shard: dict[str, Any],
    feature_contract: dict[str, Any],
    video_lookup: VideoHistoryLookup,
    preperiod_counts: np.ndarray,
    eu_users: set[int],
    fingerprint: str,
) -> dict[str, Any]:
    """Build, validate and write the features of one user shard; reuse the part when its audit matches the fingerprint.
    """
    started = time.time()
    output_path = config.parts_root / shard["name"]
    audit_path = config.audits_root / shard["name"].replace(
        ".parquet", ".json"
    )
    if output_path.is_file() and audit_path.is_file():
        prior = read_json(audit_path)
        parquet = pq.ParquetFile(output_path)
        if (
            prior.get("fingerprint") == fingerprint
            and parquet.metadata.num_rows == shard["target_rows_expected"]
            and parquet.schema_arrow.names == _output_columns(feature_contract)
        ):
            prior["reused"] = True
            return prior

    target_static = _read_filtered_users(
        config.random_static_path,
        _static_read_columns(feature_contract),
        shard["lower_user"],
        shard["upper_user"],
    ).filter(
        pl.col("user_id").is_in(shard["user_ids"])
        & _positive_play_expression()
        & (pl.col("i_cat_level1_id") > 0)
    )
    if target_static.height != shard["target_rows_expected"]:
        raise AssertionError(
            f"{shard['name']} has {target_static.height:,} targets; "
            f"expected {shard['target_rows_expected']:,}"
        )

    canonical, canonical_audit = load_canonical_timeline(
        config,
        shard["lower_user"],
        shard["upper_user"],
        video_lookup,
    )
    canonical = canonical.filter(pl.col("user_id").is_in(shard["user_ids"]))
    features, dynamic_audit = construct_target_history_and_belief(
        canonical, target_static
    )
    features, context_audit = _add_context_and_transport_flags(
        features, preperiod_counts, eu_users
    )
    output_columns = _output_columns(feature_contract)
    features = features.select(output_columns).sort(
        ["source_file", "source_row_index"]
    )
    validation_audit = validate_model_ready_frame(
        features, feature_contract, shard["target_rows_expected"]
    )
    _write_parquet_atomic(features, output_path, config)
    audit: dict[str, Any] = {
        "fingerprint": fingerprint,
        "shard": shard["shard"],
        "output": str(output_path),
        "size_mib": output_path.stat().st_size / 2**20,
        "seconds": time.time() - started,
        "reused": False,
        "canonicalization": canonical_audit,
        "dynamic_features": dynamic_audit,
        "context": context_audit,
        "validation": validation_audit,
    }
    atomic_json(audit_path, audit)
    return audit


def _selected_user_counts(
    path: Path,
    selected_users: np.ndarray,
    *,
    full_scan: bool,
    minimum_size: int,
) -> np.ndarray:
    """Count rows per user, scanning the whole file or only the selected users (smoke runs)."""
    if full_scan:
        return user_counts(path, minimum_size=minimum_size)
    lower = int(selected_users.min())
    upper = int(selected_users.max())
    frame = _read_filtered_users(path, ["user_id"], lower, upper).filter(
        pl.col("user_id").is_in(selected_users.tolist())
    )
    size = max(minimum_size, upper + 1)
    counts = np.zeros(size, dtype=np.int64)
    users = frame["user_id"].to_numpy().astype(np.int64, copy=False)
    counts[: upper + 1] = np.bincount(users, minlength=upper + 1)
    return counts


def run_contract_tests() -> dict[str, Any]:
    """Run inherited and Notebook-12-specific timing contract tests."""
    history_tests = run_history_contract_tests()

    # Four one-block sessions with two recommendations per block.  K=3 means
    # the pre-session window must retain two whole blocks (four rows), never a
    # partial boundary block.  Target state is unchanged inside a session.
    users = np.array([7, 7, 7, 7, 7], dtype=np.int64)
    times = np.array([0, 1, 700_002, 1_400_003, 2_100_004], dtype=np.int64)
    row_counts = np.array([2, 1, 2, 2, 2], dtype=np.int64)
    offsets = np.arange(6, dtype=np.int64)
    category_ids = np.array([1, 2, 3, 4, 5], dtype=np.int32)
    category_counts = row_counts.astype(np.int32)
    target_slots = np.arange(5, dtype=np.int64)
    probability, effective, ordinal = compute_presession_beliefs_for_blocks(
        users,
        times,
        row_counts,
        offsets,
        category_ids,
        category_counts,
        target_slots,
        3,
        1.0,
        SESSION_GAP_MS,
        BELIEF_CATEGORY_COUNT,
    )
    uniform = np.full(BELIEF_CATEGORY_COUNT, 1 / BELIEF_CATEGORY_COUNT)
    if not (
        np.allclose(probability[0], uniform)
        and np.allclose(probability[1], uniform)
        and effective.tolist() == [0, 0, 3, 3, 4]
        and ordinal.tolist() == [0, 0, 1, 2, 3]
    ):
        raise AssertionError("Pre-session belief boundary contract failed")
    expected_block2_cat1 = 3.0 / (3 + BELIEF_CATEGORY_COUNT)
    if not np.isclose(probability[2, 1], expected_block2_cat1):
        raise AssertionError("Belief posterior does not include all prior-session rows")
    if not np.allclose(probability.sum(axis=1), 1.0):
        raise AssertionError("Contract-test beliefs do not sum to one")

    context, _ = construct_context_arrays(
        np.array([0], dtype=np.int64), np.array([0], dtype=np.int64)
    )
    if context["ctx_tab"].item() != 1:
        raise AssertionError("Raw tab zero did not map to encoded tab one")
    return {
        "history_contract_tests": history_tests,
        "belief_current_session_excluded": "passed",
        "belief_complete_block_k_boundary": "passed",
        "belief_probability_normalization": "passed",
        "context_tab_encoding": "passed",
    }


def _completed_summary_if_reusable(
    config: PostRandomFeatureConfig,
    fingerprint: str,
) -> dict[str, Any] | None:
    """Return the saved run summary if it is complete, matches the fingerprint and all its parts exist; otherwise None.
    """
    if not config.manifest_path.is_file():
        return None
    summary = read_json(config.manifest_path)
    if (
        summary.get("status") == "complete"
        and summary.get("fingerprint") == fingerprint
    ):
        parts = summary.get("artifacts", {}).get("parts", [])
        if parts and all(Path(path).is_file() for path in parts):
            summary["reused_complete_run"] = True
            return summary
    return None


def run_pipeline(config: PostRandomFeatureConfig) -> dict[str, Any]:
    """Construct all Notebook 12 post-random EU-predictor features."""
    started = time.time()
    config.validate()
    feature_contract = load_model_feature_contract(config)
    contract = construction_contract(config, feature_contract)
    fingerprint = contract["fingerprint"]
    reusable = _completed_summary_if_reusable(config, fingerprint)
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
            "Output root is nonempty but has no Notebook 12 construction "
            "contract; choose a new directory or inspect it manually."
        )
    if config.contract_path.is_file():
        old_contract = read_json(config.contract_path)
        if old_contract.get("fingerprint") != fingerprint:
            raise RuntimeError(
                "Output root belongs to a different construction contract. "
                "Choose a new KUAIRAND_12_OUTPUT_ROOT or explicitly set "
                "KUAIRAND_12_OVERWRITE=1."
            )
    config.parts_root.mkdir(parents=True, exist_ok=True)
    config.audits_root.mkdir(parents=True, exist_ok=True)
    atomic_json(config.contract_path, contract)

    tests = run_contract_tests()
    cohort, excluded, cohort_counts = load_target_cohort(config)
    if config.run_mode == "smoke":
        selected_users = np.sort(cohort["user_id"].unique().to_numpy())[
            : config.smoke_users
        ].astype(np.int64, copy=False)
        cohort = cohort.filter(pl.col("user_id").is_in(selected_users.tolist()))
    else:
        selected_users = np.sort(cohort["user_id"].unique().to_numpy()).astype(
            np.int64, copy=False
        )

    exclusion_output = excluded.with_columns(
        pl.lit("unknown_frozen_level1_category").alias("exclusion_reason")
    ).sort(["source_file", "source_row_index"])
    _write_parquet_atomic(exclusion_output, config.exclusions_path, config)

    max_user = int(max(selected_users.max(), cohort["user_id"].max()))
    minimum_size = max_user + 1
    full_scan = config.run_mode == "full"
    preperiod_counts = _selected_user_counts(
        config.preperiod_targets_path,
        selected_users,
        full_scan=full_scan,
        minimum_size=minimum_size,
    )
    postperiod_counts = _selected_user_counts(
        config.postperiod_targets_path,
        selected_users,
        full_scan=full_scan,
        minimum_size=minimum_size,
    )
    size = max(len(preperiod_counts), len(postperiod_counts), minimum_size)
    preperiod_counts = np.pad(
        preperiod_counts, (0, size - len(preperiod_counts))
    )
    postperiod_counts = np.pad(
        postperiod_counts, (0, size - len(postperiod_counts))
    )
    timeline_counts = preperiod_counts + postperiod_counts
    target_counts = np.zeros(size, dtype=np.int64)
    target_grouped = cohort.group_by("user_id").len()
    grouped_users = target_grouped["user_id"].to_numpy().astype(
        np.int64, copy=False
    )
    target_counts[grouped_users] = target_grouped["len"].to_numpy().astype(
        np.int64, copy=False
    )
    if np.any(timeline_counts[selected_users] < target_counts[selected_users]):
        raise AssertionError("Target counts exceed complete-timeline counts")

    requested_shards = 1 if config.run_mode == "smoke" else config.n_shards
    shards = make_user_shards(
        selected_users,
        timeline_counts,
        target_counts,
        requested_shards,
    )
    eu_users = set(
        pl.read_parquet(config.eu_parameter_path, columns=["user_id"])
        ["user_id"]
        .unique()
        .to_list()
    )
    video_lookup = VideoHistoryLookup(config)
    part_audits: list[dict[str, Any]] = []
    for position, shard in enumerate(shards, start=1):
        print(
            f"Notebook 12: part {position}/{len(shards)}, users "
            f"{shard['lower_user']}--{shard['upper_user']}, "
            f"{shard['target_rows_expected']:,} target rows",
            flush=True,
        )
        part_audits.append(
            process_shard(
                config,
                shard,
                feature_contract,
                video_lookup,
                preperiod_counts,
                eu_users,
                fingerprint,
            )
        )

    part_paths = [str(config.parts_root / shard["name"]) for shard in shards]
    output_rows = sum(
        pq.ParquetFile(path).metadata.num_rows for path in part_paths
    )
    if output_rows != cohort.height:
        raise AssertionError(
            f"Final parts contain {output_rows:,} rows; expected {cohort.height:,}"
        )
    schema_names = pq.ParquetFile(part_paths[0]).schema_arrow.names
    if schema_names != _output_columns(feature_contract):
        raise AssertionError("Final part schema does not match model contract")
    for path in part_paths[1:]:
        if pq.ParquetFile(path).schema_arrow.names != schema_names:
            raise AssertionError("Final feature parts have inconsistent schemas")

    summary: dict[str, Any] = {
        "status": "complete",
        "fingerprint": fingerprint,
        "config": config.public_dict(),
        "contract_tests": tests,
        "cohort_counts_full_source": cohort_counts,
        "selected_output_rows": output_rows,
        "selected_users": int(len(selected_users)),
        "parts": len(part_paths),
        "logical_model_features": len(model_feature_columns(feature_contract)),
        "encoded_model_inputs": feature_contract["encoder_output_dimension"],
        "excluded_positive_unknown_category_rows": exclusion_output.height,
        "within_eu_label_training_support_rows": int(
            sum(
                audit["validation"][
                    "within_eu_label_training_support_rows"
                ]
                for audit in part_audits
            )
        ),
        "outside_eu_label_training_support_rows": int(
            sum(
                audit["validation"][
                    "outside_eu_label_training_support_rows"
                ]
                for audit in part_audits
            )
        ),
        "eu_training_users_in_selected_cohort": int(
            np.isin(selected_users, np.fromiter(eu_users, dtype=np.int64)).sum()
        ),
        "users_with_preperiod_history": int(
            (preperiod_counts[selected_users] > 0).sum()
        ),
        "cold_start_users": int((preperiod_counts[selected_users] == 0).sum()),
        "part_audits": part_audits,
        "artifacts": {
            "parts_directory": str(config.parts_root),
            "parts": part_paths,
            "exclusions": str(config.exclusions_path),
            "construction_contract": str(config.contract_path),
            "run_summary": str(config.manifest_path),
        },
        "seconds": time.time() - started,
    }
    atomic_json(config.manifest_path, summary)
    (config.output_root / "_SUCCESS").write_text(fingerprint + "\n")
    return summary


__all__ = [
    "PostRandomFeatureConfig",
    "config_from_environment",
    "construction_contract",
    "load_model_feature_contract",
    "run_contract_tests",
    "run_pipeline",
]
