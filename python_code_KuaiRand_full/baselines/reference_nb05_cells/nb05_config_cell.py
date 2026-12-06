"""Reference copy of Notebook 05's configuration cell (cell 1), with docstrings added.

baselines/train_baseline_mlp.py executes this cell from the notebook itself, so the baselines share the
completion model's setup; this file is for reading.
"""
# EDITABLE NOTEBOOK 05 CONFIGURATION
# Change values in this cell before running the notebook from top to bottom.

from pathlib import Path


def _locate_project_root() -> Path:
    """Return the first of the working directory and its parents that holds KuaiRand-27K/data."""
    origin = Path.cwd().resolve()
    for candidate in [origin, *origin.parents]:
        if (candidate / "KuaiRand-27K" / "data").is_dir():
            return candidate
    raise FileNotFoundError("Could not locate the RecSys Research project root")


PROJECT_ROOT = _locate_project_root()
PROCESSED_DIR = PROJECT_ROOT / "processed_data_KuaiRand"
MODEL_OUTPUT_ROOT = PROJECT_ROOT / "python_code_KuaiRand_full" / "model_outputs"

# Chronological, complete-session partition (all dates are local UTC+8).
# A session is assigned by the date of its final block, so a session that
# crosses a boundary belongs entirely to the later partition.
SESSION_GAP_MINUTES = 10.0
MLP_TRAIN_END_LOCAL = "2022-04-12 00:00:00"
MLP_VALIDATION_END_LOCAL = "2022-04-13 00:00:00"
HEAD_WEIGHT_END_LOCAL = "2022-04-14 00:00:00"
HEAD_WEIGHT_VALIDATION_END_LOCAL = "2022-04-15 00:00:00"
SELECTIVITY_VALIDATION_END_LOCAL = "2022-04-16 00:00:00"
CAUSAL_END_LOCAL = "2022-04-22 00:00:00"
RANDOM_VALIDATION_END_LOCAL = "2022-05-09 00:00:00"

# Model architecture
HIDDEN_SIZES = (256, 128, 64)
DROPOUT = 0.10
EMBEDDING_DIM_MIN = 4
EMBEDDING_DIM_CAP = 32

# Optimization and early stopping
MAX_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 5
EARLY_STOPPING_MIN_DELTA = 1e-5
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
GRADIENT_CLIP_NORM = 5.0
RANDOM_SEED = 20260724
DEVICE = "auto"  # auto prefers CUDA, then Apple MPS, then CPU

# Streaming and evaluation
BATCH_SIZE = 16_384
VALIDATION_BATCH_SIZE = 65_536
READ_BATCH_ROWS = 250_000
STATIC_SCAN_BATCH_ROWS = 1_000_000
OUTPUT_ROW_GROUP_ROWS = 250_000
COMPRESSION = "snappy"
METRIC_BINS = 2_048
CALIBRATION_BINS = 20

# Full-run controls. Set positive sample values only for a smoke test.
SAMPLE_PARTS = 0
SAMPLE_ROWS_PER_PART = 0
MAX_TRAIN_ROWS_PER_EPOCH = 0
MAX_VALIDATION_ROWS = 0

# Inputs and outputs
STATIC_INPUT_PATH = PROCESSED_DIR / "kuairand_pretraining_static_features_eligible_users.parquet"
STATIC_SCHEMA_PATH = PROCESSED_DIR / "kuairand_static_feature_schema_filtered.json"
PREPROCESSING_SUMMARY_PATH = PROCESSED_DIR / "kuairand_static_preprocessing_eligible_train_summary.json"
HISTORY_OUTPUT_DIR = PROCESSED_DIR / "kuairand_pretraining_history_features_v2"
CONTEXT_OUTPUT_DIR = PROCESSED_DIR / "kuairand_pretraining_context_features_v1"
DATASET_DIR = PROCESSED_DIR / "kuairand_pretraining_mlp_dataset_v1"
PARTITION_DIR = PROCESSED_DIR / "kuairand_pretraining_mlp_session_partition_v2"
# Change RUN_NAME when comparing runs that share the same epoch limit.
RUN_NAME = f"kuairand_multitask_mlp_apr08_11_train_apr12_val_{MAX_EPOCHS}epochs_v2"
OUTPUT_DIR = MODEL_OUTPUT_ROOT / RUN_NAME

print({
    "project_root": str(PROJECT_ROOT),
    "max_epochs": MAX_EPOCHS,
    "early_stopping_patience": EARLY_STOPPING_PATIENCE,
    "hidden_sizes": HIDDEN_SIZES,
    "batch_size": BATCH_SIZE,
    "device": DEVICE,
    "mlp_training_period": "April 8-11, complete sessions",
    "mlp_validation_period": "April 12, complete sessions",
    "head_weight_training_period": "April 13, complete sessions",
    "head_weight_validation_period": "April 14, complete sessions",
    "selectivity_training_period": "April 8-14, complete sessions",
    "selectivity_validation_period": "April 15, complete sessions",
    "causal_period": "April 16-21, complete sessions",
    "output_dir": str(OUTPUT_DIR),
})
