"""Reference copy of Notebook 05's training-config cell (cell 8), for reading alongside baselines/train_baseline_mlp.py."""
config = TrainingConfig(
    static_input_path=STATIC_INPUT_PATH.resolve(),
    static_schema_path=STATIC_SCHEMA_PATH.resolve(),
    preprocessing_summary_path=PREPROCESSING_SUMMARY_PATH.resolve(),
    history_output_dir=HISTORY_OUTPUT_DIR.resolve(),
    context_output_dir=CONTEXT_OUTPUT_DIR.resolve(),
    dataset_dir=DATASET_DIR.resolve(),
    partition_dir=PARTITION_DIR.resolve(),
    output_dir=OUTPUT_DIR.resolve(),
    session_gap_ms=SESSION_GAP_MS,
    mlp_train_end_ms=MLP_TRAIN_END_MS,
    mlp_validation_end_ms=MLP_VALIDATION_END_MS,
    head_weight_end_ms=HEAD_WEIGHT_END_MS,
    head_weight_validation_end_ms=HEAD_WEIGHT_VALIDATION_END_MS,
    selectivity_validation_end_ms=SELECTIVITY_VALIDATION_END_MS,
    causal_end_ms=CAUSAL_END_MS,
    random_validation_end_ms=RANDOM_VALIDATION_END_MS,
    hidden_sizes=HIDDEN_SIZES,
    dropout=DROPOUT,
    embedding_dim_cap=EMBEDDING_DIM_CAP,
    embedding_dim_min=EMBEDDING_DIM_MIN,
    batch_size=BATCH_SIZE,
    validation_batch_size=VALIDATION_BATCH_SIZE,
    read_batch_rows=READ_BATCH_ROWS,
    static_scan_batch_rows=STATIC_SCAN_BATCH_ROWS,
    output_row_group_rows=OUTPUT_ROW_GROUP_ROWS,
    max_epochs=MAX_EPOCHS,
    early_stopping_patience=EARLY_STOPPING_PATIENCE,
    early_stopping_min_delta=EARLY_STOPPING_MIN_DELTA,
    learning_rate=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    gradient_clip_norm=GRADIENT_CLIP_NORM,
    random_seed=RANDOM_SEED,
    device=DEVICE,
    compression=COMPRESSION,
    metric_bins=METRIC_BINS,
    calibration_bins=CALIBRATION_BINS,
    sample_parts=SAMPLE_PARTS,
    sample_rows_per_part=SAMPLE_ROWS_PER_PART,
    max_train_rows_per_epoch=MAX_TRAIN_ROWS_PER_EPOCH,
    max_validation_rows=MAX_VALIDATION_ROWS,
)
config.validate()
display(json_ready_config(config))

assert config.max_epochs == MAX_EPOCHS
assert config.session_gap_ms == 10 * 60_000
assert config.mlp_train_end_ms == MLP_TRAIN_END_MS
assert config.mlp_validation_end_ms == MLP_VALIDATION_END_MS
assert config.head_weight_end_ms == HEAD_WEIGHT_END_MS
assert config.head_weight_validation_end_ms == HEAD_WEIGHT_VALIDATION_END_MS
assert config.selectivity_validation_end_ms == SELECTIVITY_VALIDATION_END_MS
assert config.causal_end_ms == CAUSAL_END_MS
assert len(config.hidden_sizes) == 3
assert config.early_stopping_patience > 0
