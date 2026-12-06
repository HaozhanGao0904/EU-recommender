"""Prepare audited inputs and independent score gold for full-catalog ranking."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl


OUTCOMES = ["is_like", "is_hate", "is_follow", "is_forward"]
KEYS = ["source_file", "source_row_index"]
MODEL_RUN = "kuairand_eu_mlp_wide_deep_v1_20261104"
CODE_VERSION = 1


def _read_json(path: Path) -> dict:
    """Read a JSON file into a dict."""
    return json.loads(path.read_text())


def _write_json(path: Path, value: dict) -> None:
    """Write a dict as indented JSON, creating the folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def _sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in 8 MB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_signature(path: Path) -> dict:
    """Describe a file by path, size and modification time."""
    stat = path.stat()
    return {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _result(inputs: Path, summary: dict) -> dict:
    """Return the prepared inputs' summary: expected rows, users and candidates, shards, and the paths of the input files.
    """
    names = ["eligible_random_static.parquet", "candidate_pool.parquet", "exclusions.parquet",
             "feature_gold.parquet", "score_gold.parquet", "availability_audit.json", "eligibility_summary.json"]
    return {
        "expected_rows": summary["eligible_rows"], "expected_users": summary["eligible_users"],
        "total_candidates": summary["candidate_videos"], "shards": summary["shards"],
        "file_paths": {name: str(inputs / name) for name in names},
        "file_sha256": {name: _sha256(inputs / name) for name in names},
        "model_sha256": summary["model_sha256"], "model_fingerprint": summary["model_fingerprint"],
        "eligibility_summary": summary,
    }


def prepare_full_catalog_inputs(project_root: Path, output_root: Path) -> dict:
    """Keep valid engagement rows, including zero-play rows; never require EU labels."""
    project_root, output_root = Path(project_root).resolve(), Path(output_root).resolve()
    processed = project_root / "processed_data_KuaiRand"
    model_root = processed / MODEL_RUN
    source = processed / "kuairand_post_random_static_features.parquet"
    original_feature_parts = sorted((processed / "kuairand_post_random_eu_features_v1/parts").glob("part-*.parquet"))
    original_score_parts = sorted((processed / "kuairand_post_random_rank_predictions_v1/parts").glob("part-*.parquet"))
    upload_root = processed / "kuairand_video_upload_day_memmap_v1"
    spec = _read_json(model_root / "model_spec.json")
    statistics = _read_json(model_root / "training_statistics.json")
    contract = spec["feature_contract"]
    feature_columns = sum((contract[k] for k in ["continuous_features", "binary_features", "one_hot_features", "embedding_features"]), [])
    if len(feature_columns) != len(set(feature_columns)) or len(feature_columns) != 94:
        raise AssertionError("The selected EU model must retain the existing 94-input contract")
    if len(original_feature_parts) != 128 or len(original_score_parts) != 128:
        raise AssertionError("The existing 128 feature/prediction shards are required")
    signature = {
        "code_version": CODE_VERSION, "random_static": _file_signature(source),
        "feature_parts": [_file_signature(p) for p in original_feature_parts],
        "score_parts": [_file_signature(p) for p in original_score_parts],
        "upload_day": _file_signature(upload_root / "upload_day.npy"),
        "model_sha256": _sha256(model_root / "best_model.pt"),
        "model_spec_sha256": _sha256(model_root / "model_spec.json"),
        "statistics_sha256": _sha256(model_root / "training_statistics.json"),
    }
    inputs = output_root / "inputs"
    summary_path = inputs / "eligibility_summary.json"
    if summary_path.exists():
        summary = _read_json(summary_path)
        if summary["source_signature"] != signature:
            raise ValueError("Existing full-catalog inputs have different frozen sources")
        for name, digest in summary["artifact_sha256"].items():
            if _sha256(inputs / name) != digest:
                raise AssertionError(f"Prepared artifact changed: {name}")
        return _result(inputs, summary)
    if inputs.exists() and any(inputs.iterdir()):
        raise ValueError("Incomplete input artifacts exist; inspect before preparing again")
    inputs.mkdir(parents=True, exist_ok=True)
    raw = pl.read_parquet(source)
    raw_columns = raw.columns
    if raw.select(pl.struct(KEYS).n_unique()).item() != raw.height:
        raise AssertionError("Original source-row keys are not unique")
    static_features = [name for name in feature_columns if name in raw.columns]
    if set(static_features) != set(contract["static_feature_columns"]):
        raise AssertionError("Unexpected available static feature columns")
    reason_expressions = {
        "not_random": ~(pl.col("source_kind").eq("random") & pl.col("is_rand").eq(1)).fill_null(False),
        "unknown_level1_category": ~(pl.col("i_cat_level1_id") > 0).fill_null(False),
        "missing_or_invalid_key": ~pl.all_horizontal([
            pl.col("source_file").is_not_null() & (pl.col("source_file").str.len_chars() > 0),
            *[(pl.col(name).is_not_null() & pl.col(name).is_finite() & (pl.col(name) >= 0)) for name in ["source_row_index", "user_id", "video_id"]],
            pl.col("time_ms").is_not_null() & pl.col("time_ms").is_finite() & (pl.col("time_ms") > 0),
        ]),
        "missing_or_invalid_engagement_label": ~pl.all_horizontal([
            (pl.col(name).is_not_null() & pl.col(name).is_in([0, 1]) & pl.col("mask_" + name).eq(1)).fill_null(False)
            for name in OUTCOMES
        ]),
        "nonfinite_static_input": ~pl.all_horizontal([
            (pl.col(name).is_not_null() & pl.col(name).is_finite()).fill_null(False) for name in static_features
        ]),
        "invalid_binary_static_input": ~pl.all_horizontal([
            pl.col(name).is_in([0, 1]).fill_null(False) for name in contract["binary_features"] if name in raw.columns
        ]),
        "invalid_categorical_static_input": ~pl.all_horizontal([
            (pl.lit(raw.schema[name].is_integer()) & (pl.col(name) >= 0) & (pl.col(name) < contract["categorical_cardinalities"][name])).fill_null(False)
            for name in contract["one_hot_features"] + contract["embedding_features"] if name in raw.columns
        ]),
        "invalid_pair_metadata": ~pl.all_horizontal([
            (pl.col(name).is_not_null() & (pl.col(name) >= 0)).fill_null(False) for name in ["i_author_id", "i_music_id"]
        ]),
    }
    flags = raw.with_columns(*[expression.alias("_exclude_" + name) for name, expression in reason_expressions.items()])
    flag_names = ["_exclude_" + name for name in reason_expressions]
    eligible = flags.filter(~pl.any_horizontal(pl.col(flag_names))).select(raw_columns)
    excluded = flags.filter(pl.any_horizontal(pl.col(flag_names))).with_columns(
        pl.concat_list([pl.when(pl.col("_exclude_" + name)).then(pl.lit(name)).otherwise(None) for name in reason_expressions]).list.drop_nulls().alias("exclusion_reasons")
    ).select([*raw_columns, "exclusion_reasons"])
    item_columns = [name for name in raw_columns if name.startswith("i_")]
    static_consistency = eligible.group_by("video_id").agg(*[pl.col(name).n_unique().alias(name) for name in item_columns])
    if static_consistency.filter(pl.any_horizontal(pl.col(item_columns) != 1)).height:
        raise AssertionError("Candidate videos have conflicting static item metadata")
    pool = eligible.select(["video_id", *item_columns]).unique("video_id").sort("video_id")
    first_date = str(int(eligible["date"].min()))
    first_day = int(np.datetime64(f"{first_date[:4]}-{first_date[4:6]}-{first_date[6:]}", "D").astype(np.int64))
    upload_day = np.load(upload_root / "upload_day.npy", mmap_mode="r")
    ids = pool["video_id"].to_numpy()
    if np.any((ids < 0) | (ids >= len(upload_day))):
        raise AssertionError("Candidate video ID has no upload-day mapping")
    days = np.asarray(upload_day[ids])
    availability = {
        "candidate_videos": pool.height, "first_random_date": int(first_date),
        "first_random_day": first_day, "upload_day_min": int(days.min()), "upload_day_max": int(days.max()),
        "upload_date_min": str(np.datetime64("1970-01-01") + np.timedelta64(int(days.min()), "D")),
        "upload_date_max": str(np.datetime64("1970-01-01") + np.timedelta64(int(days.max()), "D")),
        "missing_upload_dates": int((days < 0).sum()),
        "videos_not_uploaded_before_first_day": int((days >= first_day).sum()),
        "all_uploaded_before_first_random_day": bool(np.all((days >= 0) & (days < first_day))),
        "source_manifest": _read_json(upload_root / "manifest.json"),
        "interpretation": "Upload timing supports physical availability; it does not verify historical eligibility or uniform exposure propensities.",
    }
    if not availability["all_uploaded_before_first_random_day"]:
        raise AssertionError("Fixed catalog contains missing or later upload dates")

    gold_columns = list(dict.fromkeys([*KEYS, "user_id", "video_id", "time_ms", *feature_columns]))
    golden = pl.concat([pl.read_parquet(path, columns=gold_columns).head(64) for path in original_feature_parts])
    golden = golden.join(eligible.select(KEYS), on=KEYS, how="semi", maintain_order="left")
    if golden.select(pl.struct(KEYS).n_unique()).item() != golden.height:
        raise AssertionError("Feature gold contains duplicate exposure keys")
    stored_scores = pl.scan_parquet(original_score_parts).select([*KEYS, "pred_y_complete", "pred_video_score"]).collect()
    score_gold = golden.select(KEYS).join(stored_scores, on=KEYS, how="inner", validate="1:1", maintain_order="left")
    if score_gold.is_empty() or score_gold.select(pl.sum_horizontal(pl.col(["pred_y_complete", "pred_video_score"]).null_count())).item():
        raise AssertionError("Comparison-model score gold is missing")
    import torch
    from kuairand_eu_mlp import EURegressor, _model_batch
    torch.set_num_threads(4)
    model = EURegressor(contract, tuple(spec["architecture"]["hidden_sizes"]), float(spec["architecture"]["dropout_after_each_hidden_layer"]))
    checkpoint = torch.load(model_root / "best_model.pt", map_location="cpu", weights_only=False)
    if checkpoint["training_fingerprint"] != spec["training_fingerprint"]:
        raise AssertionError("Best EU model specification/checkpoint mismatch")
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    gold_table = golden.with_columns(pl.lit(0.0).cast(pl.Float32).alias("EU")).to_arrow()
    batch = _model_batch(gold_table, np.arange(golden.height), contract, statistics)
    with torch.inference_mode():
        standardized = model(**{name: batch[name] for name in ["continuous", "binary", "one_hot", "embedding"]}).numpy()
    new_eu = standardized * statistics["target_scale"] + statistics["target_center"]
    if not np.isfinite(new_eu).all():
        raise AssertionError("Independent best-EU score gold is nonfinite")
    eu_gold = golden.select(KEYS).with_columns(pl.Series("pred_eu", new_eu))
    score_gold = score_gold.join(eu_gold, on=KEYS, how="inner", validate="1:1", maintain_order="left").select([*KEYS, "pred_eu", "pred_y_complete", "pred_video_score"])
    bounds = [int(pl.scan_parquet(p).select(pl.col("user_id").max()).collect().item()) for p in original_feature_parts]
    bounds[-1] = max(bounds[-1], int(eligible["user_id"].max()))
    shards, lower = [], int(eligible["user_id"].min())
    for index, upper in enumerate(bounds):
        if upper < lower:
            raise AssertionError("Existing shard user boundaries are not monotone")
        rows = eligible.filter(pl.col("user_id").is_between(lower, upper)).height
        shards.append({"shard_index": index, "lower_user": lower, "upper_user": upper, "expected_rows": rows})
        lower = upper + 1
    if sum(item["expected_rows"] for item in shards) != eligible.height:
        raise AssertionError("Sharding omitted eligible exposures")
    eligible.write_parquet(inputs / "eligible_random_static.parquet", compression="snappy")
    pool.write_parquet(inputs / "candidate_pool.parquet", compression="snappy")
    excluded.write_parquet(inputs / "exclusions.parquet", compression="snappy")
    golden.write_parquet(inputs / "feature_gold.parquet", compression="snappy")
    score_gold.write_parquet(inputs / "score_gold.parquet", compression="snappy")
    _write_json(inputs / "availability_audit.json", availability)
    artifact_names = ["eligible_random_static.parquet", "candidate_pool.parquet", "exclusions.parquet", "feature_gold.parquet", "score_gold.parquet", "availability_audit.json"]
    summary = {
        "status": "complete", "source_signature": signature,
        "raw_rows": raw.height, "raw_users": raw["user_id"].n_unique(), "raw_videos": raw["video_id"].n_unique(),
        "eligible_rows": eligible.height, "eligible_users": eligible["user_id"].n_unique(),
        "excluded_rows": excluded.height, "candidate_videos": pool.height,
        "exclusion_counts": {name: int(flags["_exclude_" + name].sum()) for name in reason_expressions},
        "eligible_nonpositive_play_rows": eligible.filter(~(pl.col("play_time_ms") > 0).fill_null(False)).height,
        "eligible_invalid_watch_ratio_rows": eligible.filter(~(pl.col("watch_ratio_raw").is_finite() & (pl.col("watch_ratio_raw") > 0)).fill_null(False)).height,
        "engagement_events": {name: int(eligible[name].sum()) for name in OUTCOMES},
        "static_input_columns_checked": static_features, "feature_count": len(feature_columns),
        "feature_gold_rows": golden.height, "score_gold_rows": score_gold.height, "score_gold_eu_backend": "independent local CPU FP32 inference",
        "score_gold_comparators": "Unchanged frozen Notebook 13 completion and video-score predictions",
        "model_run": MODEL_RUN, "model_sha256": signature["model_sha256"], "model_fingerprint": spec["training_fingerprint"],
        "availability": availability, "shards": shards,
        "eligibility_definition": "Valid source keys, known level-1 category, supported finite static inputs, valid four engagement outcomes and masks; no play-time, watch-ratio or EU-label condition.",
        "artifact_sha256": {name: _sha256(inputs / name) for name in artifact_names},
    }
    _write_json(summary_path, summary)
    return _result(inputs, summary)
