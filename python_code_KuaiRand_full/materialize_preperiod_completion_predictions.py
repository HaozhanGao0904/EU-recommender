"""Materialize frozen-MLP completion predictions for the Notebook 10b cohort.

Notebook 08 retained only the weighted composite video score, although it used
all ten frozen engagement-head probabilities to construct that score.  This
script recreates the missing ``pred_y_complete`` probability from the exact
same frozen engagement model and feature rows.  It does not retrain anything.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from time import time

import numpy as np
import polars as pl
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = PROJECT_ROOT / "python_code_KuaiRand_full"
sys.path.insert(0, str(CODE_ROOT))

import kuairand_multitask_mlp as engagement_mlp  # noqa: E402


PROCESSED_ROOT = PROJECT_ROOT / "processed_data_KuaiRand"
DATASET_PARTS_ROOT = (
    PROCESSED_ROOT / "kuairand_pretraining_mlp_dataset_v1" / "parts"
)
SCORE_ROOT = PROCESSED_ROOT / "kuairand_structural_eu_apr08_21_v2"
SCORE_PARTS_ROOT = SCORE_ROOT / "eu_recommender_scores"
SCORE_MANIFEST_PATH = SCORE_ROOT / "eu_recommender_score_manifest.json"
MODEL_ROOT = (
    CODE_ROOT
    / "model_outputs"
    / "kuairand_multitask_mlp_apr08_11_train_apr12_val_50epochs_v2"
)
OUTPUT_ROOT = PROCESSED_ROOT / "kuairand_preperiod_completion_predictions_v1"
OUTPUT_PARTS_ROOT = OUTPUT_ROOT / "parts"
MANIFEST_PATH = OUTPUT_ROOT / "prediction_manifest.json"

CODE_VERSION = 1
INFERENCE_BATCH_SIZE = 65_536


def read_json(path: Path) -> dict:
    """Read a JSON file into a dict."""
    return json.loads(path.read_text())


def fingerprint(payload: dict) -> str:
    """Return the first 16 hex digits of the SHA-256 of a dict's canonical JSON."""
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]


def atomic_json(path: Path, payload: dict) -> None:
    """Write a dict as indented JSON through a temporary file."""
    temporary = path.with_name(path.name + ".inprogress")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, path)


def expected_contract() -> tuple[dict, list[Path], list[Path]]:
    """Describe the inputs (frozen model, dataset parts, score parts) with a fingerprint, checking that the parts align.

    Returns:
        (contract, dataset part paths, score part paths).
    """
    model_spec = read_json(MODEL_ROOT / "model_spec.json")
    score_manifest = read_json(SCORE_MANIFEST_PATH)
    dataset_parts = sorted(DATASET_PARTS_ROOT.glob("part-*.parquet"))
    score_parts = sorted(SCORE_PARTS_ROOT.glob("part-*.parquet"))
    if not dataset_parts or [p.name for p in dataset_parts] != [
        p.name for p in score_parts
    ]:
        raise AssertionError("Dataset and Notebook 08 score shards do not align")
    contract = {
        "code_version": CODE_VERSION,
        "model_training_fingerprint": model_spec["training_fingerprint"],
        "score_cache_fingerprint": score_manifest["fingerprint"],
        "score_rows": int(score_manifest["eu_rows"]),
        "parts": [path.name for path in score_parts],
        "prediction": "sigmoid of the frozen y_complete engagement head",
        "current_or_future_outcome_used_as_input": False,
    }
    contract["fingerprint"] = fingerprint(contract)
    return contract, dataset_parts, score_parts


def reusable(contract: dict) -> bool:
    """Return True if a complete output with the same fingerprint and all its parts already exists."""
    if not MANIFEST_PATH.is_file() or not OUTPUT_PARTS_ROOT.is_dir():
        return False
    saved = read_json(MANIFEST_PATH)
    saved_parts = sorted(path.name for path in OUTPUT_PARTS_ROOT.glob("*.parquet"))
    return (
        saved.get("status") == "complete"
        and saved.get("fingerprint") == contract["fingerprint"]
        and saved_parts == contract["parts"]
    )


def load_model() -> tuple[
    engagement_mlp.MultiHeadMLP,
    dict,
    dict,
    torch.device,
]:
    """Load the frozen completion model, its spec and statistics, checking the checkpoint fingerprint.

    Returns:
        (model in evaluation mode, model spec, training statistics, device).
    """
    model_spec = read_json(MODEL_ROOT / "model_spec.json")
    statistics = read_json(MODEL_ROOT / "training_statistics.json")
    architecture = model_spec["architecture"]
    model = engagement_mlp.MultiHeadMLP(
        model_spec["feature_contract"],
        tuple(architecture["shared_hidden_layers"]),
        float(architecture["dropout_after_each_hidden_layer"]),
    )
    checkpoint = torch.load(
        MODEL_ROOT / "best_model.pt", map_location="cpu", weights_only=False
    )
    if checkpoint["training_fingerprint"] != model_spec["training_fingerprint"]:
        raise AssertionError("Frozen engagement checkpoint fingerprint mismatch")
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    return model.to(device).eval(), model_spec, statistics, device


def predict_part(
    dataset_path: Path,
    score_path: Path,
    model: engagement_mlp.MultiHeadMLP,
    model_spec: dict,
    statistics: dict,
    device: torch.device,
) -> pl.DataFrame:
    """Predict the completion probability for the rows of one part that carry a recommender score."""
    score_keys = pl.scan_parquet(score_path).select("static_row_index")
    frame = (
        pl.scan_parquet(dataset_path)
        .join(score_keys, on="static_row_index", how="inner", validate="1:1")
        .collect()
    )
    expected_rows = pl.scan_parquet(score_path).select(pl.len()).collect().item()
    if frame.height != expected_rows:
        raise AssertionError(f"Score-row join failed for {score_path.name}")

    table = frame.to_arrow()
    predictions = np.empty(frame.height, dtype=np.float32)
    completion_index = engagement_mlp.TARGET_COLUMNS.index("y_complete")
    contract = model_spec["feature_contract"]
    with torch.inference_mode():
        for start in range(0, frame.height, INFERENCE_BATCH_SIZE):
            stop = min(start + INFERENCE_BATCH_SIZE, frame.height)
            positions = np.arange(start, stop, dtype=np.int64)
            batch = engagement_mlp._batch_from_table(
                table, positions, contract, statistics
            )
            inputs = {
                name: batch[name].to(device)
                for name in ["continuous", "binary", "one_hot", "embedding"]
            }
            logits = model(**inputs)
            predictions[start:stop] = (
                torch.sigmoid(logits[:, completion_index]).cpu().numpy()
            )
    if not np.isfinite(predictions).all() or not (
        (predictions >= 0.0) & (predictions <= 1.0)
    ).all():
        raise AssertionError(f"Invalid completion probability in {score_path.name}")
    return pl.DataFrame(
        {
            "static_row_index": frame["static_row_index"],
            "pred_y_complete": predictions,
        }
    )


def main() -> None:
    """Write completion predictions for every part (or reuse a current output), then the manifest."""
    contract, dataset_parts, score_parts = expected_contract()
    if reusable(contract):
        saved = read_json(MANIFEST_PATH)
        print(
            f"Reused {saved['rows']:,} completion predictions from "
            f"{OUTPUT_PARTS_ROOT}"
        )
        return
    if OUTPUT_ROOT.exists():
        raise FileExistsError(
            f"Existing output is incomplete or has a different contract: {OUTPUT_ROOT}"
        )

    started = time()
    building_root = OUTPUT_ROOT.with_name(
        OUTPUT_ROOT.name + f".building.{contract['fingerprint']}"
    )
    if building_root.exists():
        raise FileExistsError(f"Stale build directory exists: {building_root}")
    building_parts = building_root / "parts"
    building_parts.mkdir(parents=True)
    model, model_spec, statistics, device = load_model()

    rows = 0
    records: list[dict[str, object]] = []
    for number, (dataset_path, score_path) in enumerate(
        zip(dataset_parts, score_parts, strict=True), start=1
    ):
        output = predict_part(
            dataset_path,
            score_path,
            model,
            model_spec,
            statistics,
            device,
        )
        output.write_parquet(
            building_parts / score_path.name,
            compression="zstd",
            statistics=True,
        )
        rows += output.height
        records.append(
            {
                "part_name": score_path.name,
                "rows": output.height,
                "mean_pred_y_complete": float(output["pred_y_complete"].mean()),
            }
        )
        print(
            f"[{number:02d}/{len(score_parts):02d}] {score_path.name}: "
            f"{output.height:,} rows"
        )

    if rows != contract["score_rows"]:
        raise AssertionError(
            f"Predicted rows {rows:,} differ from expected {contract['score_rows']:,}"
        )
    manifest = {
        "status": "complete",
        **contract,
        "rows": rows,
        "device": str(device),
        "seconds": time() - started,
        "part_summaries": records,
    }
    atomic_json(building_root / "prediction_manifest.json", manifest)
    os.replace(building_root, OUTPUT_ROOT)
    print(f"Saved {rows:,} completion predictions under {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
