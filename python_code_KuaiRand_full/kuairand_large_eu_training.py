"""Train a larger EU MLP using the unchanged Notebook 11 feature encoder.

The Modal launcher supplies existing training/validation Parquets and original
normalization/checkpoint assets. Only roles 0--3 and role 4 are read. Logical
input tensors are standardized once with Notebook 11's conversion function and
kept on the GPU. Training may use BF16 autocast; evaluation uses FP32.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn

from kuairand_eu_mlp import (
    EURegressor,
    RegressionAccumulator,
    _model_batch,
    atomic_csv,
    atomic_json,
    atomic_torch_save,
    json_fingerprint,
)


def _read_json(path: Path) -> dict:
    """Read a JSON file into a dict."""
    return json.loads(path.read_text())


def _sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in 8 MB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _volume_path(volume_root: Path, path: str) -> Path:
    """Return the path of a remote path under the mounted Modal volume."""
    return volume_root / path.lstrip("/")


def _preload(
    path: Path,
    expected_rows: int,
    roles: tuple[int, ...],
    contract: dict,
    statistics: dict,
    device: torch.device,
    *,
    keep_metadata: bool,
) -> tuple[dict[str, torch.Tensor], pa.Table | None]:
    """Use the original batch conversion exactly, then copy into GPU buffers."""
    features = sum(
        (contract[key] for key in (
            "continuous_features", "binary_features", "one_hot_features", "embedding_features"
        )),
        [],
    )
    metadata_columns = ["static_row_index", "user_id", "time_ms", "session_role_code", "EU"]
    columns = list(dict.fromkeys([*metadata_columns, *features]))
    parquet = pq.ParquetFile(path)
    if parquet.metadata.num_rows != expected_rows:
        raise AssertionError(f"Unexpected row count in {path.name}")
    result: dict[str, torch.Tensor] = {}
    metadata: list[pa.Table] = []
    offset = 0
    for batch in parquet.iter_batches(batch_size=250_000, columns=columns):
        role = batch.column("session_role_code").to_numpy(zero_copy_only=False)
        if not np.isin(role, roles).all():
            raise AssertionError(f"Unexpected split in {path.name}")
        converted = _model_batch(batch, np.arange(batch.num_rows), contract, statistics)
        if not result:
            result = {
                name: torch.empty(
                    (expected_rows, *tensor.shape[1:]), dtype=tensor.dtype, device=device
                )
                for name, tensor in converted.items()
            }
        end = offset + batch.num_rows
        for name, tensor in converted.items():
            result[name][offset:end].copy_(tensor.to(device))
        if keep_metadata:
            metadata.append(pa.Table.from_batches([batch.select(metadata_columns)]))
        offset = end
    if offset != expected_rows:
        raise AssertionError(f"Incomplete data load from {path.name}")
    return result, pa.concat_tables(metadata) if keep_metadata else None


@torch.no_grad()
def _evaluate(
    model: EURegressor,
    data: dict[str, torch.Tensor],
    batch_size: int,
    statistics: dict,
) -> tuple[dict, np.ndarray]:
    """Evaluate the model on the data in batches; metrics are on the original EU scale. Returns (metrics, predictions).
    """
    model.eval()
    accumulator = RegressionAccumulator()
    predictions = []
    center = float(statistics["target_center"])
    scale = float(statistics["target_scale"])
    for start in range(0, len(data["target"]), batch_size):
        end = start + batch_size
        standardized = model(
            data["continuous"][start:end], data["binary"][start:end],
            data["one_hot"][start:end], data["embedding"][start:end],
        )
        prediction = standardized.cpu().numpy() * scale + center
        accumulator.update(data["target_raw"][start:end].cpu().numpy(), prediction)
        predictions.append(prediction)
    return accumulator.summary(), np.concatenate(predictions)


def train_larger_mlp(
    config: dict,
    volume_root: Path,
    output: Path,
    commit: Callable[[], None],
) -> dict:
    """Fit one larger network, retain its validation-best checkpoint, and stop."""
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "run_summary.json"
    if summary_path.exists():
        existing = _read_json(summary_path)
        if existing["config"] != config:
            raise ValueError("Completed output belongs to another configuration")
        return existing
    if (output / "best_model.pt").exists() or (output / "training_history.csv").exists():
        raise ValueError("Incomplete training output exists; inspect it before restarting")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this training run")
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    gpu_name = torch.cuda.get_device_name(device)
    data_root = _volume_path(volume_root, config["data_root"])
    assets_root = _volume_path(volume_root, config["assets_root"])
    for filename, digest in config["data_sha256"].items():
        if _sha256(data_root / filename) != digest:
            raise AssertionError(f"Input checksum mismatch: {filename}")
    for filename, digest in config.get("asset_sha256", {}).items():
        if _sha256(assets_root / filename) != digest:
            raise AssertionError(f"Asset checksum mismatch: {filename}")
    original_model_sha256 = _sha256(assets_root / "baseline_model.pt")
    contract = _read_json(data_root / "feature_contract.json")
    statistics = _read_json(assets_root / "training_statistics.json")
    baseline_spec = _read_json(assets_root / "baseline_model_spec.json")
    baseline_record = _read_json(assets_root / "baseline_summary.json")
    if baseline_spec["feature_contract"] != contract:
        raise AssertionError("Feature contract differs from the original MLP")
    if baseline_spec["normalization"] != statistics:
        raise AssertionError("Normalization differs from the original MLP")
    train_rows, validation_rows = int(config["train_rows"]), int(config["validation_rows"])
    if train_rows != baseline_record["training_rows"] or validation_rows != baseline_record["validation_rows"]:
        raise AssertionError("Training/validation sizes differ from the original MLP")
    hidden_sizes = tuple(config["hidden_sizes"])
    dropout = float(config["dropout"])
    learning_rate = float(config.get("learning_rate", config.get("lr", 0.001)))
    maximum_epochs = int(config.get("maximum_epochs", config.get("max_epochs", 150)))
    patience = int(config.get("early_stopping_patience", config.get("patience", 10)))
    minimum_improvement = float(config.get("early_stopping_minimum_improvement", config.get("min_delta", 1e-5)))
    seed = int(config.get("random_seed", config.get("seed", 20260724)))
    batch_size, evaluation_batch_size = int(config["training_batch_size"]), int(config["evaluation_batch_size"])
    if maximum_epochs < 1 or patience < 1 or minimum_improvement < 0 or min(batch_size, evaluation_batch_size) < 1:
        raise ValueError("Invalid epoch, early-stopping, or batch setting")
    load_started = perf_counter()
    train, _ = _preload(data_root / "train.parquet", train_rows, (0, 1, 2, 3), contract, statistics, device, keep_metadata=False)
    validation, validation_metadata = _preload(data_root / "validation.parquet", validation_rows, (4,), contract, statistics, device, keep_metadata=True)
    torch.cuda.synchronize()
    load_seconds = perf_counter() - load_started
    print(f"Loaded {train_rows:,} training and {validation_rows:,} validation rows on {gpu_name}", flush=True)

    baseline_hidden_sizes = tuple(baseline_spec["architecture"]["hidden_sizes"])
    baseline = EURegressor(
        contract, baseline_hidden_sizes,
        float(baseline_spec["architecture"]["dropout_after_each_hidden_layer"]),
    ).to(device)
    baseline_checkpoint = torch.load(assets_root / "baseline_model.pt", map_location=device, weights_only=False)
    if baseline_checkpoint["training_fingerprint"] != baseline_spec["training_fingerprint"]:
        raise AssertionError("Original checkpoint and model specification disagree")
    baseline.load_state_dict(baseline_checkpoint["state_dict"])
    baseline_parameter_count = sum(parameter.numel() for parameter in baseline.parameters())
    baseline_metrics, baseline_prediction = _evaluate(baseline, validation, evaluation_batch_size, statistics)
    recorded_r2 = float(baseline_record["validation_metrics"]["r2"])
    if abs(float(baseline_metrics["r2"]) - recorded_r2) > 1e-4:
        raise AssertionError(f"Baseline GPU R² {baseline_metrics['r2']} differs from saved {recorded_r2}")
    del baseline, baseline_checkpoint
    print(f"Original checkpoint validation R² reproduced: {baseline_metrics['r2']:.6f}", flush=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = EURegressor(contract, hidden_sizes, dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=float(config["weight_decay"]))
    mixed_precision = bool(config.get("bf16_autocast", True)) and torch.cuda.is_bf16_supported()
    model_spec = copy.deepcopy(baseline_spec)
    model_spec.pop("training_fingerprint", None)
    model_spec["architecture"]["hidden_sizes"] = list(hidden_sizes)
    model_spec["architecture"]["dropout_after_each_hidden_layer"] = dropout
    model_spec["optimizer"].update({"learning_rate": learning_rate, "weight_decay": float(config["weight_decay"]), "gradient_clip_norm": float(config["gradient_clip_norm"])})
    model_spec["early_stopping"].update({"maximum_epochs": maximum_epochs, "patience": patience, "minimum_improvement": minimum_improvement})
    model_spec["run_name"] = config["run_name"]
    model_spec["run_fingerprint"] = config.get("run_fingerprint")
    model_spec["training_precision"] = "BF16 autocast with FP32 loss" if mixed_precision else "FP32"
    model_spec["evaluation_precision"] = "FP32; TF32 matmul disabled"
    model_spec["evaluation_role_codes"] = [4]
    model_spec["training_fingerprint"] = json_fingerprint(model_spec)
    atomic_json(output / "model_spec.json", model_spec)
    atomic_json(output / "training_statistics.json", statistics)
    history = []
    best_mse, stale_epochs, best_epoch = math.inf, 0, 0
    best_validation_r2 = -math.inf
    target_scale_squared = float(statistics["target_scale"]) ** 2
    fit_started = perf_counter()
    for epoch in range(1, maximum_epochs + 1):
        epoch_started = perf_counter()
        model.train()
        order = torch.randperm(train_rows, device=device)
        training_squared_error = torch.zeros((), device=device, dtype=torch.float64)
        for start in range(0, train_rows, batch_size):
            indices = order[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=mixed_precision):
                prediction = model(train["continuous"][indices], train["binary"][indices], train["one_hot"][indices], train["embedding"][indices])
            loss = torch.square(prediction.float() - train["target"][indices]).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(config["gradient_clip_norm"]))
            optimizer.step()
            training_squared_error += loss.detach().double() * len(indices)
        del order
        metrics, _ = _evaluate(model, validation, evaluation_batch_size, statistics)
        validation_mse = float(metrics["mse"]) / target_scale_squared
        is_best = validation_mse < best_mse - minimum_improvement
        if is_best:
            best_mse, best_epoch, stale_epochs = validation_mse, epoch, 0
            best_validation_r2 = float(metrics["r2"])
            atomic_torch_save(output / "best_model.pt", {
                "state_dict": model.state_dict(), "epoch": epoch,
                "validation_standardized_mse": validation_mse,
                "validation_metrics_raw_eu": metrics,
                "training_fingerprint": model_spec["training_fingerprint"],
                "preparation_fingerprint": baseline_spec["preparation_fingerprint"],
                "config": config,
            })
        else:
            stale_epochs += 1
        row = {
            "epoch": epoch, "train_rows": train_rows, "validation_rows": validation_rows,
            "train_standardized_mse": float(training_squared_error.item()) / train_rows,
            "validation_standardized_mse": validation_mse,
            "validation_r2": float(metrics["r2"]),
            "epoch_seconds": perf_counter() - epoch_started,
            "is_best": is_best, "stale_epochs": stale_epochs,
        }
        history.append(row)
        atomic_csv(output / "training_history.csv", pd.DataFrame(history))
        atomic_json(output / "status.json", {"status": "training", "epoch": epoch, "best_epoch": best_epoch, "best_validation_r2": best_validation_r2, "validation_r2": row["validation_r2"], "stale_epochs": stale_epochs})
        print(f"Epoch {epoch:03d}: validation R²={row['validation_r2']:.6f}; best epoch={best_epoch}; stale={stale_epochs}/{patience}; {row['epoch_seconds']:.1f}s", flush=True)
        if epoch % 5 == 0:
            commit()
        if stale_epochs >= patience:
            break
    torch.cuda.synchronize()
    fit_seconds = perf_counter() - fit_started
    checkpoint = torch.load(output / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    metrics, prediction = _evaluate(model, validation, evaluation_batch_size, statistics)
    if validation_metadata is None:
        raise AssertionError("Validation metadata is missing")
    prediction_table = validation_metadata.append_column("predicted_EU", pa.array(prediction)).append_column("baseline_predicted_EU", pa.array(baseline_prediction)).replace_schema_metadata(None)
    pq.write_table(prediction_table, output / "validation_predictions.parquet", compression="zstd")
    early_stopped = stale_epochs >= patience
    summary = {
        "status": "complete", "run_name": config["run_name"],
        "train_rows": train_rows, "validation_rows": validation_rows,
        "hidden_sizes": list(hidden_sizes), "baseline_hidden_sizes": list(baseline_hidden_sizes),
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "baseline_parameter_count": int(baseline_parameter_count),
        "validation_metrics": metrics, "baseline_validation_metrics": baseline_metrics,
        "baseline_recorded_validation_r2": recorded_r2,
        "best_epoch": best_epoch, "epochs_run": len(history),
        "fit_seconds": fit_seconds, "load_seconds": load_seconds,
        "worker_total_seconds": perf_counter() - started,
        "gpu_name": gpu_name, "early_stopped": early_stopped,
        "stopping_reason": "validation patience exhausted" if early_stopped else "maximum epochs reached",
        "training_precision": model_spec["training_precision"],
        "evaluation_precision": model_spec["evaluation_precision"],
        "config": config, "model_sha256": _sha256(output / "best_model.pt"),
        "original_model_sha256": original_model_sha256,
        "training_fingerprint": model_spec["training_fingerprint"],
        "delta_validation_r2": float(metrics["r2"]) - float(baseline_metrics["r2"]),
        "timing_scope": "Worker total includes verification, GPU preload, baseline reproduction, training, validation, and output writing; excludes image build, upload, queue, download, and final volume commit.",
    }
    atomic_json(output / "status.json", {"status": "complete", "best_epoch": best_epoch, "epochs_run": len(history), "validation_r2": float(metrics["r2"])})
    atomic_json(summary_path, summary)
    commit()
    return summary
