"""Train the 11f-architecture EU MLP on the expanded sample, optionally with structural features.

Feature encoding is Notebook 11's (_model_batch, EURegressor). The 94 original inputs keep the frozen Notebook 11
normalization; the structural inputs (s_mu_hat, s_sigma_hat, s_v_hat) and the EU target are standardized with
their training-row (roles 0-3) mean and standard deviation. Validation = role 4 (Apr 15).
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

from kuairand_eu_mlp import EURegressor, RegressionAccumulator, atomic_csv, atomic_json, atomic_torch_save, json_fingerprint
from kuairand_large_eu_training import _evaluate, _preload, _sha256

EXTRA = ["s_mu_hat", "s_sigma_hat", "s_v_hat"]


def extended_contract(contract: dict, extras: list[str]) -> dict:
    """Return a copy of the feature contract with `extras` added as normalized continuous inputs (encoder size grows).
    """
    c = copy.deepcopy(contract)
    c["continuous_features"] = list(c["continuous_features"]) + extras
    c["normalized_continuous_features"] = list(c["normalized_continuous_features"]) + extras
    c["structural_features"] = extras
    c["logical_feature_count"] = int(c["logical_feature_count"]) + len(extras)
    c["encoder_output_dimension"] = int(c["encoder_output_dimension"]) + len(extras)
    return c


def moments(path: Path, columns: list[str]) -> dict[str, tuple[float, float]]:
    """Return the mean and standard deviation of each column of a Parquet file, read in batches."""
    n = 0
    s = np.zeros(len(columns))
    q = np.zeros(len(columns))
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1_000_000, columns=columns):
        x = np.column_stack([batch.column(c).to_numpy(zero_copy_only=False).astype(np.float64) for c in columns])
        n += len(x)
        s += x.sum(0)
        q += (x ** 2).sum(0)
    mean = s / n
    sd = np.sqrt(np.maximum(q / n - mean ** 2, 1e-12))
    return {c: (float(m), float(d)) for c, m, d in zip(columns, mean, sd)}


def r2_by_group(target: np.ndarray, prediction: np.ndarray, mask: np.ndarray) -> float:
    """Return the R-squared of the predictions over the rows selected by `mask`."""
    t, p = target[mask].astype(np.float64), prediction[mask].astype(np.float64)
    return float(1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum())


def train_expanded(config: dict, volume_root: Path, output: Path, commit: Callable[[], None]) -> dict:
    """Train one EU predictor variant on GPU (11f architecture plus the variant's extra features) with AdamW and early
    stopping on validation MSE, saving the best checkpoint, history and summary (committing the volume).

    Reuses a finished run in `output`.
    """
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "run_summary.json").exists():
        return json.loads((output / "run_summary.json").read_text())
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    data_root = volume_root / config["data_root"].lstrip("/")
    for filename, digest in config["data_sha256"].items():
        if _sha256(data_root / filename) != digest:
            raise AssertionError(f"Input checksum mismatch: {filename}")
    base_contract = json.loads((data_root / "feature_contract.json").read_text())
    frozen = json.loads((data_root / "nb11_training_statistics.json").read_text())
    extras = list(config["extras"])
    contract = extended_contract(base_contract, extras)
    mom = moments(data_root / "train.parquet", extras + ["EU"])
    statistics = {
        "continuous_center": {**frozen["continuous_center"], **{c: mom[c][0] for c in extras}},
        "continuous_scale": {**frozen["continuous_scale"], **{c: mom[c][1] for c in extras}},
        "target_center": mom["EU"][0], "target_scale": mom["EU"][1],
        "normalization": "frozen Notebook 11 statistics for the 94 inputs; structural inputs and EU target from roles 0-3 of the expanded sample",
    }
    missing = [f for f in contract["continuous_features"] if f not in statistics["continuous_center"]]
    if missing:
        raise AssertionError(f"No normalization for {missing}")
    load_started = perf_counter()
    train, _ = _preload(data_root / "train.parquet", int(config["train_rows"]), (0, 1, 2, 3), contract, statistics, device, keep_metadata=False)
    validation, vmeta = _preload(data_root / "validation.parquet", int(config["validation_rows"]), (4,), contract, statistics, device, keep_metadata=True)
    torch.cuda.synchronize()
    load_seconds = perf_counter() - load_started
    gpu_name = torch.cuda.get_device_name(device)
    print(f"Loaded {config['train_rows']:,} training and {config['validation_rows']:,} validation rows on {gpu_name} ({load_seconds:.0f}s)", flush=True)
    seed = int(config["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    hidden = tuple(config["hidden_sizes"])
    model = EURegressor(contract, hidden, float(config["dropout"])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["lr"]), weight_decay=float(config["weight_decay"]))
    spec = {"feature_contract": contract, "normalization": statistics,
            "architecture": {"hidden_sizes": list(hidden), "dropout_after_each_hidden_layer": float(config["dropout"])},
            "run_name": config["run_name"], "variant": config["variant"], "extras": extras}
    spec["training_fingerprint"] = json_fingerprint(spec)
    atomic_json(output / "model_spec.json", spec)
    atomic_json(output / "training_statistics.json", statistics)
    n_train = int(config["train_rows"])
    batch_size = int(config["training_batch_size"])
    best_mse, stale, best_epoch, history = math.inf, 0, 0, []
    scale2 = statistics["target_scale"] ** 2
    fit_started = perf_counter()
    for epoch in range(1, int(config["max_epochs"]) + 1):
        tick = perf_counter()
        model.train()
        order = torch.randperm(n_train, device=device)
        sse = torch.zeros((), device=device, dtype=torch.float64)
        for start in range(0, n_train, batch_size):
            idx = order[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
                pred = model(train["continuous"][idx], train["binary"][idx], train["one_hot"][idx], train["embedding"][idx])
            loss = torch.square(pred.float() - train["target"][idx]).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(config["gradient_clip_norm"]))
            optimizer.step()
            sse += loss.detach().double() * len(idx)
        metrics, _ = _evaluate(model, validation, int(config["evaluation_batch_size"]), statistics)
        vmse = float(metrics["mse"]) / scale2
        is_best = vmse < best_mse - float(config["min_delta"])
        if is_best:
            best_mse, best_epoch, stale = vmse, epoch, 0
            atomic_torch_save(output / "best_model.pt", {"state_dict": model.state_dict(), "epoch": epoch,
                                                        "validation_metrics_raw_eu": metrics,
                                                        "training_fingerprint": spec["training_fingerprint"], "config": config})
        else:
            stale += 1
        history.append({"epoch": epoch, "train_standardized_mse": float(sse.item()) / n_train, "validation_standardized_mse": vmse,
                        "validation_r2": float(metrics["r2"]), "epoch_seconds": perf_counter() - tick, "is_best": is_best})
        atomic_csv(output / "training_history.csv", pd.DataFrame(history))
        print(f"[{config['variant']}] epoch {epoch:03d}: validation R2 {metrics['r2']:.6f}; best epoch {best_epoch}; stale {stale}/{config['patience']}; {history[-1]['epoch_seconds']:.1f}s", flush=True)
        if epoch % 5 == 0:
            commit()
        if stale >= int(config["patience"]):
            break
    ckpt = torch.load(output / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    metrics, prediction = _evaluate(model, validation, int(config["evaluation_batch_size"]), statistics)
    table = vmeta.append_column("predicted_EU", pa.array(prediction)).replace_schema_metadata(None)
    pq.write_table(table, output / "validation_predictions.parquet", compression="zstd")
    target = table["EU"].to_numpy()
    users = table["user_id"].to_numpy()
    original = np.isin(users, np.asarray(config["original_user_ids"], dtype=np.int64))
    summary = {"status": "complete", "run_name": config["run_name"], "variant": config["variant"], "extras": extras,
               "train_rows": n_train, "validation_rows": int(config["validation_rows"]), "validation_metrics": metrics,
               "validation_r2_original_2193_users": r2_by_group(target, prediction, original),
               "validation_r2_added_users": r2_by_group(target, prediction, ~original),
               "validation_rows_original_users": int(original.sum()),
               "best_epoch": best_epoch, "epochs_run": len(history), "fit_seconds": perf_counter() - fit_started,
               "load_seconds": load_seconds, "worker_total_seconds": perf_counter() - started, "gpu_name": gpu_name,
               "model_sha256": _sha256(output / "best_model.pt"), "training_fingerprint": spec["training_fingerprint"], "config": config}
    atomic_json(output / "run_summary.json", summary)
    commit()
    return summary
