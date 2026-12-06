"""Copy of kuairand_expanded_eu_training.train_expanded with an optional user-embedding branch (raw-history run).

user_embedding_dim = 0: the original EURegressor on the extended contract (same model as kuairand_expanded_eu_training).
user_embedding_dim = d > 0: EUWithUserEmbedding
    h_x = FeatureEncoder(features)                     (unchanged Notebook 11 encoder, all features)
    e_u = user table row (d), index 0 = user without training rows (kept at zero)
    c_j = Linear(video-side inputs -> d); video-side inputs = the standardized continuous columns in config["content_features"]
          and the level-2 / level-3 category embedding vectors of the encoder (the same tables, not copies)
    s   = <e_u, c_j>
    prediction = head(trunk([h_x, dropout(e_u), s]))   (trunk = the EURegressor trunk: Linear-SiLU-Dropout layers)
The user table and the content layer get weight decay config["embedding_weight_decay"]; everything else config["weight_decay"].
Normalization, targets, loss, optimizer, early stopping and outputs are those of train_expanded. The user index (sorted user ids
of the training rows) is saved as user_index.npy next to the checkpoint.
"""
from __future__ import annotations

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
from kuairand_multitask_mlp import FeatureEncoder
from kuairand_large_eu_training import _preload, _sha256
from kuairand_expanded_eu_training import extended_contract, moments, r2_by_group

CONTENT_CATEGORIES = ("i_cat_level2_id", "i_cat_level3_id")


class EUWithUserEmbedding(nn.Module):
    """EU regressor with a learned user embedding: the feature encoder's output, the (dropped-out) user embedding and
    the dot product of that embedding with a projection of the candidate's content features feed the MLP trunk.
    """

    def __init__(self, contract: dict, hidden_sizes: tuple[int, ...], dropout: float, n_users: int, dim: int, content_features: list[str]):
        """Build the feature encoder, the user embedding table (index 0 for unseen users), the content projection and the
        MLP trunk of the given widths.
        """
        super().__init__()
        self.encoder = FeatureEncoder(contract)
        cont = list(contract["continuous_features"])
        self.register_buffer("content_index", torch.as_tensor([cont.index(c) for c in content_features], dtype=torch.long))
        self.category_positions = [list(contract["embedding_features"]).index(c) for c in CONTENT_CATEGORIES]
        category_dim = sum(int(contract["embedding_dimensions"][c]) for c in CONTENT_CATEGORIES)
        self.user = nn.Embedding(n_users + 1, dim, padding_idx=0)
        with torch.no_grad():
            nn.init.normal_(self.user.weight, std=0.01); self.user.weight[0].zero_()
        self.content = nn.Linear(len(content_features) + category_dim, dim)
        self.user_dropout = nn.Dropout(dropout)
        layers: list[nn.Module] = []
        width = self.encoder.output_dimension + dim + 1
        for hidden in hidden_sizes:
            layers.extend([nn.Linear(width, hidden), nn.SiLU(), nn.Dropout(dropout)]); width = hidden
        self.trunk = nn.Sequential(*layers)
        unknown_column = len(contract["continuous_features"]) + len(contract["binary_features"])  # as in EURegressor
        with torch.no_grad():
            for cardinality in self.encoder.one_hot_cardinalities:
                self.trunk[0].weight[:, unknown_column].zero_(); unknown_column += cardinality
        self.output = nn.Linear(hidden_sizes[-1], 1)
        with torch.no_grad():
            self.output.bias.zero_()

    def forward(self, continuous, binary, one_hot, embedding, user_index):
        """Return the predicted standardized EU for each row, given the encoded features and each row's user index."""
        h = self.encoder(continuous, binary, one_hot, embedding)
        e = self.user(user_index)
        cats = [self.encoder.embeddings[p](embedding[:, p].long()) for p in self.category_positions]
        c = self.content(torch.cat([continuous[:, self.content_index].float(), *cats], dim=1))
        s = (e * c).sum(dim=1, keepdim=True)
        return self.output(self.trunk(torch.cat([h, self.user_dropout(e), s], dim=1))).squeeze(1)


def _user_index(path: Path, users_sorted: np.ndarray, device) -> torch.Tensor:
    """Map each row's user_id in a Parquet file to its embedding index (position in `users_sorted` + 1; 0 if absent)."""
    u = np.concatenate([b.column(0).to_numpy(zero_copy_only=False) for b in pq.ParquetFile(path).iter_batches(batch_size=1_000_000, columns=["user_id"])]).astype(np.int64)
    j = np.searchsorted(users_sorted, u); j = np.minimum(j, len(users_sorted) - 1)
    idx = np.where(users_sorted[j] == u, j + 1, 0)
    return torch.as_tensor(idx, dtype=torch.long, device=device)


def _forward(model, data, sl):
    """Run the model on a slice of the data, passing user indices only to the user-embedding model."""
    if isinstance(model, EUWithUserEmbedding):
        return model(data["continuous"][sl], data["binary"][sl], data["one_hot"][sl], data["embedding"][sl], data["user_index"][sl])
    return model(data["continuous"][sl], data["binary"][sl], data["one_hot"][sl], data["embedding"][sl])


@torch.no_grad()
def _evaluate(model, data, batch_size, statistics):
    """Evaluate the model on the data in batches; metrics are on the original EU scale. Returns (metrics, predictions).
    """
    model.eval(); acc = RegressionAccumulator(); out = []
    center, scale = float(statistics["target_center"]), float(statistics["target_scale"])
    for start in range(0, len(data["target"]), batch_size):
        sl = slice(start, start + batch_size)
        pred = _forward(model, data, sl).float().cpu().numpy() * scale + center
        acc.update(data["target_raw"][sl].cpu().numpy(), pred); out.append(pred)
    return acc.summary(), np.concatenate(out)


def train_embedding(config: dict, volume_root: Path, output: Path, commit: Callable[[], None]) -> dict:
    """Train one raw-history EU predictor variant on GPU (user-embedding dimension 0 = no embedding) with AdamW and
    early stopping on validation MSE, saving the best checkpoint, history and summary (committing the volume).

    Reuses a finished run in `output`.
    """
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "run_summary.json").exists():
        import json
        return json.loads((output / "run_summary.json").read_text())
    import json
    device = torch.device(config.get("device", "cuda"))
    data_root = volume_root / config["data_root"].lstrip("/")
    for filename, digest in config["data_sha256"].items():
        if _sha256(data_root / filename) != digest:
            raise AssertionError(f"Input checksum mismatch: {filename}")
    base_contract = json.loads((data_root / "feature_contract.json").read_text())
    frozen = json.loads((data_root / "nb11_training_statistics.json").read_text())
    extras = list(config["extras"])
    contract = extended_contract(base_contract, extras)
    mom = moments(data_root / "train.parquet", extras + ["EU"])
    statistics = {"continuous_center": {**frozen["continuous_center"], **{c: mom[c][0] for c in extras}},
                  "continuous_scale": {**frozen["continuous_scale"], **{c: mom[c][1] for c in extras}},
                  "target_center": mom["EU"][0], "target_scale": mom["EU"][1],
                  "normalization": "frozen Notebook 11 statistics for the 94 inputs; extra inputs and the EU target from the training rows (roles 0-3)"}
    missing = [f for f in contract["continuous_features"] if f not in statistics["continuous_center"]]
    if missing:
        raise AssertionError(f"No normalization for {missing}")
    load_started = perf_counter()
    train, _ = _preload(data_root / "train.parquet", int(config["train_rows"]), (0, 1, 2, 3), contract, statistics, device, keep_metadata=False)
    validation, vmeta = _preload(data_root / "validation.parquet", int(config["validation_rows"]), (4,), contract, statistics, device, keep_metadata=True)
    dim = int(config["user_embedding_dim"])
    users_sorted = np.unique(pq.read_table(data_root / "train.parquet", columns=["user_id"]).column(0).to_numpy().astype(np.int64))
    np.save(output / "user_index.npy", users_sorted)
    train["user_index"] = _user_index(data_root / "train.parquet", users_sorted, device)
    validation["user_index"] = _user_index(data_root / "validation.parquet", users_sorted, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    load_seconds = perf_counter() - load_started
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    print(f"Loaded {config['train_rows']:,} training and {config['validation_rows']:,} validation rows on {gpu_name} ({load_seconds:.0f}s); "
          f"{len(users_sorted):,} training users; validation rows without a user vector: {int((validation['user_index'] == 0).sum())}", flush=True)
    seed = int(config["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    hidden = tuple(config["hidden_sizes"])
    if dim > 0:
        model = EUWithUserEmbedding(contract, hidden, float(config["dropout"]), len(users_sorted), dim, list(config["content_features"])).to(device)
        emb_params = list(model.user.parameters()) + list(model.content.parameters())
        ids = {id(p) for p in emb_params}
        groups = [{"params": [p for p in model.parameters() if id(p) not in ids], "weight_decay": float(config["weight_decay"])},
                  {"params": emb_params, "weight_decay": float(config["embedding_weight_decay"])}]
    else:
        model = EURegressor(contract, hidden, float(config["dropout"])).to(device)
        groups = [{"params": list(model.parameters()), "weight_decay": float(config["weight_decay"])}]
    optimizer = torch.optim.AdamW(groups, lr=float(config["lr"]))
    spec = {"feature_contract": contract, "normalization": statistics,
            "architecture": {"hidden_sizes": list(hidden), "dropout_after_each_hidden_layer": float(config["dropout"]),
                             "user_embedding_dim": dim, "content_features": list(config.get("content_features", [])) if dim > 0 else [],
                             "content_categories": list(CONTENT_CATEGORIES) if dim > 0 else [], "n_users": int(len(users_sorted)),
                             "model_class": type(model).__name__},
            "run_name": config["run_name"], "variant": config["variant"], "extras": extras}
    spec["training_fingerprint"] = json_fingerprint(spec)
    atomic_json(output / "model_spec.json", spec)
    atomic_json(output / "training_statistics.json", statistics)
    n_train, batch_size = int(config["train_rows"]), int(config["training_batch_size"])
    best_mse, stale, best_epoch, history = math.inf, 0, 0, []
    scale2 = statistics["target_scale"] ** 2
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    fit_started = perf_counter()
    for epoch in range(1, int(config["max_epochs"]) + 1):
        tick = perf_counter(); model.train()
        order = torch.randperm(n_train, device=device)
        sse = torch.zeros((), device=device, dtype=torch.float64)
        for start in range(0, n_train, batch_size):
            idx = order[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                pred = _forward(model, train, idx)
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
            atomic_torch_save(output / "best_model.pt", {"state_dict": model.state_dict(), "epoch": epoch, "validation_metrics_raw_eu": metrics,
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
    target, users = table["EU"].to_numpy(), table["user_id"].to_numpy()
    original = np.isin(users, np.asarray(config["original_user_ids"], dtype=np.int64))
    summary = {"status": "complete", "run_name": config["run_name"], "variant": config["variant"], "extras": extras, "user_embedding_dim": dim,
               "train_rows": n_train, "validation_rows": int(config["validation_rows"]), "validation_metrics": metrics,
               "validation_r2_original_2193_users": r2_by_group(target, prediction, original) if original.any() else None,
               "validation_r2_added_users": r2_by_group(target, prediction, ~original) if (~original).any() else None,
               "best_epoch": best_epoch, "epochs_run": len(history), "fit_seconds": perf_counter() - fit_started,
               "load_seconds": load_seconds, "worker_total_seconds": perf_counter() - started, "gpu_name": gpu_name,
               "model_sha256": _sha256(output / "best_model.pt"), "training_fingerprint": spec["training_fingerprint"], "config": config}
    atomic_json(output / "run_summary.json", summary)
    commit()
    return summary
