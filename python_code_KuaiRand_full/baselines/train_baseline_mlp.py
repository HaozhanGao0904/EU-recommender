"""Train one debiasing baseline on the completion ranker's exact setup.

Shared with the completion ranker
(`model_outputs/kuairand_multitask_mlp_apr08_11_train_apr12_val_50epochs_v2`):
feature contract, input normalization (its training_statistics.json), feature
encoder, trunk (256-128-64, SiLU, dropout 0.1), training rows (partition role
0, April 8-11), early-stopping rows (role 1, April 12), AdamW (lr 1e-3, weight
decay 1e-5), batch size 16,384, gradient clip 5, patience 5, at most 50 epochs,
and random seed. The implementation of the shared pieces is executed directly
from Notebook 05, so it is the same code.

Only the output head and the loss change:

    d2q  one sigmoid output; MSE against the within-duration-group watch-time
         quantile (Zhan et al., KDD'22). Ranking score: the predicted quantile
         mapped back to watch time through the group's inverse CDF (Eq. 3).
    wtg  one linear output; MSE against Watch Time Gain (Zheng et al., MM'22).
         Ranking score: the predicted WTG.
    pda  one linear output f(u,i); BCE on completion with logit
         f(u,i) + gamma * log m_i^t, where m_i^t is the video's share of that
         day's exposures (Zhang et al., SIGIR'21, adapted to pointwise logs).
         Ranking score: f(u,i), the deconfounded ("PD") score.

Labels come from `build_baseline_labels.py`.

Usage (from the project root; the Mac uses MPS automatically):

    python3 python_code_KuaiRand_full/baselines/train_baseline_mlp.py --method d2q
    python3 python_code_KuaiRand_full/baselines/train_baseline_mlp.py --method wtg
    python3 python_code_KuaiRand_full/baselines/train_baseline_mlp.py --method pda --gamma 0.08
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import types
from pathlib import Path
from time import time
from typing import Any, Iterator

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch import nn

COMPLETION_RUN = "kuairand_multitask_mlp_apr08_11_train_apr12_val_50epochs_v2"
LABEL_DIR_NAME = "kuairand_baseline_labels_v1"
LABEL_COLUMNS = {"d2q_label": 0, "wtg_label": 1, "pda_logpop": 2, "d2q_group": 3}
METHODS = ("d2q", "wtg", "pda")
TRAIN_ROLE, VALIDATION_ROLE = 0, 1


def locate_project_root() -> Path:
    """Return the first of the working directory and this file's parents that holds processed_data_KuaiRand/ and
    python_code_KuaiRand_full/.
    """
    for candidate in [Path.cwd().resolve(), *Path(__file__).resolve().parents]:
        if (candidate / "processed_data_KuaiRand").is_dir() and (
            candidate / "python_code_KuaiRand_full"
        ).is_dir():
            return candidate
    raise FileNotFoundError("Could not locate the RecSys Research project root")


def load_notebook05(project_root: Path) -> types.ModuleType:
    """Execute Notebook 05's configuration and implementation cells as a module."""
    notebook = json.loads(
        (project_root / "python_code_KuaiRand_full" / "05_train_preperiod_multitask_mlp.ipynb").read_text()
    )
    configuration = "".join(notebook["cells"][1]["source"])
    implementation = "".join(notebook["cells"][6]["source"])
    if "CODE_VERSION = 4" not in implementation:
        raise AssertionError("Notebook 05 implementation is not the version that trained the completion ranker")
    # Drop the notebook-only display setup at the end of the cell.
    implementation = implementation.split("import pandas as pd\nfrom IPython.display import display")[0]
    module = types.ModuleType("nb05")
    module.__dict__["__file__"] = str(project_root / "python_code_KuaiRand_full" / "nb05_embedded.py")
    sys.modules["nb05"] = module
    previous = Path.cwd()
    os.chdir(project_root)
    try:
        configuration = configuration.split("print({")[0]  # skip the notebook's display
        exec(compile(configuration, "nb05_configuration", "exec"), module.__dict__)
        exec(compile(implementation, "nb05_implementation", "exec"), module.__dict__)
    finally:
        os.chdir(previous)
    return module


class BaselineMLP(nn.Module):
    """Notebook 05 encoder and trunk with one scalar output."""

    def __init__(self, nb05: types.ModuleType, contract: dict[str, Any],
                 hidden_sizes: tuple[int, int, int], dropout: float, output_bias: float):
        """Build Notebook 05's feature encoder and three-layer trunk (SiLU, dropout) with one scalar head initialized at
        `output_bias`.
        """
        super().__init__()
        self.encoder = nb05.FeatureEncoder(contract)
        layers: list[nn.Module] = []
        width = self.encoder.output_dimension
        for hidden in hidden_sizes:
            layers.extend([nn.Linear(width, hidden), nn.SiLU(), nn.Dropout(dropout)])
            width = hidden
        self.trunk = nn.Sequential(*layers)
        # Same initialization detail as MultiHeadMLP: UNKNOWN one-hot columns start at zero.
        first = self.trunk[0]
        unknown_column = len(contract["continuous_features"]) + len(contract["binary_features"])
        with torch.no_grad():
            for cardinality in self.encoder.one_hot_cardinalities:
                first.weight[:, unknown_column].zero_()
                unknown_column += cardinality
        self.head = nn.Linear(hidden_sizes[-1], 1)
        with torch.no_grad():
            self.head.bias.fill_(float(output_bias))

    def forward(self, continuous, binary, one_hot, embedding) -> torch.Tensor:
        """Return the scalar output (logit or regression value) for each row."""
        hidden = self.trunk(self.encoder(continuous, binary, one_hot, embedding))
        return self.head(hidden).squeeze(1)


def iter_batches(nb05, config, contract, manifest, statistics, label_dir: Path, *,
                 role: int, batch_size: int, epoch: int, shuffle: bool,
                 max_rows: int = 0) -> Iterator[dict[str, torch.Tensor]]:
    """Notebook 05's role-filtered streaming, plus the row-aligned baseline labels."""
    columns = list(dict.fromkeys([
        *contract["continuous_features"], *contract["binary_features"],
        *contract["one_hot_features"], *contract["embedding_features"],
        *nb05.TARGET_COLUMNS, *nb05.MASK_COLUMNS,
    ]))
    rng = np.random.default_rng(config.random_seed + 104_729 * epoch)
    part_paths = nb05._part_paths(config, manifest)
    if shuffle:
        rng.shuffle(part_paths)
    emitted = 0
    for path in part_paths:
        parquet_file = pq.ParquetFile(path)
        roles = np.load(nb05._partition_sidecar_path(config, path.name), mmap_mode="r")
        labels = np.load(label_dir / "parts" / f"{path.stem}.npy", mmap_mode="r")
        if len(roles) != parquet_file.metadata.num_rows or len(labels) != len(roles):
            raise ValueError(f"Sidecar length mismatch: {path.name}")
        offsets = np.zeros(parquet_file.metadata.num_row_groups + 1, dtype=np.int64)
        offsets[1:] = np.cumsum([parquet_file.metadata.row_group(i).num_rows
                                 for i in range(parquet_file.metadata.num_row_groups)])
        row_groups = np.arange(parquet_file.metadata.num_row_groups)
        if shuffle:
            rng.shuffle(row_groups)
        for row_group in row_groups:
            start_row, consumed = int(offsets[int(row_group)]), 0
            for batch in parquet_file.iter_batches(row_groups=[int(row_group)], columns=columns,
                                                   batch_size=config.read_batch_rows, use_threads=True):
                table = pa.Table.from_batches([batch])
                lo = start_row + consumed
                codes = np.asarray(roles[lo: lo + len(table)], dtype=np.uint8)
                block_labels = np.asarray(labels[lo: lo + len(table)], dtype=np.float32)
                consumed += len(table)
                positions = np.flatnonzero(codes == role)
                if shuffle and len(positions) > 1:
                    rng.shuffle(positions)
                for begin in range(0, len(positions), batch_size):
                    chosen = positions[begin: begin + batch_size]
                    if max_rows:
                        chosen = chosen[: max(max_rows - emitted, 0)]
                    if len(chosen) == 0:
                        if max_rows and emitted >= max_rows:
                            return
                        continue
                    out = nb05._batch_from_table(table, chosen, contract, statistics)
                    out["baseline"] = torch.from_numpy(np.ascontiguousarray(block_labels[chosen]))
                    yield out
                    emitted += len(chosen)
                    if max_rows and emitted >= max_rows:
                        return


def expected_valid_rows(nb05, config, manifest, label_dir: Path, role: int) -> int:
    """Rows of one partition role with a valid label (play time and duration valid,
    i.e. mask_y_complete == 1): the exact count every epoch must see."""
    total = 0
    for path in nb05._part_paths(config, manifest):
        roles = np.load(nb05._partition_sidecar_path(config, path.name), mmap_mode="r")
        labels = np.load(label_dir / "parts" / f"{path.stem}.npy", mmap_mode="r")
        total += int(np.count_nonzero((np.asarray(roles) == role) & np.isfinite(np.asarray(labels[:, 0]))))
    return total


def method_loss(method: str, output: torch.Tensor, batch: dict[str, torch.Tensor],
                gamma: float, complete_index: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean loss over valid rows and the number of valid rows (a device tensor).

    Invalid rows get weight zero instead of being indexed out: same value, but
    no data-dependent shapes or host synchronization (slow on MPS)."""
    if method == "d2q":
        target = batch["baseline"][:, 0]
        valid = torch.isfinite(target)
        error = (torch.sigmoid(output) - torch.nan_to_num(target)).pow(2)
    elif method == "wtg":
        target = batch["baseline"][:, 1]
        valid = torch.isfinite(target)
        error = (output - torch.nan_to_num(target)).pow(2)
    else:
        target = batch["targets"][:, complete_index]
        valid = batch["masks"][:, complete_index] == 1
        logit = output + gamma * torch.nan_to_num(batch["baseline"][:, 2])
        error = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    weight = valid.to(output.dtype)
    count = weight.sum()
    return (error * weight).sum() / count.clamp_min(1.0), count


def evaluate(model, method, gamma, complete_index, batches, device) -> dict[str, float]:
    """Return the mean validation loss of the baseline's objective (and row count) over the given batches."""
    model.eval()
    accumulate = torch.float32 if device.type == "mps" else torch.float64  # MPS has no float64
    total = torch.zeros((), dtype=accumulate, device=device)
    rows = torch.zeros((), dtype=accumulate, device=device)
    with torch.inference_mode():
        for batch in batches:
            moved = {k: v.to(device, non_blocking=device.type == "cuda") for k, v in batch.items()}
            output = model(moved["continuous"], moved["binary"], moved["one_hot"], moved["embedding"])
            loss, count = method_loss(method, output, moved, gamma, complete_index)
            total += loss.to(total.dtype) * count.to(total.dtype)
            rows += count.to(rows.dtype)
    rows_value = int(round(float(rows)))
    return {"loss": float(total) / max(rows_value, 1), "rows": rows_value}


def main() -> None:
    """Train one baseline (D2Q, WTG or PDA with a given gamma) on April 8-11 with early stopping on April 12, using the
    completion ranker's features, network and optimizer; saves the best checkpoint, history and run summary.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--gamma", type=float, default=0.0, help="PDA popularity exponent")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--max-epochs", type=int, default=0, help="0 keeps the completion ranker's 50")
    parser.add_argument("--max-train-rows", type=int, default=0, help="smoke tests only")
    parser.add_argument("--max-validation-rows", type=int, default=0, help="smoke tests only")
    parser.add_argument("--parts", type=int, default=0, help="smoke tests only: use the first N parts")
    args = parser.parse_args()
    if args.method == "pda" and args.gamma <= 0:
        raise ValueError("PDA needs --gamma > 0")

    project_root = locate_project_root()
    nb05 = load_notebook05(project_root)
    completion_dir = project_root / "python_code_KuaiRand_full" / "model_outputs" / COMPLETION_RUN
    spec = json.loads((completion_dir / "model_spec.json").read_text())
    statistics = json.loads((completion_dir / "training_statistics.json").read_text())
    summary = json.loads((completion_dir / "run_summary.json").read_text())
    contract = spec["feature_contract"]
    base = summary["config"]
    label_dir = project_root / "processed_data_KuaiRand" / LABEL_DIR_NAME
    label_statistics = json.loads((label_dir / "label_statistics.json").read_text())

    suffix = f"_gamma{args.gamma:.2f}".replace(".", "p") if args.method == "pda" else ""
    run_name = args.run_name or f"kuairand_baseline_{args.method}{suffix}_apr08_11_train_apr12_val_v1"
    output_dir = completion_dir.parent / run_name
    if (output_dir / "run_summary.json").is_file():
        raise FileExistsError(f"{output_dir} already holds a finished run")
    output_dir.mkdir(parents=True, exist_ok=True)

    config = nb05.TrainingConfig(**{
        **{k: v for k, v in base.items() if k in nb05.TrainingConfig.__dataclass_fields__},
        "static_input_path": project_root / "processed_data_KuaiRand" / Path(base["static_input_path"]).name,
        "static_schema_path": project_root / "processed_data_KuaiRand" / Path(base["static_schema_path"]).name,
        "preprocessing_summary_path": project_root / "processed_data_KuaiRand" / Path(base["preprocessing_summary_path"]).name,
        "history_output_dir": project_root / "processed_data_KuaiRand" / Path(base["history_output_dir"]).name,
        "context_output_dir": project_root / "processed_data_KuaiRand" / Path(base["context_output_dir"]).name,
        "dataset_dir": project_root / "processed_data_KuaiRand" / Path(base["dataset_dir"]).name,
        "partition_dir": project_root / "processed_data_KuaiRand" / Path(base["partition_dir"]).name,
        "output_dir": output_dir,
        "hidden_sizes": tuple(base["hidden_sizes"]),
        "max_epochs": args.max_epochs or int(base["max_epochs"]),
    })
    manifest = json.loads((config.dataset_dir / "dataset_manifest.json").read_text())
    if label_statistics["source_dataset_fingerprint"] != manifest["fingerprint"]:
        raise AssertionError("Labels were built from a different dataset cache")
    if args.parts:
        manifest = {**manifest, "part_names": manifest["part_names"][: args.parts]}

    random.seed(config.random_seed)
    np.random.seed(config.random_seed)
    torch.manual_seed(config.random_seed)
    device = nb05._resolve_device(config.device)
    complete_index = nb05.TARGET_COLUMNS.index("y_complete")

    if args.method == "pda":
        p = float(statistics["target_statistics"]["train"]["y_complete"]["prevalence"]) \
            if "train" in statistics.get("target_statistics", {}) else 0.12
        mean_logpop = float(label_statistics["pda"]["logpop_quantiles_role0_5pct_sample"]["0.5"])
        output_bias = float(np.log(p / (1 - p))) - args.gamma * mean_logpop
    else:
        output_bias = 0.0
    model = BaselineMLP(nb05, contract, config.hidden_sizes, config.dropout, output_bias).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    def batches(role: int, epoch: int, shuffle: bool, max_rows: int):
        """Yield batches of one session role (train or validation) with the baseline labels attached."""
        size = config.batch_size if role == TRAIN_ROLE else config.validation_batch_size
        return iter_batches(nb05, config, contract, manifest, statistics, label_dir, role=role,
                            batch_size=size, epoch=epoch, shuffle=shuffle, max_rows=max_rows)

    spec_out = {
        "model_class": "BaselineMLP",
        "method": args.method,
        "gamma": args.gamma if args.method == "pda" else None,
        "architecture": {"hidden_sizes": list(config.hidden_sizes), "activation": "SiLU",
                         "dropout_after_each_hidden_layer": config.dropout, "output": "one scalar"},
        "feature_contract": contract,
        "normalization_source": str(completion_dir / "training_statistics.json"),
        "label_directory": str(label_dir),
        "label_source_dataset_fingerprint": label_statistics["source_dataset_fingerprint"],
        "ranking_score": {
            "d2q": "inverse_quantiles[group(i_video_duration_log1p)] evaluated at sigmoid(output)",
            "wtg": "output",
            "pda": "output (f(u,i); popularity term removed)",
        }[args.method],
        "d2q_tables": str(label_dir / "d2q_tables.npz") if args.method == "d2q" else None,
        "training": {"rows": "partition role 0 (April 8-11)", "early_stopping": "role 1 (April 12)",
                     "optimizer": "AdamW", "learning_rate": config.learning_rate,
                     "weight_decay": config.weight_decay, "batch_size": config.batch_size,
                     "gradient_clip_norm": config.gradient_clip_norm, "max_epochs": config.max_epochs,
                     "patience": config.early_stopping_patience, "seed": config.random_seed},
    }
    print(json.dumps({"device": str(device), "method": args.method, "gamma": args.gamma,
                      "parameters": int(sum(p.numel() for p in model.parameters())),
                      "output_dir": str(output_dir)}), flush=True)

    check_rows = not (args.max_train_rows or args.max_validation_rows)
    expected_train = expected_valid_rows(nb05, config, manifest, label_dir, TRAIN_ROLE) if check_rows else None
    expected_validation = expected_valid_rows(nb05, config, manifest, label_dir, VALIDATION_ROLE) if check_rows else None
    best, best_epoch, waited, history = float("inf"), 0, 0, []
    started = time()
    for epoch in range(1, config.max_epochs + 1):
        epoch_started = time()
        model.train()
        accumulate = torch.float32 if device.type == "mps" else torch.float64
        train_total = torch.zeros((), dtype=accumulate, device=device)
        train_rows_t = torch.zeros((), dtype=accumulate, device=device)
        for batch in batches(TRAIN_ROLE, epoch, True, args.max_train_rows):
            # Blocking copies off CUDA: an asynchronous copy to MPS can read a CPU
            # buffer after the next batch has replaced it (seen as extra rows).
            moved = {k: v.to(device, non_blocking=device.type == "cuda") for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            output = model(moved["continuous"], moved["binary"], moved["one_hot"], moved["embedding"])
            loss, count = method_loss(args.method, output, moved, args.gamma, complete_index)
            loss.backward()
            if config.gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
            optimizer.step()
            train_total += loss.detach().to(accumulate) * count.to(accumulate)
            train_rows_t += count.to(accumulate)
        train_rows = int(round(float(train_rows_t)))
        train_total = float(train_total)
        validation = evaluate(model, args.method, args.gamma, complete_index,
                              batches(VALIDATION_ROLE, 0, False, args.max_validation_rows), device)
        if check_rows and (train_rows != expected_train or validation["rows"] != expected_validation):
            raise RuntimeError(
                f"Row count mismatch in epoch {epoch}: train {train_rows:,} vs {expected_train:,}, "
                f"validation {validation['rows']:,} vs {expected_validation:,}; input batches were corrupted"
            )
        improved = validation["loss"] < best - config.early_stopping_min_delta
        if improved:
            best, best_epoch, waited = validation["loss"], epoch, 0
            torch.save({"model_state_dict": model.state_dict(), "model_spec": spec_out,
                        "best_epoch": epoch, "best_validation_loss": best}, output_dir / "best_model.pt")
        else:
            waited += 1
        row = {"epoch": epoch, "seconds": round(time() - epoch_started, 2),
               "train_loss": train_total / max(train_rows, 1), "train_rows": train_rows,
               "validation_loss": validation["loss"], "validation_rows": validation["rows"],
               "improved": int(improved)}
        history.append(row)
        print(json.dumps(row), flush=True)
        with (output_dir / "training_history.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        if waited >= config.early_stopping_patience:
            print(f"Early stopping at epoch {epoch}; best epoch {best_epoch}", flush=True)
            break

    (output_dir / "model_spec.json").write_text(json.dumps(spec_out, indent=2))
    (output_dir / "run_summary.json").write_text(json.dumps({
        "status": "complete", "method": args.method, "gamma": spec_out["gamma"],
        "device": str(device), "epochs_run": len(history), "best_epoch": best_epoch,
        "best_validation_loss": best, "train_rows_per_epoch": history[-1]["train_rows"],
        "validation_rows": history[-1]["validation_rows"], "seconds": time() - started,
        "smoke_test": bool(args.max_train_rows or args.max_validation_rows or args.parts),
    }, indent=2))
    print(f"Saved best epoch {best_epoch} (validation loss {best:.6f}) to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
