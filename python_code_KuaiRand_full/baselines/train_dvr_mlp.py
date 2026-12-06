"""Train the DVR baseline (Zheng et al., MM'22): WTG target, duration removed from
the inputs, and an adversarial duration regressor behind a gradient-reversal layer.

Shared with the completion ranker and the other baselines (see
train_baseline_mlp.py): training rows (role 0, April 8-11), early-stopping rows
(role 1, April 12), feature encoder and 256-128-64 trunk, AdamW, batch size,
gradient clipping, patience and seed. WTG labels come from
build_baseline_labels.py (1-second duration bins, merged where a bin has fewer
than 10,000 training rows).

DVR-specific pieces, as in the paper (Section 4, Appendix A):
  * Duration is removed from the inputs: the normalized i_video_duration_log1p
    column is set to 0 for every row, in training and in scoring.
  * Backbone Phi regresses WTG: y_hat = Phi(x), loss L_WTG = MSE(y_hat, WTG).
  * Adversary Psi is a 1x1 dense layer predicting duration from y_hat:
    d_hat = Psi(GRL(y_hat)), loss L_D = MSE(d_hat, d), where d is the
    standardized log duration (the paper does not state the duration scale).
  * Psi minimizes alpha * L_D; Phi minimizes L_WTG - alpha * L_D, implemented by
    minimizing L_WTG + alpha * L_D with a gradient-reversal layer between them.
  * alpha = 0.1 (paper, Appendix A.4).
  * Early stopping and model selection use the validation L_WTG.
  * Ranking score: y_hat (predicted WTG).

Deviation: the paper keeps only videos of 5-120 s, which drops under 0.1% of its
data; in KuaiRand it would drop 20.7% of the training rows, so all durations
are kept.

    python3 python_code_KuaiRand_full/baselines/train_dvr_mlp.py
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from time import time

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_baseline_mlp as tb  # noqa: E402

ALPHA = 0.1
DURATION_FEATURE = "i_video_duration_log1p"


class GradientReversal(torch.autograd.Function):
    """Autograd function that is the identity in the forward pass and flips the gradient's sign in the backward pass."""

    @staticmethod
    def forward(ctx, x):
        """Return the input unchanged."""
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        """Return the negated gradient."""
        return -grad


class DurationAdversary(nn.Module):
    """Psi: a 1x1 dense layer from predicted WTG to duration."""

    def __init__(self):
        """Create the 1x1 linear layer that predicts standardized log duration from the predicted WTG."""
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, y_hat: torch.Tensor) -> torch.Tensor:
        """Predict standardized log duration from y_hat through the gradient-reversal layer."""
        return self.linear(GradientReversal.apply(y_hat).unsqueeze(1)).squeeze(1)


def split_duration(continuous: torch.Tensor, index: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (inputs with the duration column set to 0, the standardized duration)."""
    duration = continuous[:, index].clone()
    masked = continuous.clone()
    masked[:, index] = 0.0
    return masked, duration


def losses(model, adversary, batch, index):
    """Return the DVR losses for a batch: WTG mean squared error, adversary duration MSE, and the number of valid rows.

    Duration is zeroed in the inputs before the forward pass; rows with a nonfinite WTG label are excluded.
    """
    continuous, duration = split_duration(batch["continuous"], index)
    y_hat = model(continuous, batch["binary"], batch["one_hot"], batch["embedding"])
    target = batch["baseline"][:, 1]
    weight = torch.isfinite(target).to(y_hat.dtype)
    count = weight.sum()
    denominator = count.clamp_min(1.0)
    l_wtg = ((y_hat - torch.nan_to_num(target)).pow(2) * weight).sum() / denominator
    l_d = ((adversary(y_hat) - duration).pow(2) * weight).sum() / denominator
    return l_wtg, l_d, count


def main() -> None:
    """Train DVR on April 8-11 with early stopping on April 12 (WTG MSE), using the completion ranker's encoder, trunk and
    optimizer settings, and save the best checkpoint, history and run summary.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="kuairand_baseline_dvr_apr08_11_train_apr12_val_v1")
    parser.add_argument("--max-epochs", type=int, default=0)
    parser.add_argument("--max-train-rows", type=int, default=0, help="smoke tests only")
    parser.add_argument("--max-validation-rows", type=int, default=0, help="smoke tests only")
    parser.add_argument("--parts", type=int, default=0, help="smoke tests only")
    args = parser.parse_args()

    project_root = tb.locate_project_root()
    nb05 = tb.load_notebook05(project_root)
    completion_dir = project_root / "python_code_KuaiRand_full" / "model_outputs" / tb.COMPLETION_RUN
    spec = json.loads((completion_dir / "model_spec.json").read_text())
    statistics = json.loads((completion_dir / "training_statistics.json").read_text())
    base = json.loads((completion_dir / "run_summary.json").read_text())["config"]
    contract = spec["feature_contract"]
    index = contract["continuous_features"].index(DURATION_FEATURE)
    label_dir = project_root / "processed_data_KuaiRand" / tb.LABEL_DIR_NAME
    label_statistics = json.loads((label_dir / "label_statistics.json").read_text())
    output_dir = completion_dir.parent / args.run_name
    if (output_dir / "run_summary.json").is_file():
        raise FileExistsError(f"{output_dir} already holds a finished run")
    output_dir.mkdir(parents=True, exist_ok=True)

    processed = project_root / "processed_data_KuaiRand"
    config = nb05.TrainingConfig(**{
        **{k: v for k, v in base.items() if k in nb05.TrainingConfig.__dataclass_fields__},
        **{k: processed / Path(base[k]).name for k in [
            "static_input_path", "static_schema_path", "preprocessing_summary_path",
            "history_output_dir", "context_output_dir", "dataset_dir", "partition_dir"]},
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
    model = tb.BaselineMLP(nb05, contract, config.hidden_sizes, config.dropout, 0.0).to(device)
    adversary = DurationAdversary().to(device)
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(adversary.parameters()),
                                  lr=config.learning_rate, weight_decay=config.weight_decay)

    def batches(role, epoch, shuffle, max_rows):
        """Yield batches of one session role (train or validation) from the shared baseline batch iterator."""
        size = config.batch_size if role == tb.TRAIN_ROLE else config.validation_batch_size
        return tb.iter_batches(nb05, config, contract, manifest, statistics, label_dir, role=role,
                               batch_size=size, epoch=epoch, shuffle=shuffle, max_rows=max_rows)

    def move(batch):
        """Move every tensor of a batch to the training device."""
        return {k: v.to(device, non_blocking=device.type == "cuda") for k, v in batch.items()}

    accumulate = torch.float32 if device.type == "mps" else torch.float64
    check_rows = not (args.max_train_rows or args.max_validation_rows)
    expected_train = tb.expected_valid_rows(nb05, config, manifest, label_dir, tb.TRAIN_ROLE) if check_rows else None
    expected_validation = tb.expected_valid_rows(nb05, config, manifest, label_dir, tb.VALIDATION_ROLE) if check_rows else None

    spec_out = {
        "model_class": "BaselineMLP", "method": "dvr", "gamma": None,
        "architecture": {"hidden_sizes": list(config.hidden_sizes), "activation": "SiLU",
                         "dropout_after_each_hidden_layer": config.dropout, "output": "one scalar"},
        "feature_contract": contract,
        "zeroed_input_features": [DURATION_FEATURE],
        "adversary": {"form": "1x1 dense layer on predicted WTG, gradient reversal", "alpha": ALPHA,
                      "duration_target": "standardized i_video_duration_log1p"},
        "normalization_source": str(completion_dir / "training_statistics.json"),
        "label_directory": str(label_dir),
        "label_source_dataset_fingerprint": label_statistics["source_dataset_fingerprint"],
        "ranking_score": "output (predicted WTG), with i_video_duration_log1p set to 0 after normalization",
        "training": {"rows": "partition role 0 (April 8-11)", "early_stopping": "role 1 (April 12), validation WTG MSE",
                     "optimizer": "AdamW", "learning_rate": config.learning_rate,
                     "weight_decay": config.weight_decay, "batch_size": config.batch_size,
                     "gradient_clip_norm": config.gradient_clip_norm, "max_epochs": config.max_epochs,
                     "patience": config.early_stopping_patience, "seed": config.random_seed},
    }
    print(json.dumps({"device": str(device), "method": "dvr", "alpha": ALPHA,
                      "parameters": int(sum(p.numel() for p in model.parameters())),
                      "output_dir": str(output_dir)}), flush=True)

    best, best_epoch, waited, history = float("inf"), 0, 0, []
    started = time()
    for epoch in range(1, config.max_epochs + 1):
        epoch_started = time()
        model.train()
        adversary.train()
        sums = torch.zeros(3, dtype=accumulate, device=device)  # WTG loss, duration loss, rows
        for batch in batches(tb.TRAIN_ROLE, epoch, True, args.max_train_rows):
            moved = move(batch)
            optimizer.zero_grad(set_to_none=True)
            l_wtg, l_d, count = losses(model, adversary, moved, index)
            (l_wtg + ALPHA * l_d).backward()
            if config.gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(adversary.parameters()),
                                               config.gradient_clip_norm)
            optimizer.step()
            sums += torch.stack([l_wtg.detach() * count, l_d.detach() * count, count]).to(accumulate)
        model.eval()
        adversary.eval()
        vsums = torch.zeros(3, dtype=accumulate, device=device)
        with torch.inference_mode():
            for batch in batches(tb.VALIDATION_ROLE, 0, False, args.max_validation_rows):
                l_wtg, l_d, count = losses(model, adversary, move(batch), index)
                vsums += torch.stack([l_wtg * count, l_d * count, count]).to(accumulate)
        train = sums.cpu().double().numpy()  # MPS has no float64: move to CPU first
        validation = vsums.cpu().double().numpy()
        train_rows, validation_rows = int(round(train[2])), int(round(validation[2]))
        if check_rows and (train_rows != expected_train or validation_rows != expected_validation):
            raise RuntimeError(f"Row count mismatch in epoch {epoch}: train {train_rows:,} vs {expected_train:,}, "
                               f"validation {validation_rows:,} vs {expected_validation:,}")
        validation_loss = validation[0] / max(validation_rows, 1)
        improved = validation_loss < best - config.early_stopping_min_delta
        if improved:
            best, best_epoch, waited = validation_loss, epoch, 0
            torch.save({"model_state_dict": model.state_dict(), "adversary_state_dict": adversary.state_dict(),
                        "model_spec": spec_out, "best_epoch": epoch, "best_validation_loss": best},
                       output_dir / "best_model.pt")
        else:
            waited += 1
        row = {"epoch": epoch, "seconds": round(time() - epoch_started, 2),
               "train_loss": train[0] / max(train_rows, 1), "train_duration_loss": train[1] / max(train_rows, 1),
               "train_rows": train_rows, "validation_loss": validation_loss,
               "validation_duration_loss": validation[1] / max(validation_rows, 1),
               "validation_rows": validation_rows, "improved": int(improved)}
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
        "status": "complete", "method": "dvr", "gamma": None, "alpha": ALPHA, "device": str(device),
        "epochs_run": len(history), "best_epoch": best_epoch, "best_validation_loss": best,
        "train_rows_per_epoch": history[-1]["train_rows"], "validation_rows": history[-1]["validation_rows"],
        "seconds": time() - started,
        "smoke_test": bool(args.max_train_rows or args.max_validation_rows or args.parts),
    }, indent=2))
    print(f"Saved best epoch {best_epoch} (validation WTG MSE {best:.6f}) to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
