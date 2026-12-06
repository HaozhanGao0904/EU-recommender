"""Train the EU predictor with text and author features (copy of modal_train_utility_only_eu_predictor.py; run name, inputs and variants differ), Modal L40S (copy of modal_train_expanded_eu_predictor.py; run name and variants differ).

    python text_author_features/modal_train_text_author_eu_predictor.py launch
    python text_author_features/modal_train_text_author_eu_predictor.py collect
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import modal
import numpy as np

PROJECT_ROOT = Path(__import__("os").environ.get("CFP_ROOT", str(Path(__file__).resolve().parents[2])))
CODE_ROOT = PROJECT_ROOT / "python_code_KuaiRand_full"
RUN_NAME = "kuairand_eu_predictor_text_author_v1"
OUTPUT_ROOT = PROJECT_ROOT / "processed_data_KuaiRand" / RUN_NAME
INPUTS = OUTPUT_ROOT / "inputs"
REMOTE_ROOT = f"/expanded_predictor/{RUN_NAME}"
VOLUME_NAME = "recsys-kuairand-random-features"
APP_NAME = "kuairand-text-author-eu-predictor"
MODULES = ["kuairand_eu_mlp.py", "kuairand_multitask_mlp.py", "kuairand_large_eu_training.py", "kuairand_expanded_eu_training.py"]
TEXT_AUTHOR = ['text_pc_00', 'text_pc_01', 'text_pc_02', 'text_pc_03', 'text_pc_04', 'text_pc_05', 'text_pc_06', 'text_pc_07', 'text_pc_08', 'text_pc_09', 'text_pc_10', 'text_pc_11', 'text_pc_12', 'text_pc_13', 'text_pc_14', 'text_pc_15', 'text_pc_16', 'text_pc_17', 'text_pc_18', 'text_pc_19', 'text_pc_20', 'text_pc_21', 'text_pc_22', 'text_pc_23', 'text_pc_24', 'text_pc_25', 'text_pc_26', 'text_pc_27', 'text_pc_28', 'text_pc_29', 'text_pc_30', 'text_pc_31', 'has_text', 'taste_cos', 'taste_n_log1p', 'taste_resid_dot', 'ua_resid', 'ua_n_log1p', 'author_q', 'author_n_log1p']
VARIANTS = {"text_author": ["s_mu_hat", "s_sigma_hat", "s_v_hat"] + TEXT_AUTHOR}

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)
image = (
    modal.Image.from_registry("pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime", add_python="3.11")
    .pip_install("numpy==2.1.3", "pandas==2.2.3", "polars==1.32.0", "pyarrow==21.0.0")
    .env({"PYTHONPATH": "/opt/kuairand_code", "OMP_NUM_THREADS": "8"})
)
for _m in MODULES:
    image = image.add_local_file(str(CODE_ROOT / _m), f"/opt/kuairand_code/{_m}")


def _read_json(path: Path) -> dict:
    """Read a JSON file into a dict."""
    return json.loads(path.read_text())


def _write_json(path: Path, value: dict) -> None:
    """Write a dict as indented JSON (non-JSON numbers as floats), creating the folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=float) + "\n")


def _sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in 8 MB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stage_inputs() -> dict:
    """Build the training configuration (network, optimizer, early stopping, seed 20260724, data and code hashes), upload
    the train and validation files to the Modal volume once, and return the configuration, which must match a saved one.
    """
    manifest = _read_json(INPUTS / "inputs_manifest.json")
    nb11_stats = PROJECT_ROOT / "processed_data_KuaiRand/kuairand_eu_prediction_mlp_v1_75epochs/training_statistics.json"
    files = {"train.parquet": INPUTS / "train.parquet", "validation.parquet": INPUTS / "validation.parquet",
             "feature_contract.json": INPUTS / "feature_contract.json", "nb11_training_statistics.json": nb11_stats}
    original = np.load(PROJECT_ROOT / "processed_data_KuaiRand/kuairand_structural_eu_estimation_v1/structural_fixed_inputs.npz")["user_ids"]
    config = {"run_name": RUN_NAME, "hidden_sizes": [1024, 512, 256, 128, 64], "dropout": 0.1, "lr": 0.001,
              "weight_decay": 1e-5, "gradient_clip_norm": 5.0, "training_batch_size": 16384, "evaluation_batch_size": 65536,
              "max_epochs": 150, "patience": 10, "min_delta": 1e-5, "seed": 20260724,
              "train_rows": manifest["train_rows"], "validation_rows": manifest["validation_rows"],
              "data_root": f"{REMOTE_ROOT}/inputs", "data_sha256": {k: _sha256(v) for k, v in files.items()},
              "code_sha256": {m: _sha256(CODE_ROOT / m) for m in MODULES},
              "original_user_ids": [int(u) for u in original]}
    config["run_fingerprint"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    path = OUTPUT_ROOT / "launch_config.json"
    if path.exists() and (OUTPUT_ROOT / "assets_staged.json").exists():
        if _read_json(path) != config:
            raise ValueError("Existing run has a different configuration")
        return config
    _write_json(path, config)
    print(f"Uploading {sum(p.stat().st_size for p in files.values()) / 2**30:.2f} GiB", flush=True)
    with volume.batch_upload(force=True) as batch:
        for name, local in files.items():
            batch.put_file(str(local), f"{REMOTE_ROOT}/inputs/{name}")
    _write_json(OUTPUT_ROOT / "assets_staged.json", {"run_fingerprint": config["run_fingerprint"]})
    return config


@app.function(image=image, volumes={"/vol": volume}, gpu="L40S", cpu=8, memory=65536, timeout=3 * 3600, retries=0)
def train(config: dict, variant: str) -> dict:
    """Modal GPU task: train one variant (its extra feature columns) with kuairand_expanded_eu_training.train_expanded.
    """
    from kuairand_expanded_eu_training import train_expanded
    cfg = {**config, "variant": variant, "extras": VARIANTS[variant]}
    out = Path("/vol") / REMOTE_ROOT.lstrip("/") / "results" / variant
    return train_expanded(cfg, Path("/vol"), out, volume.commit)


def launch() -> dict:
    """Stage the inputs and start one training job per variant on Modal (detached); returns the existing record if
    already launched.
    """
    config = stage_inputs()
    path = OUTPUT_ROOT / "launch.json"
    if path.exists():
        return _read_json(path)
    with modal.enable_output(), app.run(detach=True):
        calls = {v: train.spawn(config, v).object_id for v in VARIANTS}
    record = {"app_name": APP_NAME, "function_call_ids": calls, "remote_results": f"{REMOTE_ROOT}/results"}
    _write_json(path, record)
    print(json.dumps(record, indent=2), flush=True)
    return record


def collect() -> dict:
    """Wait for every variant to finish, download its model files and check the checkpoint's SHA-256; returns the summaries.
    """
    record = _read_json(OUTPUT_ROOT / "launch.json")
    out = {}
    for variant, call_id in record["function_call_ids"].items():
        out[variant] = modal.FunctionCall.from_id(call_id).get()
        for name in ["best_model.pt", "model_spec.json", "training_statistics.json", "training_history.csv",
                     "validation_predictions.parquet", "run_summary.json"]:
            target = OUTPUT_ROOT / "results" / variant / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.with_suffix(target.suffix + ".download").open("wb") as handle:
                for block in volume.read_file(f"{record['remote_results']}/{variant}/{name}"):
                    handle.write(block)
            target.with_suffix(target.suffix + ".download").replace(target)
        if _sha256(OUTPUT_ROOT / "results" / variant / "best_model.pt") != out[variant]["model_sha256"]:
            raise AssertionError("checkpoint checksum mismatch")
    _write_json(OUTPUT_ROOT / "collected_summary.json", {v: {k: s[k] for k in ["validation_metrics", "validation_r2_original_2193_users", "validation_r2_added_users", "best_epoch", "epochs_run", "fit_seconds"]} for v, s in out.items()})
    print(json.dumps({v: s["validation_metrics"]["r2"] for v, s in out.items()}), flush=True)
    return out


if __name__ == "__main__":
    {"launch": launch, "collect": collect}[sys.argv[1]]()
