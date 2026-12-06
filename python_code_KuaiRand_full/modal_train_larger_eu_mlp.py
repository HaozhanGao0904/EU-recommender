"""Run the larger original EU MLP on the existing full-data Modal cache.

Launch: modal run --detach python_code_KuaiRand_full/modal_train_larger_eu_mlp.py
Collect: python python_code_KuaiRand_full/modal_train_larger_eu_mlp.py --collect
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import modal


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CODE_ROOT = PROJECT_ROOT / "python_code_KuaiRand_full"
RUN_NAME = "kuairand_eu_mlp_wide_deep_v1_20261104"
OUTPUT_ROOT = PROJECT_ROOT / "processed_data_KuaiRand" / RUN_NAME
SOURCE_ROOT = PROJECT_ROOT / "processed_data_KuaiRand/kuairand_eu_prediction_mlp_v1_75epochs"
REMOTE_ROOT = f"/notebook11f/{RUN_NAME}"
VOLUME_NAME = "recsys-kuairand-random-features"
APP_NAME = "kuairand-larger-eu-mlp"
MODULES = ["kuairand_eu_mlp.py", "kuairand_multitask_mlp.py", "kuairand_large_eu_training.py"]

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)
image = (
    modal.Image.from_registry("pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime", add_python="3.11")
    .pip_install("numpy==2.1.3", "pandas==2.2.3", "polars==1.32.0", "pyarrow==21.0.0")
    .env({"PYTHONPATH": "/opt/kuairand_code", "POLARS_MAX_THREADS": "8", "OMP_NUM_THREADS": "8"})
)
for name in MODULES:
    image = image.add_local_file(str(CODE_ROOT / name), f"/opt/kuairand_code/{name}")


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
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stage_inputs() -> dict:
    """Reuse the already uploaded data; stage only frozen model metadata."""
    dataset = PROJECT_ROOT / "processed_data_KuaiRand/kuairand_eu_catboost_full_v1_20261104/inputs/sample_manifest.json"
    manifest = _read_json(dataset)
    assert manifest["train_rows"] == manifest["available_train_rows"] == 10_110_207
    assert manifest["validation_rows"] == 1_885_989
    assets = {
        "training_statistics.json": SOURCE_ROOT / "training_statistics.json",
        "baseline_model.pt": SOURCE_ROOT / "model/best_model.pt",
        "baseline_model_spec.json": SOURCE_ROOT / "model/model_spec.json",
        "baseline_summary.json": SOURCE_ROOT / "model/run_summary.json",
    }
    config = {
        "run_name": RUN_NAME, "hidden_sizes": [1024, 512, 256, 128, 64],
        "dropout": 0.1, "lr": 0.001, "weight_decay": 1e-5,
        "gradient_clip_norm": 5.0, "training_batch_size": 16384,
        "evaluation_batch_size": 65536, "max_epochs": 150,
        "patience": 10, "min_delta": 1e-5, "seed": 20260724,
        "train_rows": manifest["train_rows"], "validation_rows": manifest["validation_rows"],
        "data_root": "/notebook11e/kuairand_eu_catboost_full_v1_20261104/inputs",
        "data_sha256": manifest["input_sha256"],
        "assets_root": f"{REMOTE_ROOT}/assets", "remote_output_root": f"{REMOTE_ROOT}/results",
        "asset_sha256": {name: _sha256(path) for name, path in assets.items()},
        "code_sha256": {name: _sha256(CODE_ROOT / name) for name in MODULES},
        "original_model_sha256": _sha256(assets["baseline_model.pt"]),
        "normalization": "Exact frozen original Notebook 11 training statistics",
        "training_precision": "CUDA bfloat16 autocast with float32 loss; float32 validation",
        "shuffle": "Reshuffle the complete training rows every epoch; validation order fixed",
    }
    config["run_fingerprint"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    path = OUTPUT_ROOT / "launch_config.json"
    if path.exists():
        if _read_json(path) != config:
            raise ValueError("Existing larger-MLP run has a different configuration")
        if (OUTPUT_ROOT / "assets_staged.json").exists():
            return config
    _write_json(path, config)
    with volume.batch_upload(force=False) as batch:
        for name, local in assets.items():
            batch.put_file(str(local), f"{REMOTE_ROOT}/assets/{name}")
        batch.put_file(str(path), f"{REMOTE_ROOT}/assets/launch_config.json")
    _write_json(OUTPUT_ROOT / "assets_staged.json", {"run_fingerprint": config["run_fingerprint"]})
    print(f"Reused full training/validation cache; staged only {sum(p.stat().st_size for p in assets.values()) / 2**20:.2f} MiB of original model metadata.", flush=True)
    return config


@app.function(image=image, volumes={"/vol": volume}, gpu="L40S", cpu=8, memory=65536, timeout=7200, max_containers=1, retries=0)
def train(config: dict) -> dict:
    """Modal GPU task: train the larger EU MLP (11f architecture) with kuairand_large_eu_training.train_larger_mlp."""
    from kuairand_large_eu_training import train_larger_mlp
    output = Path("/vol") / config["remote_output_root"].lstrip("/")
    return train_larger_mlp(config, Path("/vol"), output, volume.commit)


def launch_training() -> dict:
    """Stage the inputs and start the training on Modal (detached); returns the existing record if already launched."""
    config = stage_inputs()
    path = OUTPUT_ROOT / "launch.json"
    if path.exists():
        return _read_json(path)
    if train.is_hydrated:
        call = train.spawn(config)
    else:
        with modal.enable_output(), app.run(detach=True):
            call = train.spawn(config)
    record = {"app_name": APP_NAME, "run_name": RUN_NAME, "function_call_id": call.object_id, "volume": VOLUME_NAME, "remote_results": config["remote_output_root"]}
    _write_json(path, record)
    print(json.dumps(record, indent=2), flush=True)
    return record


def collect_results(wait: bool = True) -> dict:
    """Download the trained model and summary once finished (with `wait`, block until then), checking checksums."""
    summary_path = OUTPUT_ROOT / "run_summary.json"
    if summary_path.exists():
        summary = _read_json(summary_path)
    else:
        record = _read_json(OUTPUT_ROOT / "launch.json")
        call = modal.FunctionCall.from_id(record["function_call_id"])
        summary = call.get() if wait else call.get(timeout=0)
        for filename in ["best_model.pt", "model_spec.json", "training_statistics.json", "training_history.csv", "validation_predictions.parquet", "run_summary.json"]:
            temporary = OUTPUT_ROOT / f"{filename}.download"
            with temporary.open("wb") as target:
                for block in volume.read_file(f"{record['remote_results']}/{filename}"):
                    target.write(block)
            temporary.replace(OUTPUT_ROOT / filename)
    if _sha256(OUTPUT_ROOT / "best_model.pt") != summary["model_sha256"]:
        raise AssertionError("Downloaded larger-MLP checkpoint checksum mismatch")
    if _sha256(SOURCE_ROOT / "model/best_model.pt") != summary["original_model_sha256"]:
        raise AssertionError("Original MLP checkpoint changed")
    return summary


@app.local_entrypoint()
def main() -> None:
    """Modal local entry point: launch the training."""
    launch_training()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    arguments = parser.parse_args()
    if arguments.collect:
        print(json.dumps(collect_results(), indent=2))
    else:
        parser.error("Use modal run --detach to launch or --collect to download results")
