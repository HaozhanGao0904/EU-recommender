"""Train the raw-history EU predictor, four variants in parallel on Modal L40S: no user embedding, and user embeddings with
d = 8, 16, 32 (copy of modal_train_text_author_eu_predictor.py; run name, inputs, training module and variants differ).
Extras = the 3 structural features + the 62 raw-history columns (read from the inputs manifest); no other EU-based feature.

    python text_author_features/modal_train_raw_history_eu_predictor.py launch
    python text_author_features/modal_train_raw_history_eu_predictor.py collect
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
RUN_NAME = "kuairand_eu_predictor_raw_history_v1"
OUTPUT_ROOT = PROJECT_ROOT / "processed_data_KuaiRand" / RUN_NAME
INPUTS = OUTPUT_ROOT / "inputs"
REMOTE_ROOT = f"/expanded_predictor/{RUN_NAME}"
VOLUME_NAME = "recsys-kuairand-random-features"
APP_NAME = "kuairand-raw-history-eu-predictor"
MODULES = ["kuairand_eu_mlp.py", "kuairand_multitask_mlp.py", "kuairand_large_eu_training.py", "kuairand_expanded_eu_training.py",
           "text_author_features/kuairand_user_embedding_eu_training.py"]
VARIANTS = {"v0_no_embedding": 0, "v1_user_emb_8": 8, "v2_user_emb_16": 16, "v3_user_emb_32": 32}  # user embedding dimension d
CONTENT_BASE = ["i_video_duration_log1p"]  # video-side base column; the rest of the content inputs come from the manifest

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)
image = (
    modal.Image.from_registry("pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime", add_python="3.11")
    .pip_install("numpy==2.1.3", "pandas==2.2.3", "polars==1.32.0", "pyarrow==21.0.0")
    .env({"PYTHONPATH": "/opt/kuairand_code", "OMP_NUM_THREADS": "8"})
)
for _m in MODULES:
    image = image.add_local_file(str(CODE_ROOT / _m), f"/opt/kuairand_code/{Path(_m).name}")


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
              "original_user_ids": [int(u) for u in original],
              "extras": ["s_mu_hat", "s_sigma_hat", "s_v_hat"] + manifest["new_columns"],
              "content_features": [c for c in manifest["new_columns"] if c.startswith(("text_pc_", "vid_", "auth_"))] + ["has_text"] + CONTENT_BASE,
              "embedding_weight_decay": 0.01, "device": "cuda"}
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
    """Modal GPU task: train one variant (user-embedding dimension 0, 8, 16 or 32) with
    kuairand_user_embedding_eu_training.train_embedding.
    """
    from kuairand_user_embedding_eu_training import train_embedding
    cfg = {**config, "variant": variant, "user_embedding_dim": VARIANTS[variant]}
    out = Path("/vol") / REMOTE_ROOT.lstrip("/") / "results" / variant
    return train_embedding(cfg, Path("/vol"), out, volume.commit)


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
                     "validation_predictions.parquet", "run_summary.json", "user_index.npy"]:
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
