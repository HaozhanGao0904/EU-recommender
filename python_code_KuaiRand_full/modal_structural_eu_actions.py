"""Re-estimate structural EU with action equations on one Modal L40S GPU.

Before launching, run once locally (CPU, about 30 seconds):
    python python_code_KuaiRand_full/kuairand_structural_eu_actions.py prepare

Launch:  modal run --detach python_code_KuaiRand_full/modal_structural_eu_actions.py
Collect: python python_code_KuaiRand_full/modal_structural_eu_actions.py --collect

Uploads about 1.5 GB once (prepared structural rows, aligned action labels,
fixed inputs and the selected Notebook 10 checkpoint) and runs two fits in
parallel on three GPUs, all with the same optimizer:
  watch_only      : the Notebook 10 model re-optimized (no action equations) - the fair baseline
  actions         : action equations for like, follow, comment, share, profile entry
  actions_no_like : the same without like, so likes stay an external check
Results are downloaded into processed_data_KuaiRand/<RUN_NAME>/<variant>/.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import modal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CODE_ROOT = PROJECT_ROOT / "python_code_KuaiRand_full"
PROCESSED = PROJECT_ROOT / "processed_data_KuaiRand"
MODULE = "kuairand_structural_eu_actions.py"

RUN_NAME = "kuairand_structural_eu_actions_v1"
OUTPUT_ROOT = PROCESSED / RUN_NAME
REMOTE_ROOT = f"/structural_eu_actions/{RUN_NAME}"
VOLUME_NAME = "recsys-kuairand-random-features"
APP_NAME = "kuairand-structural-eu-actions"

# Fit settings. Remove is_like from "actions" to keep likes as an external outcome.
VARIANTS = {
    "watch_only": "",                                                          # re-optimized Notebook 10 model
    "actions": "is_like,is_follow,is_comment,is_forward,is_profile_enter",      # likes inside the likelihood
    "actions_no_like": "is_follow,is_comment,is_forward,is_profile_enter",      # likes kept as an external check
}
FIT_CONFIG = {
    "chunk_rows": 2_000_000,
    "outer_steps": 80,
    "inner_iter": 20,
    "action_block_iter": 100,
    "rel_tol": 1e-7,
    "patience": 3,
    "max_fit_minutes": 150,
}

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)
image = (
    modal.Image.from_registry("pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime", add_python="3.11")
    .pip_install("numpy==2.1.3", "pandas==2.2.3", "pyarrow==21.0.0")
    .env({"PYTHONPATH": "/opt/kuairand_code", "OMP_NUM_THREADS": "8"})
    .add_local_file(str(CODE_ROOT / MODULE), f"/opt/kuairand_code/{MODULE}")
)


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


def _input_files() -> list[Path]:
    """List the structural-estimation inputs and action labels to upload, checking that the labels match the rows."""
    prep = PROCESSED / "kuairand_structural_eu_estimation_v1"
    labels = PROCESSED / "kuairand_structural_eu_actions_labels_v1"
    manifest = _read_json(prep / "preparation_manifest.json")
    if not (labels / "action_label_manifest.json").exists():
        raise FileNotFoundError("Run `kuairand_structural_eu_actions.py prepare` first")
    if _read_json(labels / "action_label_manifest.json")["preparation_fingerprint"] != manifest["preparation_fingerprint"]:
        raise ValueError("Action labels were prepared for different structural rows")
    files = [prep / name for name in ["preparation_manifest.json", "measurement_feature_spec.json",
                                      "structural_fixed_inputs.npz", "meta_sessions.parquet"]]
    files += [prep / "prepared_interactions" / name for name in manifest["part_names"]]
    files += [labels / "action_label_manifest.json"] + [labels / "parts" / name for name in manifest["part_names"]]
    files += [PROCESSED / "kuairand_structural_eu_em_canonical_v3" / "best_em_structural_model.pt"]
    return files


def stage_inputs() -> dict:
    """Upload the inputs to the Modal volume (once) and return the run configuration, which must match a saved one."""
    files = _input_files()
    config = {
        "run_name": RUN_NAME,
        "variants": VARIANTS,
        **FIT_CONFIG,
        "code_sha256": _sha256(CODE_ROOT / MODULE),
        "input_sizes": {str(p.relative_to(PROCESSED)): p.stat().st_size for p in files},
        "remote_processed_root": f"{REMOTE_ROOT}/processed",
        "remote_output_root": f"{REMOTE_ROOT}/results",
    }
    config["run_fingerprint"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    path = OUTPUT_ROOT / "launch_config.json"
    if path.exists() and (OUTPUT_ROOT / "assets_staged.json").exists():
        if _read_json(path) != config:
            raise ValueError("Existing run has a different configuration; change RUN_NAME for a new run")
        return config
    _write_json(path, config)
    total = sum(p.stat().st_size for p in files)
    print(f"Uploading {len(files)} files ({total / 2**30:.2f} GiB) to volume {VOLUME_NAME}:{REMOTE_ROOT}", flush=True)
    with volume.batch_upload(force=True) as batch:
        for local in files:
            batch.put_file(str(local), f"{REMOTE_ROOT}/processed/{local.relative_to(PROCESSED).as_posix()}")
    _write_json(OUTPUT_ROOT / "assets_staged.json", {"run_fingerprint": config["run_fingerprint"]})
    return config


@app.function(image=image, volumes={"/vol": volume}, gpu="L40S", cpu=8, memory=32768,
              timeout=4 * 3600, max_containers=3, retries=0)
def fit(config: dict, variant: str) -> dict:
    """Modal GPU task: fit one variant (watch only, all actions, or actions without like) and return its summary."""
    import argparse
    import kuairand_structural_eu_actions as M

    args = argparse.Namespace(
        stage="fit",
        processed_root=f"/vol{config['remote_processed_root']}",
        output_root=f"/vol{config['remote_output_root']}/{variant}",
        run_name=f"{config['run_name']}_{variant}",
        actions=config["variants"][variant],
        device="cuda",
        init_checkpoint=None,
        chunk_rows=config["chunk_rows"],
        outer_steps=config["outer_steps"],
        inner_iter=config["inner_iter"],
        action_block_iter=config["action_block_iter"],
        rel_tol=config["rel_tol"],
        patience=config["patience"],
        max_parts=None,
        max_rows_per_part=None,
        overwrite=False,
        precondition=True,
        max_fit_minutes=config["max_fit_minutes"],
    )
    result = M.run_fit(args)
    volume.commit()
    return json.loads(json.dumps(result, default=float))


def launch() -> dict:
    """Stage the inputs and start one fit per variant on Modal (detached); returns the existing record if launched."""
    config = stage_inputs()
    path = OUTPUT_ROOT / "launch.json"
    if path.exists():
        return _read_json(path)
    def spawn_all():
        """Start every variant's fit and return their call ids."""
        return {variant: fit.spawn(config, variant).object_id for variant in config["variants"]}

    if fit.is_hydrated:  # already inside `modal run`
        call_ids = spawn_all()
    else:
        with modal.enable_output(), app.run(detach=True):
            call_ids = spawn_all()
    record = {"app_name": APP_NAME, "run_name": RUN_NAME, "function_call_ids": call_ids,
              "volume": VOLUME_NAME, "remote_results": config["remote_output_root"]}
    _write_json(path, record)
    print(json.dumps(record, indent=2), flush=True)
    return record


def collect_results(wait: bool = True) -> dict:
    """Download each variant's results once finished (with `wait`, block until then) and return the summaries."""
    record = _read_json(OUTPUT_ROOT / "launch.json")
    summary = {}
    for variant, call_id in record["function_call_ids"].items():
        call = modal.FunctionCall.from_id(call_id)
        summary[variant] = call.get() if wait else call.get(timeout=0)
    remote = record["remote_results"]
    for entry in volume.listdir(remote, recursive=True):
        if entry.type != modal.volume.FileEntryType.FILE:
            continue
        relative = Path(entry.path.lstrip("/")).relative_to(remote.lstrip("/"))
        target = OUTPUT_ROOT / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".download")
        with temporary.open("wb") as handle:
            for block in volume.read_file(entry.path):
                handle.write(block)
        temporary.replace(target)
    print(f"Downloaded results to {OUTPUT_ROOT}", flush=True)
    return summary


@app.local_entrypoint()
def main() -> None:
    """Modal local entry point: launch the fits."""
    launch()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    arguments = parser.parse_args()
    if arguments.collect:
        print(json.dumps(collect_results(), indent=2, default=float))
    else:
        parser.error("Use `modal run --detach` to launch or --collect to download results")
