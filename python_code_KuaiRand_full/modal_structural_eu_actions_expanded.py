"""Re-estimate structural EU with six action equations on the expanded 22,901-user sample (one Modal H100).

Run from the project's Python (no terminal needed):
    python modal_structural_eu_actions_expanded.py launch    # upload once, spawn the fit, return
    python modal_structural_eu_actions_expanded.py status
    python modal_structural_eu_actions_expanded.py collect   # wait, then download results
Results go to processed_data_KuaiRand/kuairand_structural_eu_actions_expanded_v1/ (a new folder).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import modal

PROJECT_ROOT = Path(__import__("os").environ.get("CFP_ROOT", str(Path(__file__).resolve().parents[1])))
CODE_ROOT = PROJECT_ROOT / "python_code_KuaiRand_full"
REAL_PROCESSED = PROJECT_ROOT / "processed_data_KuaiRand"
SHADOW_PROCESSED = PROJECT_ROOT / "overnight_runner/root/processed_data_KuaiRand"
INIT_DIR = REAL_PROCESSED / "kuairand_structural_eu_actions_v1/actions"
PREP = "kuairand_structural_eu_estimation_v1"
LABELS = "kuairand_structural_eu_actions_labels_expanded_v1"
MODULES = ["kuairand_structural_eu_actions.py", "kuairand_structural_eu_actions_expanded.py"]

RUN_NAME = "kuairand_structural_eu_actions_expanded_v1"
OUTPUT_ROOT = REAL_PROCESSED / RUN_NAME
REMOTE_ROOT = f"/structural_eu_actions_expanded/{RUN_NAME}"
VOLUME_NAME = "recsys-kuairand-random-features"
APP_NAME = "kuairand-structural-eu-actions-expanded"
GPU = "H100"
FIT_CONFIG = {"chunk_rows": 4_000_000, "outer_steps": 80, "inner_iter": 20, "action_block_iter": 100,
              "rel_tol": 1e-7, "patience": 3, "max_fit_minutes": 150}

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)
image = (
    modal.Image.from_registry("pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime", add_python="3.11")
    .pip_install("numpy==2.1.3", "pandas==2.2.3", "pyarrow==21.0.0")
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


def _input_files() -> list[tuple[Path, str]]:
    """List the local input files to stage and their paths on the volume, checking that the action labels match the
    structural rows and that the CPU reproduction check has passed.
    """
    prep, labels = SHADOW_PROCESSED / PREP, SHADOW_PROCESSED / LABELS
    manifest = _read_json(prep / "preparation_manifest.json")
    label_manifest = _read_json(labels / "action_label_manifest.json")
    if label_manifest["preparation_fingerprint"] != manifest["preparation_fingerprint"]:
        raise ValueError("Action labels were prepared for different structural rows")
    check = _read_json(OUTPUT_ROOT / "check" / "check_result.json")
    if not check.get("ok"):
        raise ValueError("The CPU reproduction check has not passed")
    files = [(prep / n, f"processed/{PREP}/{n}") for n in
             ["preparation_manifest.json", "measurement_feature_spec.json", "structural_fixed_inputs.npz", "meta_sessions.parquet"]]
    files += [(prep / "prepared_interactions" / n, f"processed/{PREP}/prepared_interactions/{n}") for n in manifest["part_names"]]
    files += [(labels / "action_label_manifest.json", f"processed/{LABELS}/action_label_manifest.json")]
    files += [(labels / "parts" / n, f"processed/{LABELS}/parts/{n}") for n in manifest["part_names"]]
    old = REAL_PROCESSED / PREP
    files += [(old / n, f"old_processed/{PREP}/{n}") for n in
              ["measurement_feature_spec.json", "structural_fixed_inputs.npz", "meta_sessions.parquet"]]
    files += [(INIT_DIR / n, f"init/{n}") for n in ["final_state_dict.pt", "run_summary.json"]]
    return files


ATTEMPT = "fast"  # attempt 1 (base lookups, ~45 s per objective evaluation) was cancelled; inputs are reused


def stage_inputs(write: bool = True) -> dict:
    """Upload the inputs to the Modal volume (once) and return the run configuration, which must match a saved one."""
    if (OUTPUT_ROOT / "assets_staged.json").exists():  # inputs already on the volume (attempt 1)
        files = _input_files()
        config = {"run_name": RUN_NAME, "attempt": ATTEMPT, "gpu": GPU, **FIT_CONFIG,
                  "code_sha256": {m: _sha256(CODE_ROOT / m) for m in MODULES},
                  "input_sizes": {remote: local.stat().st_size for local, remote in files}, "remote_root": REMOTE_ROOT}
        if write:
            _write_json(OUTPUT_ROOT / f"launch_config_{ATTEMPT}.json", config)
        return config
    files = _input_files()
    config = {"run_name": RUN_NAME, "gpu": GPU, **FIT_CONFIG,
              "code_sha256": {m: _sha256(CODE_ROOT / m) for m in MODULES},
              "input_sizes": {remote: local.stat().st_size for local, remote in files},
              "remote_root": REMOTE_ROOT}
    config["run_fingerprint"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    path = OUTPUT_ROOT / "launch_config.json"
    if path.exists() and (OUTPUT_ROOT / "assets_staged.json").exists():
        if _read_json(path) != config:
            raise ValueError("Existing run has a different configuration; change RUN_NAME for a new run")
        return config
    _write_json(path, config)
    total = sum(local.stat().st_size for local, _ in files)
    print(f"Uploading {len(files)} files ({total / 2**30:.2f} GiB) to {VOLUME_NAME}:{REMOTE_ROOT}", flush=True)
    with volume.batch_upload(force=True) as batch:
        for local, remote in files:
            batch.put_file(str(local), f"{REMOTE_ROOT}/{remote}")
    _write_json(OUTPUT_ROOT / "assets_staged.json", {"run_fingerprint": config["run_fingerprint"]})
    print("Upload finished", flush=True)
    return config


@app.function(image=image, volumes={"/vol": volume}, gpu=GPU, cpu=8, memory=32768, timeout=int(4.5 * 3600), retries=0)
def fit(config: dict) -> dict:
    """Modal GPU task: run the fit stage of kuairand_structural_eu_actions_expanded.py and return its summary."""
    import kuairand_structural_eu_actions_expanded as M
    root = f"/vol{config['remote_root']}"
    args = M.parser().parse_args([
        "fit", "--processed-root", f"{root}/processed", "--old-processed-root", f"{root}/old_processed",
        "--init-dir", f"{root}/init", "--output-root", f"{root}/results_{config.get('attempt', 'v1')}", "--device", "cuda",
        "--chunk-rows", str(config["chunk_rows"]), "--outer-steps", str(config["outer_steps"]),
        "--inner-iter", str(config["inner_iter"]), "--action-block-iter", str(config["action_block_iter"]),
        "--rel-tol", str(config["rel_tol"]), "--patience", str(config["patience"]),
        "--max-fit-minutes", str(config["max_fit_minutes"]),
        *(["--tau-start-quantile", str(config["start"]["tau_quantile"]), "--mu-start-noise", str(config["start"]["mu_noise"]),
           "--start-seed", str(config["start"]["seed"])] if "start" in config else []),
    ])
    args.commit_fn = volume.commit
    result = M.run_fit(args)
    volume.commit()
    return json.loads(json.dumps(result, default=float))


def launch() -> dict:
    """Stage the inputs and start the fit on Modal (detached); returns the existing record if already launched."""
    config = stage_inputs()
    path = OUTPUT_ROOT / f"launch_{ATTEMPT}.json"
    if path.exists():
        print("Already launched:", _read_json(path), flush=True)
        return _read_json(path)
    with modal.enable_output(), app.run(detach=True):
        call_id = fit.spawn(config).object_id
    record = {"app_name": APP_NAME, "run_name": RUN_NAME, "function_call_id": call_id, "volume": VOLUME_NAME,
              "remote_results": f"{REMOTE_ROOT}/results_{ATTEMPT}", "gpu": GPU, "attempt": ATTEMPT}
    _write_json(path, record)
    print(json.dumps(record, indent=2), flush=True)
    return record


def status() -> None:
    """Download the remote fit log, save it locally and print its tail."""
    record = _read_json(OUTPUT_ROOT / f"launch_{ATTEMPT}.json")
    log = b"".join(volume.read_file(f"{record['remote_results']}/fit_log.txt")).decode()
    (OUTPUT_ROOT / "remote_fit_log.txt").write_text(log)
    print(log[-3000:], flush=True)


def collect_results(wait: bool = True) -> dict:
    """Download the fit's results (all files except the last checkpoint); with `wait`, block until the fit finishes."""
    record = _read_json(OUTPUT_ROOT / f"launch_{ATTEMPT}.json")
    call = modal.FunctionCall.from_id(record["function_call_id"])
    summary = call.get() if wait else call.get(timeout=0)
    remote = record["remote_results"]
    for entry in volume.listdir(remote, recursive=True):
        if entry.type != modal.volume.FileEntryType.FILE or entry.path.endswith("latest_checkpoint.pt"):
            continue
        relative = Path(entry.path.lstrip("/")).relative_to(remote.lstrip("/"))
        target = OUTPUT_ROOT / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".download")
        with temporary.open("wb") as handle:
            for block in volume.read_file(entry.path):
                handle.write(block)
        temporary.replace(target)
    _write_json(OUTPUT_ROOT / "collected_summary.json", summary)
    print(f"Downloaded results to {OUTPUT_ROOT}", flush=True)
    return summary


ALT_STARTS = {"alt_q25": {"tau_quantile": 0.25, "mu_noise": 0.3, "seed": 1},
              "alt_q75": {"tau_quantile": 0.75, "mu_noise": 0.3, "seed": 2}}
ALT_MINUTES = 75


def launch_alternatives() -> dict:
    """Robustness: two other starting points for the added users, run in parallel for ALT_MINUTES of joint fitting."""
    path = OUTPUT_ROOT / "launch_alternatives.json"
    if path.exists():
        return _read_json(path)
    base_config = stage_inputs(write=False)
    configs = {name: {**base_config, "attempt": name, "start": start, "max_fit_minutes": ALT_MINUTES} for name, start in ALT_STARTS.items()}
    with modal.enable_output(), app.run(detach=True):
        calls = {name: fit.spawn(cfg).object_id for name, cfg in configs.items()}
    record = {"function_call_ids": calls, "remote_results": {n: f"{REMOTE_ROOT}/results_{n}" for n in calls},
              "starts": ALT_STARTS, "max_fit_minutes": ALT_MINUTES}
    _write_json(path, record)
    print(json.dumps(record, indent=2), flush=True)
    return record


def status_alternatives() -> None:
    """Print the tail of the fit log of each alternative specification."""
    record = _read_json(OUTPUT_ROOT / "launch_alternatives.json")
    for name, remote in record["remote_results"].items():
        try:
            log = b"".join(volume.read_file(f"{remote}/fit_log.txt")).decode()
        except Exception as exc:  # noqa: BLE001
            log = repr(exc)
        print(f"===== {name}\n" + log[-1500:], flush=True)


def collect_alternatives() -> None:
    """Download the main result files and a sample of label parts of each alternative specification."""
    record = _read_json(OUTPUT_ROOT / "launch_alternatives.json")
    for name, call_id in record["function_call_ids"].items():
        summary = modal.FunctionCall.from_id(call_id).get()
        remote = record["remote_results"][name]
        for rel in ["run_summary.json", "objective_history.csv", "fit_log.txt", "user_category_utility_parameters.parquet",
                    "meta_session_selectivity_parameters.parquet", "action_parameters.json"] + [f"eu_labels/part-{i:05d}.parquet" for i in range(0, 32, 8)]:
            target = OUTPUT_ROOT / f"alternative_{name}" / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("wb") as handle:
                for block in volume.read_file(f"{remote}/{rel}"):
                    handle.write(block)
        print(name, summary["final"], flush=True)


if __name__ == "__main__":
    {"launch": launch, "status": status, "collect": collect_results, "launch_alt": launch_alternatives,
     "status_alt": status_alternatives, "collect_alt": collect_alternatives}[sys.argv[1]]()
