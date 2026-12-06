"""Utility-only action equations on the expanded sample: GPU benchmark and full fit on Modal.

Inputs are already on the volume (uploaded for the expanded state-version fit); the start point is that fit's
final state (results_fast/final_state_dict.pt on the volume, checked against the local copy by SHA-256).
    python modal_structural_eu_utility_only_expanded.py bench     # ~10 min on one H100, blocks, writes bench_result.json
    python modal_structural_eu_utility_only_expanded.py launch    # spawns the fit and returns
    python modal_structural_eu_utility_only_expanded.py status
    python modal_structural_eu_utility_only_expanded.py collect   # waits, then downloads results
Results: processed_data_KuaiRand/kuairand_structural_eu_utility_only_expanded_v1/ (new folder).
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
LOCAL_START = REAL_PROCESSED / "kuairand_structural_eu_actions_expanded_v1/final_state_dict.pt"
MODULES = ["kuairand_structural_eu_actions.py", "kuairand_structural_eu_actions_expanded.py",
           "kuairand_structural_eu_utility_actions.py", "kuairand_structural_eu_utility_only_expanded.py"]
RUN_NAME = "kuairand_structural_eu_utility_only_expanded_v1"
OUTPUT_ROOT = REAL_PROCESSED / RUN_NAME
REMOTE_INPUTS = "/structural_eu_actions_expanded/kuairand_structural_eu_actions_expanded_v1"
REMOTE_OUT = f"{REMOTE_INPUTS}/results_utility_only_v3"  # v1 stopped 04:08; v2 diverged at step 11 (re-anchoring), 2026-12-05
REMOTE_BENCH = f"{REMOTE_INPUTS}/bench_utility_only"
VOLUME_NAME = "recsys-kuairand-random-features"
APP_NAME = "kuairand-structural-eu-utility-only"
GPU = "H100"
BENCH_CONFIG = {"max_parts": 4, "nodes": 16, "chunk_rows": 2_000_000}
FIT_CONFIG = {"nodes": 16, "chunk_rows": 2_000_000, "warmup_iter": 30, "outer_steps": 120, "inner_iter": 20,
              "rel_tol": 1e-7, "patience": 3, "max_fit_minutes": 200}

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


def _args(stage: str, root: str, out: str, cfg: dict) -> list[str]:
    """Build the command-line arguments of kuairand_structural_eu_utility_only_expanded.py for a stage on the Modal volume.
    """
    a = [stage, "--processed-root", f"{root}/processed", "--old-processed-root", f"{root}/old_processed",
         "--init-dir", f"{root}/init", "--start-state", f"{root}/results_fast/final_state_dict.pt",
         "--output-root", out, "--device", "cuda", "--nodes", str(cfg["nodes"]), "--chunk-rows", str(cfg["chunk_rows"])]
    for key in ["max_parts", "warmup_iter", "outer_steps", "inner_iter", "rel_tol", "patience", "max_fit_minutes"]:
        if key in cfg:
            a += [f"--{key.replace('_', '-')}", str(cfg[key])]
    return a


def _remote_start_check(root: str, expected_sha: str) -> None:
    """Raise ValueError if the start state on the Modal volume differs from the local copy (by SHA-256)."""
    got = hashlib.sha256(Path(f"{root}/results_fast/final_state_dict.pt").read_bytes()).hexdigest()
    if got != expected_sha:
        raise ValueError(f"start state on the volume differs from the local copy: {got} vs {expected_sha}")


@app.function(image=image, volumes={"/vol": volume}, gpu=GPU, cpu=8, memory=65536, timeout=3600, retries=0)
def bench(cfg: dict) -> dict:
    """Modal GPU task: run the benchmark stage and return its timings."""
    import kuairand_structural_eu_utility_only_expanded as M
    root = f"/vol{REMOTE_INPUTS}"
    _remote_start_check(root, cfg["start_sha256"])
    args = M.parser().parse_args(_args("bench", root, f"/vol{REMOTE_BENCH}", cfg))
    args.commit_fn = None
    result = M.run_bench(args)
    volume.commit()
    return json.loads(json.dumps(result, default=float))


@app.function(image=image, volumes={"/vol": volume}, gpu=GPU, cpu=8, memory=65536, timeout=int(4.5 * 3600), retries=0)
def fit(cfg: dict) -> dict:
    """Modal GPU task: run the full fit (committing the volume at each checkpoint) and return the run summary."""
    import kuairand_structural_eu_utility_only_expanded as M
    root = f"/vol{REMOTE_INPUTS}"
    _remote_start_check(root, cfg["start_sha256"])
    args = M.parser().parse_args(_args("fit", root, f"/vol{REMOTE_OUT}", cfg))
    args.commit_fn = volume.commit
    result = M.run_fit(args)
    volume.commit()
    return json.loads(json.dumps(result, default=float))


def _require_check() -> None:
    """Raise ValueError unless the local CPU check of the current code has passed."""
    check = _read_json(OUTPUT_ROOT / "check_v5" / "check_result.json")  # check of the current code
    if not check.get("ok"):
        raise ValueError("The CPU check has not passed")


def run_bench() -> dict:
    """Run the GPU benchmark on Modal after the CPU check and save the result to bench_result.json."""
    _require_check()
    cfg = {**BENCH_CONFIG, "start_sha256": _sha256(LOCAL_START),
           "code_sha256": {m: _sha256(CODE_ROOT / m) for m in MODULES}}
    with modal.enable_output(), app.run():
        result = bench.remote(cfg)
    _write_json(OUTPUT_ROOT / "bench_result.json", {"config": cfg, "result": result})
    print(json.dumps(result, indent=2), flush=True)
    return result


def launch() -> dict:
    """Start the full fit on Modal (detached) after the check and benchmark; returns the existing record if launched."""
    _require_check()
    if not (OUTPUT_ROOT / "bench_result.json").exists():
        raise ValueError("Run the benchmark first")
    path = OUTPUT_ROOT / "launch.json"
    if path.exists():
        print("Already launched:", _read_json(path), flush=True)
        return _read_json(path)
    cfg = {**FIT_CONFIG, "start_sha256": _sha256(LOCAL_START), "code_sha256": {m: _sha256(CODE_ROOT / m) for m in MODULES}}
    with modal.enable_output(), app.run(detach=True):
        call_id = fit.spawn(cfg).object_id
    record = {"app_name": APP_NAME, "function_call_id": call_id, "remote_results": REMOTE_OUT, "gpu": GPU, "config": cfg}
    _write_json(path, record)
    print(json.dumps(record, indent=2), flush=True)
    return record


def status() -> None:
    """Download the remote fit log, save it locally and print its tail."""
    record = _read_json(OUTPUT_ROOT / "launch.json")
    log = b"".join(volume.read_file(f"{record['remote_results']}/fit_log.txt")).decode()
    (OUTPUT_ROOT / "remote_fit_log.txt").write_text(log)
    print(log[-4000:], flush=True)


def collect() -> dict:
    """Wait for the fit to finish and download its results (all files except the last checkpoint)."""
    record = _read_json(OUTPUT_ROOT / "launch.json")
    summary = modal.FunctionCall.from_id(record["function_call_id"]).get()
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


if __name__ == "__main__":
    {"bench": run_bench, "launch": launch, "status": status, "collect": collect}[sys.argv[1]]()
