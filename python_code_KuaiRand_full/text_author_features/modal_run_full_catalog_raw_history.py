"""Full-catalog OPE of the raw-history EU predictor (V0) on covered users' random exposures (copy of modal_run_full_catalog_utility_only.py).

Differences: model = raw-history V0; worker = kuairand_full_catalog_worker_raw_history (adds the 62 as-of raw-history columns per candidate);
extra assets = the as-of stores, per-shard user events and text table v3 vectors. A worker checks the checksums of the small assets and of its own
user-event part (the 2 GB text-vector table is checked by size). New entry point `pilot`: one shard, 32 contexts, no outputs written.
    python text_author_features/modal_run_full_catalog_raw_history.py pilot | launch | status | collect
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from time import time

import modal

PROJECT_ROOT = Path(__import__("os").environ.get("CFP_ROOT", str(Path(__file__).resolve().parents[2])))
CODE_ROOT = PROJECT_ROOT / "python_code_KuaiRand_full"
P = PROJECT_ROOT / "processed_data_KuaiRand"
RUN_NAME = "kuairand_full_catalog_raw_history_eu_v1"
OUTPUT_ROOT = P / RUN_NAME
REMOTE_ROOT = f"/expanded_ope/{RUN_NAME}"
OLD = P / "kuairand_full_catalog_best_eu_20261104_v1"
MODEL_DIR = P / "kuairand_eu_predictor_raw_history_v1/results/v0_no_embedding"
ASOF = P / "kuairand_ope_raw_history_v1/assets"
TEXT_PCA = P / "kuairand_video_text_v3/pca32.npy"
MU_TABLE = P / "kuairand_structural_eu_utility_only_expanded_v1/user_category_utility_parameters.parquet"
VIDEO_TABLE = P / "kuairand_eu_predictor_utility_only_v1/video_effects.parquet"
VOLUME_NAME = "recsys-kuairand-random-features"
APP_NAME = "kuairand-raw-history-eu-full-catalog"
GPU = "L4"
MODULES = [
    "kuairand_eu_mlp.py", "kuairand_multitask_mlp.py", "kuairand_preperiod_history.py",
    "kuairand_preperiod_context.py", "kuairand_post_random_eu_features.py",
    "kuairand_post_random_rank_predictions.py", "kuairand_best_of_k_candidate_features.py",
    "kuairand_best_of_k_evaluation.py", "kuairand_best_of_k_ope.py",
    "kuairand_topq_cloud_worker.py", "kuairand_topq_cloud_results.py", "kuairand_full_catalog_worker.py",
    "kuairand_full_catalog_worker_expanded.py",
    "text_author_features/kuairand_raw_history_asof.py", "text_author_features/kuairand_full_catalog_worker_raw_history.py",
]
app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)
image = (
    modal.Image.from_registry("pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime", add_python="3.11")
    .pip_install("numpy==2.1.3", "pandas==2.2.3", "polars==1.32.0", "pyarrow==21.0.0", "numba==0.61.2", "scipy==1.15.3", "matplotlib==3.10.7")
    .env({"PYTHONPATH": "/opt/kuairand_code", "NUMBA_CACHE_DIR": "/tmp/numba_cache", "MPLCONFIGDIR": "/tmp/matplotlib_cache", "POLARS_MAX_THREADS": "8", "OMP_NUM_THREADS": "4"})
)
for _m in MODULES:
    image = image.add_local_file(str(CODE_ROOT / _m), f"/opt/kuairand_code/{Path(_m).name}")


def _read_json(path: Path) -> dict:
    """Read a JSON file into a dict."""
    return json.loads(path.read_text())


def _write_json(path: Path, value: dict) -> None:
    """Write a dict as indented JSON, creating the folder if needed."""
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
    """Build the run config from the earlier full-catalog run (reusing its staged assets and shards), keeping only users
    covered by the utility-only EU labels, and stage the raw-history model, the as-of history stores, the per-shard
    user events and the text vectors, with their checksums.
    """
    import numpy as np
    import polars as pl
    old = _read_json(OLD / "launch_config.json")
    users = pl.read_parquet(MU_TABLE, columns=["user_id"])["user_id"].unique().sort().to_numpy()
    eligible = pl.read_parquet(OLD / "inputs/eligible_random_static.parquet", columns=["user_id", "i_cat_level1_id"])
    covered = eligible.filter(pl.col("user_id").is_in(users.tolist()) & (pl.col("i_cat_level1_id") > 0))
    shards = []
    for s in old["shards"]:
        rows = covered.filter(pl.col("user_id").is_between(s["lower_user"], s["upper_user"])).height
        if rows:
            shards.append({**s, "expected_rows": rows})
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT_ROOT / "covered_users.npy", users.astype(np.int64))
    model_sha = _read_json(MODEL_DIR / "run_summary.json")["model_sha256"]
    if _sha256(MODEL_DIR / "best_model.pt") != model_sha:
        raise AssertionError("local checkpoint differs from the trained one")
    assets = {"model/best_model.pt": MODEL_DIR / "best_model.pt", "model/model_spec.json": MODEL_DIR / "model_spec.json",
              "model/training_statistics.json": MODEL_DIR / "training_statistics.json",
              "structural/user_category_utility_parameters.parquet": MU_TABLE,
              "structural/video_effects.parquet": VIDEO_TABLE, "structural/covered_users.npy": OUTPUT_ROOT / "covered_users.npy",
              "asof/universe.npz": ASOF / "universe.npz", "asof/video_store.npz": ASOF / "video_store.npz",
              "asof/author_store.npz": ASOF / "author_store.npz", "asof/global_rates.json": ASOF / "global_rates.json",
              **{f"asof/user_events/part-{s['shard_index']:04d}.parquet": ASOF / "user_events" / f"part-{s['shard_index']:04d}.parquet" for s in shards}}
    big = {"text/pca32.npy": TEXT_PCA}
    config = {"run_name": RUN_NAME, "gpu": GPU, "old_asset_root": old["asset_root"], "asset_paths": old["asset_paths"],
              "asset_sha256": old["asset_sha256"], "historical_inputs": old["historical_inputs"],
              "old_asset_fingerprint": old["asset_fingerprint"], "shards": shards,
              "expected_rows": int(sum(s["expected_rows"] for s in shards)), "covered_users_in_random_log": int(covered["user_id"].n_unique()),
              "structural_users": int(len(users)), "all_eligible_rows": int(eligible.height),
              "total_candidates": old["total_candidates"], "top_counts": old["top_counts"], "q_requested_percentages": old["q_requested_percentages"],
              "seed": old["seed"], "batch_contexts": old["batch_contexts"], "model_sha256": model_sha,
              "new_asset_root": f"{REMOTE_ROOT}/assets", "new_asset_sha256": {k: _sha256(v) for k, v in assets.items()},
              "big_asset_bytes": {k: v.stat().st_size for k, v in big.items()},
              "remote_output_root": f"{REMOTE_ROOT}/results", "code_sha256": {m: _sha256(CODE_ROOT / m) for m in MODULES}}
    config["asset_fingerprint"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    path = OUTPUT_ROOT / "launch_config.json"
    if path.exists() and (OUTPUT_ROOT / "assets_staged.json").exists():
        if _read_json(path) != config:
            raise ValueError("Existing run has a different contract")
        return config
    _write_json(path, config)
    with volume.batch_upload(force=True) as batch:
        for rel, local in {**assets, **big}.items():
            batch.put_file(str(local), f"{config['new_asset_root']}/{rel}")
    _write_json(OUTPUT_ROOT / "assets_staged.json", {"asset_fingerprint": config["asset_fingerprint"]})
    print(f"Staged; {len(shards)} shards, {config['expected_rows']:,} covered random exposures of {config['covered_users_in_random_log']:,} users", flush=True)
    return config


def _project(config: dict) -> Path:
    """Inside a Modal container, rebuild a project folder from the staged assets (checking each asset's SHA-256 and the
    historical inputs' sizes) so the scoring worker can run; returns its root.
    """
    root = Path("/tmp") / f"full_catalog_{config['old_asset_fingerprint']}"
    assets = Path("/vol") / config["old_asset_root"].lstrip("/")
    for relative in config["asset_paths"]:
        source = assets / relative
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            if _sha256(source) != config["asset_sha256"][relative]:
                raise AssertionError(f"Staged scoring asset changed: {relative}")
            target.symlink_to(source)
    for period, filename in [("pre", "kuairand_pretraining_targets.parquet"), ("post", "kuairand_post_randomization_targets.parquet")]:
        source = Path("/vol") / config["historical_inputs"][period]["path"].lstrip("/")
        if source.stat().st_size != config["historical_inputs"][period]["bytes"]:
            raise AssertionError("Cloud historical input size changed")
        target = root / "processed_data_KuaiRand" / filename
        if not target.exists():
            target.symlink_to(source)
    metadata = root / "processed_data_KuaiRand/kuairand_video_metadata_memmap_v2"
    if not metadata.exists():
        metadata.symlink_to(Path("/vol") / config["historical_inputs"]["metadata"].lstrip("/"))
    (root / "KuaiRand-27K/data").mkdir(parents=True, exist_ok=True)
    return root


@app.function(image=image, volumes={"/vol": volume}, gpu=GPU, cpu=8, memory=49152, max_containers=32, scaledown_window=10, timeout=3600, retries=1)
def score_shard(config: dict, shard_position: int, pilot: bool = False) -> dict:
    """Modal GPU task: score every candidate in every covered random-log context of one user shard; write its rank part.

    The pilot (shard 0) writes to a separate folder.
    """
    import numpy as np
    from kuairand_full_catalog_worker_raw_history import process_shard
    project = _project(config)
    new = Path("/vol") / config["new_asset_root"].lstrip("/")
    shard = config["shards"][shard_position]
    mine = f"asof/user_events/part-{shard['shard_index']:04d}.parquet"
    for rel, digest in config["new_asset_sha256"].items():
        if rel != "model/best_model.pt" and (not rel.startswith("asof/user_events/") or rel == mine) and _sha256(new / rel) != digest:
            raise AssertionError(f"Staged new asset changed: {rel}")
    for rel, size in config["big_asset_bytes"].items():
        if (new / rel).stat().st_size != size:
            raise AssertionError(f"Staged big asset changed size: {rel}")
    output = Path("/vol") / config["remote_output_root"].lstrip("/")
    shard = config["shards"][shard_position]
    result = process_shard(project, output / ("pilot" if pilot else ""), shard, new / "model", config["model_sha256"],
                           new / "structural/user_category_utility_parameters.parquet", new / "structural/video_effects.parquet",
                           np.load(new / "structural/covered_users.npy"), new / "asof", new / "text/pca32.npy", batch_contexts=config["batch_contexts"],
                           seed=config["seed"], max_contexts=32 if pilot else 0)
    if not pilot:
        volume.commit()
    return result


@app.function(image=image, volumes={"/vol": volume}, cpu=2, memory=4096, timeout=4 * 3600)
def run_full(config: dict) -> dict:
    """Modal task: score the pilot shard, require the logged-candidate reconstruction check to pass, then score all
    shards in parallel, tracking progress and row-count problems in status.json.
    """
    output = Path("/vol") / config["remote_output_root"].lstrip("/")
    _write_json(output / "experiment_contract.json", config)
    _write_json(output / "status.json", {"status": "pilot", "started_unix": time()})
    volume.commit()
    pilot = score_shard.remote(config, 0, True)
    _write_json(output / "pilot_audit.json", pilot)
    if pilot.get("original_candidate_max_feature_difference", 1) > 2e-6 or pilot["rows"] < 1:
        raise AssertionError("Pilot failed the logged-candidate reconstruction check")
    _write_json(output / "status.json", {"status": "parallel_scoring", "completed_shards": 0, "total_shards": len(config["shards"])})
    volume.commit()
    done, rows, mismatched = 0, 0, []
    for result in score_shard.map([config] * len(config["shards"]), range(len(config["shards"])), order_outputs=False, return_exceptions=True):
        done += 1
        if isinstance(result, Exception):
            mismatched.append({"error": repr(result)[:500]})
        else:
            rows += result["rows"]
            if result["rows"] != result["shard"]["expected_rows"]:
                mismatched.append({"shard": result["shard"]["shard_index"], "rows": result["rows"], "expected": result["shard"]["expected_rows"]})
        _write_json(output / "status.json", {"status": "parallel_scoring", "completed_shards": done, "total_shards": len(config["shards"]), "rows": rows, "problems": mismatched})
        volume.commit()
    final = {"status": "complete", "rows": rows, "expected_rows": config["expected_rows"], "problems": mismatched}
    _write_json(output / "status.json", final)
    volume.commit()
    return final


def pilot() -> dict:
    """Score shard 0 on 32 contexts on Modal without writing outputs and save the audit to pilot_audit.json."""
    config = stage_inputs()
    with modal.enable_output(), app.run():
        audit = score_shard.remote(config, 0, True)
    _write_json(OUTPUT_ROOT / "pilot_audit.json", audit)
    print(json.dumps(audit, indent=2, default=float), flush=True)
    return audit


def launch() -> dict:
    """Stage the inputs and start the full run on Modal (detached); returns the existing record if already launched."""
    config = stage_inputs()
    path = OUTPUT_ROOT / "launch.json"
    if path.exists():
        return _read_json(path)
    with modal.enable_output(), app.run(detach=True):
        call = run_full.spawn(config)
    record = {"app_name": APP_NAME, "function_call_id": call.object_id, "remote_results": config["remote_output_root"]}
    _write_json(path, record)
    print(json.dumps(record, indent=2), flush=True)
    return record


def status() -> None:
    """Print the run's status.json from the Modal volume."""
    record = _read_json(OUTPUT_ROOT / "launch.json")
    print(b"".join(volume.read_file(f"{record['remote_results']}/status.json")).decode(), flush=True)


def collect() -> dict:
    """Wait for the run to finish and download all its outputs into results/; returns the final status."""
    record = _read_json(OUTPUT_ROOT / "launch.json")
    final = modal.FunctionCall.from_id(record["function_call_id"]).get()
    remote = record["remote_results"]
    for entry in volume.listdir(remote, recursive=True):
        if entry.type != modal.volume.FileEntryType.FILE:
            continue
        rel = Path(entry.path.lstrip("/")).relative_to(remote.lstrip("/"))
        target = OUTPUT_ROOT / "results" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.with_suffix(target.suffix + ".download").open("wb") as handle:
            for block in volume.read_file(entry.path):
                handle.write(block)
        target.with_suffix(target.suffix + ".download").replace(target)
    _write_json(OUTPUT_ROOT / "collected_status.json", final)
    print(json.dumps(final), flush=True)
    return final


if __name__ == "__main__":
    {"stage": stage_inputs, "pilot": pilot, "launch": launch, "status": status, "collect": collect}[sys.argv[1]]()
