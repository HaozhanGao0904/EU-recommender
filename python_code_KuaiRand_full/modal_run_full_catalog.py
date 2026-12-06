"""Audit, then score the full fixed catalog with the best EU predictor on Modal.

Launch: modal run --detach python_code_KuaiRand_full/modal_run_full_catalog.py
Collect: python python_code_KuaiRand_full/modal_run_full_catalog.py --collect
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import time

import modal


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CODE_ROOT = PROJECT_ROOT / "python_code_KuaiRand_full"
RUN_NAME = "kuairand_full_catalog_best_eu_20261104_v1"
OUTPUT_ROOT = PROJECT_ROOT / "processed_data_KuaiRand" / RUN_NAME
REMOTE_ROOT = f"/notebook13d/{RUN_NAME}"
VOLUME_NAME = "recsys-kuairand-random-features"
APP_NAME = "kuairand-best-eu-full-catalog"
MODULES = [
    "kuairand_eu_mlp.py", "kuairand_multitask_mlp.py", "kuairand_preperiod_history.py",
    "kuairand_preperiod_context.py", "kuairand_post_random_eu_features.py",
    "kuairand_post_random_rank_predictions.py", "kuairand_best_of_k_candidate_features.py",
    "kuairand_best_of_k_evaluation.py", "kuairand_best_of_k_ope.py",
    "kuairand_topq_cloud_worker.py", "kuairand_topq_cloud_results.py", "kuairand_full_catalog_worker.py",
]
app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)
image = (
    modal.Image.from_registry("pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime", add_python="3.11")
    .pip_install("numpy==2.1.3", "pandas==2.2.3", "polars==1.32.0", "pyarrow==21.0.0", "numba==0.61.2", "scipy==1.15.3", "matplotlib==3.10.7")
    .env({"PYTHONPATH": "/opt/kuairand_code", "NUMBA_CACHE_DIR": "/tmp/numba_cache", "MPLCONFIGDIR": "/tmp/matplotlib_cache", "POLARS_MAX_THREADS": "8", "OMP_NUM_THREADS": "4"})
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


def _asset_map(prepared: dict) -> dict[str, Path]:
    """Map each scoring asset's path on the Modal volume to its local file: the best EU predictor (wide-deep, 2026-11-04),
    the completion model, the catalog inputs and their manifests.
    """
    processed = Path("processed_data_KuaiRand")
    eu_alias = processed / "kuairand_eu_prediction_mlp_v1_75epochs"
    best = PROJECT_ROOT / processed / "kuairand_eu_mlp_wide_deep_v1_20261104"
    engagement = Path("python_code_KuaiRand_full/model_outputs/kuairand_multitask_mlp_apr08_11_train_apr12_val_50epochs_v2")
    files = prepared["file_paths"]
    mapping = {
        str(processed / "kuairand_post_random_static_features.parquet"): Path(files["eligible_random_static.parquet"]),
        str(eu_alias / "model/best_model.pt"): best / "best_model.pt",
        str(eu_alias / "model/model_spec.json"): best / "model_spec.json",
        str(eu_alias / "training_statistics.json"): best / "training_statistics.json",
        "validation/feature_gold.parquet": Path(files["feature_gold.parquet"]),
        "validation/score_gold.parquet": Path(files["score_gold.parquet"]),
        "validation/candidate_pool.parquet": Path(files["candidate_pool.parquet"]),
    }
    for relative in [
        processed / "kuairand_static_preprocessing_eligible_train.pkl",
        engagement / "best_model.pt", engagement / "model_spec.json", engagement / "training_statistics.json",
        processed / "kuairand_head_weights_apr13_train_apr14_validation_v1/weight_estimation_raw_probability_v1/head_weights.json",
        processed / "kuairand_structural_eu_apr08_21_v2/eu_recommender_score_manifest.json",
    ]:
        mapping[str(relative)] = PROJECT_ROOT / relative
    return mapping


def stage_inputs() -> dict:
    """Prepare the full-catalog inputs, upload the scoring assets once, and return the run contract (assets and hashes,
    shards, q grid, bootstrap settings), which must match a saved one.
    """
    from kuairand_full_catalog_inputs import prepare_full_catalog_inputs
    import numpy as np

    prepared = prepare_full_catalog_inputs(PROJECT_ROOT, OUTPUT_ROOT)
    mapping = _asset_map(prepared)
    requested_q = [0.5, 1, 2, 5, 10, 20]
    cutoffs = np.rint(np.array(requested_q) * prepared["total_candidates"] / 100).astype(int).tolist()
    config = {
        "run_name": RUN_NAME, "expected_rows": prepared["expected_rows"],
        "expected_users": prepared["expected_users"], "total_candidates": prepared["total_candidates"],
        "shards": prepared["shards"], "model_fingerprint": prepared["model_fingerprint"],
        "model_sha256": prepared["model_sha256"], "eu_validation_r2": 0.2055015211822232,
        "asset_root": f"{REMOTE_ROOT}/project", "remote_output_root": f"{REMOTE_ROOT}/results",
        "asset_paths": list(mapping), "asset_sha256": {name: _sha256(path) for name, path in mapping.items()},
        "code_sha256": {name: _sha256(CODE_ROOT / name) for name in MODULES},
        "batch_contexts": 16, "seed": 20261104, "compute_device": "cuda",
        "max_parallel_containers": 16, "bootstrap_draws": 1000, "bootstrap_seed": 20261106,
        "q_requested_percentages": requested_q, "top_counts": cutoffs,
        "q_percentages": [100 * count / prepared["total_candidates"] for count in cutoffs],
        "q_definition": "Nearest integer number of catalog positions; requested percentages are approximate",
        "historical_inputs": {
            "pre": {"path": "/targets/notebook02/full/kuairand_pretraining_targets.parquet", "bytes": 2877520585},
            "post": {"path": "/targets/notebook02/full/kuairand_post_randomization_targets.parquet", "bytes": 3954551550},
            "metadata": "/cache/notebook02_metadata_memmap_v2",
        },
        "eligibility_summary": prepared["eligibility_summary"],
        "candidate_pairs": prepared["expected_rows"] * prepared["total_candidates"],
    }
    config["asset_fingerprint"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    contract = OUTPUT_ROOT / "launch_config.json"
    if contract.exists():
        if _read_json(contract) != config:
            raise ValueError("Existing full-catalog run has a different contract")
        if (OUTPUT_ROOT / "assets_staged.json").exists():
            return config
    _write_json(contract, config)
    with volume.batch_upload(force=False) as batch:
        for relative, local in mapping.items():
            batch.put_file(str(local), f"{config['asset_root']}/{relative}")
        batch.put_file(str(contract), f"{REMOTE_ROOT}/launch_config.json")
    _write_json(OUTPUT_ROOT / "assets_staged.json", {"asset_fingerprint": config["asset_fingerprint"]})
    return config


def _project(config: dict) -> Path:
    """Inside a Modal container, rebuild a project folder from the staged assets (checking each asset's SHA-256 and the
    historical inputs' sizes) so the scoring worker can run; returns its root.
    """
    root = Path("/tmp") / f"full_catalog_{config['asset_fingerprint']}"
    assets = Path("/vol") / config["asset_root"].lstrip("/")
    for relative in config["asset_paths"]:
        source = assets / relative
        if _sha256(source) != config["asset_sha256"][relative]:
            raise AssertionError(f"Staged scoring asset changed: {relative}")
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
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


@app.function(image=image, volumes={"/vol": volume}, gpu="L40S", cpu=8, memory=32768, max_containers=16, scaledown_window=10, timeout=7200, retries=1)
def score_shard(config: dict, shard_index: int, pilot: bool = False) -> dict:
    """Modal GPU task: score every candidate in every random-log context of one user shard and write its rank part.

    The pilot (shard 0) writes to a separate folder. Raises if the shard excluded an unexpected number of rows.
    """
    from kuairand_full_catalog_worker import process_full_catalog_shard

    project = _project(config)
    output = Path("/vol") / config["remote_output_root"].lstrip("/")
    if pilot:
        output = output / "pilot"
    shard = config["shards"][shard_index]
    result = process_full_catalog_shard(
        project, shard_index, len(config["shards"]), output,
        model_fingerprint=config["model_fingerprint"], model_sha256=config["model_sha256"],
        batch_contexts=config["batch_contexts"], seed=config["seed"],
        lower_user=shard["lower_user"], upper_user=shard["upper_user"],
        max_contexts=32 if pilot else 0, pilot=pilot,
    )
    if not pilot and result["rows"] != shard["expected_rows"]:
        raise AssertionError("Shard excluded an unexpected number of rows; inspect exclusion ledger before aggregation")
    volume.commit()
    return result


@app.function(image=image, volumes={"/vol": volume}, cpu=16, memory=32768, timeout=3600)
def summarize(config: dict) -> dict:
    """Modal task: aggregate the rank parts into Top-q results (with the user-cluster bootstrap) and write the summary.
    """
    from kuairand_topq_cloud_results import aggregate_rank_parts

    volume.reload()
    project = _project(config)
    output = Path("/vol") / config["remote_output_root"].lstrip("/")
    summary = aggregate_rank_parts(
        output, expected_shards=len(config["shards"]), expected_rows=config["expected_rows"],
        expected_users=config["expected_users"], total_candidates=config["total_candidates"],
        q_percentages=tuple(config["q_percentages"]), seed=config["bootstrap_seed"],
        bootstrap_draws=config["bootstrap_draws"],
        source_cohort_path=project / "processed_data_KuaiRand/kuairand_post_random_static_features.parquet",
    )
    summary["q_requested_percentages"] = config["q_requested_percentages"]
    summary["top_counts"] = config["top_counts"]
    summary["candidate_pairs"] = config["candidate_pairs"]
    summary["eu_model_fingerprint"] = config["model_fingerprint"]
    summary["eu_model_sha256"] = config["model_sha256"]
    _write_json(output / "run_summary.json", summary)
    volume.commit()
    return {"status": "complete", "rows": config["expected_rows"], "total_candidates": config["total_candidates"], "remote_output_root": config["remote_output_root"]}


@app.function(image=image, volumes={"/vol": volume}, cpu=2, memory=4096, timeout=14400)
def run_full(config: dict) -> dict:
    """Modal task: run the audited pilot shard, require its feature and score checks to pass, then score all shards
    and aggregate them, tracking progress in status.json.
    """
    output = Path("/vol") / config["remote_output_root"].lstrip("/")
    _write_json(output / "experiment_contract.json", config)
    _write_json(output / "status.json", {"status": "audit_pilot", "started_unix": time()})
    volume.commit()
    pilot = score_shard.remote(config, 0, True)
    if pilot.get("original_candidate_max_feature_difference", 1) > 2e-6:
        raise AssertionError("Original candidate feature check failed")
    if pilot.get("feature_gold", {}).get("overlap_rows", 0) < 1 or pilot.get("score_gold", {}).get("overlap_rows", 0) < 1:
        raise AssertionError("Pilot must overlap independent original-feature and refreshed-score gold")
    counterfactual = pilot.get("counterfactual_audit", {})
    if counterfactual.get("status") != "passed" or counterfactual.get("rows", 0) < 1 or counterfactual.get("max_abs_difference", 1) > 2e-6:
        raise AssertionError("Independent counterfactual feature audit must pass before full scoring")
    _write_json(output / "pilot_audit.json", pilot)
    _write_json(output / "status.json", {"status": "parallel_scoring", "completed_shards": 0, "total_shards": len(config["shards"]), "pilot_seconds": pilot["seconds"]})
    volume.commit()
    complete = 0
    for result in score_shard.map([config] * len(config["shards"]), range(len(config["shards"])), order_outputs=False):
        complete += 1
        _write_json(output / "status.json", {"status": "parallel_scoring", "completed_shards": complete, "total_shards": len(config["shards"]), "last_shard": result["signature"]["shard_index"]})
        volume.commit()
        print(f"Full catalog: completed {complete}/{len(config['shards'])} user shards", flush=True)
    _write_json(output / "status.json", {"status": "statistics", "completed_shards": complete})
    volume.commit()
    result = summarize.remote(config)
    _write_json(output / "status.json", result)
    volume.commit()
    return result


def launch_full_run() -> dict:
    """Stage the inputs and start the full run on Modal (detached); returns the existing record if already launched."""
    config = stage_inputs()
    record_path = OUTPUT_ROOT / "launch.json"
    if record_path.exists():
        return _read_json(record_path)
    if run_full.is_hydrated:
        call = run_full.spawn(config)
    else:
        with modal.enable_output(), app.run(detach=True):
            call = run_full.spawn(config)
    record = {"app_name": APP_NAME, "run_name": RUN_NAME, "function_call_id": call.object_id, "volume": VOLUME_NAME, "remote_results": config["remote_output_root"]}
    _write_json(record_path, record)
    print(json.dumps(record, indent=2), flush=True)
    return record


def collect_results(wait: bool = True) -> dict:
    """Download the run's summary and outputs once finished (with `wait`, block until then) and return the summary."""
    path = OUTPUT_ROOT / "run_summary.json"
    if path.exists():
        return _read_json(path)
    reporting_path = OUTPUT_ROOT / "reporting_launch.json"
    if reporting_path.exists():
        reporting = _read_json(reporting_path)
        report_call = modal.FunctionCall.from_id(reporting["function_call_id"])
        report_call.get() if wait else report_call.get(timeout=0)
    record = _read_json(OUTPUT_ROOT / "launch.json")
    call = modal.FunctionCall.from_id(record["function_call_id"])
    call.get() if wait else call.get(timeout=0)
    remote = record["remote_results"]
    files = [
        "logged_video_ranks.parquet", "policy_values.csv", "pairwise_differences.csv",
        "rank_diagnostics.csv", "outcome_summary.csv", "cohort_diagnostics.json",
        "experiment_contract.json", "pilot_audit.json", "status.json",
    ]
    config = _read_json(OUTPUT_ROOT / "launch_config.json")
    files += [f"part_audits/part-{index:04d}.json" for index in range(len(config["shards"]))]
    for outcome, stem in [("is_like", "like"), ("is_hate", "hate"), ("is_follow", "follow"), ("is_forward", "share")]:
        folder = f"engagement_outcomes/{outcome}"
        files += [f"{folder}/{name}" for name in ["policy_values.csv", "pairwise_differences.csv", "rank_diagnostics.csv", "run_summary.json", f"top_q_{stem}_rates.png", "top_q_pairwise_differences.png"]]
        files += [f"{folder}/top_q_{stem}_rates.pdf", f"{folder}/top_q_pairwise_differences.pdf"]
    files += ["run_summary.json"]
    if reporting_path.exists():
        files[-1:-1] = ["reporting_config.json", "reporting_summary.json"]
    for relative in files:
        target = OUTPUT_ROOT / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".download")
        with temporary.open("wb") as stream:
            for block in volume.read_file(f"{remote}/{relative}"):
                stream.write(block)
        temporary.replace(target)
    (OUTPUT_ROOT / "_SUCCESS").write_text("complete\n")
    return _read_json(path)


@app.local_entrypoint()
def main() -> None:
    """Modal local entry point: launch the full run."""
    launch_full_run()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect:
        print(json.dumps(collect_results(), indent=2))
    else:
        parser.error("Use modal run --detach to launch or --collect to download results")
