"""Final evaluation run: score the full catalog with EU, completion, video score,
D2Q, WTG and PDA in one Modal job (generated from modal_run_full_catalog.py).

Changes from the 13d launcher:
  * EU_MODEL_RUN selects the frozen EU model folder in processed_data_KuaiRand
    (default: the 13d model). It must keep the EURegressor class and the
    94-input contract; the EU score gold is regenerated from it.
  * The baselines listed in baselines/selected_baselines.json are uploaded and
    scored by full_catalog_worker_baselines.py.
  * The remote step merges the rank parts into logged_video_ranks.parquet with
    every rank column; policy values are computed locally afterwards with
    baselines/topq_ope_local.py (500 paired user-bootstrap draws, Holm tests).

Environment variables (all optional):
    EU_MODEL_RUN          EU model folder in processed_data_KuaiRand (default: the 13d model)
    BASELINE_METHODS      comma list from d2q,wtg,dvr,pda (default: d2q,dvr,pda)
    FINAL_EVAL_RUN_NAME   output folder name in processed_data_KuaiRand; use a new
                          name for every run with different models

Launch (from the project root), e.g. an early run with D2Q only:
    BASELINE_METHODS=d2q FINAL_EVAL_RUN_NAME=kuairand_full_catalog_eval_d2q_v1 \
        modal run --detach python_code_KuaiRand_full/baselines/modal_run_full_catalog_baselines.py
Collect (same environment variables):
    BASELINE_METHODS=d2q FINAL_EVAL_RUN_NAME=kuairand_full_catalog_eval_d2q_v1 \
        python python_code_KuaiRand_full/baselines/modal_run_full_catalog_baselines.py --collect
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from time import time

import modal

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # python_code_KuaiRand_full


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CODE_ROOT = PROJECT_ROOT / "python_code_KuaiRand_full"
EU_MODEL_RUN = os.environ.get("EU_MODEL_RUN", "kuairand_eu_mlp_wide_deep_v1_20261104")
RUN_NAME = os.environ.get("FINAL_EVAL_RUN_NAME", "kuairand_full_catalog_final_eval_v1")
BASELINE_METHODS = [m for m in os.environ.get("BASELINE_METHODS", "d2q,dvr,pda").split(",") if m]
BASELINE_ROOT = CODE_ROOT / "baselines"
OUTPUT_ROOT = PROJECT_ROOT / "processed_data_KuaiRand" / RUN_NAME
SELECTION_PATH = OUTPUT_ROOT / "selected_baselines.json"
REMOTE_ROOT = f"/final_eval/{RUN_NAME}"
VOLUME_NAME = "recsys-kuairand-random-features"
APP_NAME = "kuairand-final-eval-full-catalog"
MODULES = [
    "kuairand_eu_mlp.py", "kuairand_multitask_mlp.py", "kuairand_preperiod_history.py",
    "kuairand_preperiod_context.py", "kuairand_post_random_eu_features.py",
    "kuairand_post_random_rank_predictions.py", "kuairand_best_of_k_candidate_features.py",
    "kuairand_best_of_k_evaluation.py", "kuairand_best_of_k_ope.py",
    "kuairand_topq_cloud_worker.py", "kuairand_topq_cloud_results.py", "kuairand_full_catalog_worker.py",
]
BASELINE_MODULES = ["baseline_scoring.py", "full_catalog_worker_baselines.py"]
app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)
image = (
    modal.Image.from_registry("pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime", add_python="3.11")
    .pip_install("numpy==2.1.3", "pandas==2.2.3", "polars==1.32.0", "pyarrow==21.0.0", "numba==0.61.2", "scipy==1.15.3", "matplotlib==3.10.7")
    .env({"PYTHONPATH": "/opt/kuairand_code", "NUMBA_CACHE_DIR": "/tmp/numba_cache", "MPLCONFIGDIR": "/tmp/matplotlib_cache", "POLARS_MAX_THREADS": "8", "OMP_NUM_THREADS": "4"})
)
for name in MODULES:
    image = image.add_local_file(str(CODE_ROOT / name), f"/opt/kuairand_code/{name}")
for name in BASELINE_MODULES:
    image = image.add_local_file(str(BASELINE_ROOT / name), f"/opt/kuairand_code/{name}")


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
    """Map each scoring asset's path on the Modal volume to its local file: the EU predictor, the completion model,
    the chosen baseline checkpoints, the catalog inputs and their manifests.
    """
    processed = Path("processed_data_KuaiRand")
    eu_alias = processed / "kuairand_eu_prediction_mlp_v1_75epochs"
    best = PROJECT_ROOT / processed / EU_MODEL_RUN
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
    selection = _read_json(SELECTION_PATH)
    mapping["baselines/selected_baselines.json"] = SELECTION_PATH
    mapping[selection["d2q_tables"]] = PROJECT_ROOT / selection["d2q_tables"]
    for name in [m for m in ["d2q", "wtg", "dvr", "pda"] if m in selection]:
        for filename in ["best_model.pt", "model_spec.json"]:
            relative = f"{selection[name]}/{filename}"
            mapping[relative] = PROJECT_ROOT / relative
    return mapping


def select_baselines() -> dict:
    """For each method in BASELINE_METHODS, pick its finished run (for PDA, the
    gamma with the lowest validation loss, popularity term included) and write
    this run's selected_baselines.json. A method with no finished run is an error."""
    model_root = CODE_ROOT / "model_outputs"
    runs = {}
    for summary_path in sorted(model_root.glob("kuairand_baseline_*_apr08_11_train_apr12_val_v1/run_summary.json")):
        summary = _read_json(summary_path)
        if summary.get("status") != "complete" or summary.get("smoke_test"):
            continue
        runs[summary_path.parent.name] = summary
    def pick(method: str) -> str:
        """Return the finished run of the given method with the lowest validation loss (e.g. the best PDA gamma)."""
        options = {name: s for name, s in runs.items() if s["method"] == method}
        if not options:
            raise FileNotFoundError(f"No finished {method} baseline run in {model_root}")
        return min(options, key=lambda name: options[name]["best_validation_loss"])
    pda_grid = {name: {"gamma": s["gamma"], "best_validation_loss": s["best_validation_loss"]}
                for name, s in runs.items() if s["method"] == "pda"}
    unknown = set(BASELINE_METHODS) - {"d2q", "wtg", "dvr", "pda"}
    if unknown or not BASELINE_METHODS:
        raise ValueError(f"BASELINE_METHODS must be a nonempty subset of d2q,wtg,dvr,pda; got {BASELINE_METHODS}")
    selection = {m: f"python_code_KuaiRand_full/model_outputs/{pick(m)}" for m in BASELINE_METHODS}
    selection["d2q_tables"] = "processed_data_KuaiRand/kuairand_baseline_labels_v1/d2q_tables.npz"
    if "pda" in selection:
        selection["pda_gamma_grid"] = pda_grid
        selection["pda_rule"] = "lowest role-1 (April 12) validation BCE with the popularity term included"
    if SELECTION_PATH.exists() and _read_json(SELECTION_PATH) != selection:
        raise ValueError("selected_baselines.json exists with a different selection; delete it deliberately to reselect")
    _write_json(SELECTION_PATH, selection)
    return selection


def stage_inputs() -> dict:
    """Pick the baseline runs, prepare the full-catalog inputs, upload the scoring assets once, and return the run
    contract, which must match a saved one.
    """
    import kuairand_full_catalog_inputs as catalog_inputs
    import numpy as np

    select_baselines()
    catalog_inputs.MODEL_RUN = EU_MODEL_RUN
    prepare_full_catalog_inputs = catalog_inputs.prepare_full_catalog_inputs
    prepared = prepare_full_catalog_inputs(PROJECT_ROOT, OUTPUT_ROOT)
    mapping = _asset_map(prepared)
    requested_q = [0.5, 1, 2, 5, 10, 20]
    cutoffs = np.rint(np.array(requested_q) * prepared["total_candidates"] / 100).astype(int).tolist()
    config = {
        "run_name": RUN_NAME, "expected_rows": prepared["expected_rows"],
        "expected_users": prepared["expected_users"], "total_candidates": prepared["total_candidates"],
        "shards": prepared["shards"], "model_fingerprint": prepared["model_fingerprint"],
        "model_sha256": prepared["model_sha256"], "eu_model_run": EU_MODEL_RUN, "baseline_selection": _read_json(SELECTION_PATH),
        "asset_root": f"{REMOTE_ROOT}/project", "remote_output_root": f"{REMOTE_ROOT}/results",
        "asset_paths": list(mapping), "asset_sha256": {name: _sha256(path) for name, path in mapping.items()},
        "code_sha256": {**{name: _sha256(CODE_ROOT / name) for name in MODULES}, **{name: _sha256(BASELINE_ROOT / name) for name in BASELINE_MODULES}},
        "batch_contexts": 16, "seed": 20261104, "compute_device": "cuda",
        "max_parallel_containers": 16, "bootstrap_draws": 500, "bootstrap_seed": 20261106,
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
    from full_catalog_worker_baselines import process_full_catalog_shard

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
    """Merge rank shards into logged_video_ranks.parquet, keeping every rank column."""
    import numpy as np
    import polars as pl

    volume.reload()
    output = Path("/vol") / config["remote_output_root"].lstrip("/")
    paths = sorted((output / "rank_parts").glob("part-*.parquet"))
    if len(paths) != len(config["shards"]):
        raise AssertionError(f"Found {len(paths)} rank shards; expected {len(config['shards'])}")
    frame = pl.read_parquet(paths).sort(["source_file", "source_row_index"])
    rank_columns = [c for c in frame.columns if c.startswith("rank_")]
    if frame.height != config["expected_rows"]:
        raise AssertionError(f"Merged ranks contain {frame.height:,} rows; expected {config['expected_rows']:,}")
    if frame.select(pl.struct(["source_file", "source_row_index"]).n_unique()).item() != frame.height:
        raise AssertionError("Rank shards duplicate exposure keys")
    if frame["user_id"].n_unique() != config["expected_users"]:
        raise AssertionError("Merged ranks have an unexpected number of users")
    if frame["source_file"].unique().to_list() != ["log_random_4_22_to_5_08_27k.csv"]:
        raise AssertionError("Evaluation rows must come exclusively from the random log")
    ranks = frame.select(rank_columns).to_numpy()
    if np.any((ranks < 1) | (ranks > config["total_candidates"])):
        raise AssertionError("Invalid logged-video ranks")
    frame.with_row_index("context_id").write_parquet(output / "logged_video_ranks.parquet")
    summary = {"status": "complete", "rows": frame.height, "users": frame["user_id"].n_unique(),
               "rank_columns": rank_columns, "total_candidates": config["total_candidates"],
               "eu_model_run": config["eu_model_run"], "eu_model_sha256": config["model_sha256"],
               "baseline_selection": config["baseline_selection"]}
    _write_json(output / "run_summary.json", summary)
    volume.commit()
    return summary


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
    files = ["logged_video_ranks.parquet", "experiment_contract.json", "pilot_audit.json", "status.json"]
    config = _read_json(OUTPUT_ROOT / "launch_config.json")
    files += [f"part_audits/part-{index:04d}.json" for index in range(len(config["shards"]))]
    files += ["run_summary.json"]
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
