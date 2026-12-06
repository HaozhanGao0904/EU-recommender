"""Modal launcher for the videos-only evaluation catalog: excluded-item counts for every random-log context (see excluded_counts_worker.py).

Reuses the assets already staged for the two full-catalog runs (their launch_config.json files are read, nothing there is changed):
  baselines side   kuairand_full_catalog_baselines_v1      (EU 13d, completion, video score, D2Q, D2Q_watch, WTG, DVR, PDA), L40S as before
  raw-history side kuairand_full_catalog_raw_history_eu_v1  (raw-history EU V0), L4 as before
New on the volume: /videos_only_eval/v1/excluded_items.parquet and the results under /videos_only_eval/v1/{baselines,raw_history}.
    python modal_run_excluded_counts.py stage | pilot | launch | status | collect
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
OUT = P / "kuairand_eval_videos_only_v1"
B_CONFIG = P / "kuairand_full_catalog_baselines_v1/launch_config.json"
R_CONFIG = P / "kuairand_full_catalog_raw_history_eu_v1/launch_config.json"
REMOTE = "/videos_only_eval/v1"
VOLUME_NAME = "recsys-kuairand-random-features"
APP_NAME = "kuairand-videos-only-excluded-counts"
BATCH_CONTEXTS = 256
MODULES = [
    "kuairand_eu_mlp.py", "kuairand_multitask_mlp.py", "kuairand_preperiod_history.py",
    "kuairand_preperiod_context.py", "kuairand_post_random_eu_features.py",
    "kuairand_post_random_rank_predictions.py", "kuairand_best_of_k_candidate_features.py",
    "kuairand_best_of_k_evaluation.py", "kuairand_best_of_k_ope.py",
    "kuairand_topq_cloud_worker.py", "kuairand_topq_cloud_results.py", "kuairand_full_catalog_worker.py",
    "kuairand_full_catalog_worker_expanded.py",
    "text_author_features/kuairand_raw_history_asof.py", "text_author_features/kuairand_full_catalog_worker_raw_history.py",
    "baselines/baseline_scoring.py", "baselines/full_catalog_worker_baselines.py",
    "videos_only_eval/excluded_counts_worker.py",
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


def _link_project(root: Path, asset_root: str, asset_paths: list, asset_sha256: dict, historical: dict) -> Path:
    """Same symlink project as the two original launchers' _project (checksum checked when a link is first made)."""
    assets = Path("/vol") / asset_root.lstrip("/")
    for relative in asset_paths:
        source, target = assets / relative, root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            if _sha256(source) != asset_sha256[relative]:
                raise AssertionError(f"Staged scoring asset changed: {relative}")
            target.symlink_to(source)
    for period, filename in [("pre", "kuairand_pretraining_targets.parquet"), ("post", "kuairand_post_randomization_targets.parquet")]:
        source = Path("/vol") / historical[period]["path"].lstrip("/")
        if source.stat().st_size != historical[period]["bytes"]:
            raise AssertionError("Cloud historical input size changed")
        target = root / "processed_data_KuaiRand" / filename
        if not target.exists():
            target.symlink_to(source)
    metadata = root / "processed_data_KuaiRand/kuairand_video_metadata_memmap_v2"
    if not metadata.exists():
        metadata.symlink_to(Path("/vol") / historical["metadata"].lstrip("/"))
    (root / "KuaiRand-27K/data").mkdir(parents=True, exist_ok=True)
    return root


def _excluded_path(config: dict) -> Path:
    """Return the staged excluded-item list on the Modal volume, checking that its hash matches the launch config."""
    path = Path("/vol") / REMOTE.lstrip("/") / "excluded_items.parquet"
    if _sha256(path) != config["excluded_sha256"]:
        raise AssertionError("Staged excluded-item list changed")
    return path


def stage() -> dict:
    """Build (or check against the saved one) the launch config: excluded-item hash, both runs' configs and code hashes.
    """
    b, r = _read_json(B_CONFIG), _read_json(R_CONFIG)
    excluded = OUT / "excluded_items.parquet"
    config = {"remote": REMOTE, "excluded_sha256": _sha256(excluded), "excluded_summary": _read_json(OUT / "summary.json"),
              "batch_contexts": BATCH_CONTEXTS, "b": b, "r": r, "code_sha256": {m: _sha256(CODE_ROOT / m) for m in MODULES}}
    path = OUT / "launch_config.json"
    if path.exists():
        if _read_json(path) != config:
            raise ValueError("Existing videos-only run has a different contract")
    else:
        _write_json(path, config)
    if not (OUT / "assets_staged.json").exists():
        with volume.batch_upload(force=False) as batch:
            batch.put_file(str(excluded), f"{REMOTE}/excluded_items.parquet")
        _write_json(OUT / "assets_staged.json", {"excluded_sha256": config["excluded_sha256"]})
    print(json.dumps({"baseline_shards": len(b["shards"]), "baseline_rows": b["expected_rows"], "raw_history_shards": len(r["shards"]),
                      "raw_history_rows": r["expected_rows"], "excluded": config["excluded_summary"]}, indent=2), flush=True)
    return config


@app.function(image=image, volumes={"/vol": volume}, gpu="L40S", cpu=8, memory=32768, max_containers=16, scaledown_window=10, timeout=7200, retries=1)
def score_baseline(config: dict, shard_index: int, pilot: bool = False) -> dict:
    """Modal GPU task: count, for one baseline-side shard, how many excluded items outrank each logged video."""
    from excluded_counts_worker import baseline_counts_shard
    b = config["b"]
    project = _link_project(Path("/tmp") / f"full_catalog_{b['asset_fingerprint']}", b["asset_root"], b["asset_paths"], b["asset_sha256"], b["historical_inputs"])
    output = Path("/vol") / REMOTE.lstrip("/") / "baselines" / ("pilot" if pilot else "")
    shard = b["shards"][shard_index]
    result = baseline_counts_shard(project, shard_index, len(b["shards"]), output, b["model_fingerprint"], b["model_sha256"], _excluded_path(config),
                                   batch_contexts=config["batch_contexts"], seed=b["seed"], lower_user=shard["lower_user"],
                                   upper_user=shard["upper_user"], max_contexts=32 if pilot else 0, pilot=pilot)
    if not pilot and result["contexts_before_drop"] != shard["expected_rows"]:
        raise AssertionError("Baseline shard row count differs from the full-catalog run")
    volume.commit()
    return result


@app.function(image=image, volumes={"/vol": volume}, gpu="L4", cpu=8, memory=49152, max_containers=32, scaledown_window=10, timeout=3600, retries=1)
def score_raw(config: dict, shard_position: int, pilot: bool = False) -> dict:
    """Modal GPU task: count, for one raw-history shard, how many excluded items outrank each logged video."""
    import numpy as np
    from excluded_counts_worker import raw_history_counts_shard
    r = config["r"]
    project = _link_project(Path("/tmp") / f"full_catalog_{r['old_asset_fingerprint']}", r["old_asset_root"], r["asset_paths"], r["asset_sha256"], r["historical_inputs"])
    new = Path("/vol") / r["new_asset_root"].lstrip("/")
    shard = r["shards"][shard_position]
    mine = f"asof/user_events/part-{shard['shard_index']:04d}.parquet"
    for rel, digest in r["new_asset_sha256"].items():
        if rel != "model/best_model.pt" and (not rel.startswith("asof/user_events/") or rel == mine) and _sha256(new / rel) != digest:
            raise AssertionError(f"Staged new asset changed: {rel}")
    for rel, size in r["big_asset_bytes"].items():
        if (new / rel).stat().st_size != size:
            raise AssertionError(f"Staged big asset changed size: {rel}")
    output = Path("/vol") / REMOTE.lstrip("/") / "raw_history" / ("pilot" if pilot else "")
    result = raw_history_counts_shard(project, output, shard, new / "model", r["model_sha256"],
                                      new / "structural/user_category_utility_parameters.parquet", new / "structural/video_effects.parquet",
                                      np.load(new / "structural/covered_users.npy"), new / "asof", new / "text/pca32.npy", _excluded_path(config),
                                      batch_contexts=config["batch_contexts"], seed=r["seed"], max_contexts=32 if pilot else 0)
    if not pilot and result["contexts_before_drop"] != shard["expected_rows"]:
        raise AssertionError("Raw-history shard row count differs from the full-catalog run")
    volume.commit()
    return result


@app.function(image=image, volumes={"/vol": volume}, cpu=2, memory=4096, timeout=4 * 3600)
def run_all(config: dict) -> dict:
    """Modal task: run every baseline and raw-history shard, track progress in status.json and record failures."""
    output = Path("/vol") / REMOTE.lstrip("/")
    _write_json(output / "status.json", {"status": "scoring", "started_unix": time()})
    volume.commit()
    calls = [("baselines", i, score_baseline.spawn(config, i)) for i in range(len(config["b"]["shards"]))]
    calls += [("raw_history", i, score_raw.spawn(config, i)) for i in range(len(config["r"]["shards"]))]
    done, problems = {"baselines": 0, "raw_history": 0}, []
    for side, i, call in calls:
        try:
            call.get()
            done[side] += 1
        except Exception as exc:  # noqa: BLE001
            problems.append({"side": side, "shard": i, "error": repr(exc)[:500]})
        _write_json(output / "status.json", {"status": "scoring", "done": done, "problems": problems})
        volume.commit()
    final = {"status": "complete" if not problems else "problems", "done": done, "problems": problems,
             "expected": {"baselines": len(config["b"]["shards"]), "raw_history": len(config["r"]["shards"])}}
    _write_json(output / "status.json", final)
    volume.commit()
    return final


def _download(remote_path: str, target: Path) -> None:
    """Download one file from the Modal volume to `target` through a temporary file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".download")
    with tmp.open("wb") as handle:
        for block in volume.read_file(remote_path):
            handle.write(block)
    tmp.replace(target)


def pilot() -> None:
    """Run shard 0 of both sides on Modal and check the counts against direct ranks in the kept catalog;
    writes pilot_check.json.
    """
    import numpy as np
    import polars as pl
    config = stage()
    with modal.enable_output(), app.run():
        fb = score_baseline.spawn(config, 0, True)
        fr = score_raw.spawn(config, 0, True)
        audit_b, audit_r = fb.get(), fr.get()
    _write_json(OUT / "pilot_audit_baselines.json", audit_b)
    _write_json(OUT / "pilot_audit_raw_history.json", audit_r)
    _download(f"{REMOTE}/baselines/pilot/count_parts/part-0000.parquet", OUT / "pilot/baselines_part-0000.parquet")
    rs = config["r"]["shards"][0]["shard_index"]
    _download(f"{REMOTE}/raw_history/pilot/count_parts/part-{rs:04d}.parquet", OUT / f"pilot/raw_history_part-{rs:04d}.parquet")
    keys = ["source_file", "source_row_index"]
    pb = pl.read_parquet(OUT / "pilot/baselines_part-0000.parquet")
    stored_b = pl.read_parquet(P / "kuairand_full_catalog_baselines_v1/logged_video_ranks.parquet")
    jb = pb.join(stored_b, on=keys, how="inner", suffix="_stored")
    rank_cols = audit_b["rank_columns"]
    agree_b = {c: int((jb[c + "_full_direct"] == jb[c]).sum()) for c in rank_cols}
    pred_cols = [c for c in pb.columns if c.startswith("pred_")]
    pred_b = {c: float((jb[c] - jb[c + "_stored"]).abs().max()) for c in pred_cols}
    pr = pl.read_parquet(OUT / f"pilot/raw_history_part-{rs:04d}.parquet")
    stored_r = pl.read_parquet(P / f"kuairand_full_catalog_raw_history_eu_v1/results/rank_parts/part-{rs:04d}.parquet")
    jr = pr.join(stored_r, on=keys, how="inner", suffix="_stored")
    agree_r = int((jr["rank_eu_raw_history_full_direct"] == jr["rank_eu_raw_history"]).sum())
    pred_r = float((jr["pred_eu_raw_history"] - jr["pred_eu_raw_history_stored"]).abs().max())
    report = {
        "baselines": {"rows": pb.height, "joined_to_stored": jb.height, "dropped_logged_excluded": audit_b["dropped_logged_excluded"],
                      "derived_equals_direct_kept": audit_b["pilot_check"], "full_direct_equals_stored_rank": agree_b,
                      "logged_score_max_abs_diff_vs_stored": pred_b, "max_logged_feature_difference": audit_b["max_logged_feature_difference"],
                      "count_max": audit_b["count_max"], "seconds": round(audit_b["seconds"], 1), "pre_seconds": round(audit_b["preprocessing_seconds"], 1)},
        "raw_history": {"rows": pr.height, "joined_to_stored": jr.height, "dropped_logged_excluded": audit_r["dropped_logged_excluded"],
                        "derived_equals_direct_kept": audit_r["pilot_check"], "full_direct_equals_stored_rank": agree_r,
                        "logged_score_max_abs_diff_vs_stored": pred_r, "max_logged_feature_difference": audit_r["max_logged_feature_difference"],
                        "count_max": audit_r["count_max"], "seconds": round(audit_r["seconds"], 1), "pre_seconds": round(audit_r["preprocessing_seconds"], 1)},
    }
    ok = (audit_b["pilot_check"]["passed"] and audit_r["pilot_check"]["passed"] and all(v == jb.height == pb.height for v in agree_b.values())
          and agree_r == jr.height == pr.height and max(pred_b.values()) < 1e-5 and pred_r < 1e-5)
    report["passed"] = bool(ok)
    _write_json(OUT / "pilot_check.json", report)
    print(json.dumps(report, indent=2), flush=True)
    if not ok:
        raise AssertionError("Videos-only pilot check failed; see pilot_check.json")


def launch() -> None:
    """Start the full run on Modal (detached) after a passed pilot; does nothing if a launch is already recorded."""
    if not _read_json(OUT / "pilot_check.json")["passed"]:
        raise RuntimeError("Pilot check did not pass")
    config = stage()
    path = OUT / "launch.json"
    if path.exists():
        print(path.read_text()); return
    with modal.enable_output(), app.run(detach=True):
        call = run_all.spawn(config)
    record = {"app_name": APP_NAME, "function_call_id": call.object_id, "remote": REMOTE}
    _write_json(path, record)
    print(json.dumps(record, indent=2), flush=True)


def status() -> None:
    """Print the run status and, for each side, the number of finished shards and their total seconds."""
    state = json.loads(b"".join(volume.read_file(f"{REMOTE}/status.json")))
    out = {"time": __import__("time").strftime("%H:%M:%S"), "status": state}
    for side in ["baselines", "raw_history"]:
        try:
            entries = volume.listdir(f"{REMOTE}/{side}/part_audits")
            audits = [json.loads(b"".join(volume.read_file(e.path))) for e in entries]
            out[side] = {"parts": len(audits), "sum_seconds": round(sum(a["seconds"] for a in audits)),
                         "rows": sum(a["rows"] for a in audits), "dropped": sum(a["dropped_logged_excluded"] for a in audits)}
        except Exception as exc:  # noqa: BLE001
            out[side] = repr(exc)[:200]
    print(json.dumps(out, indent=2), flush=True)


def collect() -> None:
    """Download every count part once the run is complete."""
    config = _read_json(OUT / "launch_config.json")
    state = json.loads(b"".join(volume.read_file(f"{REMOTE}/status.json")))
    if state.get("status") != "complete":
        print(json.dumps(state, indent=2)); raise RuntimeError("run not complete")
    for side, shards in [("baselines", list(range(len(config["b"]["shards"])))), ("raw_history", [s["shard_index"] for s in config["r"]["shards"]])]:
        for i in shards:
            _download(f"{REMOTE}/{side}/count_parts/part-{i:04d}.parquet", OUT / side / "count_parts" / f"part-{i:04d}.parquet")
            _download(f"{REMOTE}/{side}/part_audits/part-{i:04d}.json", OUT / side / "part_audits" / f"part-{i:04d}.json")
    _write_json(OUT / "collected_status.json", state)
    print(json.dumps(state, indent=2), flush=True)


if __name__ == "__main__":
    {"stage": stage, "pilot": pilot, "launch": launch, "status": status, "collect": collect}[sys.argv[1]]()
