"""stage / pilot / launch / status / collect around modal_run_full_catalog_baselines.py, which is imported unchanged.

Why a wrapper: the launcher's run_full runs a 32-context pilot and then goes straight into the 128-shard map. Here the
pilot (shard 0, 32 contexts, pilot=True, same score_shard function) runs on its own first; its rank part is downloaded
and compared with the frozen 13d run (rank_eu, rank_completion, rank_video_score must match row for row), and its
timings give a cost estimate before the full run is launched. The full run's own pilot then reuses that pilot part.

Usage on the Mac (from the overnight runner): run_baselines_eval.py stage|pilot|launch|status|collect
Environment, set here when absent: BASELINE_METHODS=d2q,wtg,dvr,pda  FINAL_EVAL_RUN_NAME=kuairand_full_catalog_baselines_v1
"""
import json, os, sys, time
os.environ.setdefault("BASELINE_METHODS", "d2q,wtg,dvr,pda")
os.environ.setdefault("FINAL_EVAL_RUN_NAME", "kuairand_full_catalog_baselines_v1")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import modal
import modal_run_full_catalog_baselines as L

KEYS = ["source_file", "source_row_index"]
OLD = L.PROJECT_ROOT / "processed_data_KuaiRand" / "kuairand_full_catalog_best_eu_20261104_v1"
L40S_HOUR = 1.95 + 8 * 0.0472 + 32 * 0.0080  # USD per score_shard container-hour at Modal base rates (GPU + 8 cores + 32 GiB)


def _config() -> dict:
    """Read the saved launch configuration of the baselines run."""
    return L._read_json(L.OUTPUT_ROOT / "launch_config.json")


def stage() -> None:
    """Stage the inputs (picks the baseline runs, uploads assets) and print the run's size and model selection."""
    t = time.time()
    config = L.stage_inputs()
    print(json.dumps({"run": config["run_name"], "rows": config["expected_rows"], "users": config["expected_users"],
                      "candidates": config["total_candidates"], "shards": len(config["shards"]),
                      "eu_model_run": config["eu_model_run"], "selection": config["baseline_selection"],
                      "seconds": round(time.time() - t)}, indent=2), flush=True)


def pilot() -> None:
    """Score shard 0 on Modal and check it against the frozen 13d run (ranks, logged-candidate features, score gold);
    writes pilot_check.json and raises if a gate fails.
    """
    import numpy as np
    import polars as pl
    config = _config()
    if not (L.OUTPUT_ROOT / "assets_staged.json").exists():
        raise RuntimeError("Run stage first")
    t = time.time()
    with modal.enable_output(), L.app.run():
        result = L.score_shard.remote(config, 0, True)
    wall = time.time() - t
    L._write_json(L.OUTPUT_ROOT / "pilot_audit_standalone.json", result)
    target = L.OUTPUT_ROOT / "pilot_rank_part-0000.parquet"
    with target.open("wb") as stream:
        for block in L.volume.read_file(config["remote_output_root"] + "/pilot/rank_parts/part-0000.parquet"):
            stream.write(block)
    # 1. the launcher's own pilot gates (copied from run_full, unchanged thresholds)
    cf = result.get("counterfactual_audit", {})
    gates = {
        "original_candidate_max_feature_difference": result.get("original_candidate_max_feature_difference"),
        "feature_gold_overlap_rows": result.get("feature_gold", {}).get("overlap_rows", 0),
        "score_gold": result.get("score_gold"),
        "counterfactual_status": cf.get("status"), "counterfactual_rows": cf.get("rows"), "counterfactual_max_abs": cf.get("max_abs_difference"),
    }
    ok = (gates["original_candidate_max_feature_difference"] is not None and gates["original_candidate_max_feature_difference"] <= 2e-6
          and gates["feature_gold_overlap_rows"] >= 1 and result.get("score_gold", {}).get("overlap_rows", 0) >= 1
          and cf.get("status") == "passed" and cf.get("rows", 0) >= 1 and cf.get("max_abs_difference", 1) <= 2e-6)
    # 2. row-for-row agreement with the frozen 13d run (the completion ranker in the raw-history OPE comes from that run)
    part = pl.read_parquet(target)
    base = ["rank_eu", "rank_completion", "rank_video_score"]
    old = pl.read_parquet(OLD / "logged_video_ranks.parquet", columns=[*KEYS, "video_id", *base])
    joined = part.join(old, on=KEYS, how="inner", suffix="_13d")
    agreement = {c: {"rows": joined.height, "identical": int((joined[c] == joined[c + "_13d"]).sum()),
                     "max_abs_rank_diff": int((joined[c] - joined[c + "_13d"]).abs().max())} for c in base}
    agreement["video_id_identical"] = bool((joined["video_id"] == joined["video_id_13d"]).all())
    rank_cols = [c for c in part.columns if c.startswith("rank_")]
    pred_cols = [c for c in part.columns if c.startswith("pred_")]
    summary = {c: {"min": float(part[c].min()), "median": float(part[c].median()), "max": float(part[c].max())} for c in rank_cols + pred_cols}
    spearman = {c: float(np.corrcoef(part[c].rank().to_numpy(), part["rank_completion"].rank().to_numpy())[0, 1]) for c in rank_cols}
    # 3. cost estimate: 13d component times scaled by pilot/13d-pilot ratios of the same components
    old_pilot = L._read_json(OLD / "pilot_audit.json")
    old_parts = [L._read_json(p) for p in sorted((OLD / "part_audits").glob("part-*.json"))]
    tot = {k: sum(a.get(k, 0) for a in old_parts) for k in ["preprocessing_seconds", "candidate_feature_seconds", "scoring_seconds", "seconds"]}
    r_feat = result["candidate_feature_seconds"] / old_pilot["candidate_feature_seconds"]
    r_score = result["scoring_seconds"] / old_pilot["scoring_seconds"]
    est = tot["preprocessing_seconds"] + r_feat * tot["candidate_feature_seconds"] + r_score * tot["scoring_seconds"]
    est += tot["seconds"] - sum(tot[k] for k in ["preprocessing_seconds", "candidate_feature_seconds", "scoring_seconds"])
    cost = {"13d_container_seconds": round(tot["seconds"]), "ratio_feature": round(r_feat, 3), "ratio_scoring": round(r_score, 3),
            "estimated_container_seconds": round(est), "estimated_container_hours": round(est / 3600, 2),
            "estimated_usd_score_shards": round(est / 3600 * L40S_HOUR, 1), "usd_per_container_hour": round(L40S_HOUR, 3)}
    report = {"pilot_gates_pass": ok, "gates": gates, "agreement_with_13d": agreement, "rows": part.height,
              "baseline_checkpoints": result.get("baseline_checkpoints"), "rank_and_score_summary": summary,
              "spearman_with_rank_completion": spearman,
              "pilot_seconds": {k: round(result[k], 1) for k in ["preprocessing_seconds", "candidate_feature_seconds", "scoring_seconds", "seconds"]},
              "pilot_13d_seconds": {k: round(old_pilot[k], 1) for k in ["preprocessing_seconds", "candidate_feature_seconds", "scoring_seconds", "seconds"]},
              "wall_seconds_including_startup": round(wall), "cost_estimate": cost}
    L._write_json(L.OUTPUT_ROOT / "pilot_check.json", report)
    print(json.dumps(report, indent=2), flush=True)
    all_identical = all(agreement[c]["identical"] == agreement[c]["rows"] for c in base) and agreement["video_id_identical"] and joined.height == part.height
    if not ok or not all_identical:
        raise AssertionError("Pilot check failed; see pilot_check.json")


def launch() -> None:
    """Start the full run on Modal after a passed pilot check."""
    check = L._read_json(L.OUTPUT_ROOT / "pilot_check.json")
    if not check["pilot_gates_pass"]:
        raise RuntimeError("Pilot check did not pass")
    print(json.dumps(L.launch_full_run(), indent=2), flush=True)


def status() -> None:
    """Print the run's status and the number of finished shards and their total seconds."""
    config = _config()
    remote = config["remote_output_root"]
    try:
        state = json.loads(b"".join(L.volume.read_file(f"{remote}/status.json")))
    except Exception as exc:  # noqa: BLE001
        state = {"status_read_error": repr(exc)}
    timing = {}
    try:
        entries = L.volume.listdir(f"{remote}/part_audits")
        done = len(entries)
        audits = [json.loads(b"".join(L.volume.read_file(e.path))) for e in entries]
        if audits:
            secs = [a["seconds"] for a in audits]
            rows = sum(a["rows"] for a in audits)
            total_rows = sum(s["expected_rows"] for s in config["shards"])
            timing = {"shards": len(audits), "sum_seconds": round(sum(secs)), "mean_seconds": round(sum(secs) / len(secs), 1),
                      "max_seconds": round(max(secs)), "rows_done": rows, "share_rows_done": round(rows / total_rows, 3),
                      "scoring_seconds": round(sum(a["scoring_seconds"] for a in audits)),
                      "feature_seconds": round(sum(a["candidate_feature_seconds"] for a in audits)),
                      "projected_total_container_seconds": round(sum(secs) * total_rows / rows),
                      "projected_usd_score_shards": round(sum(secs) * total_rows / rows / 3600 * L40S_HOUR, 1)}
    except Exception as exc:  # noqa: BLE001
        done = f"not listed: {exc!r}"[:200]
    print(json.dumps({"time": time.strftime("%H:%M:%S"), "status": state, "part_audits_on_volume": done, "timing": timing}, indent=2), flush=True)


def collect() -> None:
    """Print the run summary if finished; otherwise say the run is not finished."""
    try:
        print(json.dumps(L.collect_results(wait=False), indent=2), flush=True)
    except TimeoutError:
        print("run not finished yet", flush=True)


def _download(remote_path: str, target: Path) -> None:
    """Download one file from the Modal volume to `target` through a temporary file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".download")
    with temporary.open("wb") as stream:
        for block in L.volume.read_file(remote_path):
            stream.write(block)
    temporary.replace(target)


def collect_parts() -> None:
    """Download the 128 rank parts and part audits and merge them locally with the same checks as the launcher's summarize().
    Needed because summarize() fails: the worker's rank parts already carry a context_id column (= source_row_index), and
    summarize() then calls with_row_index("context_id"). The merged file keeps the worker's context_id; no Modal compute."""
    import numpy as np
    import polars as pl
    config = _config()
    remote, out, n = config["remote_output_root"], L.OUTPUT_ROOT, len(config["shards"])
    for i in range(n):
        _download(f"{remote}/rank_parts/part-{i:04d}.parquet", out / "rank_parts" / f"part-{i:04d}.parquet")
        _download(f"{remote}/part_audits/part-{i:04d}.json", out / "part_audits" / f"part-{i:04d}.json")
    for rel in ["experiment_contract.json", "pilot_audit.json", "status.json"]:
        _download(f"{remote}/{rel}", out / "remote" / rel)
    audits = [L._read_json(out / "part_audits" / f"part-{i:04d}.json") for i in range(n)]
    for i, (a, shard) in enumerate(zip(audits, config["shards"])):
        if a["status"] != "complete" or a["signature"]["shard_index"] != i or a["signature"]["pilot"] or a["rows"] != shard["expected_rows"]:
            raise AssertionError(f"shard {i} audit is not a complete full-run audit with the expected rows")
        if a["original_candidate_max_feature_difference"] > 2e-6:
            raise AssertionError(f"shard {i} logged-candidate reconstruction differs")
    paths = [out / "rank_parts" / f"part-{i:04d}.parquet" for i in range(n)]
    frame = pl.read_parquet(paths).sort(KEYS)
    rank_columns = [c for c in frame.columns if c.startswith("rank_")]
    if frame.height != config["expected_rows"]:
        raise AssertionError(f"Merged ranks contain {frame.height:,} rows; expected {config['expected_rows']:,}")
    if frame.select(pl.struct(KEYS).n_unique()).item() != frame.height:
        raise AssertionError("Rank shards duplicate exposure keys")
    if frame["user_id"].n_unique() != config["expected_users"]:
        raise AssertionError("Merged ranks have an unexpected number of users")
    if frame["source_file"].unique().to_list() != ["log_random_4_22_to_5_08_27k.csv"]:
        raise AssertionError("Evaluation rows must come exclusively from the random log")
    ranks = frame.select(rank_columns).to_numpy()
    if np.any((ranks < 1) | (ranks > config["total_candidates"])):
        raise AssertionError("Invalid logged-video ranks")
    if not (frame["context_id"] == frame["source_row_index"]).all():
        raise AssertionError("Worker context_id is expected to equal source_row_index")
    frame.write_parquet(out / "logged_video_ranks.parquet")
    secs = sum(a["seconds"] for a in audits)
    summary = {"status": "complete", "rows": frame.height, "users": frame["user_id"].n_unique(), "rank_columns": rank_columns,
               "total_candidates": config["total_candidates"], "eu_model_run": config["eu_model_run"], "eu_model_sha256": config["model_sha256"],
               "baseline_selection": config["baseline_selection"], "worker_container_seconds": round(secs),
               "worker_usd_estimate": round(secs / 3600 * L40S_HOUR, 2),
               "max_original_candidate_feature_difference": max(a["original_candidate_max_feature_difference"] for a in audits),
               "excluded_dynamic_rows": sum(a["excluded_dynamic_rows"] for a in audits),
               "merged": "locally by run_baselines_eval.collect_parts (remote summarize() failed: duplicate context_id column)"}
    L._write_json(out / "run_summary.json", summary)
    (out / "_SUCCESS").write_text("complete\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    {"stage": stage, "pilot": pilot, "launch": launch, "status": status, "collect": collect, "collect_parts": collect_parts}[sys.argv[1]]()
