"""Run one overnight job described by jobs/<name>.json (launched from VS Code, one click per job).

kinds:
  setup     : build the shadow project root (fresh processed dir + symlinks to frozen inputs)
  notebook  : execute selected code cells of a notebook with exact-once string patches, inside the shadow root
  script    : run a python script with arguments (cwd given)
Writes logs/<name>.status.json with ok/failed, seconds, error.
"""
import json, os, sys, time, traceback, runpy
from pathlib import Path

REAL = Path(__import__("os").environ.get("CFP_ROOT", str(Path(__file__).resolve().parents[1])))
HERE = REAL / "overnight_runner"
SHADOW = HERE / "root"
REGENERATED = {
    "kuairand_pretraining_static_features_eligible_users.parquet", "kuairand_post_random_static_features.parquet",
    "kuairand_eligible_pretraining_users.parquet", "kuairand_static_preprocessing_eligible_train.pkl",
    "kuairand_static_preprocessing_eligible_train_summary.json", "kuairand_static_feature_schema_filtered.json",
    "kuairand_static_feature_run_summary.json", "kuairand_pretraining_history_features_v2",
    "kuairand_pretraining_context_features_v1", "kuairand_pretraining_mlp_dataset_v1",
    "kuairand_pretraining_mlp_session_partition_v2", "kuairand_category_beliefs_apr08_21_lastk_v2",
    "kuairand_structural_eu_apr08_21_v2", "kuairand_structural_eu_estimation_v1",
    "kuairand_structural_eu_estimation_canonical_v2", "kuairand_pretraining_static_features.parquet",
}


def setup():
    """Create the shadow project root (overnight_runner/root): links to the code and raw data, and a
    processed_data_KuaiRand folder of links to every processed input except the folders the jobs regenerate.
    """
    proc = SHADOW / "processed_data_KuaiRand"
    proc.mkdir(parents=True, exist_ok=True)
    for name in ["python_code_KuaiRand_full", "KuaiRand-27K"]:
        link = SHADOW / name
        if not link.exists():
            link.symlink_to(REAL / name)
    made = 0
    for item in (REAL / "processed_data_KuaiRand").iterdir():
        if item.name in REGENERATED or item.name.startswith("."):
            continue
        link = proc / item.name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(item)
            made += 1
    print(f"shadow root ready at {SHADOW}; {made} new symlinks", flush=True)


def run_notebook(job):
    """Run the selected code cells of a notebook as scripts inside the shadow root, after applying the job's string
    patches (each must match exactly once); every cell's run time is logged.
    """
    nb = json.loads(Path(job["notebook"]).read_text())
    codes = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    cells = range(len(codes)) if job.get("cells", "all") == "all" else job["cells"]
    source = {i: codes[i] for i in cells}
    for p in job.get("patches", []):
        cell, old, new = p["cell"], p["old"], p["new"]
        n = source[cell].count(old)
        if n != 1:
            raise AssertionError(f"patch target found {n} times in cell {cell}: {old[:80]!r}")
        source[cell] = source[cell].replace(old, new)
    os.environ.update({k: str(v) for k, v in job.get("env", {}).items()})
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.chdir(job.get("cwd", str(SHADOW)))
    sys.path.insert(0, str(REAL / "python_code_KuaiRand_full"))
    try:
        from IPython.display import display
    except Exception:
        display = print
    ns = {"__name__": "__main__", "display": display}
    for i in cells:
        t = time.time()
        print(f"\n===== cell {i} start {time.strftime('%H:%M:%S')}", flush=True)
        src_dir = HERE / "compiled_cells"
        src_dir.mkdir(exist_ok=True)
        src_file = src_dir / f"{Path(job['notebook']).stem}_cell{i:02d}.py"
        src_file.write_text(source[i])  # a real file lets numba cache compiled functions
        exec(compile(source[i], str(src_file), "exec"), ns)
        print(f"===== cell {i} done in {time.time() - t:.1f}s", flush=True)


def main():
    """Run the job named on the command line and record its state, time and any error in logs/<name>.status.json."""
    name = sys.argv[1]
    job = json.loads((HERE / "jobs" / f"{name}.json").read_text().replace("${ROOT}", str(REAL)))  # job specs store paths relative to the repo root
    status = HERE / "logs" / f"{name}.status.json"
    t0 = time.time()
    status.write_text(json.dumps({"state": "running", "pid": os.getpid(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}))
    try:
        if job["kind"] == "setup":
            setup()
        elif job["kind"] == "notebook":
            run_notebook(job)
        elif job["kind"] == "script":
            os.chdir(job.get("cwd", str(REAL)))
            sys.argv = [job["script"], *job.get("args", [])]
            os.environ.update({k: str(v) for k, v in job.get("env", {}).items()})
            sys.path.insert(0, str(Path(job["script"]).parent))
            runpy.run_path(job["script"], run_name="__main__")
        state, err = "ok", None
    except BaseException as exc:  # noqa: BLE001
        traceback.print_exc()
        state, err = "failed", repr(exc)[:2000]
    status.write_text(json.dumps({"state": state, "error": err, "seconds": time.time() - t0,
                                  "finished": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    print(f"JOB {name} {state} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
