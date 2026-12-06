"""Run several jobs one after another; stop at the first failure."""
import json, subprocess, sys
from pathlib import Path
HERE = Path(__import__("os").environ.get("CFP_ROOT", str(Path(__file__).resolve().parents[1])) + "/overnight_runner")
for name in sys.argv[1:]:
    with open(HERE / "logs" / f"{name}.log", "a") as log:
        rc = subprocess.call([sys.executable, "-u", str(HERE / "run_job.py"), name], stdout=log, stderr=subprocess.STDOUT, cwd=str(HERE))
    state = json.loads((HERE / "logs" / f"{name}.status.json").read_text()).get("state") if (HERE / "logs" / f"{name}.status.json").exists() else None
    with open(HERE / "logs" / "chain.log", "a") as c:
        c.write(f"{name}: rc={rc} state={state}\n")
    if rc != 0 or state != "ok":
        break
