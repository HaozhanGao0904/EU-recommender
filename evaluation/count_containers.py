"""List running Modal containers with their GPU types (used to estimate Modal cost while a job runs). Needs the modal CLI on PATH."""
import subprocess, json, os, re
env = {**os.environ, "NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "400"}
r = subprocess.run([__import__("shutil").which("modal") or "modal", "container", "list", "--json"], capture_output=True, text=True, timeout=60, env=env)
txt = re.sub(r"\x1b\[[0-9;]*m", "", r.stdout)
items = json.loads(txt)
apps = {}
for it in items:
    apps[it.get("App Name")] = apps.get(it.get("App Name"), 0) + 1
print("containers by app:", apps)
