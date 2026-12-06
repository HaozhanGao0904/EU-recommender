"""Print the recent logs of one Modal app: python applogs.py <app name>. Needs the modal CLI on PATH."""
import subprocess, sys
app = sys.argv[1]
try:
    r = subprocess.run([__import__("shutil").which("modal") or "modal", "app", "logs", app], capture_output=True, text=True, timeout=25)
    out = r.stdout + r.stderr
except subprocess.TimeoutExpired as e:
    out = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
print(out[-6000:])
