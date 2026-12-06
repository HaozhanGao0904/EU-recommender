"""Copy the larger processed-data folders listed in DATA_MANIFEST.md from the original project folder into this repo, largest
last, so they can be uploaded (Git LFS or another host). Nothing is deleted or overwritten; existing paths are skipped.

Usage: python scripts/export_processed_data.py --source <original project root> [--max-gb 20] [--dry-run]
The source must contain processed_data_KuaiRand/ (and overnight_expanded_v1/root/processed_data_KuaiRand/ for the expanded sample).
Expanded-sample folders are copied to overnight_runner/root/processed_data_KuaiRand/, which .gitignore excludes (it is the
runner's working folder); add them to git with `git add -f` if they should be uploaded."""
import argparse, json, shutil
from pathlib import Path


def folder_size(path: Path) -> int:
    """Total size in bytes of a file or folder."""
    return path.stat().st_size if path.is_file() else sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main() -> None:
    """Copy the listed folders, smallest first, until the size budget or free-disk margin (20 GB) is reached;
    with --dry-run, only print what would be copied.
    """
    ap = argparse.ArgumentParser(); ap.add_argument("--source", required=True); ap.add_argument("--max-gb", type=float, default=20.0); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(); repo = Path(__file__).resolve().parents[1]; src = Path(a.source)
    paths = json.loads((repo / "scripts/processed_data_paths.json").read_text())
    budget = a.max_gb * 1e9; used = 0.0
    for rel in sorted(paths, key=lambda r: folder_size(src / r) if (src / r).exists() else 0):
        s = src / rel; d = repo / rel.replace("overnight_expanded_v1/root/", "overnight_runner/root/")
        if not s.exists() or d.exists():
            continue
        size = folder_size(s)
        if used + size > budget:
            print(f"budget reached; stopping before {rel} ({size/1e9:.2f} GB)"); break
        free = shutil.disk_usage(repo).free
        if size > free - 20e9:
            print(f"not enough free disk for {rel}; stopping"); break
        print(f"{'would copy' if a.dry_run else 'copying'} {rel} ({size/1e9:.2f} GB)")
        if not a.dry_run:
            d.parent.mkdir(parents=True, exist_ok=True)
            (shutil.copytree if s.is_dir() else shutil.copy2)(s, d)
        used += size


if __name__ == "__main__":
    main()
