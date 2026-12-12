#!/usr/bin/env python3
"""Write one machine-readable record of the environment that produced raw/.

The rows in raw/ are measurements, not provenance: they do not carry the Python or
package versions, the CPU, the kernel, or the git commit. This script writes the
missing half of the record so a later reader can tell whether two batches are
comparable, and so the thesis can state the environment once instead of guessing.

Usage: python scripts/record_env.py [--out raw/environment.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(cmd: list[str]) -> str | None:
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def mem_total_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 1024 / 1024, 2)
    except OSError:
        pass
    return None


def governor() -> str | None:
    path = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    try:
        return path.read_text().strip()
    except OSError:
        return None


def packages() -> dict[str, str]:
    versions: dict[str, str] = {}
    import importlib.metadata as md
    for name in ("numpy", "scipy", "rasterio", "spectral", "numba", "pydantic",
                 "pyproj", "pyresample", "matplotlib", "pytest", "massipipe"):
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def git(*args: str) -> str | None:
    return run(["git", "-C", str(ROOT), *args])


SKIP_DIRS = {"_stage_out", "processed", "logs", "_write", "__pycache__",
             "1a_radiance", "1b_radiance_gc", "2a_reflectance", "3a_reflectance_gc",
             "mosaics", "quicklook", "imudata", "geotransform"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree(path: str | None, hash_large: bool = False) -> dict | None:
    """Count, size and (optionally) content hashes of a data directory.

    Product directories are skipped: they are outputs of the run, not inputs, and
    hashing them would both cost minutes and change the manifest after every batch.
    """
    if not path:
        return None
    base = Path(path)
    if not base.exists():
        return {"path": path, "exists": False}
    files = []
    for root, dirs, names in os.walk(base):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for name in names:
            candidate = Path(root) / name
            if candidate.is_file():
                files.append(candidate)
    files.sort()

    record = {"path": path, "exists": True,
              "files": len(files), "bytes": sum(p.stat().st_size for p in files)}
    if hash_large:
        record["sha256"] = {str(p.relative_to(base)): sha256(p)
                            for p in files if p.stat().st_size >= 1_000_000}
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "raw" / "environment.json")
    parser.add_argument("--dataset", action="append", default=[])
    parser.add_argument("--data", action="append", default=[])
    parser.add_argument("--hash", action="store_true",
                        help="also record sha256 of input files of 1 MB or more")
    args = parser.parse_args()

    source = {}
    for pattern in ("*.py", "*.sh"):
        for path in sorted(ROOT.rglob(pattern)):
            if "__pycache__" in path.parts:
                continue
            source[str(path.relative_to(ROOT))] = sha256(path)

    record = {
        "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hostname": platform.node(),
        "kernel": platform.release(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "cpu_model": cpu_model(),
        "cpu_logical": os.cpu_count(),
        "memory_total_gb": mem_total_gb(),
        "governor": governor(),
        "swap": run(["sh", "-c", "free -b | awk '/^Swap:/ {print $2, $3}'"]),
        "packages": packages(),
        "git_commit": git("rev-parse", "HEAD"),
        "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_status_porcelain": git("status", "--porcelain"),
        "source_sha256": source,
        "cwd": os.getcwd(),
        "worktree": str(ROOT),
        "data_paths": {k: os.environ.get(k) for k in
                       ("HSI_DATA", "HSI_CUBE", "HSI_SKIP_PRODUCTS", "GDAL_CACHEMAX")},
        "disk_free_gb": round(shutil.disk_usage(ROOT).free / 1e9, 1),
        "seed": os.environ.get("HSI_SEED", "20260101"),
        "datasets": [tree(p, args.hash) for p in args.dataset],
        "cubes": [tree(p, args.hash) for p in args.data],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
