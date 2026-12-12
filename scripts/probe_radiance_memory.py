#!/usr/bin/env python3
"""Where a radiance stage's memory goes: the read, then the conversion on top of it.

`VmHWM` is a high-water mark and never comes back down, so one number for a whole stage
cannot say which of its two phases set it — which is why experiment B's stage peaks all
report the same figure. This probe reports the peak twice inside one process instead:

* **the peak after the read** — unchanged `massipipe.utils.read_envi`, the reader the
  pipeline ships, giving the array and the copy that the rest of the stage inherits;
* **the peak of the conversion alone** — isolated by writing `5` to
  `/proc/self/clear_refs` at the boundary, which resets `VmHWM` to the RSS of that
  moment, so the second mark counts only what the conversion allocates above the image
  it was handed.

The difference between the two is the number a converter can be held to: how much it
needs *on top of* the data, and that is the only memory question an implementation can
answer differently from another. The absolute peak is not, because the reader sets it.

One process per cell, because the mark cannot be un-set. No warm-up call is made before
the boundary: a discarded warm-up output would raise the inherited figure, so instead
this probe reports memory only and no conversion time (a first `numba` call would carry
its JIT).

    python scripts/probe_radiance_memory.py run --dataset ~/hsibench/corpus \
        --reps 3 --output raw/radiance-memory.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from radiance_arms import NumpyOptimisedThreadedRadianceConverter  # noqa: E402

IMPLS = ["reference", "numpy-opt", "numpy-threaded", "numba", "numba-parallel"]

# The classes the probe drives, by the names experiment B uses for them.
CLASSES = {
    "reference": "RadianceConverter",
    "numpy-opt": "NumpyOptimisedRadianceConverter",
    "numpy-threaded": "NumpyOptimisedThreadedRadianceConverter",
    "numba": "NumbaOptimisedRadianceConverter",
    "numba-parallel": "NumbaOptimisedParallelRadianceConverter",
}


# ------------------------------------------------------------------ process facts
# /proc reports kB, which is KiB, so every figure here is MiB and needs the
# MiB-to-decimal-GB factor rather than a division by 1000.
MIB_TO_GB = 1.048576 / 1000.0


def status() -> dict[str, float]:
    """VmRSS / VmHWM / RssAnon / RssFile from /proc/self/status, in MiB."""
    keys = {"VmRSS": "rss_mb", "VmHWM": "hwm_mb", "RssAnon": "anon_mb",
            "RssFile": "file_mb"}
    out: dict[str, float] = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        name = line.split(":", 1)[0]
        if name in keys:
            out[keys[name]] = int(line.split()[1]) / 1024.0
    return out


def reset_hwm() -> bool:
    """Reset VmHWM to the present RSS. Linux only; False where the file is absent."""
    try:
        Path("/proc/self/clear_refs").write_text("5")
        return True
    except OSError:
        return False


def host_state() -> dict[str, float]:
    """Enough about the machine to know whether the numbers are comparable."""
    load = os.getloadavg()[0]
    available = 0.0
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            available = int(line.split()[1]) / 1024.0
            break
    return {"load1": round(load, 2), "mem_available_mb": round(available)}


# ------------------------------------------------------------------------- the cell
def cell(impl: str, dataset: Path, raw_index: int = 0) -> dict:
    import numpy as np

    import massipipe.radiance as mr
    import massipipe.utils as mpu
    from bench_radiance import raw_paths

    raw = raw_paths(dataset)[raw_index]
    raw_header = raw.with_suffix(raw.suffix + ".hdr")
    calibration = sorted((dataset / "calibration").glob("*.icp"))[0]

    host = host_state()
    baseline_mb = status()["rss_mb"]

    started = time.perf_counter()
    image, _, metadata = mpu.read_envi(raw_header)          # the shipped reader
    load_s = time.perf_counter() - started

    load = status()
    peak_load_mb = load["hwm_mb"] - baseline_mb

    if impl == "numpy-threaded":
        converter_class = NumpyOptimisedThreadedRadianceConverter
    else:
        converter_class = getattr(mr, CLASSES[impl])
    converter = converter_class(calibration)
    # calibration frames are read before the boundary so that the measured addition is
    # the conversion's arithmetic and not the calibration's two small frames
    converter.prepare_calibration_data(metadata)

    held = status()
    reset_ok = reset_hwm()
    after_reset = status()

    radiance = converter.convert_raw_image_to_radiance(image, metadata)

    peak = status()
    lines, samples, bands = image.shape
    row = {
        "impl": impl,
        "image": raw.name,
        "shape": [lines, samples, bands],
        "dtype": str(image.dtype),
        # MiB, like every other figure this probe records: the stage benchmark's file_mb is
        # decimal MB, so the two are not interchangeable
        "file_mb": round(raw.stat().st_size / 2 ** 20, 1),
        "load_s": round(load_s, 3),
        "peak_load_mb": round(peak_load_mb, 1),
        "held_mb": round(held["rss_mb"], 1),             # RSS when the conversion starts
        "held_anon_mb": round(held["anon_mb"], 1),
        "held_file_mb": round(held["file_mb"], 1),
        "after_reset_mb": round(after_reset["hwm_mb"], 1),
        "reset_ok": bool(reset_ok),
        "peak_convert_mb": round(peak["hwm_mb"], 1),     # peak since the reset
        "added_mb": round(peak["hwm_mb"] - held["rss_mb"], 1),
        "rss_end_mb": round(peak["rss_mb"], 1),
        "output_mb": round(lines * samples * bands * 2 / 2 ** 20, 1),
        "keep": float(np.float64(radiance[0, 0, 0]) + np.float64(radiance[-1, -1, -1])),
        "output_dtype": str(radiance.dtype),
        "host": host,
    }
    del radiance
    return row


# ------------------------------------------------------------------------- the driver
def cell_in_subprocess(impl: str, dataset: Path, output: Path, rep: int) -> None:
    finished = subprocess.run(
        [sys.executable, str(Path(__file__)), "run", "--dataset", str(dataset),
         "--output", str(output), "--cell", impl],
        capture_output=True, text=True)
    if finished.returncode != 0:
        raise SystemExit(f"cell {impl} failed:\n{finished.stdout}\n{finished.stderr}")
    row = json.loads(finished.stdout.strip().splitlines()[-1])
    row["rep"] = rep
    with output.open("a") as handle:
        handle.write(json.dumps(row) + "\n")
        handle.flush()
    print(f"rep {rep} {impl:16s} held={row['held_mb'] * MIB_TO_GB:5.2f} GB "
          f"added={row['added_mb'] * MIB_TO_GB:5.2f} GB "
          f"reset_ok={row['reset_ok']}", flush=True)


def run(dataset: Path, reps: int, output: Path, only_rep: int | None = None) -> int:
    done: set[tuple[str, int]] = set()
    if output.exists():
        for line in output.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row["impl"], row["rep"]))
    for rep in range(reps):
        if only_rep is not None and rep != only_rep:
            continue
        rotated = IMPLS[rep % len(IMPLS):] + IMPLS[:rep % len(IMPLS)]
        for impl in rotated:
            if (impl, rep) in done:
                continue
            cell_in_subprocess(impl, dataset, output, rep)
    return 0


def report(output: Path) -> int:
    rows = [json.loads(line) for line in output.read_text().splitlines() if line.strip()]
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["impl"], []).append(row)
    keeps = {row["keep"] for row in rows}
    print(f"{'implementation':18s} {'held':>8s} {'added':>8s} {'peak':>8s} "
          f"{'reset':>6s}")
    for impl in IMPLS:
        values = groups.get(impl, [])
        if not values:
            continue
        med = lambda key: statistics.median(item[key] for item in values) * MIB_TO_GB  # noqa: E731
        print(f"{impl:18s} {med('held_mb'):8.2f} {med('added_mb'):8.2f} "
              f"{med('peak_convert_mb'):8.2f} "
              f"{all(item['reset_ok'] for item in values)!s:>6s}")
    print(f"\nrows {len(rows)}, distinct value fingerprints {len(keeps)} "
          f"({'all implementations agree' if len(keeps) == 1 else 'MISMATCH'})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "report", "verify"))
    parser.add_argument("--dataset", default=os.environ.get(
        "HSI_DATASET", os.path.expanduser("~/hsibench/corpus")))
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--output", default="raw/radiance-memory.jsonl")
    parser.add_argument("--cell", metavar="IMPL")
    parser.add_argument("--only-rep", type=int, default=None)
    args = parser.parse_args()
    output = Path(args.output)

    if args.command == "report":
        return report(output)
    if args.cell:
        print(json.dumps(cell(args.cell, Path(args.dataset))))
        return 0
    if args.command == "verify":
        # one image, every implementation: the conversion must produce the same numbers
        dataset = Path(args.dataset)
        rows = [cell(impl, dataset) for impl in IMPLS]
        keeps = {row["keep"] for row in rows}
        for row in rows:
            print(f"{row['impl']:18s} keep={row['keep']:.6f} "
                  f"{row['output_dtype']} {row['shape']}")
        print(f"\n{'identical to reference: True' if len(keeps) == 1 else 'MISMATCH'}")
        return 0 if len(keeps) == 1 else 1
    return run(Path(args.dataset), args.reps, output, args.only_rep)


if __name__ == "__main__":
    raise SystemExit(main())
