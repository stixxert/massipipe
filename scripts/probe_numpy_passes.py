"""Why `numpy threaded` is slower than `numba`: pass by pass, on the real cube.

The shipped threaded NumPy path is not allocating temporaries — it already writes through
`out=` into one recycled per-thread slab. So its cost must be somewhere else, and this script
prices the candidates instead of arguing about them:

  1. the strided read of the `.bil` array (`read_envi` returns (lines, samples, bands) whose
     last axis has stride samples*2 bytes, so a band walk touches a new cache line each step),
  2. the saturation test, which NumPy does as a whole extra pass (`raw >= sat` builds a bool
     block, `np.any(..., axis=2)` reduces along the strided axis, then a fancy-masked write),
  3. and the fused kernels that do all of it in one loop per line.

The variants below differ by exactly one of those at a time, so each number is attributable:
  shipped      the code as it runs today
  no sat       same, saturation disabled           -> prices (2)
  contiguous   same, on a C-contiguous copy of the input -> prices (1)
  numba        one fused loop per line, single thread
  numba par     the same loop over 12 cores
All variants are checked element-identical before any number is quoted.

    python probe_numpy_passes.py [--reps 3] [--json raw/numpy-passes.json]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import massipipe.utils as mpu
from massipipe import radiance as radiance_module

DATASET = Path(os.environ.get("HSI_DATA", os.path.expanduser("~/hsibench-corpus")))
BLOCK_LINES = 64
WORKERS = 12
SAT_ZERO, SAT_VALUE = True, 2**12 - 1


def status_mb(field: str) -> float:
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith(field + ":"):
                return int(line.split()[1]) / 1024.0
    raise RuntimeError(field)


def best(fn, reps: int) -> float:
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


def blocks_of(lines: int, step: int) -> list[tuple[int, int]]:
    return [(lo, min(lines, lo + step)) for lo in range(0, lines, step)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    raw_path = sorted(DATASET.glob("0_raw/*/*.bil"))[0]
    cal = sorted(DATASET.glob("calibration/*.icp"))[0]
    baseline_mb = status_mb("VmRSS")
    t0 = time.perf_counter()
    image, _, metadata = mpu.read_envi(raw_path.with_suffix(raw_path.suffix + ".hdr"))
    load_s = time.perf_counter() - t0
    converter = radiance_module.RadianceConverter(cal, set_saturated_pixels_to_zero=SAT_ZERO)
    dark, frame = converter.prepare_calibration_data(metadata)

    contiguous = np.ascontiguousarray(image)
    lines, samples, bands = image.shape
    print(f"input {image.shape} {image.dtype}  contiguous={image.flags['C_CONTIGUOUS']}  "
          f"strides={image.strides}  read_envi {load_s:.2f} s  "
          f"RSS {baseline_mb:.0f} MB")

    def shipped(source: np.ndarray, threads: int, sat: bool = True) -> np.ndarray:
        """Exactly bench_radiance.numpy_threaded: out= into one recycled slab per thread."""
        out = np.empty(source.shape, dtype=np.uint16)
        step = max(1, source.shape[0] // (threads * 4))
        todo = blocks_of(source.shape[0], step)
        import threading
        slabs = threading.local()

        def work(block: tuple[int, int]) -> None:
            lo, hi = block
            rows = hi - lo
            slab = getattr(slabs, "value", None)
            if slab is None or slab.shape[0] < rows:
                slab = slabs.value = np.empty((rows,) + source.shape[1:], dtype=np.float32)
            target = slab[:rows]
            np.subtract(source[lo:hi], dark, out=target)
            np.multiply(target, frame, out=target)
            np.maximum(target, 0, out=target)
            if sat:
                target[np.any(source[lo:hi] >= SAT_VALUE, axis=2)] = 0
            out[lo:hi] = target.astype(np.uint16)

        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(work, todo))
        return out

    def per_pass(source: np.ndarray) -> dict[str, float]:
        """Serial, one pass at a time, so each pass's share is attributable."""
        totals = {k: 0.0 for k in ("sub", "mul", "max", "sat_any", "sat_write", "cast")}
        out = np.empty(source.shape, dtype=np.uint16)
        head = max(1, source.shape[0] // (WORKERS * 4))
        target = np.empty((head,) + source.shape[1:], dtype=np.float32)
        for lo, hi in blocks_of(source.shape[0], head):
            rows = hi - lo
            slab = target[:rows]
            t0 = time.perf_counter()
            np.subtract(source[lo:hi], dark, out=slab)
            totals["sub"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            np.multiply(slab, frame, out=slab)
            totals["mul"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            np.maximum(slab, 0, out=slab)
            totals["max"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            mask = np.any(source[lo:hi] >= SAT_VALUE, axis=2)
            totals["sat_any"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            slab[mask] = 0
            totals["sat_write"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            out[lo:hi] = slab.astype(np.uint16)
            totals["cast"] += time.perf_counter() - t0
        return totals

    kernel = radiance_module._njit_noparallel
    parallel = radiance_module._njit_parallel
    args5 = (dark, frame, SAT_ZERO, SAT_VALUE)
    kernel(image, *args5)      # warm the JIT before any clock starts
    parallel(image, *args5)

    variants = {
        "shipped, 1 thread": lambda: shipped(image, 1),
        "shipped, 12 threads": lambda: shipped(image, WORKERS),
        "no sat, 12 threads": lambda: shipped(image, WORKERS, sat=False),
        "contiguous in, 12 threads": lambda: shipped(contiguous, WORKERS),
        "numba, 1 thread": lambda: kernel(image, *args5),
        "numba parallel, 12 threads": lambda: parallel(image, *args5),
    }

    reference = shipped(image, 1)
    for name, fn in variants.items():
        same = np.array_equal(np.asarray(fn()), reference)
        if not same and "no sat" not in name:
            raise SystemExit(f"{name} is not element-identical to the reference — stop")

    passes = per_pass(image)
    total = sum(passes.values())
    seconds = {name: best(fn, args.reps) for name, fn in variants.items()}

    moved_mb = {
        "sub": 2 * lines * samples * bands * 4 / 1e6,
        "mul": 2 * lines * samples * bands * 4 / 1e6,
        "max": 2 * lines * samples * bands * 4 / 1e6,
        "sat_any": (lines * samples * bands * (4 + 1 + 1)) / 1e6,
        "sat_write": (lines * samples * bands * 4) / 1e6,
        "cast": (lines * samples * bands * (4 + 2)) / 1e6,
    }
    print(f"\n{'pass (serial, out= into one slab)':34s} {'s':>7s} {'share':>7s} "
          f"{'MB touched':>11s} {'GB/s':>7s}")
    for name, value in passes.items():
        print(f"{name:34s} {value:7.3f} {100 * value / total:6.1f}% "
              f"{moved_mb[name]:11.0f} {moved_mb[name] / 1e3 / value:7.1f}")
    print(f"{'sum of passes':34s} {total:7.3f} {100:6.1f}% "
          f"{sum(moved_mb.values()):11.0f} {sum(moved_mb.values()) / 1e3 / total:7.1f}")

    base = seconds["shipped, 12 threads"]
    print(f"\n{'variant':30s} {'convert s':>9s} {'vs shipped 12t':>15s} {'vs 1 thread':>12s}")
    for name, value in seconds.items():
        print(f"{name:30s} {value:9.3f} {base / value:14.2f}x "
              f"{seconds['shipped, 1 thread'] / value:11.2f}x")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({
            "cube": str(raw_path), "shape": list(image.shape),
            "contiguous_input": bool(image.flags["C_CONTIGUOUS"]),
            "strides": list(image.strides), "block_lines": BLOCK_LINES,
            "workers": WORKERS, "reps": args.reps, "load_s": load_s,
            "passes": passes, "passes_total_s": total,
            "moved_mb": moved_mb, "variants": seconds,
        }, indent=1) + "\n")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
