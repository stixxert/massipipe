"""The machine's streaming memory bandwidth, to say whether a pass is at the wall.

`probe_numpy_passes.py` shows the threaded NumPy path moving 21.6 GB to convert a 4.3 GB
cube, and gaining only 1.19x from 12 threads. Two explanations fit that: the passes are at
the machine's bandwidth wall, or something else serialises them. This measures the wall
directly - a plain copy, a read-only reduction and a write-only fill, single-threaded and
threaded, on arrays the size of a block.

    python probe_bw.py [--gb 2.0] [--reps 3] [--json raw/bandwidth.json]
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def best(fn, reps: int) -> float:
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gb", type=float, default=2.0)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    n = int(args.gb * 1e9 / 4)
    src = np.ones(n, dtype=np.float32)
    dst = np.empty(n, dtype=np.float32)
    chunk = n // args.threads

    def threaded(fn) -> None:
        with ThreadPoolExecutor(args.threads) as pool:
            list(pool.map(fn, range(args.threads)))

    def copy_all(_: int = 0) -> None:
        np.copyto(dst, src)

    def copy_part(i: int) -> None:
        lo, hi = i * chunk, (i + 1) * chunk
        np.copyto(dst[lo:hi], src[lo:hi])

    def read_all(_: int = 0) -> float:
        return float(src.sum())

    def read_part(i: int) -> float:
        return float(src[i * chunk:(i + 1) * chunk].sum())

    def write_all(_: int = 0) -> None:
        dst.fill(1.0)

    def write_part(i: int) -> None:
        dst[i * chunk:(i + 1) * chunk].fill(1.0)

    cases = {
        "copy 1 thread": (lambda: copy_all(), 8 * n / 1e9),
        "copy %d threads" % args.threads: (lambda: threaded(copy_part), 8 * n / 1e9),
        "read 1 thread": (lambda: read_all(), 4 * n / 1e9),
        "read %d threads" % args.threads: (lambda: threaded(read_part), 4 * n / 1e9),
        "write 1 thread": (lambda: write_all(), 4 * n / 1e9),
        "write %d threads" % args.threads: (lambda: threaded(write_part), 4 * n / 1e9),
    }
    out = {}
    print(f"{args.gb:.1f} GB arrays, {args.threads} threads, median-best of {args.reps}\n")
    print(f"{'case':22s} {'seconds':>8s} {'GB moved':>9s} {'GB/s':>8s}")
    for name, (fn, gb) in cases.items():
        seconds = best(fn, args.reps)
        out[name] = {"seconds": seconds, "gb": gb, "gb_per_s": gb / seconds}
        print(f"{name:22s} {seconds:8.3f} {gb:9.2f} {gb / seconds:8.1f}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"threads": args.threads, "gb": args.gb,
                                        "cases": out}, indent=1) + "\n")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
