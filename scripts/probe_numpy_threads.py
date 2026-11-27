"""What the threaded NumPy converter's thread pool actually does.

`NumpyBlockwiseThreadedRadianceConverter` hands the block loop to a
`ThreadPoolExecutor`. Two questions follow and neither is answered by looking at the
code: how the work is distributed over the workers, and whether a thread pool can buy
anything at all on top of NumPy, whose loops already release the GIL but are themselves
bound by memory bandwidth.

The measurement is a spy around `massipipe.radiance._np_common`, which the worker
function calls once per block. The spy records the thread that ran the block and when,
so the report can give blocks per thread, busy time per thread, and the concurrency the
pool actually reached (sum of busy time divided by the wall time of the conversion).

    python scripts/probe_numpy_threads.py --dataset ~/hsibench-corpus --reps 3 \
        --json raw/numpy-threads.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np                                          # noqa: E402

import massipipe.utils as mpu                               # noqa: E402
import radiance_arms  # noqa: E402
from radiance_arms import (  # noqa: E402
    NUMPY_BLOCKS_PER_WORKER,
    NumpyBlockwiseThreadedRadianceConverter,
)


def one_image(dataset: Path) -> tuple[Path, "np.ndarray", dict]:
    raws = sorted(glob.glob(str(dataset / "0_raw" / "*" / "*_Pika_L_1.bil")))
    if not raws:
        raise SystemExit(f"no raw images under {dataset}/0_raw")
    raw = Path(raws[0])
    image, _, metadata = mpu.read_envi(raw.with_suffix(".bil.hdr"))
    return raw, image, metadata


def calibration_file(dataset: Path) -> Path:
    found = sorted((dataset / "calibration").glob("*.icp"))
    if not found:
        raise SystemExit(f"no .icp under {dataset}/calibration")
    return found[0]


def probe(dataset: Path, reps: int) -> dict:
    raw, image, metadata = one_image(dataset)
    converter = NumpyBlockwiseThreadedRadianceConverter(
        calibration_file(dataset))
    # Unpack the calibration pack once, outside the timed region: it is a one-off
    # cost of the dataset, not a property of the converter.
    converter.prepare_calibration_data(metadata)

    log: list[tuple[str, float, float]] = []
    real = radiance_arms._np_common

    def spy(*args, **kwargs):
        started = time.perf_counter()
        out = real(*args, **kwargs)
        log.append((threading.current_thread().name, started,
                    time.perf_counter()))
        return out

    radiance_arms._np_common = spy
    try:
        measured = []
        for rep in range(reps):
            log.clear()
            started = time.perf_counter()
            converter.convert_raw_image_to_radiance(image, metadata)
            wall = time.perf_counter() - started
            measured.append((wall, list(log)))
    finally:
        radiance_arms._np_common = real

    per_thread: dict[str, dict] = {}
    for name, began, ended in measured[-1][1]:
        entry = per_thread.setdefault(
            name, {"blocks": 0, "busy_s": 0.0, "first_s": began, "last_s": ended})
        entry["blocks"] += 1
        entry["busy_s"] += ended - began
        entry["first_s"] = min(entry["first_s"], began)
        entry["last_s"] = max(entry["last_s"], ended)
    origin = min(entry["first_s"] for entry in per_thread.values())
    threads = []
    for name, entry in sorted(per_thread.items(),
                              key=lambda item: -item[1]["busy_s"]):
        span = entry["last_s"] - entry["first_s"]
        threads.append({
            "thread": re.sub(r"ThreadPoolExecutor-\d+_", "worker ", name),
            "blocks": entry["blocks"],
            "busy_s": round(entry["busy_s"], 3),
            "span_s": round(span, 3),
            "busy_share_of_span": round(entry["busy_s"] / span, 3) if span else None,
            "start_s": round(entry["first_s"] - origin, 3),
            "end_s": round(entry["last_s"] - origin, 3),
        })

    walls = [wall for wall, _ in measured]
    blocks = [thread["blocks"] for thread in threads]
    busy = [thread["busy_s"] for thread in threads]
    busy_sum = sum(busy)
    return {
        "image": raw.name,
        "shape": list(image.shape),
        "dtype": str(image.dtype),
        "workers": converter.workers,
        "blocks_per_conversion": len(measured[-1][1]),
        # the code's own rule, reported rather than inferred from the block count:
        # block = max(1, lines // (workers * blocks_per_worker))
        "block_lines": max(1, image.shape[0] // (
            converter.workers * NUMPY_BLOCKS_PER_WORKER)),
        "blocks_per_worker": NUMPY_BLOCKS_PER_WORKER,
        "reps": reps,
        "wall_s": [round(wall, 3) for wall in walls],
        "wall_median_s": round(statistics.median(walls), 3),
        "threads_used": len(threads),
        "blocks_per_thread": {"min": min(blocks), "max": max(blocks),
                              "median": statistics.median(blocks)},
        "busy_per_thread_s": {"min": round(min(busy), 3),
                              "max": round(max(busy), 3),
                              "median": round(statistics.median(busy), 3),
                              "sum": round(busy_sum, 3)},
        # how many threads were on a block at the same time, on average
        "concurrency": round(busy_sum / statistics.median(walls), 2),
        "concurrency_of_workers": round(
            busy_sum / (statistics.median(walls) * converter.workers), 3),
        "threads": threads,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=os.environ.get(
        "HSI_DATASET", os.path.expanduser("~/hsibench-corpus")))
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    report = probe(Path(args.dataset), args.reps)
    text = json.dumps(report, indent=1)
    if args.json:
        Path(args.json).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
