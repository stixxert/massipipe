"""How far the threaded NumPy converter can be squeezed, and where it stops.

`NumpyBlockwiseThreadedRadianceConverter` has exactly two knobs that matter:

* `workers` — the size of the thread pool (`os.cpu_count()` by default), and
* the block rule, `block = lines // (workers * blocks_per_worker)`, whose second
  factor is the module constant `NUMPY_BLOCKS_PER_WORKER` (4 as shipped).

Fewer, larger tasks mean less hand-off and a worse tail; more, smaller tasks mean a
better tail and more hand-off. This sweep measures that trade on one image and adds
the two numba kernels as reference points, so the remaining gap between "NumPy with
threads" and "a fused kernel" can be attributed rather than assumed.

Each cell runs in a fresh process, because a thread pool and an allocator state are
exactly the things that leak between cells. Cells are rotated across reps so no cell
sits first in every rep.

    python scripts/bench_numpy_pool.py run --dataset ~/hsibench-corpus \
        --reps 3 --output raw/numpy-pool.jsonl
"""

from __future__ import annotations

import argparse
import glob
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

import radiance_arms  # noqa: E402
# (workers, blocks per worker). 12 is the core count of the measurement machine, so
# the granularity series holds the pool at full width and the pool series holds the
# task list fine.
CELLS: list[tuple[str, int, int]] = [
    *(("numpy threaded", 12, bpw) for bpw in (1, 2, 4, 8, 16)),
    *(("numpy threaded", workers, 16) for workers in (1, 2, 4, 6)),
    ("numba", 1, 0),
    ("numba parallel", 0, 0),
]


def one_image(dataset: Path) -> tuple[Path, "np.ndarray", dict]:
    raws = sorted(glob.glob(str(dataset / "0_raw" / "*" / "*_Pika_L_1.bil")))
    if not raws:
        raise SystemExit(f"no raw images under {dataset}/0_raw")
    raw = Path(raws[0])
    import massipipe.utils as mpu
    image, _, metadata = mpu.read_envi(raw.with_suffix(".bil.hdr"))
    return raw, image, metadata


def cell(kind: str, workers: int, blocks_per_worker: int, dataset: Path) -> dict:
    import massipipe.radiance as mr

    raw, image, metadata = one_image(dataset)
    calibration = sorted((dataset / "calibration").glob("*.icp"))[0]

    if kind == "numpy threaded":
        # The block rule is read from the module at call time, so setting the
        # constant here changes the task list without touching shipped code.
        radiance_arms.NUMPY_BLOCKS_PER_WORKER = blocks_per_worker
        converter = radiance_arms.NumpyBlockwiseThreadedRadianceConverter(
            calibration, workers=workers)
    elif kind == "numba":
        converter = mr.NumbaOptimisedRadianceConverter(calibration)
    elif kind == "numba parallel":
        converter = mr.NumbaOptimisedParallelRadianceConverter(calibration)
    else:
        raise SystemExit(f"unknown kind {kind}")

    converter.prepare_calibration_data(metadata)
    # Warm-up: unzip state, JIT compilation, and the allocator's first contact with
    # a cube this size. Not measured; every implementation gets the same treatment.
    reference = mr.RadianceConverter(calibration)
    reference.prepare_calibration_data(metadata)
    expected = reference.convert_raw_image_to_radiance(image, metadata)
    converter.convert_raw_image_to_radiance(image, metadata)

    lines, samples, bands = image.shape
    block = max(1, lines // (workers * blocks_per_worker)) if blocks_per_worker else 0
    tasks = -(-lines // block) if block else 0

    started = time.perf_counter()
    out = converter.convert_raw_image_to_radiance(image, metadata)
    convert_s = time.perf_counter() - started
    same = bool((out == expected).all())

    return {
        "kind": kind,
        "workers": workers if kind == "numpy threaded" else (
            os.cpu_count() or 1 if kind == "numba parallel" else 1),
        "blocks_per_worker": blocks_per_worker,
        "block_lines": block,
        "tasks": tasks,
        "convert_s": round(convert_s, 4),
        "identical_to_reference": same,
        "image": raw.name,
        "shape": list(image.shape),
    }


def run_cell_in_subprocess(kind: str, workers: int, bpw: int, dataset: Path,
                           output: Path, rep: int) -> None:
    """One cell, one process: a pool and an allocator state must not be inherited."""
    finished = subprocess.run(
        [sys.executable, str(Path(__file__)), "run", "--dataset", str(dataset),
         "--output", str(output), "--cell", kind, str(workers), str(bpw)],
        capture_output=True, text=True)
    if finished.returncode != 0:
        raise SystemExit(f"cell {kind}/{workers}/{bpw} failed:\n"
                         f"{finished.stdout}\n{finished.stderr}")
    row = json.loads(finished.stdout.strip().splitlines()[-1])
    row["rep"] = rep
    with output.open("a") as handle:
        handle.write(json.dumps(row) + "\n")
        handle.flush()
    print(f"rep {rep} {kind} workers={workers} blocks/worker={bpw} "
          f"tasks={row['tasks']} convert={row['convert_s']:.3f}s "
          f"identical={row['identical_to_reference']}", flush=True)


def run(dataset: Path, reps: int, output: Path, only_rep: int | None = None) -> int:
    done: set[tuple] = set()
    if output.exists():
        for line in output.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row["kind"], row["workers"], row["blocks_per_worker"],
                          row["rep"]))
    order = list(CELLS)
    for rep in range(reps):
        if only_rep is not None and rep != only_rep:
            continue
        rotated = order[rep % len(order):] + order[:rep % len(order)]
        for kind, workers, bpw in rotated:
            if (kind, workers, bpw, rep) in done:
                continue
            run_cell_in_subprocess(kind, workers, bpw, dataset, output, rep)
    return 0


def report(output: Path) -> int:
    rows = [json.loads(line) for line in output.read_text().splitlines() if line.strip()]
    groups: dict[tuple, list[float]] = {}
    for row in rows:
        groups.setdefault((row["kind"], row["workers"], row["blocks_per_worker"]),
                          []).append(row["convert_s"])
    print(f"{'configuration':44s} {'convert':>10s} {'range':>18s} {'x numba':>8s}")
    base = statistics.median(groups[("numba", 1, 0)])
    parallel = statistics.median(groups[("numba parallel", os.cpu_count() or 1, 0)])
    for key in sorted(groups, key=lambda k: statistics.median(groups[k])):
        kind, workers, bpw = key
        values = groups[key]
        name = (f"{kind}, workers={workers}, blocks/worker={bpw}"
                if kind == "numpy threaded" else kind)
        print(f"{name:44s} {statistics.median(values):10.3f} "
              f"{min(values):8.3f}-{max(values):<9.3f} "
              f"{statistics.median(values) / base:8.2f}")
    print(f"\nnumba = {base:.3f} s, numba parallel = {parallel:.3f} s")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "report"))
    parser.add_argument("--dataset", default=os.environ.get(
        "HSI_DATASET", os.path.expanduser("~/hsibench-corpus")))
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--output", default="raw/numpy-pool.jsonl")
    parser.add_argument("--cell", nargs=3, metavar=("KIND", "WORKERS", "BPW"))
    parser.add_argument("--only-rep", type=int, default=None,
                        help="run a single rep, so one long sweep can be split "
                             "across calls")
    args = parser.parse_args()
    output = Path(args.output)

    if args.command == "report":
        return report(output)
    if args.cell:
        # internal: one cell, one process
        kind, workers, bpw = args.cell
        row = cell(kind, int(workers), int(bpw), Path(args.dataset))
        print(json.dumps(row))
        return 0
    return run(Path(args.dataset), args.reps, output, args.only_rep)


if __name__ == "__main__":
    raise SystemExit(main())
