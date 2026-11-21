"""Report the numbers a results table needs: median, and the range it came from.

    python scripts/analyse_matrix.py radiance-matrix.jsonl --metric stage_s
    python scripts/analyse_matrix.py radiance-matrix.jsonl --metric peak_stage_mb
    python scripts/analyse_matrix.py raw/pipeline-stages.jsonl --stage-matrix

One row per configuration. The median is over every measured cell — every run of
every image — and `min-max` is the smallest and largest of those cells.

The range is there for one reason: it stops a difference being claimed when the
measurements overlap. If two configurations' ranges overlap, they are described as
no different in the prose. No significance test is used and none is needed — the
configurations are deterministic transforms of the same input, so there is nothing
to infer beyond what was measured.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarise(values: list[float]) -> tuple[float, float, float]:
    """Median and the range it came from."""
    return statistics.median(values), min(values), max(values)


def analyse_radiance(rows: list[dict], metric: str) -> None:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[row["impl"]].append(float(row[metric]))

    baseline = statistics.median(grouped["reference"]) if "reference" in grouped else None
    images = len({(r["dataset"], r["raw"]) for r in rows})
    reps = len(rows) // max(1, len(grouped)) // max(1, images)

    print(f"\n{metric}   {images} images x {reps} reps per configuration")
    print(f"{'implementation':17s} {'median':>10s} {'min-max':>19s} {'x today':>8s}")
    for impl in ("reference", "numpy-opt", "numpy-threaded", "numba",
                 "numba-parallel"):
        if impl not in grouped:
            continue
        med, low, high = summarise(grouped[impl])
        ratio = f"{med / baseline:.2f}" if baseline else "-"
        print(f"{impl:17s} {med:10.2f} {f'{low:.2f}-{high:.2f}':>19s} {ratio:>8s}")

    # the memory claim in one line: what each implementation allocates on the way.
    # The single-threaded NumPy paths materialise a cube-sized float32 intermediate;
    # the threaded one materialises a block slab per thread; the kernels write into
    # the uint16 output as they go and allocate none.
    seen: dict[str, dict] = {}
    for row in rows:
        seen.setdefault(row["impl"], row)
    print("\nallocated on the way (from the dtypes, not measured):")
    for impl, row in seen.items():
        file_mb = row["file_mb"]
        output = f"{row['output_mb'] / file_mb:4.1f}x as output"
        if impl == "numpy-threaded":
            threads = row.get("threads") or 1
            middle = (f"a float32 slab per thread, {1 / (4 * threads):.3f}x the cube "
                      f"each ({threads} threads)")
        elif impl.startswith("numba"):
            middle = "no intermediate, writes into the output"
        else:
            middle = (f"{row['intermediate_mb'] / file_mb:4.1f}x the file as a float32 "
                      "intermediate")
        print(f"  {impl:17s} {middle}, {output}")


#: Stage -> the stage that brackets it. Used to drop a child that measured the same
#: thing as its parent.
CHILD_OF = {"glint_correct_radiance_images": "run_glint_correction",
            "create_radiance_rgb_geotiff": "run_secondary_processing"}


def analyse_stages(rows: list[dict]) -> None:
    grouped: dict[str, list[float]] = defaultdict(list)
    peaks: dict[str, list[float]] = defaultdict(list)
    added: dict[str, list[float]] = defaultdict(list)
    products: dict[str, list[float]] = defaultdict(list)
    runs, current = [], []
    for row in rows:
        if row["stage"] == "run_quicklook" and current:
            runs.append(current)
            current = []
        current.append(row)
        grouped[row["stage"]].append(float(row["wall_s"]))
        peaks[row["stage"]].append(float(row["peak_mb"]))
        added[row["stage"]].append(float(row.get("added_mb", 0.0)))
        products[row["stage"]].append(float(row.get("products", 0)))
    if current:
        runs.append(current)

    # A bracketed child whose wall equals its parent's is the parent under another
    # name -- the glint family is one step once its RGB export is switched off -- so
    # printing both would read as two stages with the same cost.
    for child, parent in CHILD_OF.items():
        if child in grouped and parent in grouped \
                and abs(statistics.median(grouped[child])
                        - statistics.median(grouped[parent])) < 0.5:
            for table in (grouped, peaks, added, products):
                table.pop(child, None)

    totals = [sum(r["wall_s"] for r in run) for run in runs]
    total_med, total_low, total_high = summarise(totals)

    reset_ok = all(row.get("reset_ok", False) for row in rows)
    print(f"\n{len(runs)} runs   total {total_med:.2f} s  "
          f"({total_low:.2f}-{total_high:.2f})"
          + ("" if reset_ok else "   peak is cumulative, not per stage"))
    print(f"{'stage':26s} {'median':>8s} {'min-max':>15s} {'share':>6s} "
          f"{'peak MB':>8s} {'added MB':>9s} {'products':>9s}")
    for stage, values in grouped.items():
        med, low, high = summarise(values)
        share = 100 * med / total_med if total_med else 0.0
        print(f"{stage:26s} {med:8.2f} {f'{low:.2f}-{high:.2f}':>15s} "
              f"{share:5.0f}% {statistics.median(peaks[stage]):8.0f} "
              f"{statistics.median(added[stage]):9.1f} "
              f"{statistics.median(products[stage]):9.0f}"
              + ("  did not run" if statistics.median(products[stage]) == 0 else ""))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("matrix", type=Path)
    parser.add_argument("--metric", default="stage_s")
    parser.add_argument("--stage-matrix", action="store_true")
    args = parser.parse_args()
    rows = load_rows(args.matrix)
    if args.stage_matrix:
        analyse_stages(rows)
    else:
        analyse_radiance(rows, args.metric)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
