#!/usr/bin/env python3
"""Does the size of the cube change the answer? Yes for memory, no for anything else.

The question a thesis has to answer is how the numbers move when the data moves, and
there are two ways data can grow: more images, or a bigger image. They are not the
same axis at all.

    more images   per-image work repeats, so every per-image cost is unchanged and
                  only the run total grows. The one exception is the step that sees
                  all images at once (the mosaic), and the page cache, which a long
                  run fills so that a later image's input is already resident.

    a bigger cube the peak memory grows with the cube, linearly, by a factor set by
                  the reader - ~4x the file for spectral, ~2x for rasterio, ~1x for a
                  memory map. Only a chunked stage escapes this, because its buffer
                  is a chunk and not a cube.

This script measures the second axis: the same stage, the same 900 samples and 300
bands, the same BIP layout, only the number of lines changed. 500, 1 000 and 2 000
lines are 0.54, 1.08 and 2.16 GB - and 2 000 lines is the ceiling a Pika-L image can
reach, so the sweep ends where the instrument does.

Only the hot cache is measured: the cold penalty for these readers was already
established at 2 000 lines, and it is a device property that does not change with the
cube. Three readers only, because the chunked ones would need a chunk-size study of
their own, which the chunk sweep already answered.

Usage
    HSI_DATA=~/hsibench-data python scripts/bench_scaling.py
"""

import json
import os
import subprocess
import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("HSI_DATA", os.path.expanduser("~/hsibench-data")))
OUT = Path(os.environ.get("HSI_OUT", ROOT / "raw/scaling.jsonl"))
# The sweep, smallest first. HSI_SCALING_LINES exists so the script can be proven on
# cubes that fit in a small machine before it is pointed at the real ones.
LINES = tuple(int(v) for v in os.environ.get("HSI_SCALING_LINES", "500,1000,2000")
              .split(","))
READERS = ("spectral", "rasterio", "memmap")


def cube_for(lines: int) -> Path:
    """The cube at this line count; 2 000 is the one the stage matrix already uses."""
    return DATA / ("max_f32_bip" if lines == 2000 else f"l{lines}_f32_bip")


def one(lines: int, reader: str, rep: int) -> dict | None:
    env = {**os.environ, "HSI_DATA": str(DATA), "HSI_CUBE": str(cube_for(lines)),
           "HSI_CACHES": "hot"}
    proc = subprocess.run([sys.executable, str(ROOT / "scripts/bench_stage.py"),
                           "cell", reader, "hot", str(rep)],
                          env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"  FAIL {lines} {reader}: "
              f"{(proc.stderr or proc.stdout).strip().splitlines()[-1:]}", flush=True)
        return None
    row = json.loads(proc.stdout.strip().splitlines()[-1])
    return dict(axis="lines", axis_value=lines, cell=reader, rep=rep,
                file_mb=row["file_mb"], wall_s=row["wall_s"],
                load_s=row["load_s"], compute_s=row["compute_s"],
                write_s=round(row["save_s"] + row["sync_s"], 3),
                peak_stage_mb=row["peak_stage_mb"],
                peak_array_mb=row["peak_array_mb"],
                rss_anon_mb=row.get("rss_anon_mb"),
                file_backed_mb=row.get("file_backed_mb"))


def main() -> int:
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    cells = list(product(LINES, READERS))
    reps = int(os.environ.get("REPS", "3"))
    for rep in range(reps):
        order = cells[rep % len(cells):] + cells[:rep % len(cells)]
        for lines, reader in order:
            row = one(lines, reader, rep)
            if row is None:
                continue
            with open(OUT, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"rep{rep} {lines:>4} lines {reader:<9} "
                  f"{row['wall_s']:6.2f} s  peak {row['peak_stage_mb']:7.1f} MB "
                  f"(file {row['file_mb'] / 1000:.2f} GB)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
