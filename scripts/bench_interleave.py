#!/usr/bin/env python3
"""Does the interleave matter? It depends entirely on how the data is touched.

The same cube on disk three ways - BSQ, BIL, BIP - holds the same numbers in the
same order per pixel and a different order per file. So the only honest question is
"faster for *what*", and this measures the five things a pipeline actually does:

    whole        read the entire cube (a load)
    block        read 64 consecutive lines (the chunk a stage streams)
    band         read one band plane (band b of every line, every sample)
    bands        read all 300 band planes, one after another (band streaming)
    spectra      read 20 000 pixels' full spectra (one pixel's spectrum)

The expectation from the file layouts is a tradeoff, not a winner:

    BSQ  a band is one contiguous run      -> band and bands are cheap
    BIL  a line is contiguous, bands interleaved within the line
    BIP  a pixel is contiguous            -> spectra and block are cheap,
                                             band is a 600-byte stride

Two readers, because they answer different questions. `rasterio` de-interleaves in
GDAL, so it can only show GDAL's cost. `memmap` hands back the file's own bytes, so
it shows the layout's cost with nothing in between - which is what a per-band loop
in a stage would pay if the stage maps its input.

Every cell runs in a fresh process, so the peak is that cell's own. Each pattern's
result is fingerprinted so the three files can be shown to hold the same data.

Usage
    HSI_DATA=~/hsibench-data python scripts/bench_interleave.py 3
"""

import json
import os
import subprocess
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get("HSI_DATA", os.path.expanduser("~/hsibench-data")))
OUT = os.environ.get("HSI_OUT", "raw/interleave.jsonl")
INTERLEAVES = ("bsq", "bil", "bip")
READERS = ("rasterio", "memmap")
PATTERNS = ("whole", "block", "band", "bands", "spectra")
BLOCK_LINES = 64
SPECTRA_PIXELS = 20_000


def cube(interleave: str) -> Path:
    """The three files, extensionless, with a sibling .hdr."""
    return DATA / f"cube_u16_{interleave}"


def header(path: Path) -> dict:
    out = {}
    for line in Path(str(path) + ".hdr").read_text().splitlines():
        if "=" in line:
            k, _, v = line.partition("=")
            out[k.strip().lower()] = v.strip()
    return out


def memmap_view(interleave: str) -> np.ndarray:
    """The file's own bytes, as (lines, samples, bands). No copy, no transpose."""
    path = cube(interleave)
    meta = header(path)
    lines, samples, bands = (int(meta[k]) for k in ("lines", "samples", "bands"))
    order = {"bsq": ((bands, lines, samples), (1, 2, 0)),
             "bil": ((lines, bands, samples), (0, 2, 1)),
             "bip": ((lines, samples, bands), (0, 1, 2))}[interleave]
    view = np.memmap(path, dtype="<u2", mode="r", shape=order[0])
    return view.transpose(order[1])


def run_pattern(reader: str, interleave: str, pattern: str) -> dict:
    """Do one access pattern once and report what it cost."""
    path = cube(interleave)
    meta = header(path)
    lines, samples, bands = (int(meta[k]) for k in ("lines", "samples", "bands"))
    fingerprint = None

    if reader == "rasterio":
        import rasterio
        from rasterio.windows import Window
        src = rasterio.open(path)          # band-first: (bands, lines, samples)
        if pattern == "whole":
            buf = np.empty((bands, lines, samples), np.uint16)
            src.read(out=buf)
            fingerprint = int(buf[:, :4, :4].sum())
        elif pattern == "block":
            buf = np.empty((bands, BLOCK_LINES, samples), np.uint16)
            total = 0
            for y in range(0, lines, BLOCK_LINES):
                n = min(BLOCK_LINES, lines - y)
                src.read(window=Window(0, y, samples, n), out=buf[:, :n, :])
                total += int(buf[0, 0, 0])
            fingerprint = total
        elif pattern == "band":
            buf = np.empty((lines, samples), np.uint16)
            src.read(bands // 2 + 1, out=buf)
            fingerprint = int(buf[:4, :4].sum())
        elif pattern == "bands":
            buf = np.empty((lines, samples), np.uint16)
            total = 0
            for b in range(1, bands + 1):
                src.read(b, out=buf)
                total += int(buf[0, 0])
            fingerprint = total
        else:
            # one pixel at a time: GDAL hands back (bands, 1, 1), the band-first
            # orientation, so the "spectrum" is a column of that window
            buf = np.empty((SPECTRA_PIXELS, bands), np.uint16)
            one = np.empty((bands, 1, 1), np.uint16)
            for i, (y, x) in enumerate(pixel_coords(lines, samples)):
                src.read(window=Window(x, y, 1, 1), out=one)
                buf[i] = one[:, 0, 0]
            fingerprint = int(buf[:, 0].sum())
        src.close()

    else:                                   # memmap: the caller reads the layout
        view = memmap_view(interleave)
        if pattern == "whole":
            buf = np.empty(view.shape, np.uint16)
            np.copyto(buf, view)
            fingerprint = int(buf[:4, :4, :].sum())
        elif pattern == "block":
            buf = np.empty((BLOCK_LINES, samples, bands), np.uint16)
            total = 0
            for y in range(0, lines, BLOCK_LINES):
                n = min(BLOCK_LINES, lines - y)
                np.copyto(buf[:n], view[y:y + n])
                total += int(buf[0, 0, 0])
            fingerprint = total
        elif pattern == "band":
            buf = np.empty((lines, samples), np.uint16)
            np.copyto(buf, view[:, :, bands // 2])
            fingerprint = int(buf[:4, :4].sum())
        elif pattern == "bands":
            buf = np.empty((lines, samples), np.uint16)
            total = 0
            for b in range(bands):
                np.copyto(buf, view[:, :, b])
                total += int(buf[0, 0])
            fingerprint = total
        else:
            buf = np.empty((SPECTRA_PIXELS, bands), np.uint16)
            for i, (y, x) in enumerate(pixel_coords(lines, samples)):
                np.copyto(buf[i], view[y, x])
            fingerprint = int(buf[:, 0].sum())
        del view

    return dict(fingerprint=fingerprint, lines=lines, samples=samples, bands=bands)


def pixel_coords(lines: int, samples: int):
    """A fixed, evenly spread sample of pixels - the same ones for every file."""
    rng = np.random.default_rng(20260101)
    ys = rng.integers(0, lines, SPECTRA_PIXELS)
    xs = rng.integers(0, samples, SPECTRA_PIXELS)
    return zip(ys.tolist(), xs.tolist())


def mb(field: str) -> float:
    for line in open("/proc/self/status"):
        if line.startswith(field):
            return int(line.split()[1]) / 1024
    return 0.0


def cell(reader: str, interleave: str, pattern: str, rep: int) -> dict:
    base = mb("VmRSS:")
    t0 = time.perf_counter()
    result = run_pattern(reader, interleave, pattern)
    wall = time.perf_counter() - t0
    return dict(reader=reader, interleave=interleave, pattern=pattern, rep=rep,
                file_mb=round(os.path.getsize(cube(interleave)) / 1e6, 1),
                wall_s=round(wall, 3),
                peak_mb=round(mb("VmHWM:") - base, 1),
                **result)


def main() -> int:
    reps = int(os.environ.get("REPS", sys.argv[1] if len(sys.argv) > 1 else "3"))
    # A rep can be run on its own (REP_START=n, REPS=1) so a long sweep fits in a
    # single call without losing the rotation, which is what keeps a cell from
    # always running first.
    rep_start = int(os.environ.get("REP_START", "0"))
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    if os.environ.get("INTERLEAVE_CHILD"):
        reader, interleave, pattern, rep = os.environ["INTERLEAVE_CHILD"].split(",")
        row = cell(reader, interleave, pattern, int(rep))
        print(json.dumps(row), flush=True)
        return 0

    cells = list(product(READERS, INTERLEAVES, PATTERNS))
    seen: dict[tuple[str, str], dict[str, int]] = {}
    for rep in range(rep_start, rep_start + reps):
        order = cells[rep % len(cells):] + cells[:rep % len(cells)]   # rotated
        for i, (reader, interleave, pattern) in enumerate(order):
            env = {**os.environ, "INTERLEAVE_CHILD": f"{reader},{interleave},{pattern},{rep}"}
            proc = subprocess.run([sys.executable, __file__], env=env,
                                  capture_output=True, text=True)
            if proc.returncode != 0:
                print(f"FAIL {reader} {interleave} {pattern}: "
                      f"{proc.stderr.strip().splitlines()[-1:]}", flush=True)
                continue
            row = json.loads(proc.stdout.strip().splitlines()[-1])
            with open(OUT, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            seen.setdefault((reader, pattern), {})[interleave] = row["fingerprint"]
            print(f"rep{rep} {reader:<8} {interleave} {pattern:<8} "
                  f"{row['wall_s']:7.3f} s  peak {row['peak_mb']:7.1f} MB", flush=True)
    # Integrity: the same access pattern on the three files must return the same
    # numbers. If it does not, the files are not the same cube and no timing on them
    # means anything.
    bad = {key: value for key, value in seen.items()
           if len(set(value.values())) > 1}
    for key, value in sorted(bad.items()):
        print(f"MISMATCH {key}: {value}")
    print("fingerprints agree across interleaves: "
          f"{not bad} ({len(seen)} reader/pattern combinations)", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
