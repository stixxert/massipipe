#!/usr/bin/env python3
"""Where spectral's memory actually goes, checkpoint by checkpoint.

`read_envi` looks like one line — open, load, wrap in `np.array` — and costs four
times the file. This walks that line with an RSS checkpoint between each step, in a
fresh process per file, so each step's contribution is attributable:

    import            interpreter + numpy + spectral
    open              the header is parsed; no pixel data touched
    load()            spectral's own array
    np.array(load())  what massipipe's read_envi adds on top of it

Two files per variant, because the two interleaves do different work: BIL needs a
transpose, BIP does not. Everything is reported as *resident* and *anonymous*,
because the difference between them is the whole point: a memory-mapped input
counts as resident while being reclaimable, and only the anonymous part is what the
process would have to keep.

Usage
    python scripts/probe_spectral_steps.py --cube FILE [--cube FILE ...]
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def status() -> dict:
    """VmRSS, VmHWM, RssAnon and RssFile, in MB, from procfs."""
    out = {}
    try:
        for line in open("/proc/self/status"):
            key = line.split(":")[0]
            if key in ("VmRSS", "VmHWM"):
                out[key.lower()] = int(line.split()[1]) / 1024
    except FileNotFoundError:
        pass
    # RssAnon and RssFile come from /proc/self/status, not from smaps_rollup: this
    # kernel's rollup does not carry them, and the two numbers are what separate the
    # memory the process must keep from the input file's pages it may lose.
    out.setdefault("rss_anon_mb", None)
    out.setdefault("rss_file_mb", None)
    try:
        for line in open("/proc/self/status"):
            key = line.split(":")[0]
            if key == "RssAnon":
                out["rss_anon_mb"] = int(line.split()[1]) / 1024
            elif key == "RssFile":
                out["rss_file_mb"] = int(line.split()[1]) / 1024
    except FileNotFoundError:
        pass
    return out


def cell(cube: str, data_path: str) -> dict:
    """One file, four checkpoints, in a fresh process (this function's own)."""
    import spectral

    steps = []

    def checkpoint(name: str, t0: float, **extra) -> None:
        now = status()
        steps.append(dict(step=name, wall_s=round(time.perf_counter() - t0, 3),
                          **extra, **{k: round(v, 1) for k, v in now.items()
                                      if isinstance(v, float)}))
        print(f"  {name:<18} {steps[-1]['wall_s']:7.3f} s  "
              f"resident {now.get('vmrss', 0):7.1f} MB  "
              f"anon {now.get('rss_anon_mb') or 0:7.1f} MB  "
              f"file {now.get('rss_file_mb') or 0:7.1f} MB", flush=True)

    t0 = time.perf_counter()
    checkpoint("import", t0)

    t0 = time.perf_counter()
    im = spectral.io.envi.open(cube + ".hdr", data_path)
    checkpoint("open", t0, shape=list(im.shape), interleave=im.metadata.get("interleave"))

    t0 = time.perf_counter()
    loaded = im.load()
    checkpoint("load", t0, loaded_dtype=str(loaded.dtype),
               loaded_contiguous=bool(loaded.flags["C_CONTIGUOUS"]),
               loaded_nbytes_mb=round(loaded.nbytes / 2**20, 1))

    t0 = time.perf_counter()
    copied = np.array(im.load())
    checkpoint("np.array(load())", t0,
               copy_contiguous=bool(copied.flags["C_CONTIGUOUS"]),
               copy_nbytes_mb=round(copied.nbytes / 2**20, 1))

    interleave = str(im.metadata.get("interleave", "?")).lower()
    data_type = str(im.metadata.get("data type", "?"))
    shape = (int(im.shape[0]), int(im.shape[1]), int(im.shape[2]))
    del loaded, copied
    # spectral's file handles have no close(); the loader is dropped and the process
    # exits, which is the reason every cell here is its own process.
    del im
    return dict(cube=os.path.basename(cube), data=os.path.basename(data_path),
                file_mb=round(os.path.getsize(data_path) / 2**20, 1),
                interleave=interleave, data_type=data_type,
                lines=shape[0], samples=shape[1], bands=shape[2], steps=steps)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cube", action="append", required=True,
                        help="cube whose header is <cube>.hdr")
    parser.add_argument("--out", default="raw/spectral-steps.jsonl")
    args = parser.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if not os.environ.get("PROBE_CHILD"):
        # VmHWM never comes back down, so each file is measured in its own process.
        import subprocess
        for cube in args.cube:
            subprocess.run([sys.executable, __file__, "--cube", cube,
                            "--out", args.out],
                           env={**os.environ, "PROBE_CHILD": "1"}, check=True)
        print(f"\nappended {args.out}")
        return 0
    cube = args.cube[0]
    print(f"\n{cube}")
    with open(args.out, "a") as fh:
        fh.write(json.dumps(cell(cube, cube)) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
