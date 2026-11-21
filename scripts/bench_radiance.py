"""Experiment B — the radiance conversion, one stage, five implementations.

One cell is one fresh process doing what the pipeline does for the first image of
a flight:

    read the raw cube with massipipe's reader -> prepare calibration -> convert
    -> write the product -> flush

The reader is held fixed at `massipipe.utils.read_envi` — today's reader, not a
variable — because the radiance conversion is the pipeline's first step and the
cube is going to be in memory either way. The cache state is fixed at COLD, which
is what the first step of a flight actually sees: the raw files have just arrived
from the camera and nothing has touched them.

    python scripts/bench_radiance.py cell <impl> [--dataset D] [--raw-index I]
    python scripts/bench_radiance.py run  [--reps 3] [--dataset D]
    python scripts/bench_radiance.py verify [--dataset D]

`cell` prints one JSON line, so each cell can be its own process: a peak is a
high-water mark and must never be shared between cells.

Five configurations, differing only in how the maths is executed:

    reference        the class the pipeline ships today, verbatim
    numpy-opt        same result, fewer temporaries
    numpy-threaded   the same maths, applied to line blocks on N threads;
                     N is `HSI_RADIANCE_WORKERS`, recorded per row
    numba            compiled, writes straight into the uint16 output
    numba-parallel   the same, threaded (prange, i.e. numba's OpenMP layer)

`reference` is the baseline, so the interesting columns are `convert_s` and
`peak_stage_mb`: the cold read and the write are identical across all five and
only shift the stage total. `numpy-threaded` exists to separate "numba" from
"parallel": if threads could not reach a kernel, the numba win would be a claim
about a compiler rather than about the parallelism.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import spectral

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from massipipe import radiance as radiance_module  # noqa: E402
from massipipe import utils as mpu  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cache_control import evict_and_certify  # noqa: E402

IMPLS = ("reference", "numpy-opt", "numpy-threaded", "numba", "numba-parallel")


def thread_count() -> int:
    """Threads for the threaded arms, so the thread count is a recorded factor."""
    return max(1, int(os.environ.get("HSI_RADIANCE_WORKERS", os.cpu_count() or 1)))


def numpy_threaded(raw, dark, radconv, sat_zero, sat_value, workers=None):
    """The shipped NumPy arithmetic, applied to line blocks on several threads.

    Not part of MassiPipe: it exists to separate "numba" from "parallel". The
    per-pixel maths is RadianceConverter's own — the same ops as `_np_common`, in
    place — so the numbers are identical by construction and `verify` proves it
    byte for byte; what changes is that each thread holds a block-sized float32
    slab instead of the whole cube, and the blocks run at once.

    Each thread reuses its block slab rather than allocating one per block. A fresh
    cube-sized float32 is a page-fault storm on first touch (measured in A), and at
    a block per thread it is still 100s of MB: recycle it, or the arm measures the
    allocator instead of the arithmetic.
    """
    import concurrent.futures
    import threading

    lines = raw.shape[0]
    out = np.empty(raw.shape[:2] + (raw.shape[2],), dtype=np.uint16)
    n_workers = max(1, workers or thread_count())
    step = max(1, lines // (n_workers * 4))
    blocks = [(y, min(lines, y + step)) for y in range(0, lines, step)]
    slabs = threading.local()

    def work(block):
        lo, hi = block
        rows = hi - lo
        slab = getattr(slabs, "value", None)
        if slab is None or slab.shape[0] < rows:
            slab = slabs.value = np.empty(
                (rows,) + raw.shape[1:], dtype=np.float32)
        target = slab[:rows]
        # the same ops as _np_common, in place into the thread's own slab
        np.subtract(raw[lo:hi], dark, out=target)
        np.multiply(target, radconv, out=target)
        np.maximum(target, 0, out=target)
        if sat_zero:
            target[np.any(raw[lo:hi] >= sat_value, axis=2)] = 0
        out[lo:hi] = target.astype(np.uint16)

    with concurrent.futures.ThreadPoolExecutor(n_workers) as pool:
        list(pool.map(work, blocks))
    return out


DATA = Path(os.environ.get("HSI_DATA", "~/hsibench-data")).expanduser()


# ---------------------------------------------------------------- measurement

def status_mb(field: str) -> float:
    """VmHWM / VmRSS in MB from /proc/self/status (Linux only)."""
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith(field + ":"):
                return int(line.split()[1]) / 1024.0
    raise RuntimeError(field)


def host_state() -> dict:
    """The machine's state at the start of the cell, because it decides the peak.

    Without it a cell measured on a box that had just been reclaimed for us reads
    as a lower peak and a slower stage, and there is no way afterwards to tell that
    from a difference between implementations. Two top-up reps of one arm were
    already lost this way before the field existed.
    """
    values = {}
    with open("/proc/meminfo") as fh:
        for line in fh:
            key, _, rest = line.partition(":")
            if key in ("MemAvailable", "SwapFree"):
                values[key] = int(rest.split()[0]) / 1024.0
    return {
        "mem_available_mb": round(values["MemAvailable"], 1),
        "swap_free_mb": round(values["SwapFree"], 1),
        "loadavg1": round(os.getloadavg()[0], 2),
    }


def kernel_threads(impl: str) -> int:
    """How many threads the kernel was allowed to use — a factor, recorded."""
    if impl == "numpy-threaded":
        return thread_count()
    if impl.startswith("numba"):
        from numba import get_num_threads
        return int(get_num_threads())
    return 1


# ---------------------------------------------------------------------- input

def raw_paths(dataset: Path) -> list[Path]:
    raws = sorted(dataset.glob("0_raw/*/*.bil"))
    if not raws:
        raise SystemExit(f"no 0_raw/*/*.bil under {dataset}")
    return raws


def calibration_path(dataset: Path) -> Path:
    packs = sorted(dataset.glob("calibration/*.icp"))
    if len(packs) != 1:
        raise SystemExit(f"expected exactly one .icp in {dataset}/calibration")
    return packs[0]


# ------------------------------------------------------------------ kernels

def make_kernel(impl: str):
    """A function (raw, dark, radconv, sat_zero, sat_value) -> uint16 array."""
    if impl == "reference":
        def reference(raw, dark, radconv, sat_zero, sat_value):
            # verbatim from RadianceConverter.convert_raw_image_to_radiance
            out = (raw - dark) * radconv
            out[out < 0] = 0
            if sat_zero:
                out[np.any(raw >= sat_value, axis=2)] = 0
            return out.astype(np.uint16)

        return reference
    if impl == "numpy-opt":
        return radiance_module._np_common
    if impl == "numpy-threaded":
        return numpy_threaded
    if impl == "numba":
        return radiance_module._njit_noparallel
    if impl == "numba-parallel":
        return radiance_module._njit_parallel
    raise SystemExit(f"unknown impl {impl}")


# ------------------------------------------------------------------- output

def write_product(header_path: Path, image, metadata) -> int:
    """The shipped save path: spectral's save_image over the whole array."""
    spectral.envi.save_image(
        header_path, image, force=True, ext=None,
        metadata={"wavelength": metadata.get("wavelength", []),
                  "wavelength units": metadata.get("wavelength units", "nm")})
    return int(image.nbytes)


def fsync_all(directory: Path) -> None:
    for path in directory.glob("*"):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


# --------------------------------------------------------------------- cell

def cell(impl: str, dataset: Path, raw_index: int = 0, cache: str = "cold") -> dict:
    raw = raw_paths(dataset)[raw_index]
    raw_header = raw.with_suffix(raw.suffix + ".hdr")
    cal = calibration_path(dataset)
    kernel = make_kernel(impl)
    sat_zero, sat_value = True, 2**12 - 1

    host = host_state()
    baseline_mb = status_mb("VmRSS")
    certified = None
    if cache == "cold":
        # evict with no mapping alive, then let the read fault the pages back in
        certified = evict_and_certify([raw, raw_header, cal])
        if not certified["cold"]:
            raise SystemExit(
                f"eviction not certified: {certified['resident_after_mb']} MB of "
                f"{raw.name} still resident — the cell would measure warm")

    t0 = time.perf_counter()
    image, _, metadata = mpu.read_envi(raw_header)          # today's reader
    load_s = time.perf_counter() - t0
    peak_array_mb = status_mb("VmHWM") - baseline_mb

    lines, samples, bands = image.shape
    # the array the maths needs on the way: float32 per pixel, and the output
    intermediate_mb = lines * samples * bands * 4 / 2**20
    output_mb = lines * samples * bands * 2 / 2**20

    t0 = time.perf_counter()
    converter = radiance_module.RadianceConverter(
        cal, set_saturated_pixels_to_zero=sat_zero)
    dark, radconv = converter.prepare_calibration_data(metadata)
    prepare_s = time.perf_counter() - t0

    out_dir = dataset / "_write"
    out_dir.mkdir(exist_ok=True)
    header_path = out_dir / f"out_{os.getpid()}.bip.hdr"

    t0 = time.perf_counter()
    out = kernel(image, dark, radconv, sat_zero, sat_value)
    convert_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    write_mb = write_product(header_path, out, metadata)
    save_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    fsync_all(out_dir)
    flush_s = time.perf_counter() - t0
    peak_stage_mb = status_mb("VmHWM") - baseline_mb

    keep = float(out[0, 0, 0]) + float(out[-1, -1, -1])
    for path in out_dir.glob("*"):
        path.unlink()

    return {
        "dataset": dataset.name, "raw": raw.name, "reader": "read_envi",
        "impl": impl, "shape": "whole", "cache": cache,
        "threads": kernel_threads(impl), **host,
        "lines": lines, "samples": samples, "bands": bands,
        "interleave": str(metadata.get("interleave", "?")).lower(),
        "contiguous": bool(image.flags["C_CONTIGUOUS"]),
        "file_mb": round(raw.stat().st_size / 2**20, 1),
        "load_s": round(load_s, 4), "prepare_s": round(prepare_s, 4),
        "convert_s": round(convert_s, 4), "save_s": round(save_s, 4),
        "flush_s": round(flush_s, 4),
        "stage_s": round(load_s + prepare_s + convert_s + save_s + flush_s, 4),
        "peak_array_mb": round(peak_array_mb, 1),
        "peak_stage_mb": round(peak_stage_mb, 1),
        "intermediate_mb": round(intermediate_mb, 1),
        "output_mb": round(output_mb, 1),
        "write_mb": round(write_mb / 2**20, 1),
        "keep": keep, "certified": certified,
    }


# ------------------------------------------------------------------- driver

def configurations() -> list[tuple[str, str]]:
    """(impl, cache) — five maths, one reader, one shape, one cache state."""
    return [(impl, "cold") for impl in IMPLS]


REQUIRED = ("dataset", "raw", "impl", "cache", "rep", "load_s", "prepare_s",
            "convert_s", "save_s", "flush_s", "stage_s", "peak_array_mb",
            "peak_stage_mb", "intermediate_mb", "output_mb", "write_mb", "keep",
            "certified", "lines", "samples", "bands", "file_mb")


def check_row(row: dict, known_keep: dict[str, float]) -> None:
    """Refuse a row that is incomplete, non-finite, or disagrees with its image.

    Every implementation must convert the same image to the same numbers, so a
    differing `keep` fingerprint means the measurement is invalid, not merely
    different. Catching it here costs nothing and is the only correctness check
    applied to every row rather than to one verification image.
    """
    missing = [key for key in REQUIRED if key not in row]
    if missing:
        raise SystemExit(f"incomplete row from {row.get('impl')}: missing {missing}")
    for key in REQUIRED[5:]:
        value = row[key]
        if isinstance(value, (int, float)) and not math.isfinite(value):
            raise SystemExit(f"non-finite {key} in row from {row['impl']}")
    if row["cache"] == "cold" and not (row["certified"] or {}).get("cold"):
        raise SystemExit(f"row from {row['impl']} is not cold-certified")
    previous = known_keep.setdefault(row["raw"], row["keep"])
    if abs(previous - row["keep"]) > 1e-6:
        raise SystemExit(
            f"{row['impl']} produced {row['keep']} for {row['raw']}, expected "
            f"{previous}: the implementations disagree on the result")
    expected_mb = row["lines"] * row["samples"] * row["bands"] * 2 / 2**20
    if abs(row["output_mb"] - expected_mb) > 1.0:
        raise SystemExit(f"output_mb {row['output_mb']} does not match the shape")


def run(dataset: Path, reps: int, output: Path) -> None:
    """Every configuration on every image, rotated so no cell keeps first place.

    Rows are appended and flushed one at a time, so an interrupted run keeps what
    it finished. A cell whose (image, implementation, cache, rep) is already in the
    file is skipped rather than written twice: re-running after an interruption
    resumes instead of double-counting.
    """
    cells = [(impl, cache, index)
             for index in range(len(raw_paths(dataset)))
             for (impl, cache) in configurations()]
    output.parent.mkdir(parents=True, exist_ok=True)
    known_keep: dict[str, float] = {}
    seen: set[tuple] = set()
    if output.exists():
        for line in output.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                seen.add((row["dataset"], row["raw"], row["impl"], row["cache"],
                          row["rep"]))
                known_keep.setdefault(row["raw"], row["keep"])
    skipped = written = 0
    with output.open("a", encoding="utf-8") as sink:
        for rep in range(reps):
            order = cells[rep % len(cells):] + cells[:rep % len(cells)]
            for impl, cache, index in order:
                # Skip *before* measuring: checking after the cell meant a resume
                # re-ran every cell already in the file and threw the result away,
                # which turned a 60-cell top-up into 300 cells of work.
                key = (dataset.name, raw_paths(dataset)[index].name, impl, cache, rep)
                if key in seen:
                    skipped += 1
                    continue
                row = cell(impl, dataset, index, cache)
                row["rep"] = rep
                key = (row["dataset"], row["raw"], row["impl"], row["cache"], rep)
                if key in seen:
                    skipped += 1
                    continue
                check_row(row, known_keep)
                seen.add(key)
                sink.write(json.dumps(row) + "\n")
                sink.flush()
                written += 1
                print(f"\r{written} rows", end="", file=sys.stderr, flush=True)
    total = sum(1 for line in output.read_text().splitlines() if line.strip())
    print(f"\nappended {written} rows to {output}"
          + (f", skipped {skipped} already present" if skipped else "")
          + f" ({total} rows in the file)", file=sys.stderr)
    report_host_spread(output)


def report_host_spread(output: Path) -> None:
    """Name the rows measured in a state the rest of the file did not see.

    A peak is comparable only to peaks taken on a machine in the same condition, so
    a top-up run that started under memory pressure is a different experiment. This
    says so at the end of the run instead of leaving it to be discovered later.
    """
    rows = [json.loads(line) for line in output.read_text().splitlines() if line.strip()]
    states = [row.get("mem_available_mb") for row in rows]
    if not states or any(state is None for state in states):
        print("host state not recorded in every row; peaks across reps are "
              "not certified comparable", file=sys.stderr)
        return
    median = sorted(states)[len(states) // 2]
    odd = sorted({(row.get("impl"), row.get("rep")) for row in rows
                  if abs(row["mem_available_mb"] - median) > 0.10 * median})
    if odd:
        named = ", ".join(f"{impl} rep {rep}" for impl, rep in odd)
        print(f"WARNING: MemAvailable differs by more than 10% from the "
              f"file's median ({median:.0f} MB) in: {named}. Those rows "
              f"measure a different machine state — do not quote them beside "
              f"the rest.", file=sys.stderr)


def verify(dataset: Path) -> int:
    """Every implementation must produce the reference's bytes exactly."""
    raw = raw_paths(dataset)[0]
    cal = calibration_path(dataset)
    image, _, metadata = mpu.read_envi(raw.with_suffix(raw.suffix + ".hdr"))
    converter = radiance_module.RadianceConverter(cal)
    dark, radconv = converter.prepare_calibration_data(metadata)
    truth = make_kernel("reference")(image, dark, radconv, True, 2**12 - 1)
    failures = 0
    for impl in IMPLS:
        kernel = make_kernel(impl)
        kernel(image[:1], dark, radconv, True, 2**12 - 1)   # numba compiles here
        got = kernel(image, dark, radconv, True, 2**12 - 1)
        same = bool(np.array_equal(got, truth))
        failures += 0 if same else 1
        differing = 0 if same else int((got != truth).sum())
        print(f"{impl:15s} identical to reference: {same}"
              + (f"  ({differing} elements differ)" if differing else ""), flush=True)
    print("PASS" if failures == 0 else f"FAIL ({failures})")
    return 0 if failures == 0 else 1


def main(argv: list[str]) -> int:
    dataset = DATA
    if "--dataset" in argv:
        dataset = Path(argv[argv.index("--dataset") + 1]).expanduser()
    raw_index = int(argv[argv.index("--raw-index") + 1]) if "--raw-index" in argv else 0

    valued = {"--dataset", "--reps", "--raw-index", "--output"}
    extra, i = [], 0
    while i < len(argv):
        if argv[i] in valued:
            i += 2
            continue
        if not argv[i].startswith("--"):
            extra.append(argv[i])
        i += 1

    if extra[0] == "cell":
        print(json.dumps(cell(extra[1], dataset, raw_index)))
        return 0
    if extra[0] == "run":
        reps = int(argv[argv.index("--reps") + 1]) if "--reps" in argv else 3
        output = Path(argv[argv.index("--output") + 1]) if "--output" in argv \
            else Path(__file__).resolve().parent.parent / "raw" / "radiance-matrix.jsonl"
        run(dataset, reps, output)
        return 0
    if extra[0] == "verify":
        return verify(dataset)
    raise SystemExit(__doc__)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
