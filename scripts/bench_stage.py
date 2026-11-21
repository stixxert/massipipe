"""Stage benchmark: whole-cube readers vs two chunked rasterio variants, hot and cold.

The cube is the largest image the Pika-L acquisition system produces, as the file
the pipeline opens first - one raw camera image, exactly as it was written:

    2000 lines x 900 samples x 300 bands x 2 bytes = 1.08 GB, uint16, BIL

Pointing HSI_CUBE at a float32 BIP cube measures the same stage on a product
(reflectance) instead; every dtype below is read from the cube's own header.

One cell is one stage measured in a fresh process:

    read  ->  add 1 to every value  ->  write ENVI BIP in 64-line blocks  ->  fsync

The output carries the input's dtype, so a reader that promotes uint16 to float32
pays for it twice: once in the array it holds and once in the cast the writer does.

The write is identical in every configuration (same block size, same byte count,
same hand-rolled writer) so that only the read varies between rows. It is written
as raw BIP bytes rather than through a Geospatial library: for BIP, consecutive
lines are already contiguous on disk, and GDAL's ENVI writer takes 124 s for this
file because it writes one band-line block at a time.

Cache state is explicit and certified:
    hot   the file is read once immediately before the timed section
    cold  os.sync + POSIX_FADV_DONTNEED, then mincore must report 0.0 MB resident
          (the residency mapping is opened and closed inside the check, because a
          live mapping pins the pages and defeats the eviction)

Configurations
    spectral        whole cube via massipipe's own reader: .load() then np.array(),
                    which is exactly what utils.read_envi does today
    rasterio        whole cube via src.read(), permuted to (lines, samples, bands)
    memmap          whole cube as a zero-copy view, every page touched
    rasterio-64     streamed in 64-line windows
    rasterio-1000   streamed in 1000-line windows

usage
    python bench_stage.py                      full run (REPS reps, rotated order)
    python bench_stage.py cell <config> <cache> [rep]
"""

from __future__ import annotations

import ctypes
import json
import mmap
import os
import statistics
import subprocess
import sys
import time

import numpy as np

LINES, SAMPLES, BANDS = 2000, 900, 300
ITEMSIZE = 4
PAGE = 4096
BLOCK = 64
DATA = os.environ.get("HSI_DATA", os.path.expanduser("~/hsibench-data"))
# HSI_CUBE names the cube without its .hdr, so a scaling sweep can point the same
# cell at 500, 1000 and 2000 lines without touching the code.
CUBE = os.environ.get("HSI_CUBE", os.path.join(DATA, "max_f32_bip"))
OUT_DIR = os.path.join(DATA, "_stage_out")


# ENVI's data type number -> the numpy dtype on disk. Reading this from the header
# is the difference between measuring the file and measuring an assumption: the
# cube may be uint16 (what the camera writes) or float32 (a product), and spectral
# promotes either to float32 while rasterio and a memory map hand back what is
# stored.
ENVI_DTYPES = {1: "u1", 2: "i2", 3: "i4", 4: "f4", 5: "f8", 12: "u2", 13: "u4"}


def _geometry(path: str):
    """lines, samples, bands, dtype on disk, interleave - from the cube's own header
    so the same code measures any cube the pipeline can open."""
    meta = {}
    try:
        for line in open(path + ".hdr"):
            if "=" in line:
                key, _, value = line.partition("=")
                meta[key.strip().lower()] = value.strip()
        data_type = int(meta["data type"])
        endian = ">" if int(meta.get("byte order", "0")) == 1 else "<"
        return (int(meta["lines"]), int(meta["samples"]), int(meta["bands"]),
                np.dtype(endian + ENVI_DTYPES[data_type]),
                meta.get("interleave", "bil").strip().lower(),
                int(meta.get("header offset", "0")))
    except (OSError, KeyError, ValueError):
        return LINES, SAMPLES, BANDS, np.dtype("<f4"), "bip", 0


(LINES, SAMPLES, BANDS, DTYPE, INTERLEAVE, OFFSET) = _geometry(CUBE)
ITEMSIZE = DTYPE.itemsize
# The stage writes the product it was asked for, which is the input's own dtype:
# read uint16 and write uint16, read float32 and write float32. A reader that
# promotes pays for the promotion in its array and again in this cast.
OUT_DTYPE = DTYPE
ENVI_TYPE_OF = {v: k for k, v in ENVI_DTYPES.items()}
SIZE = os.path.getsize(CUBE) if os.path.exists(CUBE) else \
    LINES * SAMPLES * BANDS * ITEMSIZE
DEFAULT_CONFIGS = ("spectral", "rasterio", "memmap", "rasterio-64", "rasterio-1000")
# A one-off sweep can shorten the list (e.g. the two chunked readers when asking
# what their memory is made of), without changing the matrix that is landed.
CONFIGS = tuple(os.environ.get("HSI_CONFIGS", ",".join(DEFAULT_CONFIGS)).split(","))
CACHES = ("hot", "cold")
# A scaling sweep sets HSI_CACHE=hot to keep 27 cells inside one measurement window;
# the full matrix uses both, and every cell records which one it ran in.
CACHES = tuple(os.environ.get("HSI_CACHES", "hot,cold").split(","))
WAVELENGTHS = [f"{390.86 + 2.01 * i:.2f}" for i in range(BANDS)]


def mb(field):
    for line in open("/proc/self/status"):
        if line.startswith(field):
            return int(line.split()[1]) / 1024
    return 0.0


def rss_anon():
    """Resident anonymous MB: the part of RSS this process must keep.

    /proc/self/status cannot answer this. VmRSS adds anonymous pages to file
    pages the kernel may drop at any moment, and that difference is the point
    of the memory figure: a mapped cube counts as RSS while being memory the
    operating system can take back. smaps_rollup gives RssAnon directly; a
    kernel that omits it gets the per-mapping anonymous total instead; a kernel
    with neither returns None, which is recorded as null rather than as zero.
    """
    try:
        for line in open("/proc/self/smaps_rollup"):
            if line.startswith("RssAnon:"):
                return int(line.split()[1]) / 1024
    except (FileNotFoundError, PermissionError):
        pass
    total = None
    try:
        for line in open("/proc/self/smaps"):
            if line.startswith("Anonymous:"):
                total = (total or 0) + int(line.split()[1])
    except (FileNotFoundError, PermissionError):
        return None
    return None if total is None else total / 1024


def anon_peak_of(base, prev):
    """Roll the anonymous high-water mark forward, keeping None when unknown."""
    now = rss_anon()
    if now is None or base is None:
        return prev
    delta = now - base
    return delta if prev is None else max(prev, delta)


def evict(path):
    os.sync()
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def resident_mb(path):
    """Resident bytes of the file, via mincore."""
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    fd = os.open(path, os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        view = mmap.mmap(fd, size, access=mmap.ACCESS_COPY)
        try:
            pages = (size + PAGE - 1) // PAGE
            vector = (ctypes.c_ubyte * pages)()
            address = ctypes.addressof(ctypes.c_char.from_buffer(view))
            if libc.mincore(ctypes.c_void_p(address), ctypes.c_size_t(size), vector) != 0:
                raise OSError(ctypes.get_errno(), "mincore")
            return sum(1 for p in vector if p & 1) * PAGE / 1e6
        finally:
            view.close()
    finally:
        os.close(fd)


def warm(path):
    with open(path, "rb") as f:
        while f.read(1 << 22):
            pass


def write_header(data_path):
    with open(data_path + ".hdr", "w") as f:
        f.write("ENVI\ndata type = %d\ninterleave = bip\nsensor type = Unknown\n"
                "byte order = 0\nheader offset = 0\nlines = %d\nsamples = %d\n"
                "bands = %d\nwavelength units = nanometers\nwavelength = {\n%s}\n"
                % (ENVI_TYPE_OF[OUT_DTYPE.str[1:]], LINES, SAMPLES, BANDS,
                   ",\n".join(WAVELENGTHS)))


def write_bip(data_path, get_block, lines=LINES, block=BLOCK):
    """Identical writer for every configuration: 64-line raw BIP blocks.

    get_block(y, n) must return an (n, samples, bands) array; for BIP this is
    already the on-disk order, so consecutive lines can simply be appended.
    Returns (save_s, sync_s, bytes_written).
    """
    written = 0
    with open(data_path, "wb") as f:
        t0 = time.perf_counter()
        for y in range(0, lines, block):
            n = min(block, lines - y)
            block_array = np.ascontiguousarray(get_block(y, n), dtype=OUT_DTYPE)
            f.write(block_array)
            written += block_array.nbytes
        f.flush()
        save_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        os.fsync(f.fileno())
        sync_s = time.perf_counter() - t0
    return save_s, sync_s, written


def load_whole(config):
    """Return (array in (lines, samples, bands), seconds spent getting it)."""
    if config == "spectral":
        from spectral.io import envi as envi_io

        t0 = time.perf_counter()
        # explicit header + data: the cubes are extensionless, exactly as
        # massipipe.utils.read_envi opens them, and the np.array() copy that
        # read_envi adds afterwards is included, because that is the reader the
        # pipeline actually ships. Dropping it here would flatter the baseline by
        # one whole cube of copying.
        cube = np.array(envi_io.open(CUBE + ".hdr", CUBE).load())
        return cube, time.perf_counter() - t0

    if config == "rasterio":
        import rasterio

        t0 = time.perf_counter()
        with rasterio.open(CUBE) as s:
            band_first = s.read()
        # free strided view, no copy: (bands, lines, samples) -> (lines, samples, bands)
        return band_first.transpose(1, 2, 0), time.perf_counter() - t0

    if config == "memmap":
        t0 = time.perf_counter()
        # Header-honouring: byte order, offset, dtype and interleave all come from the
        # .hdr. A naive map (little-endian, offset 0, BIP assumed) reads the file
        # without complaint and returns the wrong numbers - scripts/check_mmap_header.py
        # demonstrates that on offset and big-endian variants.
        flat = np.memmap(CUBE, dtype=DTYPE, mode="r", offset=OFFSET,
                         shape=(LINES * SAMPLES * BANDS,))
        # One value per page faults every page without paying for a reduction over
        # 540 M elements - and it has to be done on the flat map, because reshape on
        # a strided view would copy the cube and stop measuring a map.
        flat[:: PAGE // ITEMSIZE].sum()
        disk = {"bip": (LINES, SAMPLES, BANDS), "bil": (LINES, BANDS, SAMPLES),
                "bsq": (BANDS, LINES, SAMPLES)}[INTERLEAVE]
        order = {"bip": (0, 1, 2), "bil": (0, 2, 1), "bsq": (1, 2, 0)}[INTERLEAVE]
        view = flat.reshape(disk).transpose(order)
        return view, time.perf_counter() - t0

    raise SystemExit(f"not a whole-cube config: {config}")


def run_cell(config, cache, rep):
    import rasterio
    from rasterio.windows import Window

    os.makedirs(OUT_DIR, exist_ok=True)
    dst = os.path.join(OUT_DIR, f"s{os.getpid()}_{config}_{cache}.bip")

    if cache == "hot":
        warm(CUBE)
    elif cache == "cold":
        evict(CUBE)
    else:
        raise SystemExit(f"unknown cache state: {cache}")
    resident_before = resident_mb(CUBE)
    if cache == "cold" and resident_before > 1.0:
        raise SystemExit(f"eviction failed: {resident_before:.1f} MB still resident")

    base = mb("VmRSS:")
    base_anon = rss_anon()
    anon_peak = None
    t_start = time.perf_counter()

    anon_after_load = None
    file_after_load = None
    setup_s = 0.0

    def harness(clock: float) -> float:
        """Charge harness work to setup, and hand the stage its own clock back.

        Reading VmHWM and smaps_rollup walks the process's mappings: 60-130 ms on a
        cube this size, which is time nobody's phase owns and a paragraph nobody can
        write. It is the harness, so it is setup, and the stage is left as the sum of
        the phases a reader can see.
        """
        nonlocal setup_s
        now = time.perf_counter()
        setup_s += now - clock
        return now

    # Whether the array the reader handed back is C-contiguous in (lines, samples,
    # bands) is a property of the reader, not a choice: spectral returns a
    # transposed BIL view, rasterio a band-first array, a map whatever the file's
    # interleave gives. A chunked reader has no such array, so it records null.
    contiguous = None

    if config in ("spectral", "rasterio", "memmap"):
        cube, load_s = load_whole(config)
        contiguous = bool(cube.flags["C_CONTIGUOUS"])
        t_harness = time.perf_counter()
        peak_array = mb("VmHWM:") - base
        anon_peak = anon_peak_of(base_anon, anon_peak)
        anon_after_load = anon_peak
        file_after_load = max(0.0, peak_array - anon_after_load)
        harness(t_harness)

        t0 = time.perf_counter()
        result = cube + 1
        compute_s = time.perf_counter() - t0

        save_s, sync_s, written = write_bip(dst, lambda y, n: result[y:y + n])
        t_setup = time.perf_counter()
        write_header(dst)
        setup_s += time.perf_counter() - t_setup

    else:
        chunk = int(config.split("-")[1])
        read_s = compute_s = save_s = 0.0
        written = 0
        # A chunked reader never holds the cube, so there is no load boundary to
        # measure: null, not zero, or the memory chart would show a bar of 0 GB and
        # a reader would take that for a measurement.
        peak_array = None
        file_after_load = None

        # Setup is the harness, not the pipeline: two 69 MB buffers, the input
        # dataset handle, the output file. Timed separately so the stage is exactly
        # the phases a reader can see, and a chart of those phases adds up to the
        # stage without an unexplained grey remainder.
        t_setup = time.perf_counter()
        read_buf = np.empty((BANDS, min(chunk, LINES), SAMPLES), DTYPE)
        out_buf = np.empty_like(read_buf)
        f = open(dst, "wb")
        src = rasterio.open(CUBE)
        setup_s += time.perf_counter() - t_setup

        for y in range(0, LINES, chunk):
            n = min(chunk, LINES - y)
            t0 = time.perf_counter()
            src.read(window=Window(0, y, SAMPLES, n), out=read_buf[:, :n, :])
            read_s += time.perf_counter() - t0

            t0 = time.perf_counter()
            np.add(read_buf[:, :n, :], 1, out=out_buf[:, :n, :])
            compute_s += time.perf_counter() - t0

            # band-first buffer -> BIP blocks on disk, same 64-line writer
            t0 = time.perf_counter()
            for off in range(0, n, BLOCK):
                m = min(BLOCK, n - off)
                arr = np.ascontiguousarray(
                    out_buf[:, off:off + m, :].transpose(1, 2, 0), dtype=OUT_DTYPE)
                f.write(arr)
                written += arr.nbytes
            save_s += time.perf_counter() - t0

        t_setup = time.perf_counter()
        # VmHWM is a running high-water mark, so sampling it once after the loop gives
        # the same answer as sampling it every window - and sampling it per window
        # (a /proc read, and smaps_rollup for the anonymous split) was 1.3 s of
        # harness work landing inside the stage.
        peak_array = mb("VmHWM:") - base
        anon_peak = anon_peak_of(base_anon, anon_peak)
        f.close()
        src.close()
        write_header(dst)
        setup_s += time.perf_counter() - t_setup

        t0 = time.perf_counter()
        fd = os.open(dst, os.O_RDONLY)
        os.fsync(fd)
        os.close(fd)
        sync_s = time.perf_counter() - t0
        load_s = read_s

    t_end = time.perf_counter()
    peak_stage = mb("VmHWM:") - base
    anon_peak = anon_peak_of(base_anon, anon_peak)
    wall_s = t_end - t_start
    # The stage is what the phases did: the wall clock minus the harness that ran
    # inside the same window. `unaccounted_s` is what is left - Python bookkeeping
    # between phases - and it is recorded per row so the figure never has to guess at
    # a remainder, and so a check can prove there is no phantom rest.
    total_s = wall_s - setup_s
    phases_s = load_s + compute_s + save_s + sync_s

    for path in (dst, dst + ".hdr"):
        if os.path.exists(path):
            os.remove(path)

    return dict(
        config=config, cache=cache, rep=rep,
        dtype=DTYPE.name, interleave=INTERLEAVE, byte_order=int(DTYPE.byteorder == ">"),
        offset=OFFSET, out_dtype=OUT_DTYPE.name,
        contiguous=contiguous,
        # GDAL's block cache is 5 % of physical RAM unless told otherwise, and it is
        # the largest single term in a chunked reader's memory, so the row says which
        # setting produced it rather than leaving the reader to guess.
        gdal_cache_max=os.environ.get("GDAL_CACHEMAX"),
        resident_before_mb=round(resident_before, 1),
        file_mb=round(SIZE / 1e6, 1), write_mb=round(written / 1e6, 1),
        load_s=round(load_s, 3), compute_s=round(compute_s, 3),
        save_s=round(save_s, 3), sync_s=round(sync_s, 3),
        wall_s=round(wall_s, 3), total_s=round(total_s, 3),
        setup_s=round(setup_s, 3),
        unaccounted_s=round(total_s - phases_s, 3),
        peak_array_mb=None if peak_array is None else round(peak_array, 1),
        peak_stage_mb=round(peak_stage, 1),
        file_after_load_mb=None if file_after_load is None else round(file_after_load, 1),
        # The peak split. rss_anon_mb is what the stage could not give back; the
        # rest of the resident peak is the input file's own pages, which the kernel
        # may reclaim at any moment - that is why a memory map "fits" in the file's
        # size while a copy does not. anon_after_load_mb is the same number at the
        # load boundary, where a memory map should read as ~0.
        rss_anon_mb=None if anon_peak is None else round(anon_peak, 1),
        anon_after_load_mb=None if anon_after_load is None else round(anon_after_load, 1),
        file_backed_mb=None if anon_peak is None else round(max(0.0, peak_stage - anon_peak), 1),
    )


def main():
    reps = int(os.environ.get("REPS", "5"))
    start = int(os.environ.get("REP_START", "0"))
    cells = [(c, k) for c in CONFIGS for k in CACHES]
    # raw/, like every other arm: the harness used to write beside itself, which left a
    # scratch file in scripts/ and forced whoever drove it to copy the rows out.
    default = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir,
                           "raw", "stage.jsonl")
    out = os.environ.get("HSI_OUT", os.path.normpath(default))
    rows = []
    for rep in range(start, start + reps):
        order = cells[rep % len(cells):] + cells[:rep % len(cells)]
        for config, cache in order:
            proc = subprocess.run(
                [sys.executable, __file__, "cell", config, cache, str(rep)],
                capture_output=True, text=True,
            )
            if proc.returncode != 0:
                raise SystemExit(f"{config}/{cache} failed:\n{proc.stderr}")
            row = json.loads(proc.stdout.strip().splitlines()[-1])
            rows.append(row)
            with open(out, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"rep {rep} {config:14s} {cache:4s} total {row['total_s']:6.2f}s "
                  f"peak {row['peak_stage_mb']:8.0f}MB res {row['resident_before_mb']:7.1f}MB",
                  flush=True)

    med = statistics.median
    print("\nmedians (seconds)")
    print(f"{'config':14s} {'cache':5s} {'load':>7s} {'compute':>8s} {'write':>7s} "
          f"{'flush':>7s} {'total':>7s} {'peak':>9s}")
    for config in CONFIGS:
        for cache in CACHES:
            g = [r for r in rows if r["config"] == config and r["cache"] == cache]
            print(f"{config:14s} {cache:5s} "
                  f"{med([r['load_s'] for r in g]):6.2f}s "
                  f"{med([r['compute_s'] for r in g]):7.2f}s "
                  f"{med([r['save_s'] for r in g]):6.2f}s "
                  f"{med([r['sync_s'] for r in g]):6.2f}s "
                  f"{med([r['total_s'] for r in g]):6.2f}s "
                  f"{med([r['peak_stage_mb'] for r in g]):8.0f}MB")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "cell":
        rep = int(sys.argv[4]) if len(sys.argv) > 4 else 0
        print(json.dumps(run_cell(sys.argv[2], sys.argv[3], rep)))
    else:
        main()
