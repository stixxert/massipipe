"""One stage cell: read a cube, add one, write a BIP product.

The cube is the largest image the Pika-L acquisition system produces - one raw
camera image, exactly as written:

    2000 lines x 900 samples x 300 bands x 2 bytes = 1.08 GB, uint16, BIL

A cell is one stage in a fresh process:

    read  ->  add 1 to every value  ->  write ENVI BIP in 64-line blocks  ->  fsync

The write is the same block writer in every row, so only the reader and the amount
of the image it holds change. The cell is the workload for the scaling and memory
budget experiments; the interleave experiment has its own reader loop.

Cache state is explicit and certified:
    hot   the file is read once immediately before the timed section
    cold  os.sync + POSIX_FADV_DONTNEED, then mincore must report 0.0 MB resident

Configurations are three readers crossed with three shapes: the whole cube,
1/2-image pieces, and 64-line pieces. `<reader>-1000` means that reader holding a
thousand lines at a time; the bare name means it holds everything.

Usage:
    python bench_stage.py cell CONFIG CACHE REP
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import mmap
import os
import sys
import threading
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
# The product lands beside the cube, not in $HSI_DATA. A cube can be handed in from
# any corpus - a scaling sweep points HSI_CUBE elsewhere - and $HSI_DATA still defaults
# to a copy of the corpus on the boot drive, so deriving the output directory from it
# would quietly move the write onto a disk nobody meant to measure: 5 s of fsync there
# against 0.4 s on the device the cube is read from, which reads as if the writer had
# got slower. HSI_OUT_DIR overrides it, for a scratch directory on a third device.
OUT_DIR = os.environ.get("HSI_OUT_DIR") or os.path.join(
    os.path.dirname(os.path.abspath(CUBE)), "_stage_out")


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
# GDAL's block cache is a tuning knob, not part of a method. This stage walks the
# file once, front to back, and touches every block exactly once with all its bands in
# the same read, so there is no revisit for a cache to exploit: left at its default
# (5 % of physical RAM, about 1.5 GB on the measured box) it fills with the whole file
# and charges 1.0-1.1 GB to a stage that will never ask for a block twice. Bounding it
# costs nothing, so it is bounded here
# as part of the premise, and HSI_GDAL_CACHEMAX=default leaves GDAL's own setting in
# place for the cells that ask what the default costs.
GDAL_CACHE_MAX = os.environ.get("HSI_GDAL_CACHEMAX", "64")
if GDAL_CACHE_MAX != "default":
    os.environ["GDAL_CACHEMAX"] = GDAL_CACHE_MAX

# Three readers crossed with three shapes: the whole cube, 1/2-image pieces, 1/32-image
# pieces. Every row reads as cheaply as its library allows and writes with the block
# writer, so the shape is the only factor that moves with the configuration name.
#
# A memory map has no read to window: its window is a slice and the page faults happen
# inside the arithmetic. Its three rows therefore differ in where the compute and the
# write happen and in how big the two output buffers are, which is the whole of what
# chunking can change for a map.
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


def anon_mb_fast():
    """Resident anonymous MB from /proc/self/status, cheap enough to poll.

    Same accounting as smaps_rollup's RssAnon, which costs 60-130 ms a call and so
    could not follow a copy that lives for a fraction of a second. The boundaries
    still use smaps_rollup; this is used only where a phase is too short to sample at
    its ends.
    """
    try:
        for line in open("/proc/self/status"):
            if line.startswith("RssAnon:"):
                return int(line.split()[1]) / 1024
    except (FileNotFoundError, PermissionError):
        return None
    return None



class AnonSampler(threading.Thread):
    """Follow RssAnon while a writer runs, because that writer's peak lives inside it.

    A whole-cube writer can allocate the product as a bytes object and free it before
    returning: sampled only at the boundary, that gigabyte would be counted as the
    input file's pages instead of the process's own, and the memory figure would be
    wrong in the one way it exists to show. An exception in this thread would end it
    silently and leave the boundary value in its place, which is why it is stored and
    raised by stop() rather than lost.
    """

    def __init__(self, base):
        super().__init__(daemon=True)
        self.base = base
        self.peak = None
        self.samples = 0
        self.error = None
        # Do not call this `_stop`: Thread defines a private method of that name,
        # and join() calls it, so shadowing it with an Event breaks on Python <3.14.
        self._stop_event = threading.Event()

    def run(self):
        try:
            while not self._stop_event.is_set():
                now = anon_mb_fast()
                if now is not None and self.base is not None:
                    delta = now - self.base
                    self.peak = delta if self.peak is None else max(self.peak, delta)
                self.samples += 1
                time.sleep(0.002)
        except BaseException as exc:  # noqa: BLE001 - reported by stop()
            self.error = exc

    def stop(self):
        self._stop_event.set()
        self.join()
        if self.error is not None:
            raise RuntimeError(f"the anonymous-memory sampler died: {self.error!r}")
        return self.peak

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


def write_bip(data_path, get_block, lines=LINES, block=BLOCK, sync=True):
    """Identical writer for every configuration: 64-line raw BIP blocks.

    get_block(y, n) must return an (n, samples, bands) array *in the layout the
    producer holds it in*. The input of every cell is the same `.bil` cube and the
    product of every cell is the same `.bip` file, so the conversion from one to the
    other happens here, once per block, by this one function, for every configuration:
    the product is BIP from the same point in the pipeline in all of them. Its price
    depends on the layout it is handed - a block lifted out of an array in the file's
    BIL order is a transpose of a contiguous 540 KB line region, a block lifted out of
    a band-first buffer is gathered from 300 slabs 115 KB apart - so it is measured
    as its own phase, `reorder_s`, instead of being buried in the write.

    Returns (reorder_s, save_s, sync_s, bytes_written).

    `sync=False` leaves durability to the caller. The stage needs the fsync here,
    because a stage is not finished until the product is on the disk, so the fsync is
    part of this writer's cost.
    """
    written = reorder_s = 0
    save_s = 0.0
    with open(data_path, "wb") as f:
        for y in range(0, lines, block):
            n = min(block, lines - y)
            t1 = time.perf_counter()
            block_array = np.ascontiguousarray(get_block(y, n), dtype=OUT_DTYPE)
            reorder_s += time.perf_counter() - t1
            t1 = time.perf_counter()
            f.write(block_array)
            save_s += time.perf_counter() - t1
            written += block_array.nbytes
        t1 = time.perf_counter()
        f.flush()
        save_s += time.perf_counter() - t1
        sync_s = 0.0
        if sync:
            t0 = time.perf_counter()
            os.fsync(f.fileno())
            sync_s = time.perf_counter() - t0
    return reorder_s, save_s, sync_s, written


def product_metadata():
    """The fields spectral's compatibility check demands, and nothing else.

    Deliberately not the *input's* header: a raw image is BIL and the product here is
    BIP, so reusing the cube's own metadata would make the writer produce the other
    interleave and quietly change both the cost and the bytes.
    """
    return {"lines": LINES, "samples": SAMPLES, "bands": BANDS,
            "data type": ENVI_TYPE_OF[OUT_DTYPE.str[1:]], "interleave": "bip",
            "byte order": 0, "header offset": 0}


def md5_file(path, chunk=1 << 22):
    """Streaming md5 of a finished product: 1.08 GB is never held whole for a digest."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def fsync_path(path):
    """The harness owns durability, so the flush is measured the same way everywhere."""
    t0 = time.perf_counter()
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return time.perf_counter() - t0


def load_whole(config):
    """Return (array in (lines, samples, bands), seconds spent getting it)."""
    if config == "spectral":
        from spectral.io import envi as envi_io

        t0 = time.perf_counter()
        # read_subregion over the whole file: the library's own windowed read, handed a
        # window as large as the cube. One copy of the window, the file's own dtype, no
        # promotion - the fastest way this library returns the cube, and the same call
        # its chunked rows use, so reader and shape are the only things that differ
        # across rows.
        #
        # The call MassiPipe ships today is read_envi's load() with no dtype: it
        # promotes to float32 and stages the file through array.array().fromfile() and
        # tobytes() first. This cell asks for the file's own dtype instead, so the
        # reader, not the promotion, is what the row measures.
        img = envi_io.open(CUBE + ".hdr", CUBE)
        cube = img.read_subregion((0, LINES), (0, SAMPLES))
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
        # without complaint and returns the wrong numbers on a wrong offset or byte
        # order.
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


# --------------------------------------------------------------------------- #
# The windowed shape: the same product, computed one window at a time
# --------------------------------------------------------------------------- #
# A stage that holds the whole cube holds it three times over - the array the reader
# returns, the result it computes, and whatever the writer copies. A windowed stage
# holds the window and the buffer it writes from, so the reader's job changes from
# "return the cube" to "fill this window", and each library does that its own way.
#
# Only the block writer is available in this shape, because there is no whole array to
# hand a library writer. That is a property of the shape and not a choice, so the
# windowed rows are a reader comparison with the writer held fixed.


class Window:
    """One window of the cube, computed straight into a band-first output buffer.

    `read` and `compute` are timed as the phases they are, so a reader that has no
    read of its own - a memory map - reports no read time rather than a fake one.
    """

    def open(self, chunk):
        raise NotImplementedError

    def read(self, y, n):
        raise NotImplementedError

    def compute(self, y, n, out):
        raise NotImplementedError

    def close(self):
        pass


class RasterioWindow(Window):
    """read(window=...) into a reused buffer: the library's own windowed call."""

    def __init__(self):
        self.src = None
        self.buf = None
        self.Window = None

    def open(self, chunk):
        import rasterio
        from rasterio.windows import Window as _Window

        self.Window = _Window
        self.src = rasterio.open(CUBE)
        self.buf = np.empty((BANDS, chunk, SAMPLES), DTYPE)

    def read(self, y, n):
        self.src.read(window=self.Window(0, y, SAMPLES, n), out=self.buf[:, :n, :])

    def compute(self, y, n, out):
        np.add(self.buf[:, :n, :], 1, out=out[:, :n, :])

    def close(self):
        self.src.close()


class SpectralWindow(Window):
    """read_subregion: the library's windowed read, one copy of the window.

    BilFile.read_subregion takes its memmap branch and returns np.array() of just
    that window, transposed to (lines, samples, bands). It does not promote the dtype
    the way load() does - the promotion in load() is a cast to ImageArray.format, and
    this path never touches it - and it copies the window once, where load() stages
    the whole file through array.array().fromfile(), copies that, and then read_envi
    copies again. This file has no scale factor, which is the one case where the
    subregion read would divide and hand back float.
    """

    def __init__(self):
        self.img = None
        self.win = None

    def open(self, chunk):
        from spectral.io import envi as envi_io

        self.img = envi_io.open(CUBE + ".hdr", CUBE)

    def read(self, y, n):
        self.win = self.img.read_subregion((y, y + n), (0, SAMPLES))
        # spectral's subregion read returns (lines, samples, bands) on this reader's
        # memmap branch; a version that returned another order would be transposed
        # into the product silently, so the shape is checked rather than assumed
        if self.win.shape != (n, SAMPLES, BANDS):
            raise RuntimeError(f"spectral window is {self.win.shape}, wanted "
                               f"{(n, SAMPLES, BANDS)}")

    def compute(self, y, n, out):
        np.add(self.win.transpose(2, 0, 1), 1, out=out[:, :n, :])
        self.win = None


class MemmapWindow(Window):
    """A map has no read to window: the window is a slice, so the read is a touch.

    A map cannot copy the window - not copying is the point - so the only work a read
    phase can do here is the one no other reader has to ask for: make the window's
    pages resident. `read` therefore touches one value per page of the window and
    times that, which faults the same pages a copying reader's window copy would, and
    leaves the arithmetic to run on resident pages.

    Without this the map is the only reader with no read phase: its fault time lands
    inside its compute, and the table cannot say what the map's read cost against the
    others'. It also changes the access pattern the kernel sees - the touch walks the
    window in file order, where the arithmetic walks it in product order - so this row
    measures a map whose pages are brought in densely, not one that faults element by
    element.
    """

    def __init__(self):
        self.view = None
        self.flat = None

    def open(self, chunk):
        self.flat = np.memmap(CUBE, dtype=DTYPE, mode="r", offset=OFFSET,
                              shape=(LINES * SAMPLES * BANDS,))
        disk = {"bip": (LINES, SAMPLES, BANDS), "bil": (LINES, BANDS, SAMPLES),
                "bsq": (BANDS, LINES, SAMPLES)}[INTERLEAVE]
        order = {"bip": (0, 1, 2), "bil": (0, 2, 1), "bsq": (1, 2, 0)}[INTERLEAVE]
        self.view = self.flat.reshape(disk).transpose(order)

    def read(self, y, n):
        first = y * SAMPLES * BANDS
        last = (y + n) * SAMPLES * BANDS
        # on the flat map, not the transposed view: a strided slice of the view would
        # fault the same pages but walk them in product order, which is the thing this
        # phase is meant to isolate from
        self.flat[first:last:PAGE // ITEMSIZE].sum()

    def compute(self, y, n, out):
        np.add(self.view[y:y + n].transpose(2, 0, 1), 1, out=out[:, :n, :])


WINDOW_READERS = {"rasterio": RasterioWindow, "spectral": SpectralWindow,
                  "memmap": MemmapWindow}


def window_reader(config):
    """The reader half of a windowed configuration name, e.g. `memmap` of `memmap-64`."""
    base = config.split("-")[0]
    if base not in WINDOW_READERS:
        raise SystemExit(f"no windowed reader for {config}")
    return WINDOW_READERS[base]()


def run_cell(config, cache, rep):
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
    anon_sampler_n = 0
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

        # A whole-cube writer can allocate and free the whole cube inside this one
        # call - spectral's save_image makes a bytes copy of the product - so the
        # boundary samples above cannot see it: sampled only at the boundary, that
        # gigabyte would be charged to the file's pages, which is where the memory
        # figure says the kernel's pages are. Follow RssAnon while the writer runs.
        sampler = AnonSampler(base_anon)
        sampler.start()
        reorder_s, save_s, sync_s, written = write_bip(dst, lambda y, n: result[y:y + n])
        sampled = sampler.stop()
        anon_sampler_n = sampler.samples
        # a sampler that never ran would leave the boundary value in place of the
        # writer's peak, which is the one number this sampler exists to get right
        if anon_sampler_n == 0:
            raise RuntimeError("the anonymous-memory sampler recorded no samples")
        if sampled is not None:
            anon_peak = sampled if anon_peak is None else max(anon_peak, sampled)
        t_setup = time.perf_counter()
        write_header(dst)
        setup_s += time.perf_counter() - t_setup

    else:
        chunk = int(config.split("-")[1])
        reader = window_reader(config)
        read_s = compute_s = save_s = reorder_s = 0.0
        written = 0
        # A windowed reader never holds the cube, so there is no load boundary to
        # measure: null, not zero, or the memory chart would show a bar of 0 GB and
        # a reader would take that for a measurement.
        peak_array = None
        file_after_load = None

        # Setup is the harness, not the pipeline: the reader's own buffer, the output
        # buffer, the input handle, the output file. Timed separately so the stage is
        # exactly the phases a reader can see.
        t_setup = time.perf_counter()
        reader.open(chunk)
        out_buf = np.empty((BANDS, min(chunk, LINES), SAMPLES), DTYPE)
        f = open(dst, "wb")
        setup_s += time.perf_counter() - t_setup

        # The sampler runs around the loop, not just at its end, because the window a
        # reader copies lives only inside one iteration: sampled at the boundary it is
        # already freed, and a gigabyte of the reader's own memory would be counted as
        # the input file's pages instead. That was wrong by 1.08 GB on the single-window
        # spectral row before this.
        sampler = AnonSampler(base_anon)
        sampler.start()
        for y in range(0, LINES, chunk):
            n = min(chunk, LINES - y)
            t0 = time.perf_counter()
            reader.read(y, n)
            read_s += time.perf_counter() - t0

            t0 = time.perf_counter()
            reader.compute(y, n, out_buf)
            compute_s += time.perf_counter() - t0

            # band-first buffer -> BIP blocks on disk: the same conversion, at the
            # same point, as the whole-cube rows do in write_bip, so the product is
            # BIP from the same stage of the pipeline in every configuration
            for off in range(0, n, BLOCK):
                m = min(BLOCK, n - off)
                t0 = time.perf_counter()
                arr = np.ascontiguousarray(
                    out_buf[:, off:off + m, :].transpose(1, 2, 0), dtype=OUT_DTYPE)
                reorder_s += time.perf_counter() - t0
                t0 = time.perf_counter()
                f.write(arr)
                save_s += time.perf_counter() - t0
                written += arr.nbytes

        t_setup = time.perf_counter()
        # VmHWM is a running high-water mark, so sampling it once after the loop gives
        # the same answer as sampling it every window - and sampling it per window
        # (a /proc read, and smaps_rollup for the anonymous split) was 1.3 s of
        # harness work landing inside the stage.
        peak_array = mb("VmHWM:") - base
        anon_peak = anon_peak_of(base_anon, sampler.stop())
        anon_sampler_n = sampler.samples
        f.close()
        reader.close()
        write_header(dst)
        setup_s += time.perf_counter() - t_setup

        t0 = time.perf_counter()
        fsync_path(dst)
        sync_s = time.perf_counter() - t0
        load_s = read_s

    # after the phases, charged to setup: every cell proves it wrote the same bytes,
    # and comparing the digests across rows is what makes the writers comparable
    t_setup = time.perf_counter()
    md5 = md5_file(dst)
    setup_s += time.perf_counter() - t_setup

    t_end = time.perf_counter()
    peak_stage = mb("VmHWM:") - base
    anon_peak = anon_peak_of(base_anon, anon_peak)
    wall_s = t_end - t_start
    # The stage is what the phases did: the wall clock minus the harness that ran
    # inside the same window. `unaccounted_s` is what is left - Python bookkeeping
    # between phases - and it is recorded per row so the figure never has to guess at
    # a remainder, and so a check can prove there is no phantom rest.
    total_s = wall_s - setup_s
    # every row uses the block writer, so its reorder phase is always measured
    phases_s = load_s + compute_s + (reorder_s or 0.0) + save_s + sync_s

    for path in (dst, dst + ".hdr"):
        if os.path.exists(path):
            os.remove(path)

    return dict(
        config=config, cache=cache, rep=rep, md5=md5,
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
        reorder_s=None if reorder_s is None else round(reorder_s, 3),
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
        # A split is only a split if the anonymous peak is inside the resident one.
        # It can read a tenth of a megabyte over - VmHWM and RssAnon are sampled at
        # different instants - and the clamp below would then hide an over-report as
        # a clean zero, so the row says which it was instead.
        split_ok=None if anon_peak is None else anon_peak <= peak_stage + 1.0,
        anon_sampler_n=anon_sampler_n,
        anon_after_load_mb=None if anon_after_load is None else round(anon_after_load, 1),
        file_backed_mb=None if anon_peak is None else round(max(0.0, peak_stage - anon_peak), 1),
    )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "cell":
        rep = int(sys.argv[4]) if len(sys.argv) > 4 else 0
        print(json.dumps(run_cell(sys.argv[2], sys.argv[3], rep)))
    else:
        raise SystemExit("usage: bench_stage.py cell CONFIG CACHE REP")
