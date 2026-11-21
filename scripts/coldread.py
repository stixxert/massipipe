"""Read one cube warm and cold, to show what the page cache is doing.

    python scripts/coldread.py cube_u16_bip [--data ~/hsibench-data]

Warm is the page cache. Cold is the device: the file is evicted with
``posix_fadvise(POSIX_FADV_DONTNEED)`` and the eviction is *certified* with
``mincore`` before the timed read, because a cold claim that is not verified is
worth nothing. Linux only, which is the point - macOS has no ``posix_fadvise``.
"""

from __future__ import annotations

import argparse
import ctypes
import mmap
import os
import sys
import time

import numpy as np

PAGE = 4096
SAMPLES, BANDS = 900, 300


def resident_mb(path: str) -> float:
    """Resident file pages, via mincore - the vmtouch trick."""
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    handle = os.open(path, os.O_RDONLY)
    try:
        size = os.fstat(handle).st_size
        # ACCESS_COPY: a private mapping is writable from Python's side, which
        # from_buffer() needs, and still faults in the shared page cache pages.
        buffer = mmap.mmap(handle, size, access=mmap.ACCESS_COPY)
        try:
            pages = (size + PAGE - 1) // PAGE
            vector = (ctypes.c_ubyte * pages)()
            address = ctypes.addressof(ctypes.c_char.from_buffer(buffer))
            if libc.mincore(ctypes.c_void_p(address), ctypes.c_size_t(size), vector) != 0:
                raise OSError(ctypes.get_errno(), "mincore")
            return sum(1 for page in vector if page & 1) * PAGE / 2**20
        finally:
            buffer.close()
    finally:
        os.close(handle)


def evict(path: str) -> None:
    """Flush dirty pages, then drop the file's clean pages from the cache."""
    os.sync()
    handle = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(handle, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(handle)


def read(path: str, shape: tuple[int, ...], dtype: np.dtype) -> float:
    """Touch every line of the cube through a memory map, and time it."""
    view = np.memmap(path, dtype=dtype, mode="r", shape=shape)
    start = time.perf_counter()
    for line in range(shape[0]):
        view[line].sum()
    return time.perf_counter() - start


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cube", help="cube name inside the data directory")
    parser.add_argument("--data", default=os.path.expanduser("~/hsibench-data"))
    args = parser.parse_args(argv)

    path = os.path.join(args.data, args.cube)
    size = os.path.getsize(path)
    dtype = np.dtype("<u2") if "u16" in args.cube else np.dtype("<f4")
    lines = size // (dtype.itemsize * SAMPLES * BANDS)
    shape = (lines, SAMPLES, BANDS)

    warm = [read(path, shape, dtype) for _ in range(2)]
    evict(path)
    cold_resident = resident_mb(path)
    cold = read(path, shape, dtype)

    print(f"{args.cube}: {size / 2**20:.0f} MiB, shape {shape}")
    print(f"  warm read   {warm[0]:.3f} s, {warm[1]:.3f} s")
    print(f"  resident after eviction: {cold_resident:.1f} MiB")
    print(f"  cold read   {cold:.3f} s  ({size / 2**20 / cold:.0f} MiB/s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
