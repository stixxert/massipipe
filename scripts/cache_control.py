"""Control and certify the page-cache state of the input files.

One definition, used by experiment B (cold at the raw file, per cell) and by
experiment C (cold at the raw file, per run) so the two cannot drift apart.

Three facts this module exists to handle:

* ``POSIX_FADV_DONTNEED`` returns success whether or not it evicted anything, and
  it silently skips any page that is currently mapped by a process (mapcount > 0).
  So a mapping must not be alive while evicting, and the eviction must be checked.
* ``ru_majflt`` is not evidence either: a buffered ``read()`` into a user buffer
  never faults a page, so a completely cold read reports zero major faults.
* The room to check is residency, via ``mincore``: map the file after evicting and
  ask the kernel which of its pages are still in page cache.

Warm is the page cache. Cold is the device. Only ``resident_mb`` can tell them apart.
"""

from __future__ import annotations

import ctypes
import mmap
import os
from pathlib import Path


def resident_mb(path: Path) -> float:
    """How much of `path` is resident in page cache right now, in MB.

    Uses ``mincore`` over a private, writable mapping: ``ACCESS_COPY`` faults in
    the same shared page-cache pages a read-only map would, but unlike the
    read-only map its buffer is writable, which ``ctypes`` requires.
    """
    path = Path(path)
    size = path.stat().st_size
    if size == 0:
        return 0.0
    with path.open("rb") as handle:
        mapping = mmap.mmap(handle.fileno(), size, access=mmap.ACCESS_COPY)
        try:
            page = mmap.PAGESIZE
            npages = (size + page - 1) // page
            vector = (ctypes.c_ubyte * npages)()
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            base = ctypes.c_char.from_buffer(mapping)
            status = libc.mincore(ctypes.c_void_p(ctypes.addressof(base)),
                                  ctypes.c_size_t(size), vector)
            if status != 0:
                raise OSError(ctypes.get_errno(), f"mincore on {path.name}")
            return sum(vector) * page / 2**20
        finally:
            del mapping


def evict(paths) -> int:
    """Drop the clean page cache for each file. Returns how many it acted on.

    Call with no mapping alive for these files, or the pages are pinned and this
    quietly does nothing. On platforms without ``posix_fadvise`` (macOS) it returns
    0 rather than pretending: the equivalent there is ``sudo purge``.
    """
    if not hasattr(os, "posix_fadvise"):
        return 0
    os.sync()
    acted = 0
    for path in paths:
        try:
            descriptor = os.open(path, os.O_RDONLY)
        except OSError:
            continue
        try:
            os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
        else:
            acted += 1
        finally:
            os.close(descriptor)
    return acted


def evict_and_certify(paths) -> dict:
    """Evict these files and report the residency that proves it worked.

    Returns the largest residency left across the files, in MB, and whether that
    is cold enough to call it cold. One megabyte of slack absorbs the metadata a
    directory walk touches; anything near the file size means the eviction failed.
    """
    paths = [Path(p) for p in paths]
    before = {p: resident_mb(p) for p in paths if p.exists()}
    acted = evict(paths)
    after = {p: resident_mb(p) for p in paths if p.exists()}
    worst = max(after.values(), default=0.0)
    largest = max((p.stat().st_size / 2**20 for p in paths if p.exists()), default=0.0)
    return {
        "files": acted,
        "resident_before_mb": round(max(before.values(), default=0.0), 1),
        "resident_after_mb": round(worst, 1),
        "largest_file_mb": round(largest, 1),
        "cold": worst < max(1.0, 0.01 * largest),
    }


def dataset_inputs(dataset_dir: Path, calibration_dir: Path | None = None) -> list[Path]:
    """The files a run reads from the outside world: raw inputs and calibration.

    Products from earlier runs are excluded on purpose. They are overwritten by
    every run, so their cache state cannot change what is measured, and walking
    them would take longer than the measurement itself on a 20-image dataset.
    """
    roots = [Path(dataset_dir)]
    if calibration_dir:
        roots.append(Path(calibration_dir))

    inputs: list[Path] = []
    for root in roots:
        if root.is_file():
            inputs.append(root)
            continue
        for pattern in ("0_raw/**/*", "calibration/**/*", "calibration/*"):
            inputs.extend(sorted(p for p in root.glob(pattern) if p.is_file()))
    seen, unique = set(), []
    for path in inputs:
        if path not in seen:
            seen.add(path)
            unique.append(path)
    return unique
