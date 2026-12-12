"""Radiance converters that exist only for the measurement.

Nothing here is used by the pipeline. `NumpyOptimisedThreadedRadianceConverter`
is the controlled thread arm: it uses the same whole-cube float32 buffer and the
same uint16 cast as `NumpyOptimisedRadianceConverter`, and only the loop over
line ranges is handed to a thread pool. `NumpyBlockwiseThreadedRadianceConverter`
is the older block-per-call design, kept for the block/pool probes; it is a
different allocation method and is not the arm Experiment B reports.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Union

import numpy as np
from numpy.typing import NDArray

from massipipe.radiance import RadianceConverter, _np_common
from massipipe.timing import profiled

#: Blocks per worker, so an uneven machine still balances out.
NUMPY_BLOCKS_PER_WORKER = 4


def threaded_convert_shared(
    raw_image: NDArray,
    dark_frame: NDArray,
    rad_conv_frame: NDArray,
    set_saturated_pixels_to_zero: bool,
    saturation_value: float,
    workers: Union[int, None] = None,
) -> NDArray:
    """The optimised arithmetic in one shared float32 cube, split over threads.

    This is the controlled thread arm: the allocation is exactly the optimised
    arm's (one full float32 cube, then one full uint16 output). Only the loop
    over line ranges changes, so a difference from `NumpyOptimisedRadianceConverter`
    is a difference made by threads, not by a different working set.
    """
    workers = workers or (os.cpu_count() or 1)
    lines = raw_image.shape[0]
    out = np.empty(raw_image.shape, dtype=np.float32)
    block = max(1, lines // (workers * NUMPY_BLOCKS_PER_WORKER))
    spans = [(lo, min(lo + block, lines)) for lo in range(0, lines, block)]

    def convert(span: tuple[int, int]) -> None:
        lo, hi = span
        chunk = out[lo:hi]
        np.subtract(raw_image[lo:hi], dark_frame, out=chunk)
        chunk *= rad_conv_frame
        np.maximum(chunk, 0, out=chunk)
        if set_saturated_pixels_to_zero:
            chunk[np.any(raw_image[lo:hi] >= saturation_value, axis=2)] = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(convert, spans))

    return out.astype(np.uint16)


class ThreadedSharedConverter:
    """The optimised arithmetic in one shared float32 cube, split over a pool that outlives a call.

    Same allocation and same operations as `threaded_convert_shared`; the only
    difference is where the pool lives. It is created when the converter is, so a
    caller can start its threads with a warm-up call before the clock, which is
    what the compiled arms get from their first call. With the pool inside the
    call, thread creation would sit in the measured conversion for this arm and
    outside it for the Numba arm, and the two threaded forms would not be
    comparable.
    """

    def __init__(self, workers: Union[int, None] = None,
                 blocks_per_worker: int = NUMPY_BLOCKS_PER_WORKER) -> None:
        self.workers = workers or (os.cpu_count() or 1)
        self.blocks_per_worker = blocks_per_worker
        self.pool = ThreadPoolExecutor(max_workers=self.workers)

    def __call__(self, raw_image, dark_frame, rad_conv_frame,
                 set_saturated_pixels_to_zero, saturation_value):
        lines = raw_image.shape[0]
        out = np.empty(raw_image.shape, dtype=np.float32)
        block = max(1, lines // (self.workers * self.blocks_per_worker))
        spans = [(lo, min(lo + block, lines)) for lo in range(0, lines, block)]

        def convert(span: tuple[int, int]) -> None:
            lo, hi = span
            chunk = out[lo:hi]
            np.subtract(raw_image[lo:hi], dark_frame, out=chunk)
            chunk *= rad_conv_frame
            np.maximum(chunk, 0, out=chunk)
            if set_saturated_pixels_to_zero:
                chunk[np.any(raw_image[lo:hi] >= saturation_value, axis=2)] = 0

        list(self.pool.map(convert, spans))
        return out.astype(np.uint16)


def threaded_convert(
    raw_image: NDArray,
    dark_frame: NDArray,
    rad_conv_frame: NDArray,
    set_saturated_pixels_to_zero: bool,
    saturation_value: float,
    workers: Union[int, None] = None,
) -> NDArray:
    """The older block-per-call design, kept for the block/pool probes.

    Each call to `_np_common` allocates its own float32 block, so this arm never
    holds a whole float32 cube. That is a different allocation method from the
    optimised arm and is not the controlled thread comparison Experiment B uses.
    """
    workers = workers or (os.cpu_count() or 1)
    lines, samples, bands = raw_image.shape
    radiance_image = np.empty((lines, samples, bands), dtype=np.uint16)
    block = max(1, lines // (workers * NUMPY_BLOCKS_PER_WORKER))
    spans = [(lo, min(lo + block, lines)) for lo in range(0, lines, block)]

    def convert(span: tuple[int, int]) -> None:
        lo, hi = span
        radiance_image[lo:hi] = _np_common(
            raw_image[lo:hi],
            dark_frame,
            rad_conv_frame,
            set_saturated_pixels_to_zero,
            saturation_value,
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(convert, spans))

    return radiance_image

class NumpyOptimisedThreadedRadianceConverter(RadianceConverter):
    """The optimised NumPy arithmetic, with line ranges handed to a thread pool.

    The whole float32 buffer and the uint16 cast are identical to
    `NumpyOptimisedRadianceConverter`; only the loop is parallel. This is the
    controlled thread arm Experiment B reports.
    """

    def __init__(
        self,
        radiance_calibration_file: Union[Path, str],
        set_saturated_pixels_to_zero: Union[bool, None] = True,
        saturation_value: int = 2**12 - 1,
        workers: Union[int, None] = None,
    ):
        super().__init__(
            radiance_calibration_file,
            set_saturated_pixels_to_zero,
            saturation_value,
        )
        self.workers = workers or (os.cpu_count() or 1)

    def prepare(self):
        pass

    @profiled("data_compute")
    def convert_raw_image(self, raw_image: NDArray, **kwargs) -> NDArray:
        return self.convert_raw_image_to_radiance(raw_image, kwargs)

    def convert_raw_image_to_radiance(
        self,
        raw_image: NDArray,
        raw_image_metadata: dict,
    ) -> NDArray:
        dark_frame, rad_conv_frame = self.prepare_calibration_data(raw_image_metadata)
        return threaded_convert_shared(
            raw_image,
            dark_frame,
            rad_conv_frame,
            self.set_saturated_pixels_to_zero,
            self.saturation_value,
            workers=self.workers,
        )


class NumpyBlockwiseThreadedRadianceConverter(NumpyOptimisedThreadedRadianceConverter):
    """The older block-per-call design, kept for the block/pool probes."""

    def convert_raw_image_to_radiance(
        self,
        raw_image: NDArray,
        raw_image_metadata: dict,
    ) -> NDArray:
        dark_frame, rad_conv_frame = self.prepare_calibration_data(raw_image_metadata)
        return threaded_convert(
            raw_image,
            dark_frame,
            rad_conv_frame,
            self.set_saturated_pixels_to_zero,
            self.saturation_value,
            workers=self.workers,
        )
