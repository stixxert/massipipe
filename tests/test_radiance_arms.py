"""Tests for the radiance converters: the three the package ships, and the two arms
that exist only for the measurement, under ``scripts/``.

Every one of them must compute what the reference computes. The shipped three are the
point of the branch, and an arm that differs from the reference would make experiment B
compare two different computations rather than two implementations of one.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from radiance_arms import (  # noqa: E402
    NumpyBlockwiseThreadedRadianceConverter,
    NumpyOptimisedThreadedRadianceConverter,
)

from massipipe.radiance import _np_common  # noqa: E402


@pytest.mark.parametrize("base", [NumpyOptimisedThreadedRadianceConverter,
                                  NumpyBlockwiseThreadedRadianceConverter])
@pytest.mark.parametrize("raw_dtype", [np.uint16, np.float32])
def test_threaded_conversion_matches_reference(base, raw_dtype):
    """130 lines is more than one block: a single-block case would pass even if
    the loop wrote every block to the same place."""
    rng = np.random.default_rng(7)
    raw_image = rng.integers(0, 4096, size=(130, 6, 5)).astype(raw_dtype)
    original = raw_image.copy()
    dark_frame = rng.random((1, 6, 5)).astype(np.float32)
    rad_conv_frame = rng.random((1, 6, 5)).astype(np.float32)

    expected = _np_common(
        raw_image,
        dark_frame,
        rad_conv_frame,
        set_saturated_pixels_to_zero=True,
        saturation_value=4095,
    )

    class StubThreaded(base):
        # The conversion itself is what is under test, not the calibration file.
        def __init__(self):
            self.dark_frame = dark_frame
            self.rad_conv_frame = rad_conv_frame
            self.set_saturated_pixels_to_zero = True
            self.saturation_value = 4095
            self.workers = 3

        def prepare_calibration_data(self, raw_image_metadata):
            return self.dark_frame, self.rad_conv_frame

    threaded = StubThreaded().convert_raw_image_to_radiance(raw_image, {})
    np.testing.assert_array_equal(threaded, expected)
    np.testing.assert_array_equal(raw_image, original)


@pytest.mark.parametrize("converter", [
    pytest.param("NumpyOptimisedRadianceConverter", id="numpy-opt"),
    pytest.param("NumbaOptimisedRadianceConverter", id="numba"),
    pytest.param("NumbaOptimisedParallelRadianceConverter", id="numba-parallel"),
])
@pytest.mark.parametrize("raw_dtype", [np.uint16, np.float32])
def test_shipped_conversion_matches_reference(converter, raw_dtype, monkeypatch):
    """The three converters the package ships must compute what the reference computes.

    They are the point of the branch, so the check belongs in the suite rather than
    only in the benchmark: it compares each one with the reference's own expression.
    """
    import massipipe.radiance as radiance_module

    rng = np.random.default_rng(11)
    raw_image = rng.integers(0, 4096, size=(40, 6, 5)).astype(raw_dtype)
    raw_image[3, 0, 2] = 4095          # one saturated pixel zeroes that whole spectrum
    original = raw_image.copy()
    dark_frame = rng.random((1, 6, 5)).astype(np.float32)
    rad_conv_frame = rng.random((1, 6, 5)).astype(np.float32)

    expected = _np_common(
        raw_image,
        dark_frame,
        rad_conv_frame,
        set_saturated_pixels_to_zero=True,
        saturation_value=4095,
    )

    # The conversion is under test, not the calibration file it would read. The three
    # shipped converters reach their parent's calibration reader through `super()`, so
    # the reader is replaced on the base class rather than on the instance.
    monkeypatch.setattr(radiance_module.RadianceConverter, "prepare_calibration_data",
                        lambda self, metadata: (dark_frame, rad_conv_frame))
    instance = object.__new__(getattr(radiance_module, converter))
    instance.dark_frame = dark_frame
    instance.rad_conv_frame = rad_conv_frame
    instance.set_saturated_pixels_to_zero = True
    instance.saturation_value = 4095

    converted = instance.convert_raw_image_to_radiance(raw_image, {})
    np.testing.assert_array_equal(converted, expected)
    np.testing.assert_array_equal(raw_image, original)
