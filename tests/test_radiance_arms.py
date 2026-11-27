"""Tests for the benchmark-only radiance arms under ``scripts/``.

These converters are not part of the shipped library; their correctness still
matters, because an arm that does not match the reference would make the
measurement compare two different computations.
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
