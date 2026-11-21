import numpy as np
import pytest

import massipipe
from massipipe.radiance import (
    NumpyOptimisedThreadedRadianceConverter,
    _np_common_block,
    RadianceCalibrationDataset,
    _njit_noparallel,
    _njit_parallel,
    _np_common,
)


def test_radiance_calibration_dataset(example_dataset_dir, rad_cal_file_path):
    rad_cal_dataset = RadianceCalibrationDataset(rad_cal_file_path)
    dark_frame, _, _, dark_gain, dark_shutter = rad_cal_dataset.get_closest_dark_frame(
        gain=15, shutter=9.274
    )
    assert (dark_gain == 15) and (dark_shutter == 5)
    assert dark_frame.shape == (1, 900, 600)
    assert dark_frame[0, 400, 300] == 1
    rad_conv_frame, _, _ = rad_cal_dataset.get_rad_conv_frame()
    assert rad_conv_frame.shape == (1, 900, 600)
    assert rad_conv_frame[0, 400, 300] == pytest.approx(10.337038)


def test_radiance_converter(rad_cal_file_path, example_raw_image):
    radiance_converter = massipipe.RadianceConverter(rad_cal_file_path)
    raw_image, raw_wl, raw_meta = example_raw_image
    rad_image = radiance_converter.convert_raw_image_to_radiance(raw_image, raw_meta)
    assert rad_image[10, 300, 100] == 441


@pytest.mark.parametrize(
    ("converter", "raw_dtype"),
    [
        (_np_common, np.uint16),
        (_np_common, np.float32),
        (_njit_noparallel, np.float32),
        (_njit_parallel, np.float32),
        # A Pika L writes uint16, and that is the path where a float64
        # intermediate rounds differently from NumPy's float32 (see below)
        (_njit_noparallel, np.uint16),
        (_njit_parallel, np.uint16),
    ],
)
def test_optimized_radiance_kernels_match_reference(converter, raw_dtype):
    raw_image = np.array([[[1, 4, 5], [8, 5, 2], [7, 10, 1]]], dtype=raw_dtype)
    original_raw_image = raw_image.copy()
    dark_frame = np.array(
        [[[2.0, 1.0, 3.0], [0.0, 0.0, 0.0], [1.0, 1.0, 0.0]]],
        dtype=np.float32,
    )
    rad_conv_frame = np.array(
        [[[2.0, 3.0, 4.0], [0.5, 1.5, 2.0], [2.0, 2.0, 2.0]]],
        dtype=np.float32,
    )

    expected = (raw_image - dark_frame) * rad_conv_frame
    expected[expected < 0] = 0
    expected[np.any(raw_image >= 10, axis=2)] = 0
    expected = expected.astype(np.uint16)

    actual = converter(
        raw_image,
        dark_frame,
        rad_conv_frame,
        set_saturated_pixels_to_zero=True,
        saturation_value=10,
    )

    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(raw_image, original_raw_image)


@pytest.mark.parametrize("raw_dtype", [np.uint16, np.float32])
def test_block_and_threaded_conversion_match_reference(raw_dtype):
    """The block loop, and the thread pool over it, must be the reference exactly.

    130 lines is deliberately more than one 64-line block: a single-block case would
    pass even if the loop wrote every block to the same place.
    """
    rng = np.random.default_rng(7)
    raw_image = rng.integers(0, 4096, size=(130, 6, 5)).astype(raw_dtype)
    original = raw_image.copy()
    dark_frame = rng.random((1, 6, 5)).astype(np.float32)
    rad_conv_frame = rng.random((1, 6, 5)).astype(np.float32)

    expected = _np_common(raw_image, dark_frame, rad_conv_frame,
                          set_saturated_pixels_to_zero=True, saturation_value=4095)
    blocked = _np_common_block(raw_image, dark_frame, rad_conv_frame,
                              set_saturated_pixels_to_zero=True,
                              saturation_value=4095)
    np.testing.assert_array_equal(blocked, expected)

    class StubThreaded(NumpyOptimisedThreadedRadianceConverter):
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


def test_radiance_converter_file_api(example_dataset_dir, rad_cal_file_path, tmp_path):
    raw_path = (
        example_dataset_dir
        / "0_raw"
        / "OlbergholmenS1-5"
        / "OlbergholmenS1_Pika_L_5.bil.hdr"
    )
    radiance_path = tmp_path / "radiance.bip.hdr"

    radiance_converter = massipipe.RadianceConverter(rad_cal_file_path)
    radiance_converter.convert_raw_file_to_radiance(raw_path, radiance_path)

    radiance_image, _, _ = massipipe.read_envi(radiance_path)
    assert radiance_image[10, 300, 100] == 441


def test_imu_data_parser(example_times_lcf_path):
    pass


def test_image_flight_metadata(example_times_lcf_path):
    pass


def test_irradiance_converter(irrad_cal_file_path, example_raw_spec):
    irrad_converter = massipipe.IrradianceConverter(irrad_cal_file_path)
    raw_spec, _, raw_spec_meta = example_raw_spec
    irrad_spec = irrad_converter.convert_raw_spectrum_to_irradiance(raw_spec, raw_spec_meta)
    # assert np.all(irrad_spec < 1.0) # Not true if including all bands (wl < 360 nm)
    np.testing.assert_allclose(irrad_spec.squeeze()[500], 0.74095922)


@pytest.mark.parametrize(
    "converter",
    [_np_common, _njit_noparallel, _njit_parallel],
)
def test_radiance_kernels_agree_on_truncation_boundaries(converter):
    """(raw - dark) * frame can land a hair under an integer in float64.

    NumPy computes this product in float32, where it rounds up to exactly
    30.0 and truncates to 30; the same product in float64 is 29.99999985 and
    truncates to 29. The kernels must follow NumPy, or the numba converters
    silently differ from the reference by one microflick on a handful of
    pixels per image.

    Values found by sweeping raw/dark/frame, not invented.
    """
    raw_image = np.array([[[3787]]], dtype=np.uint16)
    dark_frame = np.array([[[40.0]]], dtype=np.float32)
    rad_conv_frame = np.array([[[0.008006405]]], dtype=np.float32)

    result = converter(
        raw_image,
        dark_frame,
        rad_conv_frame,
        set_saturated_pixels_to_zero=True,
        saturation_value=2**12 - 1,
    )

    expected = (raw_image - dark_frame) * rad_conv_frame
    expected = expected.astype(np.uint16)
    assert result[0, 0, 0] == expected[0, 0, 0] == 30
