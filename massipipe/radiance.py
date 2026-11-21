"""
Radiance conversion for hyperspectral images.

This module contains classes and methods for converting raw hyperspectral images
to radiance using calibration data from Resonon hyperspectral cameras.

Classes:
--------
- RadianceCalibrationDataset: Handle radiance calibration data.
- RadianceConverter: Convert raw hyperspectral images to radiance.

"""

# Imports
import logging
import os
import zipfile
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal, Protocol, Union

import numpy as np
from numba import njit
from numba.misc.special import prange
from numpy.typing import NDArray

import massipipe.utils as mpu
from massipipe.timing import profiled

# Get logger
logger = logging.getLogger(__name__)


#: Lines per block in the block-wise (threaded) NumPy radiance conversion. 64 lines is
#: 69 MB of float32 on a Pika-L image: large enough to amortise the call, small enough
#: that the intermediate is a buffer rather than a cube.
_NUMPY_BLOCK_LINES = 64

#: Blocks per worker in the threaded converter, so an uneven machine still balances out.
_NUMPY_BLOCKS_PER_WORKER = 4


class RadianceCalibrationDataset:
    """A radiance calibration dataset for Resonon hyperspectral cameras.

    Attributes
    ----------
    calibration_file: Path
        Path to Imager Calibration Pack (*.icp) file.
    calibration_dir: Path
        Folder into which all the data in the calibration_file
        is put (unzipped).
    gain_file_path: Path
        Path to "gain file", i.e. ENVI file with "gain spectra",
        per-wavelength values for converting from raw (digital numbers)
        data to radiance data (in physical units).
    dark_frame_paths: list[Path]
        List of paths to "dark frames", i.e. files with a single line / spectrum
        taken with no light incident on the sensor, taken with different gain
        and shutter values.

    Methods
    -------
    get_rad_conv_frame():
        Returns radiance conversion frame, shape (n_samples, n_channels).
    get_closest_dark_frame(gain, shutter):
        Returns dark frame which best matches given gain and shutter values.

    """

    def __init__(
        self,
        calibration_file: Union[Path, str],
        calibration_dir_name: str = "radiance_calibration_frames",
    ):
        """Un-zip calibration file and create radiance calibration dataset.

        Parameters
        ----------
        calibration_file: Union[Path, str]
            Path to *.icp Resonon "Imager Calibration Pack" file.
        calibration_dir_name: str
            Name of subdirectory into which calibration frames are unzipped.

        Raises
        ------
        zipfile.BadZipFile:
            If given *.icp file is not a valid zip file.

        """
        # Register image calibration "pack" (*.icp) and check that it exists
        self.calibration_file = Path(calibration_file)
        if not self.calibration_file.exists():
            raise FileNotFoundError(f"Calibration file {self.calibration_file} does not exist.")

        # Unzip into same directory
        self.calibration_dir = self.calibration_file.parent / calibration_dir_name
        self.calibration_dir.mkdir(exist_ok=True)
        self._unzip_calibration_file()

        # Register (single) gain curve file and multiple dark frame files
        self.gain_file_path = self.calibration_dir / "gain.bip.hdr"
        if not self.gain_file_path.exists():
            raise FileNotFoundError(f"Gain file {self.gain_file_path} does not exist.")
        self.dark_frame_paths = list(self.calibration_dir.glob("offset*gain*shutter.bip.hdr"))

        # Get dark frame gain and shutter info from filenames
        self._get_dark_frames_gain_shutter()

        # Sort gain/shutter values and corresponding filenames
        self._sort_dark_frame_gains_shutters_paths()

    def _unzip_calibration_file(self, unzip_into_nonempty_dir: bool = False) -> None:
        """Unzip *.icp file (which is a zip file).

        Parameters
        ----------
        unzip_into_nonempty_dir : bool, optional
            Whether to unzip into a non-empty directory.
        """
        if not unzip_into_nonempty_dir and any(list(self.calibration_dir.iterdir())):
            logger.info(f"Non-empty calibration directory {self.calibration_dir}")
            logger.info("Assuming calibration file already unzipped.")
            return
        try:
            with zipfile.ZipFile(self.calibration_file, mode="r") as zip_file:
                for filename in zip_file.namelist():
                    zip_file.extract(filename, self.calibration_dir)
        except zipfile.BadZipFile:
            logger.error(f"File {self.calibration_file} is not a valid ZIP file.", exc_info=True)
            raise
        except Exception as e:
            logger.error(
                f"Unexpected error when extracting calibration file {self.calibration_file}",
                exc_info=True,
            )
            raise

    def _get_dark_frames_gain_shutter(self) -> None:
        """Extract and save gain and shutter values for each dark frame."""
        # Example dark frame pattern:
        # offset_600bands_4095ceiling_5gain_900samples_75shutter.bip.hdr
        dark_frame_gains = []
        dark_frame_shutters = []
        for dark_frame_path in self.dark_frame_paths:
            # Strip file extensions, split on underscores, keep gain and shutter info
            _, _, _, gain_str, _, shutter_str = dark_frame_path.name.split(".")[0].split("_")
            dark_frame_gains.append(int(gain_str[:-4]))
            dark_frame_shutters.append(int(shutter_str[:-7]))
        # Save as NumPy arrays
        self._dark_frame_gains = np.array(dark_frame_gains, dtype=float)
        self._dark_frame_shutters = np.array(dark_frame_shutters, dtype=float)

    def _sort_dark_frame_gains_shutters_paths(self) -> None:
        """Sort gain/shutter values and corresponding file names."""
        gain_shutter_path_sorted = sorted(
            zip(self._dark_frame_gains, self._dark_frame_shutters, self.dark_frame_paths)
        )
        self._dark_frame_gains = np.array([gain for gain, _, _ in gain_shutter_path_sorted])
        self._dark_frame_shutters = np.array(
            [shutter for _, shutter, _ in gain_shutter_path_sorted]
        )
        self.dark_frame_paths = [path for _, _, path in gain_shutter_path_sorted]

    def _get_closest_dark_frame_path(
        self, gain: Union[int, float], shutter: Union[int, float]
    ) -> tuple[Path, float, float]:
        """Search for dark frame with best matching gain and shutter values."""
        # First search for files with closest matching gain
        candidate_gains = np.unique(self._dark_frame_gains)
        closest_gain = candidate_gains[np.argmin(abs(candidate_gains - gain))]

        # Then search (in subset) for single file with closest matching shutter
        candidate_shutters = np.unique(
            self._dark_frame_shutters[self._dark_frame_gains == closest_gain]
        )
        closest_shutter = self._dark_frame_shutters[np.argmin(abs(candidate_shutters - shutter))]

        # Return best match
        best_match_mask = (self._dark_frame_gains == closest_gain) & (
            self._dark_frame_shutters == closest_shutter
        )
        best_match_ind = np.nonzero(best_match_mask)[0]
        if len(best_match_ind) != 1:
            raise ValueError("There should only be a single best match for dark frame.")
        return self.dark_frame_paths[best_match_ind[0]], closest_gain, closest_shutter

    def get_closest_dark_frame(
        self, gain: Union[int, float], shutter: Union[int, float]
    ) -> tuple[NDArray, NDArray, dict, float, float]:
        """Get dark frame which most closely matches given gain and shutter values.

        Parameters
        ----------
        gain : Union[int, float]
            Gain value used for search, typically gain value of image that should
            be converted from raw to radiance. Values follow Resonon convention
            used in header files (logarithmic values, 20 log10).
        shutter : Union[int, float]
            Shutter value used for search, typically shutter value of image that should
            be converted from raw to radiance. Values follow Resonon convention
            used in header files (unit: milliseconds).

        Returns
        -------
        frame: NDArray
            Single dark frame, shape (1, n_samples, n_channels).
        wl: NDArray
            Vector of wavelengths for each spectral channel (nanometers).
        metadata: dict
            Metadata from ENVI header, formatted as dictionary.
        closest_gain: float
            Gain value for closest match among available dark frames.
        closest_shutter: float
            Shutter value for closest match among available dark frames.
        """
        closest_file, closest_gain, closest_shutter = self._get_closest_dark_frame_path(
            gain=gain, shutter=shutter
        )
        frame, wl, metadata = mpu.read_envi(closest_file)
        return frame, wl, metadata, closest_gain, closest_shutter

    def get_rad_conv_frame(self) -> tuple[NDArray, NDArray, dict]:
        """Read and return radiance conversion curve ("gain" file).

        Returns
        -------
        frame: NDArray
            Radiance conversion frame, shape (1, n_samples, n_channels).
        wl: NDArray
            Vector of wavelengths for each spectral channel (nanometers).
        metadata: dict
            Metadata from ENVI header, formatted as dictionary.

        """
        return mpu.read_envi(self.gain_file_path)

class IRadianceConverter(Protocol):

    # TODO: Find out what calibration data can be reused across images
    def prepare(self):
        ...

    def convert_raw_image(self, raw_image: NDArray, **kwargs) -> NDArray:
        ...

@dataclass(frozen=True)
class Radiance:
    radiance_converter: IRadianceConverter

    # TODO: currently only for ENVI
    @profiled("radiance")
    def convert_raw_file(
        self,
        raw_header: os.PathLike[str],
        radiance_header: os.PathLike[str],
        interleave: Literal["bip", "bil", "bsq"] = "bip",
    ) -> None:
        """Read raw image file, convert to radiance, and save to file.

        Parameters
        ----------
        raw_header: Path | str
            Path to raw hyperspectral image acquired with Resonon Pika L camera.
        radiance_header: Path | str
            Path to save converted radiance image to.
            The name of the header file should match the 'interleave' argument
            (default: bip), e.g. 'radiance_image.bip.hdr'.
        interleave: str, {'bip','bil','bsq'}, default 'bip'
            String indicating how binary image file is organized.
            See spectral.io.envi.save_image().

        Notes
        -----
        The radiance image is saved with the same metadata as the raw image.
        """
        raw_image, _, metadata = mpu.read_envi(Path(raw_header))


        radiance_image = self.radiance_converter.convert_raw_image(raw_image, **metadata)

        mpu.save_envi(
            Path(radiance_header),
            radiance_image,
            metadata,
            interleave=interleave,
        )

class RadianceConverter:
    """A class for converting raw hyperspectral images from Pika L cameras to radiance.

    Attributes
    ----------
    radiance_calibration_file: Union[Path, str]
        Path to Imager Calibration Pack (*.icp) file.
    rc_dataset: RadianceCalibrationDataset
        A radiance calibration dataset object representing the calibration
        data supplied in the *.icp file.
    rad_conv_frame: NDArray
        Frame representing conversion factors from raw data to radiance for
        every pixel and wavelength.
    rad_conv_metadata: dict
        ENVI metadata for rad_conv_frame.

    Methods
    -------
    convert_raw_image_to_radiance(raw_image, raw_image_metadata)
        Convert single image (3D array) from raw to radiance.
    convert_raw_file_to_radiance(raw_header_path, radiance_header_path, interleave='bip')
        Read raw file, convert, and save as radiance image.

    Notes
    -----
    Most image sensors register some amount of "dark current", i.e. a signal
    which is present even though no photons enter the sensor. The dark current
    should be subtracted for the measurement to be as accurate as possible.
    The amount of dark current also depends on camera gain (signal amplification)
    and camera shutter (time available for the sensor to collect photons).
    The *.icp calibration file (ICP = "Imager Calibration Pack") is a ZIP archive
    which includes dark current measurements taken at different gain and shutter
    settings (raw images). To remove dark current from a new image, this set of
    dark current frames is searched, and the one which best matches the gain and
    shutter values of the new image is used as a reference. The dark frame
    needs to be scaled to account for differences in binning, gain and shutter
    between it and the new image. The dark frame is then subtracted from the image.

    To convert raw images from digital numbers to radiance, a physical quantity,
    the raw images are multiplied with a "radiance conversion frame". This frame
    represents "microflicks per digital number" for every pixel and every
    spectral channel, where the spectral radiance unit "flick" is defined as
    "watts per steradian per square centimeter of surface per micrometer of span
    in wavelength" (see https://en.wikipedia.org/wiki/Flick_(physics) ).
    The radiance conversion frame also needs to be scaled to account for differences
    in binning, gain and shutter.

    When both the dark current frame (DCF) and the radiance conversion frame (RCF)
    have been scaled to match the raw input image (IM), the radiance output image
    (OI) is given by OI = (IM-DCF)*RCF

    Note that the conversion assumes that the camera response is completely linear
    after dark current is removed. This may not be completely accurate, but is
    assumed to be within an acceptable margin of error.

    """

    def __init__(
        self,
        radiance_calibration_file: Union[Path, str],
        set_saturated_pixels_to_zero: Union[bool, None] = True,
        saturation_value: int = 2**12 - 1,
    ):
        """Create radiance converter object.

        Parameters
        ----------
        radiance_calibration_file: Union[Path, str]
            Path to Imager Calibration Pack (*.icp) file.
            The *.icp file is a zip archive, and the file will be unzipped into
            a subfolder in the same folder containing the *.icp file.
        set_saturated_pixels_to_zero: bool, optional
            If True, saturated pixels are set to all-zero (across all bands).
        saturation_value: int, optional
            Maximum digital number for camera sensor.

        """
        self.radiance_calibration_file = Path(radiance_calibration_file)
        self.rc_dataset = RadianceCalibrationDataset(calibration_file=radiance_calibration_file)
        self.set_saturated_pixels_to_zero = bool(set_saturated_pixels_to_zero)
        self.saturation_value = saturation_value
        self.rad_conv_frame = np.array([])
        self.rad_conv_metadata = dict()
        self._get_rad_conv_frame()

    # Adherence to Protocol typing below ---

    def prepare(self):
        pass

    @profiled("data_compute")
    def convert_raw_image(self, raw_image: NDArray, **kwargs) -> NDArray:
        return self.convert_raw_image_to_radiance(raw_image, kwargs)

    def _get_rad_conv_frame(self) -> None:
        """Read radiance conversion frame from file and save as attribute."""
        rad_conv_frame, _, rad_conv_metadata = self.rc_dataset.get_rad_conv_frame()
        if (
            rad_conv_metadata["sample binning"] != "1"
            or rad_conv_metadata["spectral binning"] != "1"
        ):
            raise ValueError("Radiance conversion frame must have binning of 1.")
        if rad_conv_metadata["samples"] != "900" or rad_conv_metadata["bands"] != "600":
            raise ValueError("Radiance conversion frame must have 900 samples and 600 bands.")
        self.rad_conv_frame = rad_conv_frame
        self.rad_conv_metadata = rad_conv_metadata

    def _get_best_matching_dark_frame(self, raw_image_metadata: dict) -> tuple[NDArray, dict]:
        """Get dark frame from calibration data that best matches input data."""
        dark_frame, _, dark_frame_metadata, _, _ = self.rc_dataset.get_closest_dark_frame(
            gain=float(raw_image_metadata["gain"]),
            shutter=float(raw_image_metadata["shutter"]),
        )
        return dark_frame, dark_frame_metadata

    def _scale_dark_frame(
        self,
        dark_frame: NDArray,
        dark_frame_metadata: dict,
        raw_image_metadata: dict,
    ) -> NDArray:
        """Scale dark frame to match binning for input image."""
        if (
            dark_frame_metadata["sample binning"] != "1"
            or dark_frame_metadata["spectral binning"] != "1"
        ):
            raise ValueError("Dark frame must have binning of 1.")
        binning_factor = float(raw_image_metadata["sample binning"]) * float(
            raw_image_metadata["spectral binning"]
        )
        dark_frame = mpu.bin_image(
            dark_frame,
            sample_bin_size=int(raw_image_metadata["sample binning"]),
            channel_bin_size=int(raw_image_metadata["spectral binning"]),
        )
        dark_frame = dark_frame * binning_factor
        # NOTE: Dark frame not scaled based on differences in gain and shutter because
        # the best matching dark frame has (approx.) the same values already.

        return dark_frame

    def _scale_rad_conv_frame(self, raw_image_metadata: dict) -> NDArray:
        """Scale radiance conversion frame to match input binning, gain and shutter."""
        # Scaling due to binning
        binning_factor = 1.0 / (
            float(raw_image_metadata["sample binning"])
            * float(raw_image_metadata["spectral binning"])
        )

        # Scaling due to gain differences
        rad_conv_gain = 10 ** (float(self.rad_conv_metadata["gain"]) / 20.0)
        input_gain = 10 ** (float(raw_image_metadata["gain"]) / 20.0)
        gain_factor = rad_conv_gain / input_gain

        # Scaling due to shutter differences
        rad_conv_shutter = float(self.rad_conv_metadata["shutter"])
        input_shutter = float(raw_image_metadata["shutter"])
        shutter_factor = rad_conv_shutter / input_shutter

        # Bin (average) radiance conversion frame to have same dimensions as input
        rad_conv_frame = mpu.bin_image(
            self.rad_conv_frame,
            sample_bin_size=int(raw_image_metadata["sample binning"]),
            channel_bin_size=int(raw_image_metadata["spectral binning"]),
            average=True,
        )

        # Combine factors and scale frame
        scaling_factor = binning_factor * gain_factor * shutter_factor
        rad_conv_frame = rad_conv_frame * scaling_factor

        return rad_conv_frame

    def prepare_calibration_data(self, raw_image_metadata: dict) -> tuple[NDArray, NDArray]:
        # Check input dimensions
        if int(raw_image_metadata["samples"]) * int(raw_image_metadata["sample binning"]) != 900:
            raise ValueError(
                "Sample count and binning does not correspond to "
                "900 samples in the original image."
            )
        if int(raw_image_metadata["bands"]) * int(raw_image_metadata["spectral binning"]) != 600:
            raise ValueError(
                "Spectral band count and binning does not correspond to "
                "600 spectral bands in the original image."
            )

        # Get dark frame and radiance conversion frames scaled to input image
        dark_frame, dark_frame_metadata = self._get_best_matching_dark_frame(raw_image_metadata)
        dark_frame = self._scale_dark_frame(dark_frame, dark_frame_metadata, raw_image_metadata)
        rad_conv_frame = self._scale_rad_conv_frame(raw_image_metadata)

        # Flip frames if necessary
        if ("flip radiometric calibration" in raw_image_metadata) and (
            raw_image_metadata["flip radiometric calibration"] == "True"
        ):
            dark_frame = np.flip(dark_frame, axis=1)
            rad_conv_frame = np.flip(rad_conv_frame, axis=1)

        return dark_frame, rad_conv_frame

    def convert_raw_image_to_radiance(
        self,
        raw_image: NDArray,
        raw_image_metadata: dict,
    ) -> NDArray:
        """Convert raw image (3D array) to radiance image.

        Parameters
        ----------
        raw_image: NDArray
            Raw hyperspectral image, shape (n_lines, n_samples, n_channels).
            The image is assumed to have been created by a Resonon Pika L
            camera, which has 900 spatial pixels x 600 spectral channels
            before any binning has been applied. Typically, spectral binning
            with a bin size of 2 is applied during image acquisition, resulting
            in images with shape (n_lines, 900, 300). It is assumed that no
            spectral or spatial (sample) cropping has been applied. Where binning
            has been applied, it is assumed that
                - n_samples*sample_bin_size = 900
                - n_channels*channel_bin_size = 600.
        raw_image_metadata: dict
            ENVI metadata formatted as dict.
            See spectral.io.envi.open().

        Returns
        -------
        NDArray
            Radiance image with same shape as raw image, with spectral radiance
            in units of microflicks = 10e-5 W/(m2*nm). Microflicks are used
            to be consistent with Resonon formatting, and because microflick
            values typically are in a range suitable for (memory-efficient)
            encoding as 16-bit unsigned integer.

        Raises
        ------
        ValueError:
            In case the raw image does not have the expected dimensions.

        References
        ----------
        - ["flick" unit](https://en.wikipedia.org/wiki/Flick_(physics))
        """

        dark_frame, rad_conv_frame = self.prepare_calibration_data(raw_image_metadata)

        # Subtract dark current and convert to radiance (microflicks)
        # Note: dark_frame and rad_conv_frame are implicitly "expanded" by broadcasting
        radiance_image = (raw_image - dark_frame) * rad_conv_frame

        # Set negative (non-physical) values to zero
        radiance_image[radiance_image < 0] = 0

        # Set saturated pixels to zero (optional)
        if self.set_saturated_pixels_to_zero:
            radiance_image[np.any(raw_image >= self.saturation_value, axis=2)] = 0

        # Convert to 16-bit integer format (more efficient for storage)
        return radiance_image.astype(np.uint16)

    def convert_raw_file_to_radiance(
        self,
        raw_header_path: Union[Path, str],
        radiance_header_path: Union[Path, str],
        interleave: Literal["bip", "bil", "bsq"] = "bip",
    ) -> None:
        """Backward-compatible file conversion API."""
        Radiance(self).convert_raw_file(
            raw_header_path,
            radiance_header_path,
            interleave=interleave,
        )

def _np_common(raw_image: NDArray,
               dark_frame: NDArray,
               rad_conv_frame: NDArray,
               set_saturated_pixels_to_zero: bool,
               saturation_value: float,
    ) -> NDArray:
        # Subtract dark current and convert to radiance (microflicks)
        # Note: dark_frame and rad_conv_frame are implicitly "expanded" by broadcasting

        # Preserve NumPy's reference dtype promotion and rounding behavior.
        radiance_image = (raw_image - dark_frame) * rad_conv_frame
        np.maximum(radiance_image, 0, out=radiance_image)

        # Match the reference converter: one saturated band zeros the full pixel spectrum.
        if set_saturated_pixels_to_zero:
            radiance_image[np.any(raw_image >= saturation_value, axis=2)] = 0

        # Convert to 16-bit integer format (more efficient for storage)
        return radiance_image.astype(np.uint16)

class NumpyOptimisedRadianceConverter(RadianceConverter):
    def __init__(self,
                 radiance_calibration_file: Union[Path, str],
                 set_saturated_pixels_to_zero: Union[bool, None] = True,
                 saturation_value: int = 2**12 - 1,):
        super().__init__(radiance_calibration_file, set_saturated_pixels_to_zero, saturation_value)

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
        dark_frame, rad_conv_frame = super().prepare_calibration_data(raw_image_metadata)

        return _np_common(raw_image, dark_frame, rad_conv_frame,
                          self.set_saturated_pixels_to_zero, self.saturation_value)


def _np_common_block(raw_image: NDArray,
                     dark_frame: NDArray,
                     rad_conv_frame: NDArray,
                     set_saturated_pixels_to_zero: bool,
                     saturation_value: float,
                     ) -> NDArray:
    """`_np_common`, applied to the cube in blocks so the temporaries stay small.

    The arithmetic is the reference's own, called unchanged: what differs is that a
    block of lines is converted at a time, so the float32 intermediate is one block
    instead of one cube. That is the whole content of "make NumPy cheaper here".
    """
    lines, samples, bands = raw_image.shape
    radiance_image = np.empty((lines, samples, bands), dtype=np.uint16)
    block = max(1, min(lines, _NUMPY_BLOCK_LINES))
    for lo in range(0, lines, block):
        hi = min(lo + block, lines)
        radiance_image[lo:hi] = _np_common(np.ascontiguousarray(raw_image[lo:hi]),
                                           dark_frame, rad_conv_frame,
                                           set_saturated_pixels_to_zero,
                                           saturation_value)
    return radiance_image


class NumpyOptimisedThreadedRadianceConverter(RadianceConverter):
    """The NumPy reference, with the block loop handed to a thread pool.

    Included in the measurement because "make NumPy faster" usually means "use
    threads", and a recommendation for fused kernels should be measured against
    that alternative rather than assumed to beat it. Each thread converts its own
    block into the shared output array, so no locking is needed: the blocks are
    disjoint slices of a pre-allocated result.
    """

    def __init__(self,
                 radiance_calibration_file: Union[Path, str],
                 set_saturated_pixels_to_zero: Union[bool, None] = True,
                 saturation_value: int = 2**12 - 1,
                 workers: Union[int, None] = None,):
        super().__init__(radiance_calibration_file, set_saturated_pixels_to_zero, saturation_value)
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
        # Through self, not super(): a subclass that supplies the frames (a test, or a
        # camera with a different calibration source) then needs no other hook.
        dark_frame, rad_conv_frame = self.prepare_calibration_data(raw_image_metadata)

        lines, samples, bands = raw_image.shape
        radiance_image = np.empty((lines, samples, bands), dtype=np.uint16)
        # Several blocks per worker, so an uneven machine still balances out.
        block = max(1, lines // (self.workers * _NUMPY_BLOCKS_PER_WORKER))
        spans = [(lo, min(lo + block, lines)) for lo in range(0, lines, block)]

        def convert(span: tuple[int, int]) -> None:
            lo, hi = span
            radiance_image[lo:hi] = _np_common(np.ascontiguousarray(raw_image[lo:hi]),
                                               dark_frame, rad_conv_frame,
                                               self.set_saturated_pixels_to_zero,
                                               self.saturation_value)

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            list(pool.map(convert, spans))

        return radiance_image


@njit(parallel=False, cache=False)
def _njit_noparallel(raw_image: NDArray,
               dark_frame: NDArray,
               rad_conv_frame: NDArray,
               set_saturated_pixels_to_zero: bool,
               saturation_value: float,
) -> NDArray:
    # Subtract dark current and convert to radiance (microflicks)
    # Note: dark_frame and rad_conv_frame are implicitly "expanded" by broadcasting

    lines, samples, bands = raw_image.shape

    radiance_image = np.empty((lines, samples, bands), dtype=np.uint16)

    for line in range(lines):
        for sample in range(samples):
            saturated = False
            if set_saturated_pixels_to_zero:
                for band in range(bands):
                    if raw_image[line, sample, band] >= saturation_value:
                        saturated = True
                        break

            for band in range(bands):
                raw_value = raw_image[line, sample, band]
                dark_value = dark_frame[0, sample, band]
                rad_conv = rad_conv_frame[0, sample, band]

                # Do the arithmetic in float32, as NumPy does. In float64
                # this product crosses a handful of exact-integer boundaries
                # the other way, and the truncation below then differs from
                # the reference implementation by one microflick.
                value = np.float32(
                    (np.float32(raw_value) - dark_value) * rad_conv
                )

                if value < 0.0 or saturated:
                    value = 0.0

                radiance_image[line, sample, band] = np.uint16(value)

    return radiance_image

@njit(parallel=True, cache=False)
def _njit_parallel(raw_image: NDArray,
               dark_frame: NDArray,
               rad_conv_frame: NDArray,
               set_saturated_pixels_to_zero: bool,
               saturation_value: float,
) -> NDArray:
    lines, samples, bands = raw_image.shape

    radiance_image = np.empty((lines, samples, bands), dtype=np.uint16)

    for line in prange(lines):
        for sample in range(samples):
            saturated = False
            if set_saturated_pixels_to_zero:
                for band in range(bands):
                    if raw_image[line, sample, band] >= saturation_value:
                        saturated = True
                        break

            for band in range(bands):
                raw_value = raw_image[line, sample, band]
                dark_value = dark_frame[0, sample, band]
                rad_conv = rad_conv_frame[0, sample, band]

                # Do the arithmetic in float32, as NumPy does. In float64
                # this product crosses a handful of exact-integer boundaries
                # the other way, and the truncation below then differs from
                # the reference implementation by one microflick.
                value = np.float32(
                    (np.float32(raw_value) - dark_value) * rad_conv
                )

                if value < 0.0 or saturated:
                    value = 0.0

                radiance_image[line, sample, band] = np.uint16(value)

    return radiance_image

class NumbaOptimisedRadianceConverter(RadianceConverter):
    def __init__(self,
                 radiance_calibration_file: Union[Path, str],
                 set_saturated_pixels_to_zero: Union[bool, None] = True,
                 saturation_value: int = 2**12 - 1,):
        super().__init__(radiance_calibration_file, set_saturated_pixels_to_zero, saturation_value)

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
        dark_frame, rad_conv_frame = super().prepare_calibration_data(raw_image_metadata)

        return _njit_noparallel(
            raw_image,
            dark_frame,
            rad_conv_frame,
            self.set_saturated_pixels_to_zero,
            self.saturation_value,
        )


class NumbaOptimisedParallelRadianceConverter(RadianceConverter):
    def __init__(self,
                 radiance_calibration_file: Union[Path, str],
                 set_saturated_pixels_to_zero: Union[bool, None] = True,
                 saturation_value: int = 2**12 - 1,):
        super().__init__(radiance_calibration_file, set_saturated_pixels_to_zero, saturation_value)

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
        dark_frame, rad_conv_frame = super().prepare_calibration_data(raw_image_metadata)

        return _njit_parallel(raw_image, dark_frame, rad_conv_frame,
                          self.set_saturated_pixels_to_zero, self.saturation_value)
