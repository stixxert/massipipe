"""Write a synthetic MassiPipe dataset: N large BIL images plus Pika L calibration.

    python scripts/make_synthetic_dataset.py --out ~/synth --images 3 --lines 2000 \
        --seed 20260101 --stamp 20260101

Everything it writes is in the layout and naming MassiPipe expects, so the output
can be pointed at with ``massipipe --dataset-dir <out>`` and can also be fed to
``scripts/bench_radiance.py`` and ``scripts/profile_pipeline.py`` as their dataset:

    <out>/0_raw/<flight>/<flight>_Pika_L_<n>.bil         uint16, ~--size-gb each
    <out>/0_raw/<flight>/<flight>_Pika_L_<n>.bil.hdr     ENVI header, 300 bands
    <out>/0_raw/<flight>/<flight>_Pika_L_<n>.bil.times   one timestamp per line
    <out>/0_raw/<flight>/<flight>_Pika_L_<n>.lcf         GNSS/IMU track
    <out>/0_raw/<flight>/<flight>_downwelling_<n>_pre.spec(+.hdr)
    <out>/calibration/<name>.icp                         radiance pack (zip)
    <out>/calibration/<name>.dcp                         downwelling pack (zip)

The images are 1 GB by default, which is ~30x a real Pika L frame: they are
written as very long flight lines, which is the only way to get a cube that is
big enough for memory measurements to mean anything. Every value is synthetic —
smooth illumination and spectral envelope plus noise, clipped to the camera
ceiling — so nothing here can say anything about real radiances, only about
memory and time.

Per-image ``imudata/<name>_<n>_imudata.json`` is deliberately not written: the
pipeline derives it from ``.lcf`` + ``.bil.times`` (``create_imudata_json_file``),
and a hand-written copy would only be one more thing to get wrong.

Sizes: N=4 at the default size is ~4 GB of cubes, ~25 MB of calibration (a
278 MB unpack, matching the real pack's 504 members).
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import numpy as np

from pika_l_spectral_grids import (
    CALIBRATION_WAVELENGTHS,
    RAW_WAVELENGTHS,
    SPEC_WAVELENGTHS,
)

# Pika L / Flame-S-VIS-NIR defaults, matching the MASSIMAL test dataset.
SAMPLES = 900
BANDS = 300
CEILING = 4095
GAIN = 24
SHUTTER_MS = 9.899
FRAMERATE = 100.0
SPEC_BANDS = 2048

# A real downwelling spectrum carries Fraunhofer absorption lines, and the
# pipeline's WavelengthCalibrator fits a polynomial to them — it raises "Less
# than 3 absorption lines found" and the whole irradiance calibration step is
# skipped if they are missing. A smooth synthetic spectrum therefore makes the
# pipeline fail for a reason that has nothing to do with the pipeline, which is
# exactly the kind of thing a benchmark must not contain.
FRAUNHOFER_NM = (430.78, 486.13, 518.36, 589.30, 656.28, 686.72, 760.30, 822.70)
FRAUNHOFER_DEPTH = 0.30
FRAUNHOFER_SIGMA_NM = 2.2
# The calibration pack is always at the camera's native 900 samples x 600 bands,
# whatever binning the images were acquired with; the pipeline bins it down.
CAL_SAMPLES = 900
CAL_BANDS = 600
CAL_GAIN = 0.0
CAL_SHUTTER = 16.334
# The real pack has one frame for every gain 0..24 and shutter 5..95 (step 10).
DARK_GAINS = tuple(range(25))
DARK_SHUTTERS = tuple(range(5, 100, 10))
LINES_PER_BLOCK = 64


def spectral_grid(values: tuple[float, ...], count: int) -> list[float]:
    """Use the sensor's own sample positions; interpolate only for odd test shapes."""
    if count == len(values):
        return list(values)
    source = np.linspace(0.0, 1.0, len(values))
    target = np.linspace(0.0, 1.0, count)
    return [round(float(value), 3) for value in np.interp(target, source, values)]


def envi_header(shape: tuple[int, int, int], interleave: str, data_type: int,
                wl: list[float] | None, extra: dict[str, str] | None = None) -> str:
    """ENVI header text, field order mirroring what the Resonon software writes."""
    lines, samples, bands = shape
    fields = {"data type": str(data_type), "interleave": interleave,
              "lines": str(lines), "samples": str(samples), "bands": str(bands)}
    if extra:
        fields.update(extra)
    fields["byte order"] = "0"
    fields["header offset"] = "0"
    if wl is not None:
        fields["wavelength units"] = "nanometers"
    body = "\n".join(f"{key} = {value}" for key, value in fields.items())
    if wl is None:
        return f"ENVI\n{body}\n"
    wl_text = ", ".join(f"{value:.3f}" for value in wl)
    return f"ENVI\n{body}\nwavelength = {{{wl_text}}}\n"


def profiles(samples: int, bands: int) -> tuple[np.ndarray, np.ndarray]:
    """A darker-edged across-track profile and a bell-shaped spectral envelope."""
    across = np.linspace(-1.0, 1.0, samples, dtype=np.float32)
    sample_profile = 1.0 - 0.35 * across**2
    band_axis = np.arange(bands, dtype=np.float32)
    band_profile = np.exp(-0.5 * ((band_axis - 0.45 * bands) / (0.30 * bands)) ** 2)
    return sample_profile, band_profile


def write_image(path: Path, n_lines: int, samples: int, bands: int, interleave: str,
                rng: np.random.Generator, block: int = LINES_PER_BLOCK) -> None:
    """Stream a uint16 cube to disk, one block of lines at a time."""
    sample_profile, band_profile = profiles(samples, bands)
    # Build the base plane directly in on-disk order, so no whole-cube transpose
    # is ever needed: BIL stores (line, band, sample), BIP (line, sample, band).
    if interleave == "bil":
        base = np.outer(band_profile, sample_profile)
    else:
        base = np.outer(sample_profile, band_profile)
    with open(path, "wb") as handle:
        for start in range(0, n_lines, block):
            count = min(block, n_lines - start)
            illumination = 1.0 + 0.25 * np.sin((start + np.arange(count, dtype=np.float32)) / 180.0)
            data = CEILING * 0.55 * illumination[:, None, None] * base[None, :, :]
            data += rng.random(data.shape, dtype=np.float32) * 45.0
            np.clip(data, 0, CEILING, out=data)
            handle.write(data.astype(np.uint16).tobytes())


def write_times(path: Path, n_lines: int, framerate: float) -> None:
    times = 1000.0 + np.arange(n_lines, dtype=np.float64) / framerate
    np.savetxt(path, times, fmt="%.6f")


def write_lcf(path: Path, n_lines: int, framerate: float, lcf_hz: float,
              origin: tuple[float, float]) -> None:
    """GNSS/IMU track: a straight 8 m/s line, ~120 m up, held inside the image window."""
    lon0, lat0 = origin
    duration = n_lines / framerate
    count = max(4, int(round(duration * lcf_hz)))
    t = 1300000000.0 - 2.0 + np.arange(count, dtype=np.float64) / lcf_hz  # GPS seconds
    along = (t - t[0] - 2.0) * 8.0
    latitude = lat0 + along / 111320.0
    longitude = lon0 + along / (111320.0 * np.cos(np.radians(lat0)))
    track = np.column_stack([
        t,
        0.8 * np.sin(along / 40.0),       # roll, degrees
        1.2 * np.cos(along / 55.0),       # pitch, degrees
        np.full_like(t, 45.0),            # yaw, degrees
        longitude,
        latitude,
        120.0 + 4.0 * np.sin(along / 30.0),
        # The delivered LCF has four status/quality columns after the seven the
        # parser reads; keep them present so the file transfer has the same shape.
        np.zeros_like(t),
        np.zeros_like(t),
        np.full_like(t, 5.0),
        np.full_like(t, 4.0),
    ])
    np.savetxt(path, track, fmt="%.6f")


def write_downwelling_spec(path: Path, rng: np.random.Generator, timestamp: float) -> None:
    """Write a pipeline fixture, not a sensor model: format and line positions only."""
    wl = np.asarray(SPEC_WAVELENGTHS)
    shape = np.linspace(-1.0, 1.0, SPEC_BANDS, dtype=np.float64)
    spectrum = 2000.0 * np.exp(-1.6 * (shape + 0.15) ** 2) + 250.0
    for centre in FRAUNHOFER_NM:
        spectrum -= spectrum * FRAUNHOFER_DEPTH * np.exp(
            -0.5 * ((wl - centre) / FRAUNHOFER_SIGMA_NM) ** 2)
    spectrum += rng.random(SPEC_BANDS) * 12.0
    with open(path, "wb") as handle:
        handle.write(spectrum.astype(np.float64).tobytes())
    extra = {"timestamp": f"{timestamp:.3f}", "shutter": "4.405"}
    path.with_suffix(path.suffix + ".hdr").write_text(
        envi_header((1, 1, SPEC_BANDS), "bip", 5, wl, extra))


ZIP_STAMP = (2026, 1, 1, 0, 0, 0)


def zip_write(archive: zipfile.ZipFile, name: str, data: bytes,
              compress: bool = True) -> None:
    """Write one member with fixed metadata, so the same data makes the same zip.

    zipfile stamps every member with the current local time by default, which would
    change the .icp/.dcp hash on every run even when the pixels are identical.
    The calibration packs store their gain/offset frames uncompressed, so use
    ``compress=False`` for those members to keep the transfer the same.
    """
    info = zipfile.ZipInfo(name, date_time=ZIP_STAMP)
    info.compress_type = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    info.external_attr = 0o644 << 16
    archive.writestr(info, data)


def write_radiance_pack(path: Path, rng: np.random.Generator) -> None:
    """``.icp``: one gain frame (float64) plus one dark frame per gain/shutter pair.

    The headers carry the fields ``radiance.py`` insists on: ``sample binning`` /
    ``spectral binning`` of 1, ``gain`` and ``shutter`` (used to rescale the pack
    to each image's own gain and shutter), and ``ceiling`` on the dark frames.
    """
    wl = list(CALIBRATION_WAVELENGTHS)
    _, band_profile = profiles(CAL_SAMPLES, CAL_BANDS)
    shape = (1, CAL_SAMPLES, CAL_BANDS)
    gain = (0.4 + 1.8 * band_profile)[None, None, :] * np.ones(shape)
    gain += rng.random(shape) * 0.02
    gain_extra = {"shutter": f"{CAL_SHUTTER:.3f}", "gain": f"{CAL_GAIN}",
                  "spectral binning": "1", "sample binning": "1"}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        zip_write(archive, "gain.bip", gain.astype(np.float64).tobytes(), compress=False)
        zip_write(archive, "gain.bip.hdr", envi_header(shape, "bip", 5, wl, gain_extra),
                   compress=False)
        # The real pack also carries a single average offset frame alongside the
        # per-gain/shutter frames; radiance.py does not select it, but its bytes
        # are part of what the sensor delivers and what the first unpack writes.
        offset = 38.0 + rng.normal(0.0, 0.2, shape)
        zip_write(archive, "offset.bip", offset.astype(np.float64).tobytes(), compress=False)
        offset_extra = {"shutter": f"{CAL_SHUTTER:.3f}", "gain": f"{CAL_GAIN}",
                        "spectral binning": "1", "sample binning": "1"}
        zip_write(archive, "offset.bip.hdr", envi_header(shape, "bip", 5, wl, offset_extra),
                   compress=False)
        for dark_gain in DARK_GAINS:
            for dark_shutter in DARK_SHUTTERS:
                name = (f"offset_{CAL_BANDS}bands_{CEILING}ceiling_{dark_gain}gain"
                        f"_{CAL_SAMPLES}samples_{dark_shutter}shutter.bip")
                # A coarse correlated field, like a dark frame: same 1.08 MB
                # member, and a realistic compressed size without pretending
                # the values are measured detector data.
                coarse = 38.0 + np.round(
                    rng.normal(0.0, 1.0, (1, CAL_SAMPLES // 2, CAL_BANDS // 2)))
                dark = np.repeat(np.repeat(coarse, 2, axis=1), 2, axis=2)
                dark_extra = {"ceiling": str(CEILING), "shutter": str(dark_shutter),
                              "gain": f"{dark_gain:.1f}", "spectral binning": "1",
                              "sample binning": "1"}
                zip_write(archive, name, dark.astype(np.uint16).tobytes())
                zip_write(archive, name + ".hdr",
                           envi_header(shape, "bip", 12, None, dark_extra))


def write_downwelling_pack(path: Path, rng: np.random.Generator) -> None:
    """``.dcp``: sensitivity (float64) and dark current (float32) spectra."""
    wl = list(SPEC_WAVELENGTHS)
    shape = np.linspace(-1.0, 1.0, SPEC_BANDS, dtype=np.float64)
    sensitivity = 0.8 + 1.4 * np.exp(-1.6 * (shape + 0.15) ** 2) + rng.random(SPEC_BANDS) * 0.01
    dark = 95.0 + rng.random(SPEC_BANDS) * 8.0
    extra = {"shutter": "6.0"}  # irradiance.py reads shutter from both spectra
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        # The real .dcp members are stored, not deflated.
        zip_write(archive, "gain.spec", sensitivity.astype(np.float64).tobytes(),
                  compress=False)
        zip_write(archive, "gain.spec.hdr",
                  envi_header((1, 1, SPEC_BANDS), "bip", 5, wl, extra), compress=False)
        zip_write(archive, "offset.spec", dark.astype(np.float32).tobytes(), compress=False)
        zip_write(archive, "offset.spec.hdr",
                  envi_header((1, 1, SPEC_BANDS), "bip", 4, wl, extra), compress=False)


def lines_for_size(size_gb: float, samples: int, bands: int, itemsize: int = 2) -> int:
    return max(1, int(round(size_gb * 2**30 / (samples * bands * itemsize))))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path, help="dataset directory to create")
    parser.add_argument("--images", type=int, default=1, help="number of raw images")
    parser.add_argument("--size-gb", type=float, default=1.0, help="target size per image")
    parser.add_argument("--lines", type=int, default=0,
                        help="exact line count; overrides --size-gb")
    parser.add_argument("--samples", type=int, default=SAMPLES)
    parser.add_argument("--bands", type=int, default=BANDS)
    parser.add_argument("--flight", default="flight01", help="flight directory / image prefix")
    parser.add_argument("--framerate", type=float, default=FRAMERATE)
    parser.add_argument("--lcf-hz", type=float, default=200.0)
    parser.add_argument("--interleave", choices=("bil", "bip"), default="bil",
                        help="raw images are BIL on the camera; BIP only for load tests")
    parser.add_argument("--origin", nargs=2, type=float, default=(10.02, 59.05),
                        metavar=("LON", "LAT"))
    parser.add_argument("--seed", type=int, default=20260101)
    parser.add_argument("--stamp", default="20260101",
                        help="date suffix on the calibration pack names; fixed so a "
                             "rerun on another day produces the same file names")
    parser.add_argument("--skip-existing", action="store_true",
                        help="leave images that already have the right size alone")
    args = parser.parse_args(argv)

    flight_dir = args.out / "0_raw" / args.flight
    calibration_dir = args.out / "calibration"
    flight_dir.mkdir(parents=True, exist_ok=True)
    calibration_dir.mkdir(parents=True, exist_ok=True)

    n_lines = args.lines or lines_for_size(args.size_gb, args.samples, args.bands)
    image_mb = n_lines * args.samples * args.bands * 2 / 2**20
    print(f"{args.images} x {image_mb:,.0f} MB ({n_lines:,} lines x {args.samples} samples "
          f"x {args.bands} bands, uint16 {args.interleave}) -> {flight_dir}")

    wl = spectral_grid(RAW_WAVELENGTHS, args.bands)
    image_extra = {
        "ceiling": str(CEILING), "sample binning": "1", "spectral binning": "2",
        "shutter": f"{SHUTTER_MS:.3f}", "shutter units": "milliseconds",
        "gain": str(GAIN), "framerate": f"{args.framerate:g}",
        "direction": "logo right", "flip radiometric calibration": "False",
        "target": args.flight,
    }
    for index in range(1, args.images + 1):
        # One stream per image, and one for its downwelling spectrum, so skipping
        # an image that already exists cannot change any later image, its spectrum,
        # or the calibration packs.
        rng = np.random.default_rng(args.seed + index)
        rng_spec = np.random.default_rng(args.seed + 2_000_000 + index)
        stem = f"{args.flight}_Pika_L_{index}"
        bil_path = flight_dir / f"{stem}.{args.interleave}"
        if args.skip_existing and bil_path.exists() and \
                bil_path.stat().st_size == n_lines * args.samples * args.bands * 2:
            print(f"  {bil_path.name}: already complete, skipped")
        else:
            write_image(bil_path, n_lines, args.samples, args.bands, args.interleave, rng)
            print(f"  {bil_path.name}: {bil_path.stat().st_size / 2**20:,.0f} MB")
        bil_path.with_suffix(bil_path.suffix + ".hdr").write_text(
            envi_header((n_lines, args.samples, args.bands), args.interleave, 12, wl, image_extra))
        write_times(flight_dir / f"{stem}.{args.interleave}.times", n_lines, args.framerate)
        write_lcf(flight_dir / f"{stem}.lcf", n_lines, args.framerate, args.lcf_hz,
                  tuple(args.origin))
        write_downwelling_spec(
            flight_dir / f"{args.flight}_downwelling_{index}_pre.spec", rng_spec,
            timestamp=1693389754.505 + index)

    # Calibration has its own stream, independent of the number of images.
    rng_cal = np.random.default_rng(args.seed + 1_000_000)
    stamp = args.stamp
    icp_path = calibration_dir / f"SyntheticRad_{stamp}.icp"
    dcp_path = calibration_dir / f"SyntheticDownwelling_{stamp}.dcp"
    write_radiance_pack(icp_path, rng_cal)
    write_downwelling_pack(dcp_path, rng_cal)
    print(f"  {icp_path.name}: {icp_path.stat().st_size / 2**20:,.1f} MB")
    print(f"  {dcp_path.name}: {dcp_path.stat().st_size / 2**20:,.1f} MB")
    print(f"done: {args.images * image_mb / 1024:,.2f} GB of cubes in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
