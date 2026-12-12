"""Check that a dataset and a machine can carry a measurement, before it runs.

Every check here is one that, if it failed silently, would produce a number that
looks fine and means nothing: a truncated cube, a header that does not describe
the file, a missing calibration pack, a stage that will abort because its config
is empty, a disk that fills halfway through, a machine without the memory the
pipeline needs. Run it on the machine that will do the measuring.

    python3 preflight.py --dataset ~/hsibench/corpus --images 20

Exit code 0 means every check passed; 1 means at least one did not, and the
failing line says which.
"""

from __future__ import annotations

import argparse
import os
import shutil
import zipfile
from pathlib import Path

PASS, FAIL = "PASS", "FAIL"
results: list[tuple[str, str, str]] = []


def check(name: str, ok: bool, detail: str = "", ok_detail: str = "") -> bool:
    """Record one check; `detail` is shown when it fails, `ok_detail` when it passes."""
    results.append((PASS if ok else FAIL, name, detail if not ok else ok_detail))
    return ok


def _glint_reference_numbers(config: Path) -> list[int]:
    """The reference image numbers the glint stage will actually fit to.

    Read through yaml rather than matched as text: `reference_image_numbers: null`
    is pydantic's default and passes a substring test, and so does a bare key, while
    massipipe.pipeline aborts the stage and logs that it has no reference images.
    """
    try:
        import yaml  # noqa: PLC0415

        loaded = yaml.safe_load(config.read_text()) or {}
        value = (loaded.get("massipipe_options", {})
                       .get("radiance_gc", {})
                       .get("reference_image_numbers"))
    except Exception:  # noqa: BLE001 - an unreadable config is a failed check, not a crash
        return []
    return [int(item) for item in (value or [])]


def read_header(path: Path) -> dict[str, str]:
    """Parse an ENVI header into lower-case keys with stripped values."""
    header: dict[str, str] = {}
    for line in path.read_text(errors="replace").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            header[key.strip().lower()] = value.strip()
    return header


def wavelength_count(header: dict[str, str]) -> int:
    raw = header.get("wavelength", "")
    body = raw.strip().strip("{}")
    return len([item for item in body.replace("\n", " ").split(",") if item.strip()])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--images", type=int, default=20)
    parser.add_argument("--lines", type=int, default=2000,
                        help="image lines at the Pika-L 2000-line ceiling")
    parser.add_argument("--samples", type=int, default=900)
    parser.add_argument("--bands", type=int, default=300)
    parser.add_argument("--min-free-gb", type=float, default=None,
                        help="free space required; default: 9x the corpus")
    args = parser.parse_args(argv)

    dataset: Path = args.dataset.expanduser()
    expected_bytes = args.lines * args.samples * args.bands * 2

    # ---------------------------------------------------------------- corpus
    if not check("dataset exists", dataset.is_dir(),
                 f"{dataset} does not exist: run `make data` (or scripts/prepare_data.sh) "
                 f"first, or pass the dataset it built"):
        return print_results()
    raw_files = sorted(dataset.glob("0_raw/*/*Pika_L*.bil"))
    check(f"{args.images} raw images", len(raw_files) == args.images,
          f"found {len(raw_files)}")

    bad_size, bad_shape, bad_wl, bad_times, bad_lcf = [], [], [], [], []
    for raw in raw_files:
        header_path = raw.with_suffix(raw.suffix + ".hdr")
        if raw.stat().st_size != expected_bytes:
            bad_size.append(f"{raw.name}={raw.stat().st_size}")
            continue
        if not header_path.exists():
            bad_size.append(f"{raw.name} has no header")
            continue
        header = read_header(header_path)
        shape = (header.get("lines"), header.get("samples"), header.get("bands"))
        if shape != (str(args.lines), str(args.samples), str(args.bands)):
            bad_shape.append(f"{raw.name}={shape}")
        if header.get("interleave", "").lower() != "bil":
            bad_shape.append(f"{raw.name} interleave={header.get('interleave')}")
        if header.get("data type") != "12":
            bad_shape.append(f"{raw.name} data type={header.get('data type')}")
        if header.get("byte order") != "0" or header.get("header offset") != "0":
            bad_shape.append(f"{raw.name} byte order/offset not 0")
        if wavelength_count(header) != args.bands:
            bad_wl.append(f"{raw.name}={wavelength_count(header)}")

        times = raw.with_suffix(raw.suffix + ".times")
        if not times.exists() or len(times.read_text().split()) != args.lines:
            bad_times.append(raw.name)

        lcf = raw.with_suffix(".lcf")          # per image, next to the .bil
        if not lcf.exists():
            bad_lcf.append(raw.name)
        else:
            for line in lcf.read_text().splitlines():
                if line.strip() and len(line.split()) < 7:
                    bad_lcf.append(f"{raw.name} columns")
                    break

    check("every image is the expected size", not bad_size, "; ".join(bad_size[:3]))
    check("every header describes its file", not bad_shape, "; ".join(bad_shape[:3]))
    check("every header lists the wavelengths", not bad_wl, "; ".join(bad_wl[:3]))
    check("one timestamp per line", not bad_times, "; ".join(bad_times[:3]))
    check("LCF present with at least 7 columns", not bad_lcf, "; ".join(bad_lcf[:3]))

    downwelling = sorted(dataset.glob("0_raw/*/*_downwelling_*_pre.spec.hdr"))
    check("downwelling spectrum per image", len(downwelling) == len(raw_files),
          f"found {len(downwelling)}")

    # ---------------------------------------------------------- calibration
    calibration = dataset / "calibration"
    icps = sorted(calibration.glob("*.icp"))
    dcps = sorted(calibration.glob("*.dcp"))
    check("exactly one .icp", len(icps) == 1, icps[0].name if icps else "none")
    check("exactly one .dcp", len(dcps) == 1, dcps[0].name if dcps else "none")

    if icps:
        with zipfile.ZipFile(icps[0]) as archive:
            names = archive.namelist()
        gain = [name for name in names if name.endswith("gain.bip.hdr")]
        check("radiance pack has gain.bip.hdr", len(gain) == 1,
              f"{len(names)} members")
        if gain:
            with zipfile.ZipFile(icps[0]) as archive:
                text = archive.read(gain[0]).decode(errors="replace")
            header = {
                key.strip().lower(): value.strip()
                for key, value in (line.split("=", 1) for line in text.splitlines()
                                   if "=" in line)
            }
            ok = (header.get("samples") == "900" and header.get("bands") == "600"
                  and "shutter" in header and "gain" in header)
            check("gain frame is native 900x600 with gain and shutter", ok,
                  f"samples={header.get('samples')} bands={header.get('bands')}")

    # --------------------------------------------------------------- config
    config = dataset / "config.seabee.yaml"
    if check("config exists (run --prepare first)", config.exists(), str(config)):
        reference = _glint_reference_numbers(config)
        check("glint has a reference image configured",
              bool(reference),
              "empty or missing: the glint stage logs `No reference images ... aborting` "
              "and writes nothing, so its stage row would time an empty stage",
              f"{len(reference)} set")

    # --------------------------------------------------------- environment
    corpus_gb = len(raw_files) * expected_bytes / 2**30
    # Measured on the reported workload with the product set that
    # scripts/prepare_data.sh prepares: radiance (1.08 GB per 1.08 GB cube),
    # glint-corrected radiance (1.06), reflectance (1.80) and the RGB export
    # (0.11) write 3.85 times the raw bytes. 4.2 leaves a margin without
    # refusing a disk the batch would actually fit on.
    products_gb = 4.2 * corpus_gb
    free_gb = shutil.disk_usage(dataset.parent).free / 2**30
    need_gb = args.min_free_gb if args.min_free_gb is not None else products_gb
    check(f"{need_gb:.0f} GB free where products land", free_gb >= need_gb,
          f"{free_gb:.0f} GB free at {dataset.parent}")

    available_mb = 0
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available_mb = int(line.split()[1]) / 1024
    check("8 GB of memory available", available_mb >= 8 * 1024,
          f"{available_mb:.0f} MB available")

    print(f"\ncorpus {corpus_gb:.1f} GB   products about {products_gb:.0f} GB   "
          f"free {free_gb:.0f} GB   available RAM {available_mb:.0f} MB")
    return print_results()


def print_results() -> int:
    """The table of checks and the verdict; 0 when every check passed."""
    width = max(len(name) for _, name, _ in results)
    for state, name, detail in results:
        print(f"{state}  {name:{width}s}  {detail}")
    failures = sum(1 for state, _, _ in results if state == FAIL)
    print(f"\n{'PASS' if not failures else f'FAIL ({failures})'}  "
          f"{len(results)} checks")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
