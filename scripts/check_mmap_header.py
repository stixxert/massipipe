#!/usr/bin/env python3
"""Can a memory map read a real Pika-L ENVI file, and what does the header change?

A memory map is the one reader that does no work of its own: it hands NumPy the
file's own bytes and lets the kernel place them. That also makes it the one reader
whose *correctness* depends entirely on the header, because the header is the only
thing that says where the data starts, how the bytes are ordered, and in what order
the three axes sit on disk. Get one of those wrong and NumPy raises nothing: it
reads plausible numbers from the wrong offsets, and every downstream product is
quietly wrong.

The .hdr is a separate text file, so a map does not read it. It must be parsed:
"samples", "lines", "bands", "interleave", "data type", "byte order" and
"header offset" are the six fields that decide the mapping, and the last three are
the ones people get wrong.

This script proves the mapping against the same file read by spectral, on the real
Pika-L image that ships with MassiPipe, and then builds two variants of that file to
show what happens when a header is not honoured:

    1. header offset = 1024   (a 1 KiB preamble before the pixel data)
    2. byte order = 1         (big-endian data, which ENVI permits)

For each variant it compares the careful map (dtype and offset taken from the
header) and a naive map (little-endian uint16 at offset 0) against spectral. The
careful map must match; the naive one must not, and must not raise.

Usage
    python scripts/check_mmap_header.py [--zip PATH] [--keep DIR]
"""

import argparse
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import spectral

# ENVI "data type" -> NumPy. Only the ones a Pika-L or its products can use, plus
# the rest of the standard table so the function is usable for third-party data.
ENVI_DTYPE = {
    1: "u1", 2: "i2", 3: "i4", 4: "f4", 5: "f8",
    6: "c8", 9: "c16", 12: "u2", 13: "u4", 14: "i8", 15: "u8",
}

# interleave -> the array shape the bytes on disk actually describe, and the
# permutation that turns that view into (lines, samples, bands)
ON_DISK = {
    "bsq": lambda l, s, b: ((b, l, s), (1, 2, 0)),
    "bil": lambda l, s, b: ((l, b, s), (0, 2, 1)),
    "bip": lambda l, s, b: ((l, s, b), (0, 1, 2)),
}


def read_header(path: Path) -> dict:
    """Parse an ENVI .hdr into a dict of the fields a memory map needs."""
    header: dict = {}
    for line in path.read_text(errors="replace").splitlines():
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().lower()
        value = value.strip()
        if value.startswith("{"):                      # a list, possibly multi-line
            while "}" not in value:
                value += " " + next(iter(header.pop("_tail", "") or [""]))
            value = value.strip("{}")
        header[key] = value
    return header


def hdr_fields(header: dict) -> tuple[int, int, int, str, np.dtype, int]:
    """The six fields that decide the mapping: lines, samples, bands, interleave,
    dtype and offset."""
    lines = int(header["lines"])
    samples = int(header["samples"])
    bands = int(header["bands"])
    interleave = str(header["interleave"]).strip().lower()
    code = ENVI_DTYPE[int(header["data type"])]
    byte_order = int(header.get("byte order", 0))
    dtype = np.dtype(code).newbyteorder("<" if byte_order == 0 else ">")
    offset = int(header.get("header offset", 0))
    return lines, samples, bands, interleave, dtype, offset


def careful_map(data_path: Path, header: dict) -> np.ndarray:
    """Map the file honouring every field, and return (lines, samples, bands)."""
    lines, samples, bands, interleave, dtype, offset = hdr_fields(header)
    on_disk, back = ON_DISK[interleave](lines, samples, bands)
    view = np.memmap(data_path, dtype=dtype, mode="r", offset=offset,
                     shape=on_disk)
    return view.transpose(back)


def naive_map(data_path: Path, header: dict) -> np.ndarray:
    """What a map looks like when the header is assumed rather than read:
    little-endian uint16 at offset 0, in the interleave everyone assumes."""
    lines, samples, bands = (int(header[k]) for k in ("lines", "samples", "bands"))
    on_disk, back = ON_DISK[str(header["interleave"]).strip().lower()](
        lines, samples, bands)
    return np.memmap(data_path, dtype="<u2", mode="r", shape=on_disk).transpose(back)


def spectral_read(hdr_path: Path, data_path: Path) -> np.ndarray:
    """Spectral's answer, as float64 so the comparison is exact for uint16."""
    image = spectral.io.envi.open(str(hdr_path), str(data_path))
    return np.asarray(image.load(), dtype=np.float64)


def rewrite_variant(src_bil: Path, src_hdr: Path, out_dir: Path, *,
                    offset: int = 0, byte_order: int = 0) -> tuple[Path, Path]:
    """Copy the real file with a preamble and/or byteswapped data, and fix its
    header, so the traps can be shown on real numbers rather than invented ones."""
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path = out_dir / "variant.bil"
    hdr_path = out_dir / "variant.bil.hdr"
    payload = np.fromfile(src_bil, dtype="<u2")
    if byte_order == 1:
        payload = payload.byteswap()
    with open(data_path, "wb") as fh:
        if offset:
            fh.write(b"\0" * offset)
        fh.write(payload.tobytes())
    text = src_hdr.read_text()
    for key, value in (("header offset", offset), ("byte order", byte_order)):
        lines = [ln for ln in text.splitlines()
                 if not ln.strip().lower().startswith(key)]
        lines.insert(1, f"{key} = {value}")
        text = "\n".join(lines) + "\n"
    hdr_path.write_text(text)
    return hdr_path, data_path


def main() -> int:
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent.parent
    parser.add_argument("--zip", type=Path,
                        default=root / "tests/example_data/"
                        "massimal_larvik_olbergholmen_202308301001-test_hsi.zip")
    parser.add_argument("--keep", type=Path, default=None,
                        help="work here instead of a temporary directory")
    args = parser.parse_args()

    work = args.keep or Path(tempfile.mkdtemp(prefix="hdrcheck-"))
    work.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip) as zf:
        zf.extractall(work)
    raw = sorted(work.rglob("*_Pika_L_*.bil"))
    if not raw:
        print(f"FAIL  no Pika-L .bil under {work}/0_raw")
        return 1
    src_bil = raw[0]
    src_hdr = src_bil.with_suffix(".bil.hdr")

    header = read_header(src_hdr)
    _l, _s, _b, interleave, dtype, offset = hdr_fields(header)
    print(f"real file: {src_bil.name}")
    print("  the six fields that decide the mapping")
    for key in ("lines", "samples", "bands", "interleave", "data type",
                "byte order", "header offset"):
        print(f"    {key:<14} {header[key]}")
    print(f"  so: {dtype.name} at byte {offset}, {interleave} on disk, "
          f"-> {'contiguous' if interleave == 'bip' else 'strided'} view in "
          f"(lines, samples, bands)")
    print(f"  the .hdr is a separate text file ({src_hdr.name}), "
          f"so the data file itself starts at byte 0")

    variants = [("as delivered", dict()),
                ("offset 1024", dict(offset=1024)),
                ("big-endian", dict(byte_order=1))]
    failures = 0
    for name, kwargs in variants:
        if kwargs:
            hdr_path, data_path = rewrite_variant(src_bil, src_hdr,
                                                  work / name.replace(" ", "-"),
                                                  **kwargs)
        else:
            hdr_path, data_path = src_hdr, src_bil
        reference = spectral_read(hdr_path, data_path)
        variant = read_header(hdr_path)
        careful = np.asarray(careful_map(data_path, variant), dtype=np.float64)
        naive = np.asarray(naive_map(data_path, variant), dtype=np.float64)
        careful_ok = np.array_equal(careful, reference)
        naive_ok = np.array_equal(naive, reference)
        naive_raised = False if naive is not None else True
        print(f"\n{name}")
        print(f"  spectral           {reference.shape} mean {reference.mean():.3f}")
        print(f"  careful map        {'equal' if careful_ok else 'DIFFERS'}"
              f"{'' if careful_ok else '  <- header not honoured'}")
        print(f"  naive map          {'equal' if naive_ok else 'differs silently'}"
              f" (mean {naive.mean():.3f}, no exception raised: {not naive_raised})")
        trap = bool(kwargs)
        if not careful_ok:
            failures += 1
        if trap and naive_ok:
            failures += 1

    print()
    if failures:
        print(f"FAIL  {failures} check(s) failed")
        return 1
    print("PASS  the careful map equals spectral on all three files, and the naive "
          "map is wrong - without raising - on both traps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
