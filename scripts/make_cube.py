#!/usr/bin/env python3
"""Write one ENVI cube of a given size, for a scaling sweep.

The read/write stage benchmark needs the *same* stage at several cube sizes, so the
cubes have to differ in one thing only: the number of lines (the along-track axis,
which for a Pika-L image is also the acquisition time). Everything else - 900
samples, 300 bands, BIP, little-endian, header offset 0 - is held fixed, and the
header always carries a wavelength list so readers behave as they would on a real
product.

Written in 64-line blocks straight into on-disk order, so the generator never holds
the whole cube (a 2 000-line float32 cube would otherwise need 2.16 GB plus the
transpose copy).

Usage
    python scripts/make_cube.py --out ~/hsibench-data/l500_f32_bip --lines 500
"""

import argparse
import os
import sys

import numpy as np

SAMPLE, BAND = 900, 300
DTYPES = {"f4": (np.float32, 4), "u2": (np.uint16, 12)}
BLOCK = 64


def header(lines: int, samples: int, bands: int, envi_type: int,
           interleave: str = "bip") -> str:
    wavelengths = ", ".join(f"{390.86 + 2.01 * b:.2f}" for b in range(bands))
    return (f"ENVI\n"
            f"description = {{synthetic cube, {lines} lines, {interleave}}}\n"
            f"samples = {samples}\n"
            f"lines   = {lines}\n"
            f"bands   = {bands}\n"
            f"header offset = 0\n"
            f"file type = ENVI Standard\n"
            f"data type = {envi_type}\n"
            f"interleave = {interleave}\n"
            f"byte order = 0\n"
            f"wavelength units = Nanometers\n"
            f"wavelength = {{{wavelengths}}}\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="data path; header is <out>.hdr")
    parser.add_argument("--lines", type=int, required=True)
    parser.add_argument("--samples", type=int, default=SAMPLE)
    parser.add_argument("--bands", type=int, default=BAND)
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="f4")
    # The stage benchmark's cube is a .bil one - the raw camera's own order - and the
    # interleave experiment needs one per layout. On a .bil file a map gives back a
    # transposed view and a whole-cube reader pays a permutation, so the two are not
    # interchangeable; without this flag neither could be regenerated.
    parser.add_argument("--interleave", choices=("bip", "bil", "bsq"), default="bip")
    parser.add_argument("--seed", type=int, default=20260101)
    args = parser.parse_args()

    dtype, envi_type = DTYPES[args.dtype]
    expected = args.lines * args.samples * args.bands * np.dtype(dtype).itemsize
    if os.path.exists(args.out) and os.path.getsize(args.out) == expected:
        print(f"exists, {expected:,.0f} bytes: {args.out}")
        return 0

    rng = np.random.default_rng(args.seed)
    # a smooth, plausible base plane plus noise: compresses neither better nor worse
    # than real data at the noise floor, and the same generator for every size
    line_ramp = np.linspace(0.6, 1.0, args.lines, dtype=np.float32)[:, None, None]
    track = np.linspace(0.8, 1.2, args.samples, dtype=np.float32)[None, :, None]
    envelope = np.linspace(0.3, 1.0, args.bands, dtype=np.float32)[None, None, :]

    with open(args.out, "wb") as fh:
        for y in range(0, args.lines, BLOCK):
            n = min(BLOCK, args.lines - y)
            noise = rng.random((n, args.samples, args.bands), dtype=np.float32)
            block = (line_ramp[y:y + n] * track * envelope * 3000.0) + noise * 40.0
            block = block.astype(dtype, copy=False)
            # One block at a time in on-disk order: (lines, samples, bands) for
            # bip, (lines, bands, samples) for bil, which is the camera's own
            # layout. BSQ is band-major, so a line block cannot be written
            # sequentially: write each band's slice at its own offset. The random
            # stream is still consumed in line order, so all three files hold the
            # same logical cube.
            if args.interleave == "bil":
                fh.write(block.transpose(0, 2, 1).tobytes())
            elif args.interleave == "bsq":
                itemsize = np.dtype(dtype).itemsize
                for band in range(args.bands):
                    offset = (band * args.lines + y) * args.samples * itemsize
                    fh.seek(offset)
                    fh.write(block[:, :, band].tobytes())
            else:
                fh.write(block.tobytes())
    with open(args.out + ".hdr", "w") as fh:
        fh.write(header(args.lines, args.samples, args.bands, envi_type,
                        args.interleave))
    print(f"wrote {args.out}: {expected:,.0f} bytes, "
          f"{args.lines}x{args.samples}x{args.bands} {args.dtype} {args.interleave}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
