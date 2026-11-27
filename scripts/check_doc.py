#!/usr/bin/env python3
"""Regenerate the results tables in EXPERIMENTS.md from the raw rows, and check them.

The rule this enforces is "derive, don't transcribe". Every number in a results
table is computed here from ``raw/*.jsonl`` - the same rows the figures are drawn
from - so a table cannot drift from its data by a typo, and a stale table is a
failing check rather than a wrong thesis.

Blocks are marked in the document:

    <!-- BEGIN table:radiance -->
    ...generated...
    <!-- END table:radiance -->

``--write`` rewrites them; the default is ``--check``, which regenerates each block
in memory and compares it with the file. Prose is not checked; it must cite the
table it summarises.

Usage
    python scripts/check_doc.py            # check, exit 1 if anything is stale
    python scripts/check_doc.py --write    # regenerate the blocks in place
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "EXPERIMENTS.md"
RAW = ROOT / "raw"


# --------------------------------------------------------------------------- #
# rows
# --------------------------------------------------------------------------- #
MIB_TO_GB = 1.048576 / 1000   # peaks are MiB, the labels are decimal GB


def rows(name: str) -> list[dict]:
    path = RAW / name
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def median(values: list[float]) -> float:
    return statistics.median(values) if values else 0.0


def spread(values: list[float]) -> tuple[float, float]:
    return (min(values), max(values)) if values else (0.0, 0.0)


def per_image(config_key, rows_in: list[dict], metric: str) -> dict[str, float]:
    """Median over reps, per image - the unit of analysis is the image, not the run."""
    by_image: dict[str, list[float]] = {}
    for row in rows_in:
        by_image.setdefault(row[config_key], []).append(float(row[metric]))
    return {image: median(values) for image, values in by_image.items()}


# --------------------------------------------------------------------------- #
# B - radiance in isolation
# --------------------------------------------------------------------------- #
IMPL_ORDER = ("reference", "numpy-opt", "numpy-threaded", "numba", "numba-parallel")
# The class name as the software spells it. Nothing shorter and nothing invented.
IMPL_LABEL = {"reference": "NumPy reference", "numpy-opt": "NumPy optimised",
              "numpy-threaded": "NumPy threaded", "numba": "Numba",
              "numba-parallel": "Numba parallel"}


def _radiance_medians() -> dict[str, dict]:
    out = {}
    for impl in IMPL_ORDER:
        by_image = [r for r in rows("radiance-matrix.jsonl") if r["impl"] == impl]
        if not by_image:
            continue
        stages = per_image("raw", by_image, "stage_s")
        entry = {metric: median([float(r[metric]) for r in by_image])
                 for metric in ("load_s", "prepare_s", "convert_s", "save_s",
                                "flush_s", "stage_s", "peak_stage_mb",
                                "output_mb", "intermediate_mb")}
        lo, hi = spread(list(stages.values()))
        entry.update(stage_min_s=lo, stage_max_s=hi, n=len(stages))
        out[impl] = entry
    return out


def table_radiance() -> str:
    med = _radiance_medians()
    if not med:
        return "_raw/radiance-matrix.jsonl missing_"
    base = med["reference"]["stage_s"]
    head = ("| implementation | load | convert | write | stage | stage range | "
            "× today | peak of the cell |\n|---|---|---|---|---|---|---|---|\n")
    lines = []
    for impl in IMPL_ORDER:
        if impl not in med:
            continue
        d = med[impl]
        write = d["save_s"] + d["flush_s"]
        lines.append(
            f"| {IMPL_LABEL[impl]} | {d['load_s']:.2f} s | {d['convert_s']:.3f} s | "
            f"{write:.2f} s | {d['stage_s']:.2f} s | "
            f"{d['stage_min_s']:.2f}-{d['stage_max_s']:.2f} s | "
            f"{base / d['stage_s']:.2f}× | {d['peak_stage_mb'] * MIB_TO_GB:.2f} GB |")
    return head + "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# C - the pipeline
# --------------------------------------------------------------------------- #


def table_pipeline() -> str:
    """The six rows of C, with the phase split taken from the pipeline's own log."""
    import plot_results

    med = plot_results.medians_stages()
    phases, _ = plot_results.stage_phases()
    if not med:
        return "_raw/pipeline-stages.jsonl missing_"
    total = sum(d["wall_s"] for d in med.values())
    head = ("| step | what it does | wall | CPU | share | load | compute | save | "
            "other | peak resident | products |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|\n")
    lines = []
    for stage, label, *_ in plot_results.STAGE_ROWS:
        if stage not in med:
            continue
        d, w = med[stage], phases[stage]["wall"]
        lines.append(
            f"| {label} | {WHAT_IT_DOES[stage]} | {d['wall_s']:.1f} | "
            f"{d['cpu_s']:.1f} | {100 * d['wall_s'] / total:.1f} % | "
            f"{w['data_load']:.1f} | {w['data_compute']:.1f} | "
            f"{w['data_save']:.1f} | {w['other']:.1f} | "
            f"{d['peak_mb'] * MIB_TO_GB:.2f} GB | "
            f"{int(d['products'])} |")
    lines.append(f"| **whole run** | | **{total:.1f}** | "
                 f"**{sum(d['cpu_s'] for d in med.values()):.1f}** | 100 % | "
                 f"**{sum(phases[s]['wall']['data_load'] for s in med):.1f}** | "
                 f"**{sum(phases[s]['wall']['data_compute'] for s in med):.1f}** | "
                 f"**{sum(phases[s]['wall']['data_save'] for s in med):.1f}** | "
                 f"**{sum(phases[s]['wall']['other'] for s in med):.1f}** | | |")
    return head + "\n".join(lines) + "\n"


WHAT_IT_DOES = {
    "run_quicklook": "reads each raw image, writes PNG previews",
    "run_raw_data_processing": "raw → uint16 radiance + irradiance",
    "create_radiance_rgb_geotiff": "reads radiance, keeps 3 bands, writes an RGB GeoTIFF",
    "run_secondary_processing": "radiance + irradiance → float32 reflectance",
    "run_glint_correction": "Hedley glint correction on the radiance product",
    "run_mosaics": "one 8-bit GeoTIFF per product",
}


# --------------------------------------------------------------------------- #
# D - the interleave
# --------------------------------------------------------------------------- #
PATTERN_TEXT = {
    "whole": "everything, one read",
    "block": "1/32-image chunks, buffer reused",
    "bands": "every band, one band at a time",
    "band": "one band (692 nm)",
    "spectra": "20 000 pixel spectra, one at a time",
}


# What this table reports, and what stays in raw/ because a source already answers it.
# A row is reported only if it decides a sentence later in the document. These two do
# not: MassiPipe reads the cube whole, or keeps three bands, and never walks 300 bands or
# 20 000 individual spectra. The mechanism they would demonstrate - a stride costs what it
# skips, and a GDAL window costs what it opens - is documented, so they are measured,
# parked in raw/interleave.jsonl, and recorded in raw/interleave-unreported.why.
REPORTED = ("whole", "block", "band")
UNREPORTED = {
    "bands": {
        "why": "nothing in MassiPipe walks the bands one at a time",
        "source": "ENVI / Library of Congress interleave rule; Drepper 2007 \u00a76.4 on "
                  "strided access and prefetch",
    },
    "spectra": {
        "why": "nothing in MassiPipe reads individual pixel spectra",
        "source": "GDAL block model and per-window read overhead (GDAL documentation)",
    },
}


def validate_unreported(text: str) -> None:
    """A pattern is either reported or parked with a reason and a source - never both.

    ``text`` is the document with its tables already regenerated, so a parked pattern
    that is still sitting in an old results block is caught rather than excused.
    """
    on_disk = {row["pattern"] for row in rows("interleave.jsonl")}
    undecided = on_disk - set(REPORTED) - set(UNREPORTED)
    if undecided:
        raise SystemExit(f"interleave.jsonl: patterns with no decision: {sorted(undecided)}")
    both = set(REPORTED) & set(UNREPORTED)
    if both:
        raise SystemExit(f"interleave.jsonl: both reported and parked: {sorted(both)}")
    for key, entry in UNREPORTED.items():
        if not entry.get("why") or not entry.get("source"):
            raise SystemExit(f"parked pattern {key!r} needs a why and a source")
    for key in UNREPORTED:
        label = PATTERN_TEXT.get(key, key)
        if label in text:
            raise SystemExit(f"parked pattern {key!r} is quoted in {DOC.name}: {label!r}")


def assert_interleaves_agree() -> None:
    """The three files must hold the same numbers, or no timing on them compares."""
    seen: dict[tuple[str, str], dict[str, int]] = {}
    for row in rows("interleave.jsonl"):
        if row.get("fingerprint") is None:
            raise SystemExit(f"interleave.jsonl: a null fingerprint for "
                             f"{row['reader']}/{row['pattern']}/{row['interleave']}")
        seen.setdefault((row["reader"], row["pattern"]), {})[row["interleave"]] = \
            row["fingerprint"]
    bad = {key: value for key, value in seen.items() if len(set(value.values())) != 1}
    if bad:
        raise SystemExit(f"interleave.jsonl: the interleaves hold different data: {bad}")


# The point of experiment D is not to re-measure the interleave rule, which ENVI and
# NV5 already publish, but to find the access pattern where the rule bites and to say
# which of those patterns this pipeline actually uses. A pattern nothing in MassiPipe
# does is not reported at all: it decides nothing, so it is parked (see UNREPORTED).
PIPELINE_USE = {
    "whole": "yes, every stage",
    "block": "not yet: this is the recommendation",
    "band": "yes, the RGB imagery keeps 3 of 300",
}


def table_interleave() -> str:
    """One block per reader: the same five access patterns in the three interleaves."""
    subset = rows("interleave.jsonl")
    if not subset:
        return "_raw/interleave.jsonl missing_\n"
    grouped: dict[tuple[str, str, str], list[float]] = {}
    for row in subset:
        key = (row["reader"], row["pattern"], row["interleave"])
        grouped.setdefault(key, []).append(float(row["wall_s"]))
    blocks = []
    for reader in ("rasterio", "memmap"):
        head = (f"`{reader}`: seconds to perform one access pattern, median of the "
                "reps\n\n"
                "| what the stage asks for | `.bsq` | `.bil` | `.bip` | fastest "
                "| does MassiPipe do this? |\n"
                "|---|---|---|---|---|---|\n")
        lines = []
        for pattern in REPORTED:
            values = {inter: statistics.median(grouped[(reader, pattern, inter)])
                      for inter in ("bsq", "bil", "bip")
                      if (reader, pattern, inter) in grouped}
            if not values:
                continue
            best = min(values, key=values.get)
            lines.append(f"| {PATTERN_TEXT.get(pattern, pattern)} | "
                         + " | ".join(f"{values.get(i, float('nan')):.3f}"
                                      for i in ("bsq", "bil", "bip"))
                         + f" | `.{best}` | {PIPELINE_USE.get(pattern, '?')} |")
        blocks.append(head + "\n".join(lines) + "\n")
    return "\n".join(blocks)


def table_scaling_lines() -> str:
    subset = [r for r in rows("scaling.jsonl") if r.get("axis") == "lines"]
    if not subset:
        return "_raw/scaling.jsonl missing_\n"
    grouped: dict[tuple[int, str], list[dict]] = {}
    for row in subset:
        grouped.setdefault((int(row["axis_value"]), row["cell"]), []).append(row)
    head = ("| lines | on disk | reader | stage time | peak resident | of which the "
            "process allocated |\n|---|---|---|---|---|---|\n")
    lines = []
    for (n, cell), items in sorted(grouped.items(),
                                   key=lambda kv: (kv[0][0], kv[0][1])):
        med = lambda k: statistics.median(float(r[k]) for r in items)  # noqa: E731
        lines.append(f"| {n} | {med('file_mb') / 1000:.2f} GB | `{cell}` | "
                     f"{med('wall_s'):.2f} s | "
                     f"{med('peak_stage_mb') * MIB_TO_GB:.2f} GB | "
                     f"{med('rss_anon_mb') * MIB_TO_GB:.2f} GB |")
    return head + "\n".join(lines) + "\n"


CHILD_OF = {"glint_correct_radiance_images": "run_glint_correction",
            "create_radiance_rgb_geotiff": "run_secondary_processing"}


def table_scaling_images() -> str:
    """Per stage: total and per-image cost at ten images and at twenty."""
    twenty = rows("pipeline-stages.jsonl")
    ten = rows("pipeline-stages-10images.jsonl")
    if not twenty or not ten:
        return ("_raw/pipeline-stages.jsonl or the 10-image file missing_\n")
    def per_image(items: list[dict]) -> dict[str, float]:
        out: dict[str, list[float]] = {}
        for row in items:
            out.setdefault(row["stage"], []).append(float(row["wall_s"]))
        return {stage: statistics.median(v) for stage, v in out.items()}
    a, b = per_image(ten), per_image(twenty)
    # A child step that costs exactly what its parent costs is not a second
    # measurement: with radiance_gc_rgb switched off the glint family is one step,
    # so the child row would print the parent's numbers under another name.
    for child, parent in CHILD_OF.items():
        if child in a and parent in a and abs(a[child] - a[parent]) < 0.5:
            del a[child]
        if child in b and parent in b and abs(b[child] - b[parent]) < 0.5:
            del b[child]
    head = ("| stage | 10 images: total | 10 images: per image | 20 images: total | "
            "20 images: per image | change |\n|---|---|---|---|---|---|\n")
    lines = []
    for stage in sorted(set(a) & set(b), key=lambda k: -b[k]):
        p10, p20 = a[stage] / 10, b[stage] / 20
        lines.append(f"| `{stage}` | {a[stage]:.1f} s | {p10:.2f} s | "
                     f"{b[stage]:.1f} s | {p20:.2f} s | "
                     f"{(p20 / p10 - 1) * 100:+.0f} % |")
    return head + "\n".join(lines) + "\n"



# The five configurations the budget table reports, named by what the stage holds.
STAGE_LABEL = {
    "memmap": "memory map, whole cube",
    "rasterio-64": "rasterio, 1/32 chunk",
    "rasterio-1000": "rasterio, 1/2 chunk",
    "rasterio": "rasterio, whole cube",
    "spectral": "spectral, whole cube",
}


# --------------------------------------------------------------------------- #
# E - the memory budget (cgroup v2)
# --------------------------------------------------------------------------- #
BUDGET_ORDER = ("memmap", "rasterio-64", "rasterio-1000", "rasterio", "spectral")


def table_budget() -> str:
    """The smallest cap a stage survives, and what it holds there."""
    data = rows("memory-budget.jsonl")
    if not data:
        return "_raw/memory-budget.jsonl missing_"
    head = ("| reader | smallest cap it survived | cgroup peak at that cap | "
            "cgroup peak uncapped | anonymous at that cap | stage at that cap | "
            "stage uncapped | killed at |\n"
            "|---|---|---|---|---|---|---|---|\n")
    lines = []
    for config in BUDGET_ORDER:
        mine = [r for r in data if r["config"] == config]
        if not mine:
            continue
        order = lambda r: 99.0 if r["budget_x"] == "max" else float(r["budget_x"])

        def agg(sel, field):
            vals = [float(r[field]) for r in sel if r.get(field) is not None]
            return statistics.median(vals) if vals else 0.0

        alive = sorted({order(r) for r in mine if not r.get("oom")})
        dead = sorted({order(r) for r in mine if r.get("oom")})
        if not alive:
            continue
        low = alive[0]
        at = [r for r in mine if order(r) == low]
        cap = [r for r in mine if order(r) == 99.0]
        cap_x = f"{low:.2f}×" if low < 99 else "uncapped"
        if low == 1.1:
            cap_x += " (smallest tested)"
        killed = ""
        if dead:
            # A kill is not necessarily monotone: the map survives 1.10× in every
            # rep but loses one rep at 1.25×. Report the lowest cap that killed
            # anything, and say "and below" only if no smaller cap survived.
            # The boundary is the highest cap that killed anything below the
            # smallest surviving cap; using the minimum would report 1.10x for a
            # whole-cube row that also dies at 2.00x.
            lowest = max(dead)
            label = f"{lowest:.2f}×" if lowest < 99 else "uncapped"
            killed_reps = sum(1 for r in mine if order(r) == lowest and r.get("oom"))
            if any(order(r) == lowest and not r.get("oom") for r in mine):
                killed = f"{label} ({killed_reps} of 3 reps)"
            elif any(order(r) < lowest and not r.get("oom") for r in mine):
                killed = f"{label} ({killed_reps} of 3 reps)"
            elif lowest <= 1.1:
                # 1.10x is the smallest cap tested, so "and below" would claim
                # untested caps. Say what was observed instead.
                killed = f"{label} (all reps)"
            else:
                killed = f"{label} and below"
        lines.append(
            f"| {STAGE_LABEL.get(config, config)} | {cap_x} | "
            f"{agg(at, 'cgroup_peak_mb') * MIB_TO_GB:.2f} GB | "
            f"{agg(cap, 'cgroup_peak_mb') * MIB_TO_GB:.2f} GB | "
            f"{agg(at, 'anon_max_mb') * MIB_TO_GB:.2f} GB | "
            f"{agg(at, 'stage_s'):.2f} s | "
            f"{agg(cap, 'stage_s'):.2f} s | {killed or '-'} |")
    return head + "\n".join(lines) + "\n"


def table_radiance_memory() -> str:
    """What the read leaves behind, and what each converter adds on top of it.

    `VmHWM` is a high-water mark, so a single number for a stage cannot say which phase
    set it. `scripts/probe_radiance_memory.py` marks the process at the boundary: it
    records the RSS when the conversion starts and resets `VmHWM` there, so the second
    mark counts only the conversion. Every row must have verified that reset.
    """
    rows = [json.loads(line)
            for line in (RAW / "radiance-memory.jsonl").read_text().splitlines()
            if line.strip()]
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["impl"], []).append(row)
    head = ("| implementation | image on disk | peak after the read | held when the "
            "conversion starts | the conversion allocates | peak of the conversion |\n"
            "|---|---|---|---|---|---|\n")
    lines = []
    for impl in IMPL_ORDER:
        group = grouped[impl]
        assert all(row["reset_ok"] for row in group), f"{impl}: VmHWM was not reset"
        get = lambda key: statistics.median(row[key] for row in group)  # noqa: E731
        added = get("added_mb")
        low = min(row["added_mb"] for row in group)
        high = max(row["added_mb"] for row in group)
        low_s, high_s = f"{low * MIB_TO_GB:.2f}", f"{high * MIB_TO_GB:.2f}"
        spread = (f"{added * MIB_TO_GB:.2f}" if low_s == high_s or high - low <= 1.0
                  else f"{low_s}-{high_s}")
        lines.append(
            # file_mb in this probe is MiB (the file size divided by 2**20), as every
            # /proc-derived figure here is, so it converts with MIB_TO_GB. Dividing it
            # by 1000 like the stage benchmark's decimal MB made the same 1.08 GB cube
            # read 1.03 GB in this table and 1.08 GB in the stage table.
            f"| {IMPL_LABEL.get(impl, impl)} | {get('file_mb') * MIB_TO_GB:.2f} GB | "
            f"{get('peak_load_mb') * MIB_TO_GB:.2f} GB | "
            f"{get('held_mb') * MIB_TO_GB:.2f} GB | **{spread} GB** | "
            f"{get('peak_convert_mb') * MIB_TO_GB:.2f} GB |")
    return head + "\n".join(lines) + "\n"


TABLES = {
    "radiance": table_radiance,
    "radiance memory": table_radiance_memory,
    "pipeline": table_pipeline,
    "interleave": lambda: (assert_interleaves_agree(), table_interleave())[1],
    "budget": table_budget,
    "scaling lines": table_scaling_lines,
    "scaling images": table_scaling_images,
}


# --------------------------------------------------------------------------- #
# the check
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true",
                        help="the default: compare every table with its raw rows")
    parser.add_argument("--write", action="store_true",
                        help="rewrite the tables from raw/ instead of comparing")
    args = parser.parse_args()
    text = DOC.read_text()
    stale, missing = [], []
    for name, build in TABLES.items():
        begin, end = f"<!-- BEGIN table:{name} -->", f"<!-- END table:{name} -->"
        if begin not in text:
            missing.append(name)
            continue
        head, _, rest = text.partition(begin)
        old, _, tail = rest.partition(end)
        new = "\n" + build() + "\n"
        if old.strip() != new.strip():
            stale.append(name)
        text = head + begin + new + end + tail
    validate_unreported(text)
    if args.write:
        DOC.write_text(text)
        print(f"rewrote {len(TABLES) - len(missing)} table(s) in {DOC.name}")
        for name in missing:
            print(f"  no marker for {name}")
        return 0
    print(f"tables checked: {len(TABLES) - len(missing)}  "
          f"stale: {stale or 'none'}  without a marker: {missing or 'none'}")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
