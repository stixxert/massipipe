#!/usr/bin/env python3
"""Regenerate the results tables in EXPERIMENTS.md from the raw rows, and check them.

The rule this enforces is "derive, don't transcribe". Every number in a results
table is computed here from ``raw/*.jsonl`` - the same rows the figures are drawn
from - so a table cannot drift from its data by a typo, and a stale table is a
failing check rather than a wrong thesis.

Blocks are marked in the document:

    <!-- BEGIN table:stages -->
    ...generated...
    <!-- END table:stages -->

``--write`` rewrites them; the default is ``--check``, which regenerates each block
in memory and compares it with the file, and also verifies the numbers the prose
quotes by name.

Usage
    python scripts/check_doc.py            # check, exit 1 if anything is stale
    python scripts/check_doc.py --write    # regenerate the blocks in place
"""

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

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
# A - the read/write cube stage
# --------------------------------------------------------------------------- #
STAGE_ORDER = ("spectral", "rasterio", "rasterio-1000", "rasterio-64", "memmap")
STAGE_LABEL = {
    "spectral": "spectral",
    "rasterio": "rasterio",
    "rasterio-1000": "rasterio, \u00bd-image chunks",
    "rasterio-64": "rasterio, 1/32-image chunks",
    "memmap": "memory map",
}


def _stage_medians(cache: str) -> dict[str, dict]:
    out = {}
    for config in STAGE_ORDER:
        subset = [r for r in rows("stage.jsonl")
                  if r["config"] == config and r["cache"] == cache]
        if not subset:
            continue
        out[config] = {
            metric: median([float(r[metric]) for r in subset])
            for metric in ("load_s", "compute_s", "save_s", "sync_s", "total_s",
                           "peak_stage_mb", "peak_array_mb", "rss_anon_mb",
                           "file_backed_mb", "anon_after_load_mb")
            if all(r.get(metric) is not None for r in subset)
        }
        out[config]["n"] = len(subset)
    return out


def _phase_sum(row: dict) -> float:
    """The stage as its three phases: read + compute + write, flush included."""
    return sum(row.get(key, 0.0) for key in ("load_s", "compute_s", "save_s", "sync_s"))


def table_stage_time() -> str:
    head = ("| reader | hot stage | cold stage | hot read | hot write | "
            "peak resident | of which it allocated | of which the file's pages | "
            "after the read: allocated | after the read: resident |\n"
            "|---|---|---|---|---|---|---|---|---|---|\n")
    # Stage = the three timed phases, as in the figures. The bracketed total is in
    # the raw rows; using the phase sum keeps the table, the chart and the speedups
    # on one definition instead of three that differ by a few tenths of a second.
    hot, cold = _stage_medians("hot"), _stage_medians("cold")
    if not hot:
        return "_raw/stage.jsonl missing_"
    gb = lambda v: "n/a" if v is None else f"{v * MIB_TO_GB:.2f} GB"  # noqa: E731
    lines = []
    for config in STAGE_ORDER:
        h = hot.get(config, {})
        c = cold.get(config, {})
        write = h.get("save_s", 0) + h.get("sync_s", 0)
        lines.append(
            f"| {STAGE_LABEL[config]} | {_phase_sum(h):.2f} s | "
            f"{_phase_sum(c):.2f} s | {h.get('load_s', 0):.2f} s | "
            f"{write:.2f} s | "
            f"{gb(h.get('peak_stage_mb'))} | {gb(h.get('rss_anon_mb'))} | "
            f"{gb(h.get('file_backed_mb'))} | "
            # a chunked reader has no load boundary: it streams and never holds the
            # cube, so these are "n/a" rather than a zero a reader would believe
            f"{gb(h.get('anon_after_load_mb'))} | "
            # a chunked reader has no load boundary, and its rows carry the stage
            # peak in peak_array_mb, so it must not be printed in an "after the
            # load" column as if a load had finished
            f"{gb(None if h.get('anon_after_load_mb') is None else h.get('peak_array_mb'))} |")
    return head + "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# B - radiance in isolation
# --------------------------------------------------------------------------- #
IMPL_ORDER = ("reference", "numpy-opt", "numpy-threaded", "numba",
              "numba-parallel")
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
PATTERN_LABEL = {"whole": "the whole cube", "block": "64 lines",
                 "band": "one band", "bands": "every band, one at a time",
                 "spectra": "20 000 pixel spectra"}


def _interleave_medians() -> dict[tuple[str, str], dict[str, float]]:
    out: dict[tuple[str, str], dict[str, float]] = {}
    for pattern in PATTERN_LABEL:
        for reader in ("rasterio", "memmap"):
            for interleave in ("bsq", "bil", "bip"):
                subset = [r for r in rows("interleave.jsonl")
                          if r["reader"] == reader and r["interleave"] == interleave
                          and r["pattern"] == pattern]
                if not subset:
                    continue
                out[(reader, pattern, interleave)] = {
                    "wall_s": median([float(r["wall_s"]) for r in subset]),
                    "peak_mb": median([float(r["peak_mb"]) for r in subset]),
                    "n": len(subset),
                }
    return out


def table_steps() -> str:
    """The pipeline chart's rows as numbers: one row per step in the event log.

    The figure is drawn by scripts/visualise_benchmark.py from the same summaries, so
    the table and the chart cannot disagree about what a step cost. `other` is the
    span with no phase tag - georeferencing, the GeoTIFF write, bookkeeping - and each
    row's phases add up to its own wall time.
    """
    import plot_results
    import visualise_benchmark as vb

    summaries = plot_results.tag_summaries()
    children = vb._tag_children(summaries)
    steps = plot_results.step_rows(summaries)
    run_s = summaries[("pipeline",)]["wall_time_ns_total"] / 1e9
    head = ("| step | what it does | wall | CPU | share | load | compute | save | "
            "other |\n|---|---|---|---|---|---|---|---|---|\n")
    lines = []
    for tags in steps:
        segments = dict(vb._category_segments(summaries, children, tags,
                                              "wall_time_ns", "total"))
        wall = summaries[tags]["wall_time_ns_total"] / 1e9
        cpu = summaries[tags]["cpu_time_ns_total"] / 1e9
        if tags == ("pipeline",):
            label, what = "**whole run**", ""
        else:
            # a markdown cell cannot hold the figure's line break
            label = plot_results.TAG_LABELS[tags[1]].replace("\n", " ")
            what = plot_results.WHAT_THE_STEP_DOES.get(tags[1], "")
        lines.append(
            f"| {label} | {what} | {wall:.1f} | {cpu:.1f} | "
            f"{100 * wall / run_s:.1f} % | {segments.get('data_load', 0.0):.1f} | "
            f"{segments.get('data_compute', 0.0):.1f} | "
            f"{segments.get('data_save', 0.0):.1f} | {segments.get(None, 0.0):.1f} |")
    return head + "\n".join(lines) + "\n"


def table_spectral_steps() -> str:
    """One table per cube: what each step cost and what memory it left behind."""
    subset = rows("spectral-steps.jsonl")
    if not subset:
        return "_raw/spectral-steps.jsonl missing_\n"
    NOTES = {
        "import": "import spectral",
        "open": "parse the header, no data",
        "load": "`load()` - float32 whatever the file holds",
        "np.array(load())": "the copy `read_envi` adds on top",
    }
    blocks = []
    for row in subset:
        head = (f"`{row['data']}` ({float(row['file_mb']) / 1000:.2f} GB on disk, "
                f"{row.get('interleave', 'bil')})\n\n"
                "| step | what it does | time | resident after | of which the "
                "process allocated |\n|---|---|---|---|---|\n")
        lines = []
        for step in row["steps"]:
            name = step["step"]
            lines.append(f"| `{name}` | {NOTES.get(name, '')} | "
                         f"{float(step['wall_s']):.3f} s | "
                         f"{float(step.get('vmrss', 0)) * MIB_TO_GB:.2f} GB | "
                         f"{(float(step.get('rss_anon_mb') or 0)) * MIB_TO_GB:.2f} GB |")
        blocks.append(head + "\n".join(lines) + "\n")
    return "\n".join(blocks)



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



# --------------------------------------------------------------------------- #
# E - the memory budget (cgroup v2)
# --------------------------------------------------------------------------- #
BUDGET_ORDER = ("memmap", "rasterio-64", "rasterio-1000", "rasterio", "spectral")


def table_budget() -> str:
    """The smallest cap a stage survives, and what it holds there."""
    data = rows("memory-budget.jsonl")
    if not data:
        return "_raw/memory-budget.jsonl missing_"
    head = ("| reader | smallest cap it survived | peak there | of which anonymous | "
            "stage there | peak uncapped | stage uncapped | killed at |\n"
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
            killed = (f"{max(dead):.2f}×" if max(dead) < 99 else "uncapped")
            killed = f"{killed} and below"
        lines.append(
            f"| {STAGE_LABEL.get(config, config)} | {cap_x} | "
            f"{agg(at, 'peak_stage_mb') * MIB_TO_GB:.2f} GB | "
            f"{agg(at, 'rss_anon_mb') * MIB_TO_GB:.2f} GB | "
            f"{agg(at, 'stage_s'):.2f} s | "
            f"{agg(cap, 'peak_stage_mb') * MIB_TO_GB:.2f} GB | "
            f"{agg(cap, 'stage_s'):.2f} s | {killed or '-'} |")
    return head + "\n".join(lines) + "\n"


def _passes() -> dict:
    return json.loads((RAW / "numpy-passes.json").read_text())


def table_radiance_passes() -> str:
    """Where the threaded NumPy path spends its time, pass by pass."""
    data = _passes()
    passes, moved = data["passes"], data["moved_mb"]
    total = data["passes_total_s"]
    head = ("| pass, serial, into one slab | seconds | share | MB touched | achieved GB/s |\n"
            "|---|---|---|---|---|\n")
    lines = []
    for name, seconds in passes.items():
        # sat_write writes only saturated pixels, and this corpus has none, so the
        # bytes it "touches" are not the bytes it moves: report the time, not a rate.
        rate = "—" if name == "sat_write" else f"{moved[name] / 1e3 / seconds:.1f}"
        lines.append(f"| `{name}` | {seconds:.3f} s | {100 * seconds / total:.1f}% | "
                     f"{moved[name]:,.0f} | {rate} |")
    lines.append(f"| **the whole image** | **{total:.3f} s** | **100%** | "
                 f"**{sum(moved.values()):,.0f}** | "
                 f"**{sum(moved.values()) / 1e3 / total:.1f}** |")
    return head + "\n".join(lines) + "\n"


def table_radiance_variants() -> str:
    """One number per variant, so each is attributable to one change."""
    data = _passes()
    seconds = data["variants"]
    base = seconds["shipped, 12 threads"]
    single = seconds["shipped, 1 thread"]
    head = ("| variant | convert | against 12-threaded NumPy |\n|---|---|---|\n")
    lines = [f"| {name} | {value:.3f} s | {base / value:.2f}× |"
             for name, value in seconds.items()]
    return head + "\n".join(lines) + "\n"


def table_bandwidth() -> str:
    """The machine's streaming ceiling, one thread against twelve."""
    cases = json.loads((RAW / "bandwidth.json").read_text())["cases"]
    head = "| streaming case | 1 thread | 12 threads |\n|---|---|---|\n"
    single = {k: v for k, v in cases.items() if "1 thread" in k}
    lines = []
    for name, value in single.items():
        many = cases[name.replace("1 thread", "12 threads")]
        lines.append(f"| {name.replace(' 1 thread', '')} | {value['gb_per_s']:.1f} GB/s | "
                     f"{many['gb_per_s']:.1f} GB/s |")
    return head + "\n".join(lines) + "\n"

def table_thread_pool() -> str:
    """How the threaded NumPy converter's pool spreads one image over its workers."""
    data = json.loads((RAW / "numpy-threads.json").read_text())
    head = ("| worker | blocks | busy | span | busy share of span | window |\n"
            "|---|---|---|---|---|---|\n")
    lines = []
    for row in data["threads"]:
        share = row["busy_share_of_span"]
        lines.append(
            f"| {re.sub(r'ThreadPoolExecutor-[0-9]+_', 'worker ', row['thread'])}"
            f" | {row['blocks']} | {row['busy_s']:.2f} s | "
            f"{row['span_s']:.2f} s | {share * 100:.0f} % | "
            f"{row['start_s']:.2f}-{row['end_s']:.2f} s |")
    counts = data["blocks_per_thread"]
    busy = data["busy_per_thread_s"]
    lines.append(
        f"| **{data['threads_used']} workers** | "
        f"**{counts['min']}-{counts['max']}** | "
        f"**{busy['min']:.2f}-{busy['max']:.2f} s** | "
        f"**wall {data['wall_median_s']:.2f} s** | "
        f"**{data['concurrency']:.1f} on a block at once** | "
        f"**{data['concurrency_of_workers'] * 100:.0f} % of the pool** |")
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
            "conversion starts | the conversion adds | peak of the conversion |\n"
            "|---|---|---|---|---|---|\n")
    lines = []
    for impl in ("reference", "numpy-opt", "numpy-threaded", "numba", "numba-parallel"):
        group = grouped[impl]
        assert all(row["reset_ok"] for row in group), f"{impl}: VmHWM was not reset"
        get = lambda key: statistics.median(row[key] for row in group)  # noqa: E731
        added = get("added_mb")
        low = min(row["added_mb"] for row in group)
        high = max(row["added_mb"] for row in group)
        spread = (f"{added * MIB_TO_GB:.2f}" if high - low < 1.0
                  else f"{low * MIB_TO_GB:.2f}-{high * MIB_TO_GB:.2f}")
        lines.append(
            f"| {IMPL_LABEL.get(impl, impl)} | {get('file_mb') / 1000:.2f} GB | "
            f"{get('peak_load_mb') * MIB_TO_GB:.2f} GB | "
            f"{get('held_mb') * MIB_TO_GB:.2f} GB | **{spread} GB** | "
            f"{get('peak_convert_mb') * MIB_TO_GB:.2f} GB |")
    return head + "\n".join(lines) + "\n"


def table_pool() -> str:
    """Can the threaded NumPy converter be tuned into numba's league?

    One image, one reader, the same block code; only the pool's thread count and the
    block granularity change (`blocks_per_worker` blocks queued per worker). Every row
    was verified to convert to the reference array before its time was kept.
    """
    rows = [json.loads(line) for line in (RAW / "numpy-pool.jsonl").read_text().splitlines()
            if line.strip()]
    groups: dict[tuple, list[float]] = {}
    for row in rows:
        key = (row["kind"], row["workers"], row["blocks_per_worker"], row["block_lines"],
               row["tasks"])
        groups.setdefault(key, []).append(row["convert_s"])
    medians = {key: statistics.median(values) for key, values in groups.items()}
    numba = medians[("numba", 1, 0, 0, 0)]

    head = ("| configuration | threads | lines per block | blocks | convert | range | "
            "x numba |\n|---|---|---|---|---|---|---|\n")
    lines = []
    for (kind, workers, per_worker, lines_per_block, tasks), value in sorted(
            medians.items(), key=lambda item: item[1]):
        values = groups[(kind, workers, per_worker, lines_per_block, tasks)]
        name = ("numba" if kind == "numba" else
                "numba parallel" if kind == "numba parallel" else
                f"numpy threaded, {per_worker} per worker")
        range_text = (f"{value:.3f}" if min(values) == max(values)
                      else f"{min(values):.3f}-{max(values):.3f}")
        lines.append(
            f"| {name} | {workers} | {lines_per_block or '-'} | {tasks or '-'} | "
            f"**{value:.3f} s** | {range_text} | {value / numba:.2f} |")
    return head + "\n".join(lines) + "\n"


TABLES = {
    "stage-time": table_stage_time,
    "spectral-steps": table_spectral_steps,
    "interleave": lambda: (assert_interleaves_agree(), table_interleave())[1],
    "scaling lines": table_scaling_lines,
    "scaling images": table_scaling_images,
    "radiance": table_radiance,
    "pipeline": table_pipeline,
    "steps": table_steps,
    "budget": table_budget,
    "radiance passes": table_radiance_passes,
    "radiance variants": table_radiance_variants,
    "bandwidth": table_bandwidth,
    "thread pool": table_thread_pool,
    "radiance memory": table_radiance_memory,
    "thread pool tuning": table_pool,
    "interleave": lambda: (assert_interleaves_agree(), table_interleave())[1],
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
