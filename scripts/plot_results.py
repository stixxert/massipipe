"""The two experiment figures, from the raw rows, at print size.

One rule decides everything about the canvas: the figure is authored at exactly
5.0 in = 127 mm = \\linewidth, and never wider, so that a 9 pt label arrives as
9 pt in the thesis. Nothing here re-crops (`bbox_inches='tight'` would destroy
that mapping), and `layout="constrained"` fits the axes inside the fixed canvas.

    python3 plot_results.py            # writes figures/*.svg

fig1  radiance: where the time goes, per implementation
fig2  radiance: peak resident memory, per implementation
fig3  pipeline: time and peak memory, per stage
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D
from matplotlib.patches import Patch  # noqa: E402

mpl.rcParams.update({
    "svg.fonttype": "path",     # text as outlines: identical on any machine
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.linewidth": 0.8,
    "grid.linewidth": 0.6,
    "savefig.dpi": 300,
})

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"
RAW = ROOT / "raw"
# Experiment C runs the pipeline three times, each from a certified cold start; the
# three stage files are concatenated into one so every figure sees the same rows.
STAGES = RAW / "pipeline-stages.jsonl"
# Run 1 of the first three was removed by a later step's cleanup, so the three
# measured runs are 2, 3 and 4 - the ones whose stage rows are in STAGES.
# The three measured runs of the current C batch. Each run writes a timing log
# beside its stage rows, and both are landed under raw/ so a phase split can
# always be recomputed from the data the tables came from.
RUN_LOGS = [RAW / f"run-{i}.jsonl" for i in (1, 2, 3)]
INK = "#404040"
MUTED = "#7a7a7a"
GRID_ALPHA = 0.25

# Two units arrive in the rows and must not share a divisor: file_mb is decimal
# MB (bytes / 1e6) while peak_*_mb is MiB (/proc/self/status kB / 1024). The
# peaks are labelled in decimal GB, so the divisor carries the 1.048576.
MIB_TO_GB = 1.048576 / 1000.0

FIG_W = 5.0                 # 127 mm, the one rule
BAR = 0.62
NEUTRAL = "#595959"         # single-metric bars: one series, no colour needed
REFERENCE = "#d9d9d9"       # the data itself, drawn as a bar rather than a line
DIVIDER = "#BAB0AC"
# The radiance cell is one implementation doing three things in order, so its
# three parts are a single-hue ramp. The pipeline figure borrows the palette
# scripts/visualise_benchmark.py already uses for exactly these spans
# (data_load / data_compute / data_save / other), so a reader who has seen the
# project's profile charts recognises the colours.
PHASE = {"load": "#1F3D5C", "convert": "#4D7FAE", "write": "#A8C6E0"}
SPAN_COLOURS = {"data_load": "#4C78A8", "data_compute": "#F58518",
                "data_save": "#54A24B", "other": "#BAB0AC"}
FAMILY = {"numpy": "#4C78A8", "numba": "#F58518"}   # figB2: hue = implementation family
LOSS_LIGHTEN = 0.62   # how far a span is tinted where it was not using the CPU

# Row labels are what the code calls them, plus what they mean.
# "numpy-opt" is a separate class in the code: one preallocated float32 cube and
# in-place arithmetic, 1.127 s against the reference's 1.251 s. It is not a
# renamed reference. "numpy-threaded" uses the same allocation and changes only
# the thread count, so the two rows are a controlled pair. The two-decimal labels
# are deliberate: at one decimal adjacent rows can print the same number and look
# like a duplicate-row bug.
RADIANCE_ROWS = [
    ("reference", "NumPy reference"),
    ("numpy-opt", "NumPy optimised"),
    ("numpy-threaded", "NumPy threaded"),
    ("numba", "Numba"),
    ("numba-parallel", "Numba parallel"),
]
# Nine rows in pipeline order: five stages and the four steps expensive enough to
# be charged on their own. `children` names a row whose time is *inside* this one,
# so the parent's wall and CPU are reduced by it — the brackets nest and the rows
# must not double-count. Peaks are never reduced: a peak is a high-water mark, so a
# child that dashed to 4 GB stays part of the parent's peak while it ran.
STAGE_ROWS: list[tuple[str, str, tuple[str, ...], tuple[str, ...]]] = [
    ("run_quicklook", "Quicklook", (), ()),
    ("run_raw_data_processing", "Radiance", (), ()),
    ("create_radiance_rgb_geotiff", "Radiance RGB imagery", (), ()),
    ("run_secondary_processing", "Reflectance", ("create_radiance_rgb_geotiff",), ()),
    # Glint correction is one row, measured on the radiance product only
    # (reflectance_gc is switched off for this experiment). Its two steps appear in
    # the raw rows but are not plotted and not subtracted: the row IS the family.
    # Its peak is the highest of the steps, because each step resets the high-water
    # mark and the parent's own mark is therefore only its tail.
    ("run_glint_correction", "Glint correction radiance", (),
     ("glint_correct_radiance_images",
      "create_glint_corrected_radiance_rgb_geotiff")),
    ("run_mosaics", "Mosaic", (), ()),
]

STAGE_TAGS: dict[str, tuple[str, ...]] = {
    "run_quicklook": ("quicklook",),
    "run_raw_data_processing": ("radiance", "irradiance"),
    "create_radiance_rgb_geotiff": ("radiance_rgb",),
    "run_secondary_processing": ("reflectance",),
    # one row, four tags: the row is the whole glint family, so its segments are
    # everything its four steps loaded, computed and saved
    "run_glint_correction": ("radiance_gc", "radiance_gc_rgb", "reflectance_gc",
                              "reflectance_gc_rgb"),
    "run_mosaics": ("mosaic",),
}


def rows(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"missing {path}: run the experiment first")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def medians_radiance() -> dict[str, dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows(RAW / "radiance-matrix.jsonl"):
        grouped[row["impl"]].append(row)
    out = {}
    for impl, group in grouped.items():
        get = lambda key: statistics.median(row[key] for row in group)  # noqa: E731
        out[impl] = {
            "n": len(group),
            "load_s": get("load_s"),
            "convert_s": get("convert_s"),
            "prepare_s": get("prepare_s"),
            "write_s": get("save_s") + get("flush_s"),
            # The measured total, not the sum of per-phase medians: the two differ
            # by a few hundredths of a second and the table has always used this one.
            "stage_s": get("stage_s"),
            "convert_min_s": min(row["convert_s"] for row in group),
            "convert_max_s": max(row["convert_s"] for row in group),
            "stage_min_s": min(row["stage_s"] for row in group),
            "stage_max_s": max(row["stage_s"] for row in group),
            "peak_stage_mb": get("peak_stage_mb"),
            "peak_array_mb": get("peak_array_mb"),
            "intermediate_mb": get("intermediate_mb"),
            "file_mb": get("file_mb"),
        }
    return out


def medians_radiance_memory() -> dict[str, dict]:
    """The conversion's own peak, isolated from the read by resetting VmHWM.

    `raw/radiance-memory.jsonl` comes from `scripts/probe_radiance_memory.py`, which
    marks the process twice: what it holds when the conversion starts, and the peak
    since that mark. `added_mb` is the difference, and it is the only part of a
    radiance stage's memory that an implementation can change.
    """
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows(RAW / "radiance-memory.jsonl"):
        grouped[row["impl"]].append(row)
    out = {}
    for impl, group in grouped.items():
        get = lambda key: statistics.median(row[key] for row in group)  # noqa: E731
        out[impl] = {
            "n": len(group),
            "file_mb": get("file_mb"),
            "peak_load_mb": get("peak_load_mb"),
            "held_mb": get("held_mb"),
            "added_mb": get("added_mb"),
            "peak_convert_mb": get("peak_convert_mb"),
            "added_min_mb": min(row["added_mb"] for row in group),
            "added_max_mb": max(row["added_mb"] for row in group),
            "reset_ok": all(row["reset_ok"] for row in group),
        }
    return out


def medians_stages() -> dict[str, dict]:
    """Median wall/CPU/peak per row, with nested children subtracted from parents."""
    by_stage: dict[str, list[dict]] = defaultdict(list)
    for row in rows(STAGES):
        by_stage[row["stage"]].append(row)
    for stage, *_ in STAGE_ROWS:
        if stage not in by_stage:
            raise SystemExit(
                f"{STAGES} has no row for {stage}: it was measured before the RGB "
                "previews were bracketed as their own steps. Re-run experiment C.")
    out: dict[str, dict] = {}
    for stage, _, subtract, peak_with in STAGE_ROWS:
        items = by_stage[stage]
        wall = statistics.median(row["wall_s"] for row in items)
        cpu = statistics.median(row["cpu_s"] for row in items)
        for child in subtract:
            wall -= statistics.median(row["wall_s"] for row in by_stage[child])
            cpu -= statistics.median(row["cpu_s"] for row in by_stage[child])
        # A peak is a per-run high-water mark, so the family peak is taken inside each
        # run (max over the stage and its bracketed steps) and only then medianed.
        peaks = []
        for index, row in enumerate(items):
            peaks.append(max([row["peak_mb"]]
                             + [by_stage[name][index]["peak_mb"]
                                for name in peak_with if name in by_stage]))
        out[stage] = {
            "wall_s": max(wall, 0.0),
            "cpu_s": max(cpu, 0.0),
            "peak_mb": statistics.median(peaks),
            "products": int(statistics.median(row["products"] for row in items)),
        }
    return out


def _exclusive_split(summaries, children, tags) -> dict[str, list[float]]:
    """Split one tag path into load / compute / save / other by *exclusive* time.

    A tag path owns the time its children do not: subtracting child totals before
    categorising is what makes the segments telescope to the path's own total, so
    a stage bar can never overrun its stage. This is the same rule
    scripts/visualise_benchmark.py applies, and it replaces an earlier hand-rolled
    version of this figure that summed every phase event and double-counted reads
    nested inside a compute call.
    """
    totals: dict[str, list[float]] = {key: [0.0, 0.0] for key in SPAN_COLOURS}

    def accumulate(path) -> None:
        wall, cpu = summaries[path]
        child_wall = child_cpu = 0.0
        for child in children.get(path, ()):
            accumulate(child)
            child_wall += summaries[child][0]
            child_cpu += summaries[child][1]
        own_wall = wall - child_wall
        own_cpu = max(cpu - child_cpu, 0.0)
        if own_wall <= dust(wall):
            return
        key = path[-1] if path[-1] in SPAN_COLOURS else "other"
        totals[key][0] += own_wall
        totals[key][1] += own_cpu

    accumulate(tags)
    return totals


def dust(total: float) -> float:
    """Floating-point dust, relative to the path, is not a visible segment."""
    return abs(total) * 1e-9


def stage_phases() -> tuple[dict[str, dict], list[str]]:
    """Wall and CPU seconds per stage per span, from the timing event log.

    The stage a tag belongs to is read from the code, not guessed (see
    STAGE_TAGS). Whatever a stage spent outside profiled children lands in
    `rest`, so the segments always add up to the stage rather than to something
    larger than it.
    """
    from massipipe.timing import aggregate_tag_files

    # One summary per run, then the median across runs: the event logs of the three
    # runs are separate files, and a phase's cost is the median of what it cost each
    # time rather than the sum of three runs.
    per_run = []
    for log in RUN_LOGS:
        if not log.exists():
            print(f"warning: {log.name} missing - the phase split uses fewer runs")
            continue
        per_run.append({tuple(row["tags"]):
                        (row["wall_time_ns_total"] / 1e9,
                         row["cpu_time_ns_total"] / 1e9)
                        for row in aggregate_tag_files([str(log)])})
    summaries: dict[tuple[str, ...], tuple[float, float]] = {}
    for path in per_run[0]:
        if any(path not in run for run in per_run):
            continue
        summaries[path] = tuple(
            statistics.median(run[path][i] for run in per_run) for i in (0, 1))
    children: dict[tuple[str, ...], list[tuple[str, ...]]] = defaultdict(list)
    for path in summaries:
        if path and path[:-1] in summaries:
            children[path[:-1]].append(path)

    unmapped: set[str] = set()
    out: dict[str, dict] = {}
    for stage, aliases in STAGE_TAGS.items():
        merged = {key: [0.0, 0.0] for key in SPAN_COLOURS}
        for path in summaries:
            if len(path) != 2 or path[0] != "pipeline":
                continue
            if path[1] not in aliases:
                continue
            for key, values in _exclusive_split(summaries, children, path).items():
                merged[key][0] += values[0]
                merged[key][1] += values[1]
        out[stage] = {"wall": {key: value[0] for key, value in merged.items()},
                      "cpu": {key: value[1] for key, value in merged.items()}}
    for path in summaries:
        if len(path) == 2 and path[0] == "pipeline" and path[1] not in SPAN_COLOURS:
            if not any(path[1] in aliases for aliases in STAGE_TAGS.values()):
                unmapped.add(path[1])
    return out, sorted(unmapped)


# The names the figure and the C table use for the steps in the event log. A tag
# with no label is an error rather than a row called `radiance_gc`: the reader is
# supposed to read the figure without the code. Values are the names the report uses.
TAG_LABELS = {
    "pipeline": "Pipeline",
    "quicklook": "Quicklook",
    "radiance": "Radiance",
    "radiance_rgb": "Radiance RGB imagery",
    "reflectance": "Reflectance",
    # the glint steps are spelled out in full, and the two longest names are broken
    # over two lines: a tick label at 5 in wide has room for about 22 characters, and
    # a name is better wrapped than abbreviated
    "radiance_gc": "Glint correction radiance",
    "radiance_gc_rgb": "Glint correction radiance\nRGB imagery",
    "reflectance_gc": "Glint correction reflectance",
    "reflectance_gc_rgb": "Glint correction reflectance\nRGB imagery",
    "mosaic": "Mosaic",
}


def tag_summaries() -> dict[tuple[str, ...], dict]:
    """One summary per tag path, holding the *median* over the runs.

    scripts/visualise_benchmark.py already knows how to turn these summaries into the
    pipeline chart, so the only thing this adds is the central value: the same median
    the C table quotes, rather than the sum of three runs or a mean of them.
    """
    from massipipe.timing import aggregate_tag_files

    per_run = []
    for log in RUN_LOGS:
        if not log.exists():
            print(f"warning: {log.name} missing - the C figure uses fewer runs")
            continue
        per_run.append({tuple(row["tags"]): row
                        for row in aggregate_tag_files([str(log)])})
    if not per_run:
        raise SystemExit("no run logs: the C figure needs the timing event logs")
    common = set(per_run[0]).intersection(*(set(run) for run in per_run))
    out: dict[tuple[str, ...], dict] = {}
    for path in common:
        out[path] = {
            "tags": list(path),
            "wall_time_ns_total": statistics.median(
                run[path]["wall_time_ns_total"] for run in per_run),
            "cpu_time_ns_total": statistics.median(
                run[path]["cpu_time_ns_total"] for run in per_run),
        }
    return out


def step_rows(summaries: dict[tuple[str, ...], dict]) -> list[tuple[str, ...]]:
    """The step rows in cost order, with the whole run pinned on top."""
    # a top-level `pipeline/data_load` is a phase with no step around it: the chart
    # drops those spans itself, and they stay inside the whole-run row
    names = [path[-1] for path in summaries if len(path) == 2
             and path[0] == "pipeline" and path[-1] not in SPAN_COLOURS
             # irradiance is one-dimensional and folded into the Radiance stage;
             # a sub-pixel row is not a stage the figure can show.
             and path[-1] != "irradiance"]
    missing = sorted(set(names) - set(TAG_LABELS))
    if missing:
        raise SystemExit(f"steps in the log with no label: {', '.join(missing)}")
    cost = {name: summaries[("pipeline", name)]["wall_time_ns_total"] for name in names}
    return [("pipeline",)] + [("pipeline", name) for name in
                              sorted(names, key=lambda name: -cost[name])]


def check_phases_fit(stages: dict[str, dict], phases: dict[str, dict]) -> list[str]:
    """The spans of a stage must add up to the stage that the *other* instrument saw.

    The stage wall time comes from instrument_stages() (a wall-clock bracket plus
    /proc/self/status); the spans come from the event log. Two independent
    instruments agreeing to a couple of percent is the check that makes the
    figure trustworthy, and a disagreement is named rather than smoothed over.
    """
    notes = []
    for stage, label, *_ in STAGE_ROWS:
        measured = sum(phases[stage]["wall"].values())
        wall = stages[stage]["wall_s"]
        delta = measured - wall
        if abs(delta) > wall * 0.02:
            notes.append(f"{label}: event log says {measured:.1f} s, stage "
                         f"bracket says {wall:.1f} s ({delta:+.1f} s)")
    return notes


def frame(n_rows: int, height: float):
    """A shared six-row axis: same order, same inverted y, in every figure."""
    fig, ax = plt.subplots(figsize=(FIG_W, height), layout="constrained")
    ax.set_ylim(n_rows - 0.5, -0.5)             # inverted once, never per panel
    ax.grid(axis="x", alpha=GRID_ALPHA)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    return fig, ax


def label(ax, x, y, text, bold=False, inside=False):
    """A value label with a white halo, so a gridline never cuts through it.

    `inside=True` centres it on a point inside a bar: white on the dark segment, ink on
    the hatched one, where white would be invisible.
    """
    effects = [] if inside == "solid" else [
        __import__("matplotlib.patheffects", fromlist=["x"])
        .withStroke(linewidth=2.4, foreground="white")]
    ax.text(x, y, text, va="center", ha="center" if inside else "left",
            fontsize=8, fontweight="bold" if bold else "normal",
            color="white" if inside == "solid" else INK, path_effects=effects)


def fig1_radiance_time(data: dict[str, dict]) -> Path:
    fig, ax = frame(len(RADIANCE_ROWS), 2.45)
    left = [0.0] * len(RADIANCE_ROWS)
    for part, key in (("load", "load_s"), ("convert", "convert_s"),
                      ("write", "write_s")):
        values = [data[impl][key] for impl, _ in RADIANCE_ROWS]
        ax.barh(range(len(values)), values, left=left, height=BAR,
                color=PHASE[part], edgecolor="none", label=part, zorder=3)
        left = [a + b for a, b in zip(left, values)]
    for index, (impl, _) in enumerate(RADIANCE_ROWS):
        total = data[impl]["stage_s"]
        label(ax, total + 0.08, index, f"{total:.2f} s", bold=True)
    ax.set_yticks(range(len(RADIANCE_ROWS)))
    ax.set_yticklabels([text for _, text in RADIANCE_ROWS])
    ax.set_xlim(0, max(sum(data[impl][k] for k in ("load_s", "convert_s", "write_s"))
                       for impl, _ in RADIANCE_ROWS) * 1.18)
    ax.set_xlabel("stage time (s)")
    # the key goes in its own band above the axes: inside the data area it lands on
    # the shortest bar and its value label
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False, ncol=3,
              handlelength=1.1, columnspacing=1.6)
    path = FIGURES / "figB1-radiance-time.svg"
    fig.savefig(path, format="svg")
    plt.close(fig)
    return path


def fig2_radiance_memory(memory: dict[str, dict]) -> Path:
    """What the conversion allocates, on top of the image the read leaves in memory.

    The absolute peak of a radiance stage is set by the read — every implementation gets
    the same 2.06 GB float32 array, and `read_envi`'s second copy makes a 4.12 GB
    transient on the way — so a chart of stage peaks cannot separate the converters.
    Marking the process at the boundary between the read and the conversion can, and
    that is what this figure draws: the bar is the peak of the conversion phase, split
    into the image it inherited (hatched) and what it allocated on top (solid, in the
    family's colour).

    Drawn to the same recipe as the stage-memory figure: a pale scale row for the file itself at the top
    (so every multiple below is read against a bar and not an annotation), a dashed
    line down from that bar, and the absolute value with its multiple in a fixed column
    right of the longest bar.
    """
    impls = [impl for impl, _ in RADIANCE_ROWS]
    for impl in impls:
        assert memory[impl]["reset_ok"], f"{impl}: VmHWM was not reset, cell unusable"

    # MiB -> decimal GB, the same conversion the peaks use; dividing by 1000 here
    # made the scale row 1.03 GB while the table said 1.08 GB.
    cube_gb = statistics.median(memory[impl]["file_mb"] for impl in impls) * MIB_TO_GB
    totals = {impl: (memory[impl]["held_mb"] + memory[impl]["added_mb"]) * MIB_TO_GB
              for impl in impls}
    widest = max(totals.values())
    # the multiple trails its bar (as in the legacy stage-memory figure); the canvas has
    # to reach past the longest bar for that label to fit
    xmax = max(widest * 1.13, cube_gb * 1.35)
    fig, ax = plt.subplots(figsize=(FIG_W, 3.1), layout="constrained")

    # Two scale rows, not one: the file's uint16 bytes, and the float32 array of the same
    # image that every reader hands the conversion (twice the bytes). Named exactly as in
    # the legacy stage-memory figure.
    ref_h = 0.34
    refs = [(-2.0, "raw image (uint16)", cube_gb),
            (-1.0, "raw image, cast to float32", cube_gb * 2.0)]
    for ref_y, _label, size in refs:
        ax.barh(ref_y, size, height=ref_h, color=REFERENCE, edgecolor=INK,
                linewidth=0.5, zorder=3)
        ax.annotate(f"{size / cube_gb:.1f}x", xy=(size, ref_y), xytext=(4, 0),
                    textcoords="offset points", va="center_baseline",
                    fontsize=8, color=INK, zorder=4)
    # and the file's size carried down through every bar as a line
    ax.axvline(cube_gb, color=INK, linewidth=1.0, linestyle=(0, (4, 2)), zorder=1,
               alpha=0.85)

    for index, impl in enumerate(impls):
        row = memory[impl]
        held = row["held_mb"] * MIB_TO_GB
        added = row["added_mb"] * MIB_TO_GB
        family = "numba" if impl.startswith("numba") else "numpy"
        ax.barh(index, held, height=BAR, color="none", edgecolor=INK,
                linewidth=0.9, hatch="////", zorder=3)
        ax.barh(index, added, left=held, height=BAR, color=FAMILY[family],
                edgecolor="none", zorder=3)
        total = held + added
        # same convention as the legacy stage-memory figure: the measured rows carry the
        # multiple, because their size is the bar read against the axis
        ax.annotate(f"{total / cube_gb:.1f}x", xy=(total, index), xytext=(4, 0),
                    textcoords="offset points", va="center_baseline",
                    fontsize=8, color=INK, zorder=4)
        label(ax, held + added / 2, index, f"+{added:.1f}", inside="solid")

    ax.set_yticks([y for y, _, _ in refs] + list(range(len(impls))))
    ax.set_yticklabels([label for _, label, _ in refs]
                       + [text for _, text in RADIANCE_ROWS])
    ax.grid(axis="x", alpha=GRID_ALPHA, zorder=1)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.invert_yaxis()
    ax.set_ylim(len(impls) - 0.45, refs[0][0] - 0.5)
    ax.set_xlim(0, xmax)
    ax.set_xticks(range(0, int(xmax)), minor=False)
    ax.set_xlabel("peak resident memory during the conversion (GB)")

    held_gb = statistics.median(memory[impl]["held_mb"] for impl in impls) * MIB_TO_GB
    handles = [Patch(facecolor=FAMILY["numpy"], edgecolor="none",
                     label="conversion allocates"),
               Patch(facecolor="none", edgecolor=INK, linewidth=0.9, hatch="////",
                     label="read input (already held)")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.01),
              frameon=False, ncol=2, fontsize=7.2, handlelength=1.2,
              borderaxespad=0.0, columnspacing=1.0, handletextpad=0.4)

    path = FIGURES / "figB2-radiance-memory.svg"
    fig.savefig(path, format="svg")
    plt.close(fig)
    return path


def _lighten(colour: str, amount: float) -> tuple[float, float, float]:
    red, green, blue = (int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return (red + (1 - red) * amount, green + (1 - green) * amount,
            blue + (1 - blue) * amount)


def _phase_bar(ax, summaries, children, tags, y, bar_height, wall_offset,
               cpu_offset):
    """Draw one wall/CPU pair as stacked load, compute, save, other, I/O-loss bars."""
    import visualise_benchmark as vb

    wall_segments = vb._category_segments(summaries, children, tags,
                                          "wall_time_ns", "total")
    cpu_segments = dict(vb._category_segments(summaries, children, tags,
                                              "cpu_time_ns", "total"))
    left = 0.0
    for span, wall_time in wall_segments:
        color = vb.SPAN_COLORS.get(span, vb.REMAINDER_COLOR)
        ax.barh(y + wall_offset, wall_time, left=left, height=bar_height,
                color=color, edgecolor=color, linewidth=0.5, zorder=3)
        cpu_time = min(cpu_segments.get(span, 0.0), wall_time)
        if cpu_time > 0.0:
            ax.barh(y + cpu_offset, cpu_time, left=left, height=bar_height,
                    color=color, edgecolor=color, linewidth=0.5, zorder=3)
        loss = wall_time - cpu_time
        if loss > 0.0:
            ax.barh(y + cpu_offset, loss, left=left + cpu_time,
                    height=bar_height, color=vb._lighten(color, vb.LOSS_LIGHTEN),
                    edgecolor=color, linewidth=0.4, zorder=3)
        left += wall_time


def fig3_pipeline_time(summaries: dict[tuple[str, ...], dict],
                       stages: dict[str, dict]) -> Path:
    """The whole run and its stages on one scale, separated by a gap and a rule.

    The pipeline bar is the only place the run's load / compute / save split appears,
    so it has to stay. It is not a stage, though, so it sits above the stage rows with
    a blank row and a divider between them; both are drawn on the same x scale, which
    is what makes the comparison honest.
    """
    import visualise_benchmark as vb

    rows_ = step_rows(summaries)
    stage_rows = [tags for tags in rows_[1:]
                  if not (len(tags) == 2 and tags[-1] in vb.SPAN_TAGS)]
    stage_rows = vb._chronological_rows(stage_rows, vb.first_start_ns(RUN_LOGS))
    labels = {tags: TAG_LABELS[tags[1]] for tags in stage_rows
              if len(tags) == 2 and tags[1] in TAG_LABELS}
    children = vb._tag_children(summaries)
    whole_wall = summaries[("pipeline",)]["wall_time_ns_total"] / 1e9
    whole_cpu = summaries[("pipeline",)]["cpu_time_ns_total"] / 1e9
    path = FIGURES / "figC1-pipeline-time.svg"
    xmax = max(whole_wall, whole_cpu) * 1.25
    with plt.rc_context({"font.size": 8.0, "axes.titlesize": 8.0,
                         "axes.labelsize": 8.0, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 8.0}):
        fig, ax = plt.subplots(figsize=(FIG_W, 4.0))
        fig.subplots_adjust(left=0.34, right=0.98, top=0.82, bottom=0.12)
        ax.set_xlim(0, xmax)
        ax.grid(axis="x", alpha=GRID_ALPHA)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)

        # Pipeline row, then a normal row gap, then the stages. One x scale for all.
        _phase_bar(ax, summaries, children, ("pipeline",), 0.0, 0.30, -0.20, 0.20)
        stage_y = [0.9 + index for index in range(len(stage_rows))]
        for y, tags in zip(stage_y, stage_rows):
            _phase_bar(ax, summaries, children, tags, y, 0.34, -0.18, 0.18)
        ax.axhline(0.50, color=DIVIDER, linewidth=0.8, zorder=2)
        # One label column after the longer bar: the bars differ in length, so
        # labelling each bar at its own end would shift CPU time to the right.
        label_x = max(whole_wall, whole_cpu) + 4
        ax.text(label_x, -0.20, "wall time", ha="left", va="center",
                fontsize=7.5, color=MUTED)
        ax.text(label_x, 0.20, "CPU time", ha="left", va="center",
                fontsize=7.5, color=MUTED)
        ax.set_yticks([0.0] + stage_y)
        ax.set_yticklabels(["Pipeline"] + [labels[tags] for tags in stage_rows])
        ax.set_ylim(stage_y[-1] + 0.5, -0.5)
        ax.set_xlabel("seconds")

        handles = [
            Patch(facecolor=vb.SPAN_COLORS[span], edgecolor=vb.SPAN_COLORS[span],
                  label=vb.SPAN_LABELS[span])
            for span in vb.SPAN_TAGS
        ]
        handles.append(Patch(facecolor=vb.REMAINDER_COLOR,
                             edgecolor=vb.REMAINDER_COLOR, label="other"))
        handles.append(Patch(facecolor=vb._lighten(vb.REMAINDER_COLOR,
                                                   vb.LOSS_LIGHTEN),
                             edgecolor=vb.REMAINDER_COLOR, label="I/O wait"))
        ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01),
                  ncol=5, frameon=False, fontsize=7.2, columnspacing=1.0,
                  handlelength=1.2, handletextpad=0.4, borderaxespad=0.0)
        fig.savefig(path, format="svg")
        plt.close(fig)
    return path


def fig5_pipeline_memory(stages: dict[str, dict]) -> Path:
    """Peak resident memory per step, with the run peak marked on reflectance."""
    peaks = [stages[stage]["peak_mb"] * MIB_TO_GB for stage, *_ in STAGE_ROWS]
    rows = [(text, value) for (_, text, *_), value in zip(STAGE_ROWS, peaks)]
    values = [value for _, value in rows]
    run_peak = max(values)
    path = FIGURES / "figC2-pipeline-memory.svg"
    fig, ax = plt.subplots(figsize=(FIG_W, 2.85))
    fig.subplots_adjust(left=0.34, right=0.98, top=0.92, bottom=0.16)
    ax.grid(axis="x", alpha=GRID_ALPHA)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)

    peak_index = values.index(run_peak)
    colours = [NEUTRAL] * len(values)
    colours[peak_index] = INK
    ax.barh(range(len(rows)), values, height=BAR, color=colours,
            edgecolor="none", zorder=3)
    for index, value in enumerate(values):
        label(ax, value + value * 0.02, index, f"{value:.1f} GB", bold=True)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([text for text, _ in rows])
    # Emphasise the run peak with weight and ink, not with a label inside the bar.
    for index, text in enumerate(ax.get_yticklabels()):
        text.set_color(INK if index == peak_index else MUTED)
        if index == peak_index:
            text.set_fontweight("bold")
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(0, max(values) * 1.22)
    ax.set_xlabel("peak resident memory (GB)")
    fig.savefig(path, format="svg")
    plt.close(fig)
    return path


def main() -> int:
    FIGURES.mkdir(exist_ok=True)
    radiance = medians_radiance()
    memory = medians_radiance_memory()
    stages = medians_stages()
    phases, unmapped = stage_phases()
    for note in check_phases_fit(stages, phases):
        print(f"note: {note}")
    if unmapped:
        print(f"note: tags with no stage in the figure: {', '.join(unmapped)}")
    (ROOT / "raw" / "radiance-medians.json").write_text(
        json.dumps(radiance, indent=2) + "\n")
    (ROOT / "raw" / "pipeline-stage-medians.json").write_text(
        json.dumps(stages, indent=2) + "\n")
    (ROOT / "raw" / "radiance-memory-medians.json").write_text(
        json.dumps(memory, indent=2) + "\n")
    for path in (fig1_radiance_time(radiance), fig2_radiance_memory(memory),
                 fig3_pipeline_time(tag_summaries(), stages), fig5_pipeline_memory(stages)):
        print(f"wrote {path.relative_to(ROOT)}  ({path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
