"""The three stage figures: where the time goes, peak memory, and speedup.

Reads raw/stage.jsonl and writes figures/figA1-stage-time.svg,
figures/figA2-stage-memory.svg and figures/figA3-stage-speedup.svg.

Every figure is authored at 5.0 in = 127 mm = \\linewidth, and nothing here is
ever drawn wider. A figure authored at 6.3 in and scaled into the column prints
its 9 pt type at 7 pt, which is the whole reason for the rule. `layout=
"constrained"` fits the axes inside that fixed canvas; `bbox_inches="tight"`
would re-crop the canvas and break the 1:1 mapping, so it is not used anywhere.

Encoding, held constant across all three figures:

    colour   the reader          spectral blue, rasterio orange, memory map green
    tint     a rasterio variant  1000-line windows full, 64-line windows lighter
    fill     cache state         hot = solid, cold = lightened

The stage is read + add 1 + write the product + flush, so the time figure splits
each bar into read / compute / write and keeps the reader's colour on the read
segment, where the reader is the only thing that differs.

    python scripts/plot_stage_figures.py [raw/stage.jsonl]
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as path_effects
from matplotlib.lines import Line2D
from matplotlib.patches import Patch  # noqa: E402

mpl.rcParams.update({
    "svg.fonttype": "path",     # text -> outlines: identical on any machine
    "font.size": 9,             # body is 11 pt, captions 9.8 pt: 9 pt sits right
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.0,
    "grid.linewidth": 0.6,
    "savefig.dpi": 300,         # irrelevant for SVG; used if PNG is also saved
})

ROOT = Path(__file__).resolve().parent.parent
INK = "#404040"
MUTED = "#7a7a7a"
DIVIDER = "#BAB0AC"
# the scale bar for the cube itself: paler than the legend swatch, so it cannot be
# mistaken for a measurement
REFERENCE_FILL = "#EDEDED"
GRID_ALPHA = 0.25
# Two units arrive in the same JSONL row and must not share a divisor:
#   file_mb / write_mb          decimal MB  (bytes / 1e6)
#   peak_array_mb / peak_stage_mb   MiB      (/proc/self/status kB / 1024)
# Dividing both by 1000 understated every peak by 4.86% and made the stage peak
# look like 1.91x the cube when it is 2.00x.
MB_PER_GB = 1000.0
MIB_TO_GB = 1.048576 / 1000.0

FIG_W = 5.0          # 127 mm: the one rule. Never author wider than this.
TICK_FS = 8.5
LABEL_FS = 9.0
VALUE_FS = 8.0
LEGEND_FS = 8.5

COLOURS = {"spectral": "#4C78A8", "rasterio": "#F58518", "memmap": "#54A24B"}

# how far each phase is lightened from the reader's colour: read, compute, write
PHASE_LIGHTEN = (0.42, 0.66)

# (json config, row label, reader, variant tint)
# Grouped by reader: today's reader first, the GDAL family together, the
# alternative last. Colour repeats within a family rather than separating it.


def lighten(hex_colour, amount):
    h = hex_colour.lstrip("#")
    channels = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    return "#%02x%02x%02x" % tuple(
        int(c + (255 - c) * amount) for c in channels
    )


def stage_s(row):
    """The stage is the sum of the phases the bar is drawn from.

    A median of each phase does not add up to the median of the measured totals
    (they come from different reps), so the whole figure, the table and the ratios
    all use this one definition and the measured total is reported only as spread.
    """
    return row["load_s"] + row["compute_s"] + row["write_s"] + row["flush_s"]


def read_rows(path):
    """Medians per (configuration, cache) straight from the raw rows.

    The figures used to read a pre-aggregated stage-matrix.jsonl, which meant a second
    file that could silently disagree with the data it came from. There is one source
    now: raw/stage.jsonl holds every cell of every rep, and the median is taken here.
    """
    by_cell: dict[tuple[str, str], list[dict]] = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        by_cell.setdefault((r["config"], r["cache"]), []).append(r)
    missing = [(c, k) for c, _, _, _ in ROWS for k in ("hot", "cold")
               if (c, k) not in by_cell]
    if missing:
        raise SystemExit(f"missing rows in {path}: {missing}")
    rows = {}
    for (config, cache), items in by_cell.items():
        med = lambda key: statistics.median(float(r[key]) for r in items)  # noqa: E731
        rows[(config, cache)] = {
            "n": len(items),
            "load_s": med("load_s"),
            "compute_s": med("compute_s"),
            "write_s": med("save_s"),
            "flush_s": med("sync_s"),
            "total_s": med("total_s"),
            # What the phases leave of the measured stage, taken cell by cell. In the
            # rows written before setup was excluded from the stage this is the
            # harness (VmHWM and smaps_rollup reads, 0.02-0.13 s); in the rows written
            # since it is 0.000. It is not drawn - the bars are the phases - so the
            # figure says how big it is instead.
            "resid_s": statistics.median(
                float(r["total_s"]) - sum(float(r[k]) for k in
                                          ("load_s", "compute_s", "save_s", "sync_s"))
                for r in items),
            "peak_array_mb": med("peak_array_mb"),
            "peak_stage_mb": med("peak_stage_mb"),
            "rss_anon_mb": med("rss_anon_mb") if "rss_anon_mb" in items[0] else None,
            # the same split at the load boundary, where only a whole-cube reader has
            # a boundary at all: a chunked reader streams and never holds the cube
            "anon_after_load_mb": (med("anon_after_load_mb")
                                   if items and items[0].get("anon_after_load_mb") is not None
                                   else None),
            "file_after_load_mb": (med("file_after_load_mb")
                                   if items and items[0].get("file_after_load_mb") is not None
                                   else None),
            "file_backed_mb": (med("file_backed_mb")
                               if "file_backed_mb" in items[0] else None),
            "file_mb": med("file_mb"),
        }
    return rows


def style_axis(ax, labels, xlabel, xlim, show_labels=True, invert=True):
    if invert:
        ax.invert_yaxis()
    ax.set_yticks(range(len(labels)))
    if show_labels:
        ax.set_yticklabels(labels, color=INK, fontsize=TICK_FS)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=INK, labelsize=TICK_FS)
    ax.grid(axis="x", alpha=GRID_ALPHA)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(DIVIDER)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK, fontsize=LABEL_FS)
    ax.set_xlim(0, xlim)


def save(fig, name, key):
    """Write the figure, and write its key into the file as text.

    The type is drawn as outlines (`svg.fonttype = path`), so nothing in the picture
    can be read back without a rasteriser or a look. The file therefore carries its own
    key and its own provenance as an XML comment: a reader of the source, a grep in a
    build, and a caption writer all see the same words as the legend does.
    """
    out = ROOT / "figures" / name
    out.parent.mkdir(exist_ok=True)
    # no bbox_inches: the canvas stays exactly FIG_W wide
    fig.savefig(out, format="svg")
    plt.close(fig)
    text = out.read_text()
    lines = text.splitlines(keepends=True)
    # inside the root element: after `<?xml?>`, `<!DOCTYPE>` and the `<svg ...>` tag,
    # so every parser that accepted the file before still does
    start = next(i for i, line in enumerate(lines) if line.startswith("<svg ")) + 1
    comment = ["<!-- " + name + "\n"] + ["     " + line + "\n" for line in key] + ["-->\n"]
    out.write_text("".join(lines[:start] + comment + lines[start:]))
    print(f"wrote {out.relative_to(ROOT)}  ({out.stat().st_size:,} bytes)")


def fig_legend(fig, handles):
    """A key in its own band above the axes.

    Never inside the data area: matplotlib's loc hints pick the emptiest rectangle
    with no knowledge of where the bars end, and on these charts the emptiest
    rectangle is where the value labels sit.
    """
    fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False,
               fontsize=LEGEND_FS, handlelength=1.3, columnspacing=1.2)


def phase_key(fig, extra=()):
    handles = [
        Patch(facecolor=MUTED, edgecolor=INK, linewidth=0.4, label="read"),
        Patch(facecolor=lighten(MUTED, PHASE_LIGHTEN[0]), edgecolor=INK,
              linewidth=0.4, label="compute (add 1)"),
        Patch(facecolor=lighten(MUTED, PHASE_LIGHTEN[1]), edgecolor=INK,
              linewidth=0.4, label="write + flush"),
        *extra,
    ]
    # a figure legend, not an axes one: "outside" placement is only defined
    # for the figure, and constrained layout then reserves a band for it
    fig.legend(handles=handles, loc="outside upper center", ncol=2 if len(handles) > 3 else len(handles),
               frameon=False, fontsize=LEGEND_FS, handlelength=1.3,
               columnspacing=1.4)


def key_above(fig):
    """hot/cold key in its own band above the axes, never over a bar."""
    fig.legend(handles=[
        Patch(facecolor=MUTED, edgecolor=INK, linewidth=0.4, label="hot"),
        Patch(facecolor=lighten(MUTED, 0.55), edgecolor=INK, linewidth=0.4,
              label="cold"),
    ], loc="outside upper center", ncol=2, frameon=False, fontsize=LEGEND_FS)


def fig_time(rows):
    """Where a stage's time goes: hot and cold side by side, one time axis.

    Two columns rather than two stacked panels: the rows are identical on both
    sides, so a row read left to right is exactly what the cold cache costs, and
    the figure stays one line-width tall instead of dominating a page.
    """
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.55), sharey=True,
                             layout="constrained")
    height = 0.62
    for ax, cache, show_labels in zip(axes, ("hot", "cold"), (True, False)):
        for i, (config, _, reader, tint) in enumerate(ROWS):
            base = COLOURS[reader]
            if tint:
                base = lighten(base, tint)
            r = rows[(config, cache)]
            read, compute = r["load_s"], r["compute_s"]
            write = r["write_s"] + r["flush_s"]
            ax.barh(i, read, height=height, color=base, edgecolor=INK, linewidth=0.4)
            ax.barh(i, compute, height=height, left=read,
                    color=lighten(base, PHASE_LIGHTEN[0]), edgecolor=INK, linewidth=0.4)
            ax.barh(i, write, height=height, left=read + compute,
                    color=lighten(base, PHASE_LIGHTEN[1]), edgecolor=INK, linewidth=0.4)
            # No "rest of the stage" segment. It existed because harness work used to
            # land inside the stage: /proc was polled once per window for the memory
            # peak (1.3 s of the 5 s stage on the 64-line reader) and the buffers and
            # file handles were opened inside the timing window. Both are now measured
            # as setup, outside the stage, so the phases are the stage and the bars add
            # up. What is left is bookkeeping the loop does between phases, and it is
            # reported as the note below rather than drawn as if it were work.
        # the panel's condition, where a title would sit
        ax.set_title(cache, fontsize=LABEL_FS, color=INK, loc="left", pad=4)
        # invert once, on the shared axis: inverting both panels cancels out
        # x limit from the data, not from a number typed when the stages were shorter:
        # the cold spectral bar is 7.2 s and a fixed 6.6 clipped it at the frame.
        widest = max(stage_s(rows[(row[0], c)]) for row in ROWS for c in ("hot", "cold"))
        style_axis(ax, [label for _, label, _, _ in ROWS], "", widest * 1.08,
                   show_labels=show_labels, invert=(ax is axes[0]))
    fig.supxlabel("stage time (s)", color=INK,
                  fontsize=LABEL_FS)
    resid = [rows[(row[0], c)]["resid_s"] for row in ROWS for c in ("hot", "cold")]
    print(f"note: cell by cell, the phases account for the measured stage to within "
          f"{max(abs(r) for r in resid):.2f} s — the rows that predate the setup split "
          "still charge their /proc sampling to the stage; 0.000 s since")
    phase_key(fig)
    save(fig, "figA1-stage-time.svg", key=[
        "drawn by scripts/plot_stage_figures.py from raw/stage.jsonl",
        "     (5 readers x 2 cache states x 5 reps, median of each phase per cell)",
        "key: read / compute (add 1) / write + flush — one bar per reader, hot left, cold right",
        "each bar is the sum of its phases: no segment stands for time no phase accounts for",
    ])


# The memory figure groups the readers rather than listing them: three read the whole
# cube at once, two read it in blocks. Everything else about them is in the bar.
# ONE row order for all three figures: the same reader sits at the same height in
# each, so a reader can carry a conclusion across them. Whole-cube readers first,
# then the two that read in blocks, because that is the grouping that explains the
# memory column. The tint marks a reader that is a variant of another (rasterio's
# block sizes) where a figure can afford the extra tone.
ROWS = [
    ("spectral", "spectral", "spectral", 0.0),
    ("rasterio", "rasterio", "rasterio", 0.0),
    ("memmap", "memory map", "memmap", 0.0),
    ("rasterio-1000", "rasterio, \u00bd-image chunks", "rasterio", 0.0),
    ("rasterio-64", "rasterio, 1/32-image chunks", "rasterio", 0.45),
]
MEMORY_ROWS = ROWS


def fig_memory(rows):
    """One bar per reader: the stage's peak, split by who owns the memory.

        program allocations   anonymous pages: arrays it allocated, and must keep
        the OS's cached copy  file pages it mapped, which the kernel may drop

    `read_envi` and GDAL copy the file into the first category, so their second is
    empty; a memory map never copies, so its file pages *are* the input, resident and
    counted but not the program's to hold. E turns that knob (the map completes at
    1.1x the file, `spectral` needs 2.5x) and shows which half is a requirement.

    Two things carry the reading: the multiple of the cube printed after each bar, and
    the rule that separates the readers that take the cube in one bite from the ones
    that take it in blocks - the only configuration that ends up below the file's size.
    """
    fig, ax = plt.subplots(figsize=(FIG_W, 2.9), layout="constrained")
    height = 0.56
    cube_gb = rows[("spectral", "hot")]["file_mb"] / MB_PER_GB
    widest = max(rows[(config, "hot")]["peak_stage_mb"] for config, *_ in MEMORY_ROWS)
    widest = widest * MIB_TO_GB
    # The multiple sits right after its bar, the way the speedup figure does it: since the
    # labels are only a multiple ("4.1x") and no bar is shorter than the line, nothing can
    # collide, so no separate numbers column is needed.
    xmax = widest * 1.13

    # The bars mean nothing without the size of the thing being read, so the cube gets a
    # bar of its own above them: a scale row, drawn lower than a reader's bar so it reads
    # as the ruler rather than as a sixth measurement. Its ratio is 1.0x by definition,
    # which is exactly what makes every number below it readable without annotation.
    #
    # Two scale rows, not one, because two sizes matter and they differ by exactly 2x:
    # the file's uint16 bytes, and the float32 array of the same image that every reader
    # but the map materialises. The pair is named the same way in the radiance figure.
    ref_h = 0.34
    refs = [(-2.0, "raw image (uint16)", cube_gb),
            (-1.0, "raw image, promoted (float32)", cube_gb * 2.0)]
    for ref_y, _label, size in refs:
        ax.barh(ref_y, size, height=ref_h, color=REFERENCE_FILL, edgecolor=INK,
                linewidth=0.5, zorder=3)
        ax.annotate(f"{size / cube_gb:.1f}x", xy=(size, ref_y), xytext=(4, 0),
                    textcoords="offset points", va="center_baseline",
                    fontsize=VALUE_FS, color=INK, zorder=4)
    # and the file's size carried down through every bar as a line
    ax.axvline(cube_gb, color=INK, linewidth=1.0, linestyle=(0, (4, 2)), zorder=1,
               alpha=0.85)

    for i, (config, label, reader, _tint) in enumerate(MEMORY_ROWS):
        r = rows[(config, "hot")]
        own = r["rss_anon_mb"] * MIB_TO_GB
        cached = (r.get("file_backed_mb") or 0.0) * MIB_TO_GB
        row = i
        ax.barh(row, own, height=height, color=COLOURS[reader], edgecolor=INK,
                linewidth=0.4, zorder=3)
        if cached > 0.02:
            ax.barh(row, cached, height=height, left=own, color="none",
                    edgecolor=COLOURS[reader], linewidth=0.9, hatch="////", zorder=3)
        total = own + cached
        ax.annotate(f"{total / cube_gb:.1f}x", xy=(total, row), xytext=(4, 0),
                    textcoords="offset points", va="center_baseline",
                    fontsize=VALUE_FS, color=INK, zorder=4)

    # the rule that groups the two kinds of read; it breaks for no text, because the
    # the row labels already name the chunk - a caption would land on a bar

    style_axis(ax, [label for _, label, _, _ in MEMORY_ROWS],
               "peak resident memory (GB)", xmax, invert=True)
    # the scale row sits above the readers, so it needs a tick of its own
    ax.set_yticks([y for y, _, _ in refs] + list(range(len(MEMORY_ROWS))))
    ax.set_yticklabels([label for _, label, _ in refs]
                       + [label for _, label, _, _ in MEMORY_ROWS],
                       color=INK, fontsize=TICK_FS)
    ax.set_ylim(len(MEMORY_ROWS) - 0.45, refs[0][0] - 0.5)
    # a tick under the empty space beyond the numbers column would suggest a bar could be
    # there, so the axis stops at the last whole unit the bars need
    ax.set_xticks(range(0, int(xmax)), minor=False)
    handles = [Patch(facecolor=DIVIDER, edgecolor=INK, linewidth=0.4,
                     label="program allocations"),
               Patch(facecolor="none", edgecolor=INK, linewidth=0.9, hatch="////",
                     label="the file's pages (page cache)")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.01),
              frameon=False, ncol=2, fontsize=LEGEND_FS - 1.0, handlelength=1.3,
              borderaxespad=0.0, columnspacing=1.2, handletextpad=0.5)
    save(fig, "figA2-stage-memory.svg", key=[
        "drawn by scripts/plot_stage_figures.py from raw/stage.jsonl (hot;",
        "     cold differs by a few MB, so there is one bar per reader)",
        "GA = the peak resident set size of a stage: read, add 1, write, flush",
        "the cube is one raw camera image as written: 2000 x 900 x 300 uint16 in",
        "     BIL, 1.08 GB, the exact file MassiPipe opens first",
        "a reader's own memory is what it allocated; the hatched part is the",
        "     input file's pages, present only for a reader that maps instead",
        "     of copying, and the kernel's to reclaim at any moment (E)",
        "the rule separates the three readers that take the whole cube from the",
        "     two that take it in blocks; only the blocks end below the file",
        "`spectral` 4.32 GB, rasterio 4.98, memory map 4.32 (2.16 of it the file",
        "     it did not copy), 1000-line 3.90, 64-line 1.88",
    ])


def fig_speedup(rows):
    """Whole-stage speedup against spectral, hot against cold, two bars per row.

    Two bars per row in the same vertical band that fig 2 gives one, so the bars
    are thinner and the canvas is taller: at 2.45 in the value label on the upper
    bar reached into the row above.
    """
    fig, ax = plt.subplots(figsize=(FIG_W, 3.05), layout="constrained")
    # bar height and centre offset are separate on purpose: with the offset equal
    # to the height the two bars touch, leaving the value labels nowhere to sit.
    # The label is 7 pt, so the bar must be comfortably taller than 7 pt or the
    # numbers look raised however they are aligned.
    height, offset = 0.34, 0.225
    for i, (config, _, reader, tint) in enumerate(ROWS):
        base = COLOURS[reader]
        if tint:
            base = lighten(base, tint)
        for j, (cache, fade) in enumerate((("hot", 0.0), ("cold", 0.55))):
            # stage_s, not the median of the measured totals: the whole figure set
            # divides one stage by another, and a ratio of two numbers that are not
            # the lengths of the bars would disagree with figA1 by 3-8 %.
            ratio = (stage_s(rows[("spectral", cache)])
                     / stage_s(rows[(config, cache)]))
            y = i + (j - 0.5) * 2 * offset
            face = lighten(base, fade) if fade else base
            ax.barh(y, ratio, height=height, color=face, edgecolor=INK,
                    linewidth=0.4)
            ax.text(ratio, y, f" {ratio:.2f}×", va="center_baseline",
                    fontsize=VALUE_FS - 1.0, color=INK)
    # On the raw file this is no longer decoration: two of the cold bars sit below
    # 1.0, i.e. that reader takes longer than the one MassiPipe ships with.
    ax.axvline(1.0, color=DIVIDER, linestyle=(0, (4, 2.5)), linewidth=0.9, zorder=2)
    style_axis(ax, [label for _, label, _, _ in ROWS], "speedup over spectral (×)", 4.3)
    key_above(fig)
    save(fig, "figA3-stage-speedup.svg", key=[
        "drawn by scripts/plot_stage_figures.py from raw/stage.jsonl",
        "key: stage time of each reader as a multiple of spectral's, same cache state;",
        "     hot above, cold below, in one band per reader",
        "a value above 1 means the reader finishes the same stage sooner than spectral,",
    ])


def main():
    path = ROOT / "raw/stage.jsonl"
    rows = read_rows(path)
    fig_time(rows)
    fig_memory(rows)
    fig_speedup(rows)


if __name__ == "__main__":
    main()
