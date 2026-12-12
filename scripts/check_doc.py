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

``raw/`` is written by ``make measure`` and is not part of the package, so without a
batch of rows this exits 1 with the file to produce rather than touching the document
on disk: a table whose rows are missing is an error, never a placeholder to write over
the numbers.

Usage
    python scripts/check_doc.py            # check, exit 1 if anything is stale
    python scripts/check_doc.py --write    # regenerate the blocks in place
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# The scripts import each other and the checkout's own package, so both ends of the
# tree are on the path; the command therefore works from a fresh clone, without an
# installed massipipe or an exported PYTHONPATH.
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

DOC = ROOT / "EXPERIMENTS.md"
RAW = ROOT / "raw"


# --------------------------------------------------------------------------- #
# rows
# --------------------------------------------------------------------------- #
MIB_TO_GB = 1.048576 / 1000   # peaks are MiB, the labels are decimal GB


class MissingSource(Exception):
    """A table's rows are absent or empty, so the table cannot be derived.

    Raised rather than returned as a placeholder: ``--write`` used to bake
    ``_raw/... missing_`` into the document, and the check after it then passed,
    so a lost measurement silently replaced the table it belonged to.
    """


def rows(name: str) -> list[dict]:
    path = RAW / name
    if not path.exists():
        raise MissingSource(f"raw/{name}")
    try:
        read = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except json.JSONDecodeError as exc:
        raise MissingSource(f"raw/{name} (not valid JSONL: {exc})") from exc
    if not read:
        raise MissingSource(f"raw/{name} (empty)")
    return read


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
# The names the thesis uses for the five implementations, so that a reader who has
# both documents open reads the same list in both.
IMPL_LABEL = {"reference": "Reference", "numpy-opt": "Optimised NumPy",
              "numpy-threaded": "Multithreaded NumPy", "numba": "Numba",
              "numba-parallel": "Numba parallel"}


def _radiance_medians() -> dict[str, dict]:
    out = {}
    for impl in IMPL_ORDER:
        by_image = [r for r in rows("radiance-matrix.jsonl") if r["impl"] == impl]
        if not by_image:
            continue
        entry = {metric: median([float(r[metric]) for r in by_image])
                 for metric in ("load_s", "prepare_s", "convert_s", "save_s",
                                "flush_s", "stage_s", "peak_stage_mb",
                                "output_mb", "intermediate_mb")}
        lo, hi = spread([float(r["stage_s"]) for r in by_image])
        entry.update(stage_min_s=lo, stage_max_s=hi, n=len(by_image))
        out[impl] = entry
    return out


def table_radiance() -> str:
    med = _radiance_medians()
    if not med:
        raise MissingSource("raw/radiance-matrix.jsonl (no arm rows)")
    base = med["reference"]["stage_s"]
    head = ("| implementation | load | compute | save | stage | stage range (all reps) | "
            "× today | stage RSS increase |\n|---|---|---|---|---|---|---|---|\n")
    lines = []
    for impl in IMPL_ORDER:
        if impl not in med:
            continue
        d = med[impl]
        save = d["save_s"] + d["flush_s"]
        lines.append(
            f"| {IMPL_LABEL[impl]} | {d['load_s']:.2f} s | {d['convert_s']:.2f} s | "
            f"{save:.2f} s | {d['stage_s']:.2f} s | "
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
        raise MissingSource("raw/pipeline-stages.jsonl (no stage rows)")
    total = sum(d["wall_s"] for d in med.values())
    # The step's own name is the row label: what each step does is one sentence of
    # prose above the table, because eleven columns of text do not read at any width.
    head = ("| step | wall (share) | CPU | load | compute | save | other | "
            "peak resident | files written |\n"
            "|---|---|---|---|---|---|---|---|---|\n")
    lines = []
    for stage, label, *_ in plot_results.STAGE_ROWS:
        if stage not in med:
            continue
        d, w = med[stage], phases[stage]["wall"]
        lines.append(
            f"| {label} | {d['wall_s']:.1f} s ({100 * d['wall_s'] / total:.1f} %) | "
            f"{d['cpu_s']:.1f} | "
            f"{w['data_load']:.1f} | {w['data_compute']:.1f} | "
            f"{w['data_save']:.1f} | {w['other']:.1f} | "
            f"{d['peak_mb'] * MIB_TO_GB:.2f} GB | "
            f"{int(d['products'])} |")
    # The row is the sum of the six stage medians, which is the denominator of every
    # share; it is not the median run (685.8 s), and the document says so.
    lines.append(f"| **six stages, summed** | **{total:.1f} s (100 %)** | "
                 f"**{sum(d['cpu_s'] for d in med.values()):.1f}** | "
                 f"**{sum(phases[s]['wall']['data_load'] for s in med):.1f}** | "
                 f"**{sum(phases[s]['wall']['data_compute'] for s in med):.1f}** | "
                 f"**{sum(phases[s]['wall']['data_save'] for s in med):.1f}** | "
                 f"**{sum(phases[s]['wall']['other'] for s in med):.1f}** | | "
                 f"**{sum(int(d['products']) for d in med.values())}** |")
    return head + "\n".join(lines) + "\n"

def table_radiance_memory() -> str:
    """What the read leaves behind, and what each converter adds on top of it.

    `VmHWM` is a high-water mark, so a single number for a stage cannot say which phase
    set it. `scripts/probe_radiance_memory.py` marks the process at the boundary: it
    records the RSS when the conversion starts and resets `VmHWM` there, so the second
    mark counts only the conversion. Every row must have verified that reset.
    """
    probe_rows = rows("radiance-memory.jsonl")
    grouped: dict[str, list[dict]] = {}
    for row in probe_rows:
        grouped.setdefault(row["impl"], []).append(row)
    # Column names are the thesis's (Table 7.2 and Section 5.5.3): the first is the
    # file, then the three quantities the memory experiment records.
    head = ("| implementation | file on disk | loading RSS increase | held after loading | "
            "conversion RSS increase | peak total RSS during conversion |\n"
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
            # file_mb is MiB: probe_radiance_memory.py divides st_size by 2**20. The
            # /proc figures beside it are KiB-derived and arrive already in MiB. Both
            # convert with MIB_TO_GB; dividing by 1000 would read the same 1.08 GB cube
            # as 1.03 GB here and 1.08 GB in the stage table.
            f"| {IMPL_LABEL.get(impl, impl)} | {get('file_mb') * MIB_TO_GB:.2f} GB | "
            f"{get('peak_load_mb') * MIB_TO_GB:.2f} GB | "
            f"{get('held_mb') * MIB_TO_GB:.2f} GB | **{spread} GB** | "
            f"{get('peak_convert_mb') * MIB_TO_GB:.2f} GB |")
    return head + "\n".join(lines) + "\n"


TABLES = {
    "radiance": table_radiance,
    "radiance memory": table_radiance_memory,
    "pipeline": table_pipeline,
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

    # The document's markers are validated before anything is written. An unpaired
    # END used to make partition() return an empty tail, and --write then cut the file
    # down to the first table: one dropped comment line could delete the report.
    for name in TABLES:
        begin, end = f"<!-- BEGIN table:{name} -->", f"<!-- END table:{name} -->"
        if text.count(begin) != 1 or text.count(end) != 1:
            print(f"marker error: table:{name} has {text.count(begin)} BEGIN and "
                  f"{text.count(end)} END marker(s), one of each is required")
            return 1
        if text.index(begin) > text.index(end):
            print(f"marker error: table:{name} has its END marker above its BEGIN marker")
            return 1

    # A table whose rows are missing is an error in both modes: the document keeps the
    # table it had, and the check says which file to produce, rather than --write
    # replacing the numbers with a placeholder that the next --check accepts.
    try:
        built = {name: build() for name, build in TABLES.items()}
    except MissingSource as exc:
        print(f"cannot build the tables: {exc}")
        print("The document is unchanged. Run the batch that writes raw/, then try again.")
        return 1

    stale = []
    for name in TABLES:
        begin, end = f"<!-- BEGIN table:{name} -->", f"<!-- END table:{name} -->"
        head, _, rest = text.partition(begin)
        old_table, _, tail = rest.partition(end)
        table = "\n" + built[name] + "\n"
        if old_table.strip() != table.strip():
            stale.append(name)
        text = head + begin + table + end + tail

    if args.write:
        if not stale:
            print(f"tables checked: {len(TABLES)}  stale: none, nothing to write")
            return 0
        DOC.write_text(text)
        print(f"rewrote {len(stale)} of {len(TABLES)} table(s) in {DOC.name}: {stale}")
        return 0
    print(f"tables checked: {len(TABLES)}  stale: {stale or 'none'}")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
