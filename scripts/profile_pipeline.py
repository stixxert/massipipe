#!/usr/bin/env python3
"""Run the MassiPipe pipeline with event profiling enabled.

Every processing stage is switched on (and allowed to overwrite existing
products) so that a single profile run covers all product types, including
reflectance and glint correction. Stages that need extra configuration - glint
correction reference images, for instance - still run only when that
configuration is present in the config file.

Examples:
    python scripts/profile_pipeline.py --profile-output run.jsonl DATASET
    python scripts/profile_pipeline.py --profile-output second-run.jsonl DATASET -config config.yaml
    python scripts/visualise_benchmark.py run.jsonl second-run.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))

from massipipe.config import write_config  # noqa: E402
from massipipe.pipeline import create_rad_converter, get_image_number, run, setup  # noqa: E402
from massipipe.irradiance import IrradianceConverter  # noqa: E402
from massipipe.timing import profile_events, profiled  # noqa: E402
from massipipe.utils import parse_arguments  # noqa: E402

from cache_control import dataset_inputs, evict_and_certify  # noqa: E402

# The five top-level stages, in the order pipeline.run() calls them.
# stage -> the product directories it is responsible for, by their field names on
# BaseProductPaths (the on-disk names are 1a_radiance, 2b_reflectance_gc, ...)
# The five pipeline stages, plus the steps that are expensive in their own right
# and would otherwise be charged to the stage that happens to call them. The three
# RGB previews are the case in point: each re-reads a whole product to keep three
# bands, and inside run_secondary_processing / run_glint_correction that read was
# indistinguishable from reflectance or glint compute. Bracketing them separately
# costs nothing and makes the stage table say what it means.
STAGE_PRODUCTS: dict[str, tuple[str, ...]] = {
    "run_quicklook": ("quicklook",),
    "run_raw_data_processing": ("radiance",),
    "create_radiance_rgb_geotiff": ("radiance_rgb",),
    "run_secondary_processing": ("reflectance",),   # rgb child measured separately
    "glint_correct_radiance_images": ("radiance_gc",),
    "create_glint_corrected_radiance_rgb_geotiff": ("radiance_gc_rgb",),
    "run_glint_correction": ("radiance_gc", "radiance_gc_rgb", "reflectance_gc",
                             "reflectance_gc_rgb"),
    "run_mosaics": ("mosaic", "mosaic_orthophoto"),
}

STAGE_NAMES = (
    "run_quicklook",
    "run_raw_data_processing",
    "run_secondary_processing",
    "run_glint_correction",
    "run_mosaics",
    "create_radiance_rgb_geotiff",
    "glint_correct_radiance_images",
    "create_glint_corrected_radiance_rgb_geotiff",
)


def _vmhwm_mb() -> float:
    """Peak resident memory so far, in MB, or 0.0 where /proc is unavailable."""
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def _vmrss_mb() -> float:
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def _count_products(runtime_context, stage: str, since_ns: int) -> int:
    """How many product files this stage wrote or rewrote while it ran.

    A stage that produced nothing shows `products: 0`, which is the difference
    between "this stage costs nothing" and "this stage did not run". MassiPipe
    catches and logs stage errors rather than raising, so a failed or unconfigured
    stage otherwise looks exactly like a fast one.

    Freshness, not existence: the count is of files modified since the stage began.
    Products left by an earlier run would otherwise make a stage that aborts today
    look like it did work, which is exactly how a silently failing glint stage hid
    itself once already.
    """
    total = 0
    for name in STAGE_PRODUCTS.get(stage, ()):
        directory = Path(getattr(runtime_context.base_product_paths, name))
        if directory.exists():
            total += sum(1 for path in directory.rglob("*")
                         if path.is_file() and path.stat().st_mtime_ns >= since_ns)
    return total


def reset_peak_mb() -> bool:
    """Restart the resident-memory high-water mark at the current RSS.

    Writing ``5`` to ``/proc/self/clear_refs`` resets ``VmHWM`` to the process's
    present RSS (Linux 4.0+). Without it the mark only ever rises, so a stage that
    follows a larger one reports zero growth even when it allocates — which is what
    made `run_glint_correction` look free. Returns whether the reset took effect;
    on any other platform the numbers fall back to a cumulative mark and the row
    says so in `reset_ok`.
    """
    try:
        Path("/proc/self/clear_refs").write_text("5")
    except OSError:
        return False
    return True


def instrument_stages(sink) -> None:
    """Record wall time, CPU time and resident memory per stage.

    Brackets nest: a child measured inside its parent gets its own row and its own
    peak, and the parent's wall time still contains the child's, so a reader must
    subtract (the figure does, via the child list) rather than add the rows up.

    Each stage is measured in its own window: the high-water mark is reset at the
    stage boundary, so `peak_mb` is the highest RSS reached *while that stage ran*,
    `inherited_mb` is the RSS it started from, and `added_mb` is what it allocated
    above that. Because a peak cannot sit below the RSS at reset, a stage that only
    frees memory reports `added_mb = 0` rather than a negative number — read
    `added_mb` as "allocated on top of what it inherited", not as its footprint.
    """
    import massipipe.pipeline as pipeline_module

    for name in STAGE_NAMES:
        original = getattr(pipeline_module, name)

        def wrapper(runtime_context, _original=original, _name=name):
            inherited = _vmrss_mb()
            reset_ok = reset_peak_mb()
            stage_start_ns = time.time_ns()
            started, cpu_started = time.perf_counter(), time.process_time()
            rusage_before = resource.getrusage(resource.RUSAGE_SELF)
            try:
                return _original(runtime_context)
            finally:
                rusage_after = resource.getrusage(resource.RUSAGE_SELF)
                peak = _vmhwm_mb()
                sink.write(json.dumps({
                    "stage": _name,
                    "wall_s": round(time.perf_counter() - started, 4),
                    "cpu_s": round(time.process_time() - cpu_started, 4),
                    "peak_mb": round(peak, 1),
                    "inherited_mb": round(inherited, 1),
                    "added_mb": round(max(0.0, peak - inherited), 1),
                    "rss_end_mb": round(_vmrss_mb(), 1),
                    "reset_ok": reset_ok,
                    "products": _count_products(runtime_context, _name,
                                                stage_start_ns),
                    # which stages were switched off for this run, so a share can
                    # never be read as a share of the full product set
                    "skip_products": " ".join(SKIP_PRODUCTS),
                    "majflt": rusage_after.ru_majflt - rusage_before.ru_majflt,
                    "minflt": rusage_after.ru_minflt - rusage_before.ru_minflt,
                }) + "\n")
                sink.flush()

        wrapper.__name__ = original.__name__
        setattr(pipeline_module, name, wrapper)


def _validate_profile_output(
    parser: argparse.ArgumentParser, profile_output: Path, cli_args: list[str]
) -> None:
    """Keep the event log separate from inputs and prevent accidental overwrites.

    MassiPipe's parser extracts the forwarded dataset, config, and calibration paths
    using the CLI's existing option spellings. Relative paths and symlinks are
    resolved before comparing them with the profile output. The output must be
    outside the dataset and calibration directories, must not replace the config
    file, and must not already exist (the later ``open('x')`` also enforces that).
    """
    cli_options = parse_arguments(cli_args)
    output_path = profile_output.resolve()

    # Directory inputs are protected as trees, not just as exact paths.
    protected_directories = [Path(cli_options.dataset_dir).resolve()]
    if cli_options.calibration_dir is not None:
        protected_directories.append(Path(cli_options.calibration_dir).resolve())
    if any(
        output_path == directory or directory in output_path.parents
        for directory in protected_directories
    ):
        parser.error("--profile-output must not be inside the dataset or calibration directory")

    # The config is a file input: forbid replacing that path, but not sibling outputs.
    if cli_options.config is not None and output_path == Path(cli_options.config).resolve():
        parser.error("--profile-output must not overwrite the config file")

    if output_path.exists():
        parser.error(f"profile output already exists: {profile_output}")


def parse_args(argv: list[str] | None = None) -> tuple[Path, list[str]]:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--evict-cache",
        action="store_true",
        help=(
            "evict the page cache for the raw and calibration files before the run, "
            "so the first stage reads them from the device, and certify the eviction "
            "by residency (mincore); the run aborts if the files are still cached"
        ),
    )
    parser.add_argument(
        "--prepare",
        action="store_true",
        help=(
            "do the once-per-dataset setup and exit: export the config template and "
            "unpack the calibration packs, so no one-time cost lands inside a "
            "measured run; requires no --profile-output"
        ),
    )
    parser.add_argument(
        "--profile-output",
        type=Path,
        required=False,
        help=(
            "new JSONL file for profile events; keep it outside the dataset/calibration "
            "directories and do not overwrite the config or an existing file"
        ),
    )
    profile_args, cli_args = parser.parse_known_args(argv)
    if not cli_args:
        parser.error("MassiPipe CLI arguments are required after --profile-output")

    if profile_args.prepare:
        return None, cli_args, False, True
    if profile_args.profile_output is None:
        parser.error("--profile-output is required unless --prepare is given")
    _validate_profile_output(parser, profile_args.profile_output, cli_args)
    return profile_args.profile_output, cli_args, profile_args.evict_cache, False


# Nothing is switched off by default. An earlier version skipped the glint correction
# on reflectance to save about 200 s per run, on the argument that it is the same code
# on a smaller cube - but it made every share in the stage table a share of a *reduced*
# run, and the pipeline would no longer be the pipeline as it ships. HSI_SKIP_PRODUCTS
# still exists for a sensitivity run, and its value is written into every stage row, so
# a table can never be read as a full-product run when it was not one.
SKIP_PRODUCTS = tuple(name for name in
                      os.environ.get("HSI_SKIP_PRODUCTS", "").replace(",", " ").split()
                      if name)


def enable_all_products(options: BaseModel, *, overwrite: bool = True) -> None:
    """Switch on every processing stage except the ones this experiment skips.

    Walks the nested configuration models (for example ``mosaic.radiance_gc_rgb``),
    so a stage added to the configuration is enabled here without further changes.
    A denied name is refused at every level, which is what we want: switching off
    ``reflectance_gc`` also switches off ``mosaic.reflectance_gc_rgb``, because a
    mosaic of products that are never written is not a measurement.
    """

    for name in type(options).model_fields:
        value = getattr(options, name)
        if isinstance(value, BaseModel):
            # The skip list names nested models ("reflectance_gc"), so it has to be
            # tested at the recursion point; leaf fields are only "create" and
            # "overwrite" and would never match a product name.
            if name in SKIP_PRODUCTS:
                if hasattr(value, "create"):
                    value.create = False
                if hasattr(value, "overwrite"):
                    value.overwrite = False
                continue
            enable_all_products(value, overwrite=overwrite)
        elif name == "create" or (name == "overwrite" and overwrite):
            setattr(options, name, True)


def setup_runtime(cli_args: list[str]):
    """Build the runtime context with every product switched on."""
    parsed_args = parse_arguments(cli_args)
    setup_args: dict[str, Any] = {"dataset_dir": parsed_args.dataset_dir}
    if parsed_args.config:
        setup_args["config_file_path"] = parsed_args.config
    if parsed_args.calibration_dir:
        setup_args["calibration_dir"] = parsed_args.calibration_dir

    runtime_context = setup(**setup_args)
    enable_all_products(runtime_context.config.massipipe_options)
    return runtime_context


def prepare_dataset(cli_args: list[str]) -> int:
    """Pay every once-per-dataset cost now, so no measured run pays it.

    Two of them are not page cache and cannot be evicted: the config template is
    exported on first setup, and each calibration pack is unzipped into its frame
    directory on first use (later runs log "Assuming calibration file already
    unzipped" and skip it). Doing them here is cheaper and more honest than
    discarding a whole measured run, which would hide them rather than remove them.
    """
    runtime_context = setup_runtime(cli_args)
    create_rad_converter(runtime_context)          # unpacks the .icp
    IrradianceConverter(runtime_context.calibration_paths.irradiance)   # unpacks the .dcp

    # Glint correction needs at least one reference image number in the config or
    # it logs an error and returns, which would show up as a stage that costs 0 %.
    # Set it here, once, so the run measures the stage instead of skipping it.
    options = runtime_context.config.massipipe_options
    changed = False
    if not options.radiance_gc.reference_image_numbers:
        raw_files = sorted(runtime_context.product_paths.raw)
        reference = get_image_number(raw_files[0]) if raw_files else 1
        options.radiance_gc.reference_image_numbers = [reference]
        changed = True
        print(f"Set radiance_gc.reference_image_numbers = [{reference}]")
    # The exported config is what the measured runs read back, so it has to carry
    # the switches --prepare used, or a skipped stage comes back from the file.
    config_path = runtime_context.bootstrap_options.config_file_path
    write_config(runtime_context.config.model_dump(), config_path)
    if changed or SKIP_PRODUCTS:
        print(f"Wrote the effective config to {config_path} "
              f"(skipped: {', '.join(SKIP_PRODUCTS) or 'nothing'})")
    print(f"Prepared {runtime_context.bootstrap_options.dataset_dir}: "
          f"config at {runtime_context.bootstrap_options.config_file_path}, "
          f"calibration packs unpacked")
    return 0


@profiled("pipeline")
def run_profiled_cli(cli_args: list[str]) -> int:
    run(setup_runtime(cli_args))
    return 0


def main(argv: list[str] | None = None) -> int:
    profile_output, cli_args, evict_cache, prepare = parse_args(argv)
    if prepare:
        return prepare_dataset(cli_args)

    if evict_cache:
        parsed_args = parse_arguments(cli_args)
        inputs = dataset_inputs(Path(parsed_args.dataset_dir),
                                parsed_args.calibration_dir)
        certified = evict_and_certify(inputs)
        print(f"Cold start: evicted {certified['files']} input files, "
              f"resident {certified['resident_before_mb']:.1f} -> "
              f"{certified['resident_after_mb']:.1f} MB of "
              f"{certified['largest_file_mb']:.1f} MB largest")
        if not certified["cold"]:
            raise SystemExit(
                "eviction not certified - the run would measure a warm read")

    profile_output.parent.mkdir(parents=True, exist_ok=True)

    stages_output = profile_output.with_name(profile_output.stem + "-stages.jsonl")
    with profile_output.open("x", encoding="utf-8") as output, \
            stages_output.open("x", encoding="utf-8") as stages:
        instrument_stages(stages)
        with profile_events(output):
            result = run_profiled_cli(cli_args)

    print(f"Wrote profile events to {profile_output}")
    print(f"Wrote per-stage memory to {stages_output}")

    # A stage that produced no product did not do its work: MassiPipe logs stage
    # errors and returns instead of raising, so this is the only place a skipped
    # stage can be caught. Reporting it as a 0 % share would be a false result.
    stages = [json.loads(line) for line in stages_output.read_text().splitlines()
              if line.strip()]
    silent = [row["stage"] for row in stages if row.get("products", 0) == 0]
    if silent:
        print("FAIL: these stages produced no products, so their share is not a "
              f"measurement: {', '.join(silent)}", file=sys.stderr)
        print("      check the run log in the dataset's logs/ directory",
              file=sys.stderr)
        return 3
    for row in stages:
        if not row.get("reset_ok", False):
            print(f"WARNING: peak for {row['stage']} is cumulative, not per stage",
                  file=sys.stderr)
            break
    print(f"Every stage produced products: {', '.join(str(r['products']) for r in stages)}")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
