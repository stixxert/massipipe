# MassiPipe: radiance conversion and pipeline measurements

MassiPipe ([repository](https://github.com/mh-skjelvareid/massipipe)) with four radiance
converters added next to the existing reference implementation, plus the timing and memory
instrumentation that measures them.

The measurements the report quotes come from this package: `massipipe/radiance.py` and
`scripts/radiance_arms.py` hold the conversions that were compared, `massipipe/timing.py` the
spans that timed them, and [EXPERIMENTS.md](EXPERIMENTS.md) is the measurement report, with
`figures/` beside it. Nothing here implements the design the report proposes: its properties
are specifications an implementation is judged against, and no part of this package runs them.

`make test` compares the shipped converters with the reference implementation on the same
inputs, on a fresh clone and with no corpus. To reproduce the tables, `make data` rebuilds the
corpus from one seed (21.6 GB) and `make measure` reruns the batch; `make check` then fails if
a table disagrees with the rows that batch wrote. The rows are not shipped.

## The radiance converters

Radiance conversion takes the raw digital numbers (DNs) of an image and turns them into
radiance: subtract a dark frame, multiply by the conversion frame, clamp negatives, zero the
spectra that hit saturation, and store the result as `uint16`. On a corpus image that means
reading a 1.08 GB cube, working on a float32 copy of it and writing a cube of the same
shape, so most of the time goes on moving bytes. How much of the arithmetic can be avoided,
and how much memory it needs, is what the five implementations in the report test.

Four of the five are in the package, behind one interface; the fifth only exists for the
benchmark:

| Converter | How it works | File |
|---|---|---|
| `RadianceConverter` (reference) | whole-cube NumPy expressions, with two full-size float32 cubes alive | `massipipe/radiance.py` |
| `NumpyOptimisedRadianceConverter` | one preallocated float32 cube, arithmetic in place | `massipipe/radiance.py` |
| `NumbaOptimisedRadianceConverter` | per-pixel compiled kernel writing straight into the `uint16` output | `massipipe/radiance.py` |
| `NumbaOptimisedParallelRadianceConverter` | the same kernel over `prange`, twelve threads | `massipipe/radiance.py` |
| `NumpyOptimisedThreadedRadianceConverter` | the optimised NumPy arithmetic over a thread pool; not in the package | `scripts/radiance_arms.py` |

The report calls these five the reference, optimised NumPy, multithreaded NumPy, Numba and
Numba parallel implementations, and its tables carry those names.

Choose one by setting it on the runtime context before the run:

```python
from massipipe.pipeline import setup, run
from massipipe.radiance import NumpyOptimisedRadianceConverter   # optional: another converter

context = setup("path/to/dataset")
context.config.massipipe_options.reflectance.create = True       # products are off by default
context.radiance_converter = NumpyOptimisedRadianceConverter
run(context)
```

A run that sets nothing uses `RadianceConverter` and behaves as the released pipeline does.
Its products are the same bytes as the released pipeline's for everything outside the
glint-corrected images: the radiance cube, the irradiance spectrum and their headers, the
three-band image, the preview image, the radiance mosaic, the reflectance cube and header,
the geotransform, the imudata JSON and the config file. The glint-corrected products cannot
be compared byte for byte anywhere, including between two runs of the released pipeline,
because glint correction trains on a random sample of the reference image and
`massipipe/utils.py` seeds no generator. The three alternative converters compute what the
reference computes, which `tests/test_radiance_arms.py` and `scripts/bench_radiance.py
verify` both check, and `scripts/compare_with_upstream.sh` repeats the product comparison
against a checkout of the released package.

## The measurement tooling

`massipipe/timing.py` wraps a stage or a conversion in a span and writes one JSONL line per
span with wall time and CPU time; peak resident memory is read from `/proc` around the
points where it grows, in `scripts/probe_radiance_memory.py` and
`scripts/profile_pipeline.py`. `scripts/` also builds the synthetic corpus from one seed,
checks that an input is cold before timing it, runs three complete pipeline runs with a
fresh process each, and regenerates every table and figure in the report from the measured
rows.

The pipeline runs through `setup()` and `run()` over a validated `RuntimeContext`, and
`python -m massipipe <dataset_dir>` does the same from the command line. Code written
against the released package's `Pipeline(dataset_dir).run()` needs the two calls in the
snippet above.

## Running the experiments

Install the dependencies once with conda and pip, build the corpus once, then run the
batch. The corpus is 21.6 GB and the batch takes roughly an hour on the machine described
in the report.

```sh
# 0. once: dependencies (GDAL and rasterio from conda, the rest from pip)
conda create -n massipipe python=3.12 && conda activate massipipe
conda install -c conda-forge gdal rasterio
pip install -e .[dev]

# 1. once: build the twenty-image synthetic corpus, 21.6 GB
make data

# 2. measure: five radiance implementations, a memory measurement, three cold pipeline runs
#    (about an hour of measurement on the machine in EXPERIMENTS.md)
make measure
```

Leave room on the disk. The pipeline writes about 85 GB of output into the corpus
directory, so plan for something like 110 GB free, and `scripts/preflight.py` stops the
batch before it starts if the disk cannot hold what the product set writes. The corpus goes
in `$HOME/hsibench/corpus`; `make data ROOT=/srv/fast/hsibench` and the matching
`make measure ROOT=...` put it on another disk. If the conda environment is not active,
name the interpreter: `make measure PYTHON=/path/to/python`.

After a batch, `make check` compares the report's tables with the rows the batch wrote and
`make figures` redraws the four figures. Neither of them measures anything again.

### What the package holds

The report and its four figures are part of the package. The rows they are generated from
are not: `make measure` writes `raw/`, a few hundred kilobytes of JSON lines describing what
one machine did on one day, and every table in the report is the median of those rows. So
`make check` and `make figures` need a batch before they can do anything, and they name the
file that is missing when there is none. `make test` runs without one. The rows stay out of
the package: `runs/` and `raw/` are where a batch writes them, and both are ignored.

### What each target runs

| Target | Command | What it writes |
|---|---|---|
| `make data` | `scripts/prepare_data.sh` | `$ROOT/corpus`: 20 raw cubes, calibration, one seed |
| `make measure` | `scripts/run_all.sh` | `raw/*.jsonl`, `runs/`, then tables and figures |
| `make check` | `scripts/check_doc.py --check` | nothing; fails if a table is stale or its rows are missing |
| `make figures` | `scripts/plot_results.py` | `figures/figB1…figC2.svg` |
| `make test` | `python -m pytest -q` | nothing |

`scripts/run_all.sh` runs everything in one sequence. It checks the corpus, the glint
setting and the free disk before it changes anything on disk, keeps the rows it is about to
replace in `runs/previous/`, and stops at the first failed step so that one `raw/` never
holds rows from two code states. The pipeline runs last, because it fills the disk and a
fuller disk writes more slowly.

### Environment variables

The defaults are what the report used. The variables are there so that a small corpus can
stand in for the twenty-image one, and so the settings the measurement depends on are
visible:

| Variable | Default | What it changes |
|---|---|---|
| `HSI_IMAGES`, `HSI_LINES` | 20, 2000 | corpus size for `make data`, and the count `preflight.py` expects |
| `HSI_SEED` | 20260101 | the corpus's seed; the same seed produces the same bytes |
| `HSI_FLIGHT` | flight01 | the flight folder name inside `0_raw/` |
| `HSI_FORCE` | unset | rebuild the corpus even if it already exists |
| `HSI_SKIP_PRODUCTS` | three products | the product set a pipeline run skips |
| `HSI_RADIANCE_WORKERS` | every CPU | threads in the two multithreaded radiance arms |
| `HSI_DATASET` | `$HOME/hsibench/corpus` | the dataset the benchmark and the memory measurement read |

For a quick check that the batch works, without the 21.6 GB corpus:

```sh
make data ROOT=/tmp/smoke HSI_IMAGES=2 HSI_LINES=120
make measure ROOT=/tmp/smoke HSI_IMAGES=2 HSI_LINES=120
```

That takes about two minutes and writes rows of its own, but it leaves the report's tables
and figures alone, since those belong to the twenty-image batch.

### What is in `scripts/`

```text
prepare_data.sh            build the corpus from one seed
make_synthetic_dataset.py  Pika L shaped cubes, headers, calibration, navigation
pika_l_spectral_grids.py   the Pika L band centres the corpus uses
preflight.py               refuse a corpus or a disk the batch cannot finish on
record_env.py              write raw/environment.json: the machine and its inputs
bench_radiance.py          experiment B: five arms, cold, three interleaved reps
radiance_arms.py           the multithreaded NumPy form, kept out of the package
probe_radiance_memory.py   B's memory: loading ↑, held after loading, conversion ↑
profile_pipeline.py        experiment C: one cold run, one row per stage
run_corpus_runs.sh         three cold pipeline runs, one process each
run_all.sh                 the whole batch in one sequence
check_doc.py               regenerate the tables from raw/, fail on drift
plot_results.py            redraw the four figures from raw/
figure_palette.py          the colours the figures share
visualise_benchmark.py     the per-run summary plot_results prints
cache_control.py           the one definition of a cold input
compare_with_upstream.sh   run this code and a released checkout, compare products
```

Inside the package, `massipipe/radiance.py` holds the converters, `massipipe/timing.py`
holds the spans, `massipipe/pipeline.py` the stages, and `massipipe/config.py` the runtime
context those stages read.

## Credits

MassiPipe, its documentation and the pipeline measured here are Martin Hansen Skjelvareid's
work, released under the terms in [LICENSE](LICENSE). Cite the released software:
[10.5281/zenodo.14748766](https://doi.org/10.5281/zenodo.14748766). The MASSIMAL project
background, the camera descriptions and the contribution guidelines are in the released
package's [README](https://github.com/mh-skjelvareid/massipipe#readme).
