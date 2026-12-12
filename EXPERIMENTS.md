# Experiments: how the numbers were made

Everything quoted here comes from one batch that one machine ran. Each experiment says what
it asks, how it was measured and what came out, and closes with what the result changes in
the pipeline. Every table is generated from the JSONL rows in `raw/`, and every figure from
the same rows; the rows are the batch's output and are not part of the package, so the tables
below are the ones that batch wrote.

## The experiments at a glance

One factor changes per section and everything else is held fixed, so a difference between
two rows of a table is the factor and not the machine:

| experiment | one factor | held fixed | what is reported |
|---|---|---|---|
| **B**: radiance converters | the conversion implementation | reader, writer, image set | conversion and stage time, RSS increases |
| **C**: shipped pipeline | the stage | twenty images, cold start, product set | stage wall/CPU, peak resident memory |

## The machine and the data

All measurements come from one machine: an AMD Ryzen 5 5600X with 6 cores and 12 hardware
threads, 32 GB of DDR4-3000 memory, which the kernel reports as 30.25 GiB, Ubuntu Server
26.04 LTS on kernel 7.0.0-44, and the cubes on a second NVMe, a 1 TB WD Black SN750 mounted
at `/srv/fast` rather than the boot drive. The batch writes `raw/environment.json` itself,
with the package versions, the CPU governor, the free disk, a SHA-256 of every input file of
1 MB or more, and a SHA-256 of every source file it ran. Seconds belong to that machine;
shares and per-image ratios are what can be compared somewhere else.

The corpus is twenty synthetic Pika L images, each 2 000 × 900 × 300 uint16 BIL and 1.08 GB
on disk, which is 21.6 GB for the set. It is generated from one seed by
`scripts/prepare_data.sh` (seed `20260101`, fixed calibration names), so the same command
produces the same bytes on any day. Its file contracts are the delivered ones: the raw
headers carry the Pika L band centres, the `.icp` has the 504-member gain/shutter structure
at 900 × 600, and the `.dcp` and `.spec` have 2 048 spectral samples. Only the numerical
values are synthetic.

## What one measurement is

1. The cube is the unit. Each image is one observation. Repeating a cell steadies it; it
   does not create evidence.
2. A cell is one process, one image, one configuration. Every cell is measured three
   times, interleaved, with the cell order rotated so no configuration always runs
   first. The pipeline experiment is the exception: it is three complete cold runs,
   because a pipeline run is the unit being measured.
3. Correctness before timing. Every implementation is proven element-identical to the
   reference before a clock touches it. A stage that computes different bytes measures
   nothing.
4. Hot and cold are separate. Cold means the kernel reports zero resident pages for the
   input (`mmap` + `mincore`), not that `posix_fadvise` was called.
5. Report the median and its range. When two ranges overlap, the text says the
   configurations are no different. No significance test is used: the configurations are
   deterministic transforms of the same input.
6. Every quoted number is generated from `raw/`. `scripts/check_doc.py` regenerates each
   table and fails if a table and its rows disagree, or if a table's rows are gone.

### How peak memory is measured

Three numbers, defined once:

| name | instrument | meaning |
|---|---|---|
| **peak resident** | `VmHWM` in `/proc/self/status` | the highest resident set size the measured process reached in one window. It includes the input file's pages that the kernel has loaded. |
| **anonymous** | `RssAnon` | the part the process allocated and must hold; the kernel cannot drop it. |
| **file-backed** | peak resident minus anonymous | the input file's cache. The kernel may drop it under pressure, so it is not a requirement. |

B uses a fresh process per cell, so the window is the cell. C resets the mark at each stage
boundary and reports that stage's peak. B resets the mark between the read and the
conversion, which is why its memory table separates the loading RSS increase from the
conversion RSS increase.

An RSS increase is the extra memory reached above the resident set held when a phase begins,
so it is a rise and not a level. A peak is a level: the resident set the process itself
reached. The two cannot be added up or subtracted from one another without knowing which
window each came from.

## B. Five radiance converters

The question is which implementation of the same radiance arithmetic is worth shipping in
the package. The arithmetic is fixed: subtract a dark frame, multiply by the conversion
frame, clamp negatives, zero a pixel whose raw value reaches saturation, and store as
`uint16`. Every arm is proven element-identical before a clock touches it.

Five implementations, over 20 images and 3 cold reps each, with the reader and the writer
held fixed so that only the conversion changes. The optimised NumPy form and the
multithreaded NumPy form use the same allocation: one preallocated float32 cube and one
uint16 output. They differ only in whether the line loop runs on one thread or twelve. The
reference keeps two float32 cubes alive; the fused kernels write straight into the uint16
output. The multithreaded NumPy form lives in `scripts/radiance_arms.py` and not in the
package, so it is measured here and nowhere else.

<!-- BEGIN table:radiance -->
| implementation | load | compute | save | stage | stage range (all reps) | × today | stage RSS increase |
|---|---|---|---|---|---|---|---|
| Reference | 3.40 s | 1.74 s | 1.51 s | 6.59 s | 5.99-7.93 s | 1.00× | 6.49 GB |
| Optimised NumPy | 3.36 s | 1.12 s | 1.51 s | 6.03 s | 5.73-6.97 s | 1.09× | 5.41 GB |
| Multithreaded NumPy | 3.36 s | 1.01 s | 1.50 s | 5.89 s | 5.57-6.93 s | 1.12× | 5.54 GB |
| Numba | 3.42 s | 0.94 s | 1.23 s | 5.61 s | 5.28-6.34 s | 1.18× | 4.38 GB |
| Numba parallel | 3.38 s | 0.22 s | 1.23 s | 4.86 s | 4.68-5.19 s | 1.36× | 4.39 GB |

<!-- END table:radiance -->

![Where a radiance image goes](figures/figB1-radiance-time.svg)

*Time of one radiance cell, per implementation, split into load, conversion and save.*

![What the conversion allocates, on top of the image it inherited](figures/figB2-radiance-memory.svg)

*What the conversion adds on top of the input it inherited, per implementation, as a
multiple of the image on disk; the read is drawn for scale.*

The conversion is almost eight times faster, and the stage is 1.4 times faster. Conversion
falls from 1.74 s to 0.22 s, but the stage only falls from 6.59 s to 4.86 s, because loading
and saving the cube cost 3.40 s and 1.23-1.51 s and do not move. Loading and saving are 75 %
of the reference stage, 81-83 % of the other three forms, and 95 % of the parallel kernel,
so there is a ceiling no converter can pass. Reporting a kernel speedup without the stage
would report a step rather than a pipeline.

Removing the whole-cube temporaries speeds up the conversion by 1.55 times and the stage by
1.09 times. One preallocated float32 cube and in-place arithmetic take conversion from 1.74
s to 1.12 s and the stage from 6.59 s to 6.03 s, with the conversion's RSS increase going
from 4.32 GB to 3.24 GB, a quarter less.

Threads on the same buffer give 2 % of the stage and save no memory. With the same
whole-cube allocation as the optimised form, twelve threads take conversion from 1.12 s to
1.01 s (1.11 times) but the stage only from 6.03 s to 5.89 s (1.02 times), and the
conversion's RSS increase is 3.37 GB against 3.24 GB, so it saves no memory either. The
stage ranges overlap (5.73-6.97 s against 5.57-6.93 s), so the two forms are reported as no
different, and the recorded ranges are what the thesis reports: the parallel compiled form
stays entirely below the serial one. Both parallel rows use twelve threads; the difference
is the threading layer. The fused kernels are the time win, 0.94 s in the serial kernel
(1.18 times the stage) and 0.22 s in the parallel one (1.36 times). Threads divide the
arithmetic but move the same bytes; only the fused kernel removes the whole-cube
temporaries.

<!-- BEGIN table:radiance memory -->
| implementation | file on disk | loading RSS increase | held after loading | conversion RSS increase | peak total RSS during conversion |
|---|---|---|---|---|---|
| Reference | 1.08 GB | 4.32 GB | 2.37 GB | **4.32 GB** | 6.69 GB |
| Optimised NumPy | 1.08 GB | 4.32 GB | 2.37 GB | **3.24 GB** | 5.61 GB |
| Multithreaded NumPy | 1.08 GB | 4.32 GB | 2.37 GB | **3.37 GB** | 5.74 GB |
| Numba | 1.08 GB | 4.32 GB | 2.37 GB | **1.13 GB** | 3.50 GB |
| Numba parallel | 1.08 GB | 4.32 GB | 2.37 GB | **1.14 GB** | 3.51 GB |

<!-- END table:radiance memory -->

The read dominates the stage, and the conversion changes only what it allocates. Every arm
rises 4.32 GB while it reads a cube, because that transient belongs to the reader and is
over before the converter runs. The stage then reaches a peak RSS increase of 6.49 GB for
the reference, 5.41 GB for the optimised NumPy form, 5.54 GB for the same form on twelve
threads, and 4.38-4.39 GB for the fused kernels. The conversion's own RSS increase is 4.32,
3.24, 3.37, 1.13 and 1.14 GB respectively; that column, not the stage increase, is what a
different implementation can change.

Three numbers are in play and they are not interchangeable. The stage RSS increase and the
conversion RSS increase are both rises above the resident set held when that phase began, so
4.32 GB of the 6.49 GB stage increase is the read. The peak total RSS during the conversion
is a level rather than a rise: it is the 2.37 GB still held after the read plus what the
conversion allocates, so 2.37 + 4.32 gives the reference 6.69 GB, and 2.37 + 1.13 or 1.14
gives the compiled kernels 3.50 GB and 3.51 GB. A single 16-bit output cube is 1.08 GB, so
the compiled forms' 1.13 GB and 1.14 GB sit just above the size of the output they write.

## C. The shipped pipeline

This experiment asks where a flight-sized workload spends its time: which stages own the
run, how much of it is reading and writing, and which stages use more than one core.

It is measured on twenty images and three complete runs, each in a fresh process from
certified cold inputs, with the same product set. Glint correction fits one model per run
from a single reference image, the first cube of the set, and applies it to all twenty
cubes. The run is the pipeline as shipped, with three configured outputs left off
(`radiance_gc_rgb`, `reflectance_gc`, `reflectance_gc_rgb`), and every stage row records
that string. Glint correction is applied to the radiance cube and not to reflectance, so no
glint-corrected reflectance cube or three-band image of one is written, and the mosaic stage
writes one type rather than several. The six measured stages group the fourteen stages of
the reference implementation, so the radiance row holds the conversion, the irradiance
spectra and their wavelength calibration, and the reflectance row also holds the navigation
log processing and the geotransform calculation. Together they write 201 output files, ten
for each image plus the mosaic, and the last column of the table counts them.

The six steps in run order are the preview image (each raw cube read, one PNG written),
radiance processing (digital numbers to uint16 radiance, plus the irradiance spectra), the
three-band image (three bands of radiance to one GeoTIFF), reflectance (radiance over
irradiance, float32), glint correction (Hedley, on the radiance product) and the mosaic (one
8-bit GeoTIFF). In the table, wall, CPU, load, compute, save and other are seconds, the
share is the wall time as a fraction of the six-stage sum, the peak is resident memory in
decimal GB, and the last column counts the files the step writes.

<!-- BEGIN table:pipeline -->
| step | wall (share) | CPU | load | compute | save | other | peak resident | files written |
|---|---|---|---|---|---|---|---|---|
| Preview image | 79.8 s (11.7 %) | 69.7 | 71.5 | 0.0 | 6.8 | 1.5 | 4.55 GB | 20 |
| Radiance processing | 136.0 s (19.9 %) | 122.2 | 62.6 | 44.8 | 30.9 | 0.0 | 6.70 GB | 80 |
| Three-band image | 75.8 s (11.1 %) | 65.9 | 69.7 | 0.0 | 0.0 | 6.2 | 4.65 GB | 20 |
| Reflectance | 181.0 s (26.5 %) | 161.6 | 62.3 | 76.8 | 40.8 | 0.0 | 7.89 GB | 40 |
| Glint correction | 207.8 s (30.4 %) | 321.9 | 68.6 | 108.0 | 31.9 | 0.0 | 6.30 GB | 40 |
| Mosaic | 2.4 s (0.4 %) | 1.9 | 0.0 | 0.0 | 0.0 | 2.4 | 1.54 GB | 1 |
| **six stages, summed** | **682.8 s (100 %)** | **743.3** | **334.7** | **229.6** | **110.3** | **10.1** | | **201** |

<!-- END table:pipeline -->

![Where a run spends its time, and its CPU](figures/figC1-pipeline-time.svg)

*Wall and CPU time per stage, with the whole run above them on the same scale.*

![Peak resident memory per step, with reflectance marked as the run peak](figures/figC2-pipeline-memory.svg)

*Peak resident memory per step; reflectance, in bold, is the run's peak.*

Both figures keep the run separate from the stages. In the time figure it is the Pipeline
strip above a divider, on the same scale as the stages; each row has a wall bar above a CPU
bar, labelled at the end of the Pipeline row. In the memory figure the run's peak is not a
row at all: it is the reflectance step, whose label is set in bold.

Reading and writing are 65 % of the run, and glint correction is its largest step. Loading
and writing together are 445 s of the 682.8 s of stage time; computing is 229.6 s. Glint
correction is the largest step at 207.8 s (30.4 %), then reflectance at 181.0 s (26.5 %),
radiance processing at 136.0 s (19.9 %), the preview image at 79.8 s (11.7 %) and the
three-band image at 75.8 s (11.1 %). The mosaic is the smallest step at 2.4 s (0.4 %). Of
the 334.7 s of loading, 200.6 s is the three stages that re-read a product an earlier stage
has written: the three-band image 69.7 s, reflectance 62.3 s and glint correction 68.6 s.
The four phase columns and the wall column come from two instruments: the phases are
medians, across the three runs, of the spans the event log recorded inside each stage, and
the wall is the profiler's own bracket around that stage. The two need not add up, and do
not: radiance processing's four parts sum to 138.3 s around a bracket of 136.0 s, and the
summed row to 684.7 s around 682.8 s. The sum of the six stage medians is also not the
median run: the three runs took 672.3 s, 685.8 s and 704.7 s, a median of 685.8 s. The
shortest and the longest differ by 32.4 s, about 4.7 % of the median, and a range taken from
three runs may understate the spread a longer series would show.

Apart from glint correction, the run is single-threaded. Glint correction uses 321.9 s of
CPU in 207.8 s of wall (1.55 times); the other five steps sit between 0.80 and 0.90 times.
Across a whole run, processor time is 1.09 times the wall time, so the run keeps slightly
more than one core busy on average. A twenty-image run therefore does not fill the machine,
and what could be parallelised sits inside each stage, in the lines and samples of one cube,
rather than across images.

Reflectance is where the run needs the most memory. It reaches 7.89 GB, about 3.7 times the
2.16 GB float32 array it reads. The file is 1.08 GB on disk and the reader converts it to
32-bit floating point on load, so the input is one 2.16 GB array. The stage starts at 0.22
GB of resident memory and rises about 7.7 GB to that peak; the input and two equally sized
temporaries would be 6.48 GB, which is most of the rise. A peak cannot say which arrays were
in use while it was reached, so this does not establish that the stage held exactly three.
Twenty 2.16 GB cubes would exceed the 32 GB of the machine, so the memory a scheduler has to
find is per cube.

## What this means for the pipeline

The two experiments measure different things: the conversion implementation in B and the
whole pipeline in C. Neither shows what would happen with a different reader, a different
file layout, a smaller cube or two cubes in parallel, because none of those was measured.

- The reflectance stage needs 7.89 GB against the 2.16 GB array it reads, and that is the
  memory the run has to find room for, not memory the work needs. Nothing here measured what
  the stage would need if the cube arrived in pieces. In B, removing the whole-cube
  temporaries lowers the stage peak from 6.49 GB to 4.38 GB and the conversion's own peak
  from 6.69 GB to 3.50 GB, so the temporaries, not the input, set what the stage holds.
- C spends 445 s of its 682.8 s loading and writing, and 200.6 s of that is three stages
  reading a product an earlier stage wrote. The run is bounded by bytes rather than by
  arithmetic.
- B makes the conversion almost eight times faster, from 1.74 s to 0.22 s, while its stage
  falls only from 6.59 s to 4.86 s, a 26 % cut, because the bytes around the conversion
  dominate it.
- Twelve threads on the shared buffer give 2 % of the stage and no memory saving. The
  fused kernel's 26 % stage reduction comes with the compiled arithmetic and its smaller
  working set, and the parallel compiled form adds a further 13 % (4.86 s against 5.61 s).
- All of this is two measurements of one pipeline on one machine. Claims about other
  readers, layouts, cube sizes or several cubes in flight are outside what the rows
  contain.

## Reproducing

```sh
make data       # once: the twenty-image corpus, 21.6 GB
make measure    # every experiment, three reps, in one sequence
make check      # fail if a table in this document disagrees with raw/
make figures    # redraw figures/ from raw/
```

`make measure` runs `scripts/run_all.sh`, which does the rest of the work in order and
stops at the first failed step:

1. `scripts/preflight.py` refuses a truncated corpus, a missing calibration pack, an
   empty glint setting, or a disk that would fill before the batch ends. It runs before
   anything on disk changes, so a refused machine costs nothing. The rows a batch
   replaces are copied to `runs/previous/` first.
2. `scripts/record_env.py` writes `raw/environment.json`.
3. `scripts/bench_radiance.py verify` proves the five implementations agree element for
   element, then `scripts/bench_radiance.py run` measures B, one fresh process per cell.
4. `scripts/probe_radiance_memory.py` measures B's memory, resetting `VmHWM` at the
   boundary between the read and the conversion. It uses one of the corpus cubes; all
   twenty have the same dimensions.
5. `scripts/run_corpus_runs.sh` runs C three times, each from a certified cold start.
   This step runs last because it writes about 85 GB of output, and a fuller disk
   changes what a write costs. Every stage catches its own error, so a stage that wrote
   no product is a failed batch rather than a fast one.
6. `pytest`, then `check_doc.py --write` and `--check`, then `plot_results.py`: the tests
   pass, the tables are regenerated and verified, and the figures are redrawn.

The batch writes these files into `raw/`, which is not part of the package: `make measure`
writes them, `make check` reads them, and a copy of the code without a batch has none, so the
check names the file to produce rather than passing the table.

| file | what it holds | written by |
|---|---|---|
| `raw/environment.json` | the machine, the packages, and a hash of every input file of 1 MB or more | `record_env.py` |
| `raw/radiance-matrix.jsonl` | 300 cells: 20 images × 5 arms × 3 interleaved reps | `bench_radiance.py` |
| `raw/radiance-medians.json` | per-arm medians over those 300 cells | `plot_results.py` |
| `raw/radiance-memory.jsonl` | 15 memory cells: 5 arms × 3 reps | `probe_radiance_memory.py` |
| `raw/radiance-memory-medians.json` | per-arm memory medians | `plot_results.py` |
| `raw/run-1.jsonl`, `run-2.jsonl`, `run-3.jsonl` | one complete pipeline run each, one span per row | `profile_pipeline.py`, copied out of `runs/` by `run_all.sh` |
| `raw/pipeline-stages.jsonl` | the three runs' stage rows, concatenated | `profile_pipeline.py`, concatenated by `run_all.sh` |
| `raw/pipeline-stage-medians.json` | per-stage medians over the three runs | `plot_results.py` |

Every table here is the median of those rows and nothing else. A table is regenerated by
`make measure` and checked by `make check`; it is never edited by hand.

## What this cannot claim

One machine, one disk, one filesystem; synthetic cubes with smooth structure, so nothing
here says how compression or real spectra behave; only cold states after eviction is
certified; a peak is resident memory, which is an occupancy rather than a requirement; and
the work is measurement, not optimisation, apart from the converter forms compared in B. The
irradiance spectra, calibration packs and raw cubes are synthetic fixtures: they match the
file layout and header contract, not the sensor's radiometry, and no reflectance or glint
product is validated against real imagery.