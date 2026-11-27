# Experiments: how the numbers were made

This document is the experimental chapter, not a lab notebook. It states one
question per experiment, the design that answers it, the result, and what the
result changes. Every table is generated from the JSONL rows in `raw/`; every
figure is generated from the same rows.

## The machine and the data

All measurements come from one machine: an AMD Ryzen 5 5600X (6 cores, 12 hardware
threads), 30.25 GB of RAM, Ubuntu on kernel 7.0.0-44, and the cubes on a second NVMe
(WD SN550, `/srv/fast`, not the boot drive). `raw/environment.json` records the
package versions, CPU governor, memory and disk state, and a SHA-256 of every input,
written by the batch itself. Absolute seconds belong to that machine; shares and
per-image ratios are what travel.

The corpus is twenty synthetic Pika L images, each 2 000 × 900 × 300 uint16 BIL,
1.08 GB. It is generated from one seed by `scripts/prepare_data.sh` (seed
`20260101`, fixed calibration names), so the same command produces the same bytes
on any day. Its file contracts are the delivered ones: the raw headers carry the
Pika L band centres, the `.icp` has the 504-member gain/shutter structure at
900 × 600, and the `.dcp` and `.spec` have 2 048 spectral samples. Only the
numerical values are synthetic. The fixed cubes for the memory experiments are
generated the same way.

## What one measurement is

1. **The cube is the unit.** Each image is one observation. Repeating a cell
   steadies it; it does not create evidence.
2. **A cell is one process, one image, one configuration.** Every cell is measured
   three times, interleaved, with the cell order rotated so no configuration always
   runs first. The pipeline experiment is the exception: it is three complete cold
   runs, because a pipeline run is the unit being measured.
3. **Correctness before timing.** Every implementation is proven element-identical
   to the reference before a clock touches it. A stage that computes different
   bytes measures nothing.
4. **Hot and cold are separate.** Cold means the kernel reports zero resident pages
   for the input (`mmap` + `mincore`), not that `posix_fadvise` was called.
5. **Report the median and its range.** When two ranges overlap, the text says the
   configurations are no different. No significance test is used: the
   configurations are deterministic transforms of the same input.
6. **Every quoted number is generated from `raw/`.** `scripts/check_doc.py`
   regenerates each table and fails if a table and its rows disagree.

### How peak memory is measured

Three numbers, defined once:

| name | instrument | meaning |
|---|---|---|
| **peak resident** | `VmHWM` in `/proc/self/status` | the highest resident set size the measured process reached in one window. It includes the input file's pages that the kernel has loaded. |
| **anonymous** | `RssAnon`, or the cgroup's `anon` counter | the part the process allocated and must hold; the kernel cannot drop it. |
| **file-backed** | peak resident minus anonymous | the input file's cache. The kernel may drop it under pressure, so it is not a requirement. |

B and D use a fresh process per cell, so the window is the cell. C resets the
mark at each stage boundary and reports that stage's peak. B resets the mark
between the read and the conversion, which is why its memory table separates
“peak after the read” from “the conversion adds”.

In one sentence for the thesis: *peak memory is the highest resident set size the
process reached in one window, read from the kernel's high-water mark; it is split
into anonymous memory, which the code must hold, and file-backed pages, which are
the input and which the kernel may reclaim.*

Experiment E is the exception and says so in its table: there the question is what
a cgroup can survive, so the reported number is the cgroup's own `memory.peak`.
A process peak can be higher than the cgroup peak because it counts mapped file
pages charged outside the cgroup; the E section uses only the cgroup number.

## The experiments at a glance

Each section changes one factor and holds the rest fixed. That is the whole design:

| experiment | one factor | held fixed | what is reported |
|---|---|---|---|
| **B** — radiance converters | the conversion implementation | reader, writer, image set | conversion and stage time, added memory |
| **C** — shipped pipeline | the stage | twenty images, cold start, product set | stage wall/CPU, peak resident memory |
| **D** — file layout | interleave and access pattern | the cube's contents, reader | read time and layout ranking |
| **E** — memory budget | cgroup `memory.max` | the stage cell, cold input, zero swap | the smallest cap that survives |
| **Scaling** | cube size, then image count | reader, writer, pipeline | stage time and peak memory |

## B. Five radiance converters

**Question.** Which implementation of the same radiance arithmetic is worth
shipping? The arithmetic is fixed: subtract dark, multiply by the conversion
frame, clamp negatives, optionally zero a pixel whose raw value reaches saturation,
and cast to uint16. Every arm is proven element-identical before timing.

**Design.** Five implementations × 20 images × 3 cold reps. The reader and the
writer are held fixed; only the conversion changes. `numpy-opt` and the threaded NumPy arm
use the same allocation: one preallocated float32 cube and one uint16 output. They
differ only in whether the line loop runs on one thread or twelve. The reference
keeps two float32 cubes alive; the fused kernels write straight into the uint16
output.

<!-- BEGIN table:radiance -->
| implementation | load | compute | save | stage | stage range | × today | peak of the cell |
|---|---|---|---|---|---|---|---|
| NumPy reference | 3.40 s | 1.738 s | 1.51 s | 6.59 s | 6.15-6.88 s | 1.00× | 6.49 GB |
| NumPy optimised | 3.36 s | 1.122 s | 1.51 s | 6.03 s | 5.85-6.11 s | 1.09× | 5.41 GB |
| NumPy parallel | 3.36 s | 1.013 s | 1.50 s | 5.89 s | 5.71-6.04 s | 1.12× | 5.54 GB |
| Numba | 3.42 s | 0.938 s | 1.23 s | 5.61 s | 5.39-5.70 s | 1.18× | 4.38 GB |
| Numba parallel | 3.38 s | 0.224 s | 1.23 s | 4.86 s | 4.71-4.98 s | 1.36× | 4.39 GB |

<!-- END table:radiance -->

![Where a radiance image goes](figures/figB1-radiance-time.svg)
![What the conversion allocates, on top of the image it inherited](figures/figB2-radiance-memory.svg)

**B.1 A 7.8× kernel is a 1.4× stage.** Conversion falls from 1.738 s to 0.224 s,
but the stage only falls from 6.59 s to 4.86 s, because loading and saving the
cube cost 3.40 s and 1.23-1.51 s and do not move. Load and save are 69-76 % of
the three NumPy stages and 88 % of the parallel one, so there is a ceiling no
converter can pass; reporting kernel speedups without the stage would report a
step, not the pipeline.

**B.2 Removing the whole-cube temporaries is worth 1.55× in conversion and 1.09×
in the stage.** One preallocated float32 cube and in-place arithmetic take conversion
from 1.738 s to 1.122 s and the stage from 6.59 s to 6.03 s, with the conversion's
added memory going from 4.32 GB to 3.24 GB (1.33× less).

**B.3 Threads on the same buffer buy 2 % of the stage, not memory.** With the
same whole-cube allocation as `numpy-opt`, twelve threads take conversion from
1.122 s to 1.013 s (1.11×) but the stage only from 6.03 s to 5.89 s (1.02×), and
the conversion adds 3.37 GB against 3.24 GB, so it saves no memory either. Both
parallel rows use twelve threads; the difference is the threading layer. The
fused kernels are the time win: 0.938 s single-threaded
(1.18× stage) and 0.224 s parallel (1.36× stage). Threads divide the arithmetic but
move the same bytes; only the fused kernel removes the whole-cube temporaries.

<!-- BEGIN table:radiance memory -->
| implementation | image on disk | peak after the read | held when the conversion starts | the conversion allocates | peak of the conversion |
|---|---|---|---|---|---|
| NumPy reference | 1.08 GB | 4.32 GB | 2.37 GB | **4.32 GB** | 6.69 GB |
| NumPy optimised | 1.08 GB | 4.32 GB | 2.37 GB | **3.24 GB** | 5.61 GB |
| NumPy parallel | 1.08 GB | 4.32 GB | 2.37 GB | **3.37 GB** | 5.74 GB |
| Numba | 1.08 GB | 4.32 GB | 2.37 GB | **1.13 GB** | 3.50 GB |
| Numba parallel | 1.08 GB | 4.32 GB | 2.37 GB | **1.14 GB** | 3.51 GB |

<!-- END table:radiance memory -->

**B.4 The read sets the floor; the conversion sets the rest.** Every arm peaks at
4.32 GB after the read, because that transient belongs to the reader and is over
before the converter runs. The stage then peaks at 6.49 GB for the reference,
5.41 GB for the one-cube NumPy arm, 5.54 GB for the same arm on twelve threads,
and 4.38-4.39 GB for the fused kernels. The conversion allocates 4.32, 3.24, 3.37, 1.13 and
1.14 GB respectively; that allocated column, not the stage peak, is what a different
implementation can change.

## C. The shipped pipeline

**Question.** On a real flight-sized workload, which stages own the run, how much
of the run is I/O, and which stages use more than one core?

**Design.** Twenty images, three complete fresh-process runs, each from certified
cold raw inputs, with the same product set. The run is the pipeline as shipped
except that three products not under study are skipped; the exact skip string is in
every row. One 10-image run is the count axis.

<!-- BEGIN table:pipeline -->
| step | what it does | wall | CPU | share | load | compute | save | other | peak resident | products |
|---|---|---|---|---|---|---|---|---|---|---|
| Quicklook | reads each raw image, writes PNG previews | 79.8 | 69.7 | 11.7 % | 71.5 | 0.0 | 6.8 | 1.5 | 4.55 GB | 20 |
| Radiance | raw → uint16 radiance + irradiance | 136.0 | 122.2 | 19.9 % | 62.6 | 44.8 | 30.9 | 0.0 | 6.70 GB | 80 |
| Radiance RGB imagery | reads radiance, keeps 3 bands, writes an RGB GeoTIFF | 75.8 | 65.9 | 11.1 % | 69.7 | 0.0 | 0.0 | 6.2 | 4.65 GB | 20 |
| Reflectance | radiance + irradiance → float32 reflectance | 181.0 | 161.6 | 26.5 % | 62.3 | 76.8 | 40.8 | 0.0 | 7.89 GB | 40 |
| Glint correction radiance | Hedley glint correction on the radiance product | 207.8 | 321.9 | 30.4 % | 68.6 | 108.0 | 31.9 | 0.0 | 6.30 GB | 40 |
| Mosaic | one 8-bit GeoTIFF per product | 2.4 | 1.9 | 0.4 % | 0.0 | 0.0 | 0.0 | 2.4 | 1.54 GB | 1 |
| **whole run** | | **682.8** | **743.3** | 100 % | **334.7** | **229.6** | **110.3** | **10.1** | | |

<!-- END table:pipeline -->

![Where a run spends its time, and its CPU](figures/figC1-pipeline-time.svg)
![Peak resident memory per step, with reflectance marked as the run peak](figures/figC2-pipeline-memory.svg)

Both figures keep the run separate from the stages. In the time figure it is the
Pipeline strip above a divider, on the same scale as the stages; each row has a wall
bar above a CPU bar, labelled at the end of the Pipeline row. In the memory figure it
is not a row at all, and the reflectance bar is highlighted as the run peak.

**C.1 The run is 65 % I/O and the largest step is glint correction.** Loading and
writing together are 445 s of 683 s; computing is 230 s. Glint correction is the
largest step at 207.8 s (30 %), then reflectance at 181.0 s (26 %), radiance at
136.0 s (20 %), quicklook at 79.8 s (12 %) and the RGB export at 75.8 s (11 %).
The mosaic is 2.4 s (0.4 %) and is nearly flat in image count: there is almost no
cross-image work in the run.

**C.2 The pipeline is effectively single-threaded except for glint.** Glint
correction uses 321.9 s of CPU in 207.8 s of wall (1.55×); every other step is at
or below 1.0×. A 20-image run therefore does not fill the box; the work that is
available to parallelise is inside each stage — lines and pixels of one cube — not
across images.

**C.3 The reflectance stage is the memory peak.** It reaches 7.89 GB for a 1.08 GB
uint16 input (7.3×) because it holds the radiance input, the float32 result and the
temporary of the conversion. That is the per-cube memory a scheduler has to find;
it is not a reason to run several cubes at once.

## D. File layout

**Question.** Does the file's interleave change what a reader costs?

**Design.** The same uint16 cube written three ways (`.bsq`, `.bil`, `.bip`), and
the same access patterns read from each. Fingerprints prove the three files hold
the same cube before any time is quoted.

<!-- BEGIN table:interleave -->
`rasterio`: seconds to perform one access pattern, median of the reps

| what the stage asks for | `.bsq` | `.bil` | `.bip` | fastest | does MassiPipe do this? |
|---|---|---|---|---|---|
| everything, one read | 1.499 | 3.138 | 1.813 | `.bsq` | yes, every stage |
| 1/32-image chunks, buffer reused | 1.202 | 1.974 | 1.413 | `.bsq` | not yet: this is the recommendation |
| one band (692 nm) | 0.063 | 0.067 | 1.118 | `.bsq` | yes, the RGB imagery keeps 3 of 300 |

`memmap`: seconds to perform one access pattern, median of the reps

| what the stage asks for | `.bsq` | `.bil` | `.bip` | fastest | does MassiPipe do this? |
|---|---|---|---|---|---|
| everything, one read | 0.570 | 0.479 | 0.457 | `.bip` | yes, every stage |
| 1/32-image chunks, buffer reused | 0.326 | 0.313 | 0.213 | `.bip` | not yet: this is the recommendation |
| one band (692 nm) | 0.003 | 0.014 | 0.046 | `.bsq` | yes, the RGB imagery keeps 3 of 300 |

<!-- END table:interleave -->

**D.1 Each reader prefers its own order.** GDAL is fastest on `.bsq` (1.50 s for a
whole cube) and slowest on `.bil` (3.14 s, 2.1× worse). The memory map is almost
layout-blind on a whole cube (0.46–0.57 s), because it returns the file's bytes as
strides. A one-band read reverses the ranking: 0.06–0.07 s for GDAL on `.bsq`/`.bil`
but 1.12 s on `.bip`. There is no single best layout; the access pattern and the
reader decide, and choosing the right reader is worth more than choosing a layout.

## E. Memory budget: from a peak to a requirement

**Question.** A peak measured on a box with RAM to spare is an occupancy, not a
requirement. What does a stage actually need to finish?

**Design.** Five readers × seven cgroup `memory.max` levels × three reps, with
`memory.swap.max = 0`, so a lower peak can only come from reclaiming file pages.
Each cell is the same stage cell as the scaling sweep, so the workload is unchanged.

<!-- BEGIN table:budget -->
| reader | smallest cap it survived | cgroup peak at that cap | cgroup peak uncapped | anonymous at that cap | stage at that cap | stage uncapped | killed at |
|---|---|---|---|---|---|---|---|
| memory map, whole cube | 1.10× (smallest tested) | 2.38 GB | 4.41 GB | 2.18 GB | 1.98 s | 1.50 s | 1.25× (1 of 3 reps) |
| rasterio, 1/32 chunk | 1.10× (smallest tested) | 2.38 GB | 2.52 GB | 0.35 GB | 2.73 s | 2.37 s | - |
| rasterio, 1/2 chunk | 1.25× | 2.70 GB | 4.55 GB | 2.36 GB | 3.20 s | 2.70 s | 1.25× (1 of 3 reps) |
| rasterio, whole cube | 2.50× | 5.40 GB | 6.70 GB | 4.51 GB | 3.15 s | 2.52 s | 2.00× and below |
| spectral, whole cube | 2.50× | 5.40 GB | 6.57 GB | 4.34 GB | 3.11 s | 2.43 s | 2.00× and below |

<!-- END table:budget -->

**E.1 A peak is not a requirement.** Rasterio in 64-line chunks survives the
smallest cap tested (1.10×) with a cgroup peak of 2.38 GB, while its uncapped cgroup
peak is 2.52 GB and its anonymous half is 0.35 GB. Nothing in the code changed;
the kernel simply took back file pages it had been leaving resident.

**E.2 The requirement boundary is about two to two and a half cubes for a
whole-cube reader, and about one for a chunked one.** Spectral and whole-cube GDAL
die at 2.00× and need 2.50× (5.40 GB); rasterio in half-image chunks survives
1.25× in two of three reps and all three at 1.50×; the memory map and rasterio in
1/32 chunks survive 1.10×. The order is not the order of their uncapped
peaks, because what decides survival is which pages are reclaimable.

**E.3 For a memory map the requirement is the output.** Its anonymous half is
2.18 GB at every budget — the output array — while its process `VmHWM` is about
4.3 GB. The difference is the input's file pages, which the kernel can drop. At
1.25× one of three map reps is killed even though 1.10× survives all three: the
boundary is a cliff, not a slope.

**E.4 A budget costs time as well as completion.** The map goes from 1.50 s
uncapped to 1.98 s at 1.10×; 64-line GDAL from 2.37 to 2.73 s; whole-cube GDAL from
2.52 to 3.15 s. Nothing slows in proportion to the pressure, but “fits” is not
free, and a stage that is killed has no time at all.

## Scaling

**Question.** Do the conclusions from one cube survive a different cube size and a
different number of images?

**Design.** The same stage at 500, 1 000 and 2 000 lines (float32 BIP, same
geometry), and the same pipeline on 10 and 20 images.

<!-- BEGIN table:scaling lines -->
| lines | on disk | reader | stage time | peak resident | of which the process allocated |
|---|---|---|---|---|---|
| 500 | 0.54 GB | `memmap` | 1.26 s | 1.08 GB | 0.54 GB |
| 500 | 0.54 GB | `rasterio` | 1.60 s | 1.30 GB | 1.28 GB |
| 500 | 0.54 GB | `spectral` | 1.19 s | 1.09 GB | 1.08 GB |
| 1000 | 1.08 GB | `memmap` | 2.47 s | 2.16 GB | 1.08 GB |
| 1000 | 1.08 GB | `rasterio` | 2.65 s | 2.40 GB | 2.37 GB |
| 1000 | 1.08 GB | `spectral` | 2.13 s | 2.17 GB | 2.16 GB |
| 2000 | 2.16 GB | `memmap` | 3.80 s | 4.32 GB | 2.16 GB |
| 2000 | 2.16 GB | `rasterio` | 5.27 s | 4.56 GB | 4.54 GB |
| 2000 | 2.16 GB | `spectral` | 4.51 s | 4.33 GB | 4.32 GB |

<!-- END table:scaling lines -->

<!-- BEGIN table:scaling images -->
| stage | 10 images: total | 10 images: per image | 20 images: total | 20 images: per image | change |
|---|---|---|---|---|---|
| `run_secondary_processing` | 103.9 s | 10.39 s | 256.8 s | 12.84 s | +24 % |
| `run_glint_correction` | 100.0 s | 10.00 s | 207.8 s | 10.39 s | +4 % |
| `run_raw_data_processing` | 54.4 s | 5.44 s | 136.0 s | 6.80 s | +25 % |
| `run_quicklook` | 39.5 s | 3.95 s | 79.8 s | 3.99 s | +1 % |
| `create_radiance_rgb_geotiff` | 28.0 s | 2.80 s | 75.8 s | 3.79 s | +35 % |
| `run_mosaics` | 1.4 s | 0.14 s | 2.4 s | 0.12 s | -12 % |

<!-- END table:scaling images -->

**S.1 Time grows with the cube; the ranking does not change.** Doubling the lines
roughly doubles the stage for every reader (map 1.26 → 2.47 → 3.80 s, GDAL
1.60 → 2.65 → 5.27 s, spectral 1.19 → 2.13 → 4.51 s). Peak memory is a straight
line through the origin at about twice the file, because a stage holds its input
and its output; the chunked stage is the one that breaks the line.

**S.2 Per-image cost is not constant across flight size.** From 10 to 20 images
the per-image change is +24 % for reflectance, +4 % for glint, +25 % for radiance,
+1 % for quicklook, +35 % for the RGB export and −12 % for the mosaic. The
10-image run is therefore not a scaled-down copy of the 20-image run: reads,
writes and the per-stage working set all respond to the longer flight. A flight
can be estimated as image count times a per-image cost only roughly, and the
stage mix, not one constant, is what the estimate needs.

## What this means for the pipeline

The evidence points one way: **process one cube at a time and parallelise inside
it.**

- **Memory.** The reflectance stage needs 7.89 GB for one 1.08 GB cube. On the
  30.25 GB box, two cubes in that stage would need about 16 GB and four about
  32 GB before any other process; chunking inside a cube cuts the anonymous
  requirement to 0.35 GB and lets a 1/32 chunk survive a 1.10× cgroup cap (E).
- **Bandwidth.** A plain 2 GB `copyto` runs at 29.1 GB/s on one thread and
  28.0 GB/s on twelve; one core already saturates the memory bus. Twelve NumPy
  threads gain 1.19×, while the fused kernel gains from removing temporaries and
  from cores together (B). More cubes in parallel would add contention, not
  bandwidth.
- **Disk.** C spends 445 s of 683 s loading and writing on one NVMe. Concurrent
  cubes would interleave reads and writes on the same device; they would not
  create throughput.
- **Page cache.** C deliberately does not evict between stages: stage *n+1* reads
  what stage *n* wrote. Several cubes at once would evict each other's
  intermediates and discard that reuse.
- **Granularity.** Every stage and product is per image; the only whole-flight
  stage, the mosaic, is 2.4 s of 683 s (0.4 %) and nearly flat in image count. Each
  cube's lines and pixels are embarrassingly parallel, which is where the
  parallel kernel already works.

The honest limit: the per-image stages are independent, so cross-cube parallelism
is possible and would divide wall time by the number of workers if memory,
bandwidth and disk were infinite. They are not. The design choice is to spend the
available memory on a larger cube or a faster reader, not on a second cube.

## Reproducing

```sh
# once, on a clean machine
sh scripts/prepare_data.sh /srv/fast/hsibench

# every experiment, three reps, in one quiet sequence
PYTHON=/srv/fast/hsibench/venv/bin/python \
HSI_DATA=/srv/fast/hsibench/data \
HSI_SKIP_PRODUCTS="radiance_gc_rgb reflectance_gc reflectance_gc_rgb" \
sh scripts/run_all.sh /srv/fast/hsibench/corpus /srv/fast/hsibench/corpus10
```

`raw/environment.json` names the exact Python, packages, kernel, governor, data
hashes and source hashes. `scripts/check_doc.py --check` regenerates every table
and fails if a table and its rows disagree; `pytest` runs the experiment tests.
The figures are regenerated by `scripts/plot_results.py`.

**What this cannot claim.** One machine, one disk, one filesystem; synthetic cubes
with smooth structure, so nothing here says how compression or real spectra behave;
only hot and cold states; a peak is resident memory, not a requirement until E
turns it into one; and the work is measurement, not optimisation, except for the
one `numpy-opt` converter measured in B. The irradiance spectra, calibration packs
and raw cubes are synthetic fixtures: they match the file layout and header
contract, not the sensor's radiometry, and no reflectance or glint product is
validated against real imagery.
