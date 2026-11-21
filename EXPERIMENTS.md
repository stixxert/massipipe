# Six experiments, one method

The thesis asks one question — where does a hyperspectral cube actually cost
memory and time, and what changes if you stop needing it all at once — and
answers it with six experiments that share a single protocol. Presenting the
method once and applying it six times is the point: the methodology chapter
becomes a page, not three.

| | question | status |
|---|---|---|
| **A. Loaders and stages** | which reader, and what does a stage cost? | done — 5 readers × 2 cache states × 5 reps |
| **B. Radiance in isolation** | does the first per-pixel step need the whole cube? | done — 5 converters (3 designs) × 20 images × 3 reps, cold |
| **C. The pipeline as it ships** | where does a real run spend its time and memory? | done — 3 runs of 20 images |
| **D. The interleave** | does BIL / BSQ / BIP matter to how the cube is *used*? | done — 3 interleaves × 2 readers × 3 reported patterns (2 more measured, parked) |
| **E. The memory budget** | is the peak a requirement or an occupancy? | done — 5 readers × 7 caps |
| **scaling** | what changes when the cube or the flight gets bigger? | done — 3 cube sizes, 10 vs 20 images |

**What this replaces.** An earlier round of this work profiled the pipeline with
`massipipe/timing.py` on a Mac (`mac.jsonl`, `benchmark-mac-mean.png`,
`benchmark-mac-total.png` in the repository root) and produced a load-matrix note. Three of
its conclusions survive here as measurements rather than assumptions: the residency rule
(about 4× the file for `spectral`, 2× for GDAL, 1× for a map, measured at the load boundary
in A2 and visible again in the pipeline's own quicklook stage), the finding that a map
allocates nothing to read while its stage still allocates the output (A3), and the
per-product contiguity rule in *What Pika-L's `.bil` means for a map*. Everything else is superseded: the older artifacts report
wall-clock seconds from a laptop with no cache control, no peak-memory instrumentation and no
certified cold state, so their absolute numbers are not comparable with these and are not
used. `scripts/visualise_benchmark.py` from that round is kept and reused, because its way of
splitting a stage into load, compute and save is what figures A1 and C1 are drawn with.

## Why each experiment exists, and what would make it unnecessary

Five of the six experiments are not contributions; they are the measurements that make
experiment C's numbers mean something and that justify the design this thesis recommends.
Saying that plainly is cheaper than defending six contributions, and it forces a question on
every experiment: **does it produce a number that no published source gives for this
software, this hardware and this image size, and is that number used to decide something
later in this document?** If the first answer is "a source gives it", the source is cited and
only the part that differs is measured — usually the *fraction*, not the mechanism. If the
second answer is no, the experiment is cut.

| experiment | already published | the number no source gives | used to decide |
|---|---|---|---|
| **A. Loaders and stages** | that a memory map is zero-copy, that GDAL has a block cache, that chunked reads bound memory — all documented by their authors | the residency and requirement of each reader on the Pika-L 2 000-line cube, and the load share of a real stage (66 / 64 / 4 %) | the residency rule, the chunk recommendation, and how C's 8.25 GB peak is read |
| **B. Radiance in isolation** | that a compiled kernel beats NumPy loops by orders of magnitude (Milla & Rucci, 2022: 1 018× numba, 1 050× Cython over the best CPython), and that a kernel whose ceiling is bytes moved gains little from cores (Roofline: Williams, Waterman & Patterson, 2009) | the *fraction* of a real stage the conversion is (41 %), hence a 1.69× ceiling; and that `optimised` measures 1.00× against `reference` at 1.03 GB per image | the recommendation (threads, not micro-optimisation) and the claim that per-pixel work cannot be this pipeline's big win |
| **C. The pipeline as it ships** | nothing equivalent: MassiPipe's `timing.py` records wall and CPU time only, and nothing in the repository reports memory, so no profile of a full flight is published | every number in it | the contribution |
| **D. The interleave** | the BSQ/BIL/BIP rule (ENVI, Library of Congress); NV5's 0.750 / 0.706 / 0.738 s locally and 1.417 / 0.730 / 1.671 s over a network share; SIproc's I/O-bound conversion | the same question on local NVMe with GDAL *and* a map, at 2.16 GB, and the three-bands-out-of-a-`.bip`-product path every RGB imagery export takes | "keep the formats, convert nothing" — the layout moves a read 1.2-1.5× where the reader moves it 4-5× — and why per-band access through GDAL is a symptom of selective access |
| **E. The memory budget** | cgroup v2 `memory.max` semantics; the idea that a peak may be occupancy rather than requirement | the survival ladder per reader — 1.1× for a map and 64-line chunks, 1.5× for 1 000-line, 2.5× for a whole cube | that the map's resident peak is not a requirement, which is the memory argument of the whole document |
| **Scaling** | that cost grows with data volume | the flatness of cost *per image* from 10 to 20 images, and the −17…+15 % creep with one stage as the exception | that a 30-image run would not earn its cost (S6) — a negative result that still changes a decision |

**Contribution against preparation.** In thesis terms: A, B, D and E belong to the method and
preparation chapter, where they exist so that C can be read — C is the empirical chapter, and
the design rules the document ends with are the contribution. An experiment that is only
preparation is not weaker for being labelled so; it is weaker when it is presented as a
finding whose answer was already in a paper, which is exactly what this table prevents.

### Mechanism or multiplier: what each row has to earn

The table above is that test applied to whole experiments. Applied to *rows* it is one
question, and the question has an uncomfortable property: most of what a benchmark like this
can measure is already documented, and the only thing it can add is a factor.

**Does this row supply a number that a later sentence in this document uses?** If it does, it
is measured and reported. If it only demonstrates that a documented mechanism is present here
too — a map is zero-copy, a stride costs what it skips, a fused kernel moves fewer bytes than
an expression-by-expression NumPy path — then the mechanism is cited, the row is *parked* in
`raw/` beside its reason, and what gets measured instead is the **multiplier**: what that
mechanism is worth on this code, this cube and this hardware.

| rows | mechanism, and its source | the multiplier, which is ours | verdict |
|---|---|---|---|
| **A**, five readers | zero-copy mapping (`mmap(2)`; POSIX); GDAL's block cache and windowed reads (GDAL documentation); bounded memory from windowed reads (rasterio, xarray/Zarr documentation); that `spectral` returns float32 for any input (`spectral` documentation) | on a real uint16 `.bil`: resident 4.39 / 2.29 / 1.29 GB, i.e. 4.1× / 2.1× / 1.2× the file, across readers that differ by 2.9× in stage time; load share 66 / 64 / 57 %; and 0.20 GB once the GDAL cache is capped | **measure all five** — each is a reader MassiPipe can be pointed at, so the table *is* the decision |
| **A**, hot against cold | a map turns a read into page faults, and `mmap` only edits page tables — pages are populated on first access (Drepper, 2007, §7.5; `mmap(2)`) | cold costs the map 1.64× and `spectral` 1.08×, and it drops GDAL from 1.32-1.40× faster than `spectral` to 0.91-0.98× | measure the three factors, cite the mechanism |
| **A**, the step table | nothing — this is MassiPipe's own read path (`utils.py:140`) | `load()` plus `np.array()` hold 4.34 GB for a 1.03 GB file | measure: it is a diagnosis of this code, not of a library |
| **B**, kernel against loops | a compiled kernel beats CPython loops by three orders of magnitude (Milla & Rucci, 2022) | the conversion is 41 % of the cold stage, so the ceiling is 1.69× | measure the fraction, cite the ratio |
| **B**, threads against a fused kernel | a kernel whose ceiling is bytes moved gains little from cores, and every core shares one memory bandwidth (Roofline: Williams, Waterman & Patterson, 2009; Drepper, 2007, §6.4.3; STREAM: McCalpin, 1995) | 2.41× for buffers and threads inside NumPy; 1.69× for the stage; 21.6 GB moved by the NumPy path against 3.2 GB fused | measure the multiples, cite the model |
| **B**, five converters | — | 1.00 / 1.30 / 1.46 / 1.69× | **measure all five**: all five ship, so the table is the choice a user makes |
| **C** | nothing equivalent is published | every number | measure everything |
| **D**, whole cube, blocks, one band | the BSQ/BIL/BIP rule (ENVI; Library of Congress); its magnitude (NV5, 2015); conversion being I/O-bound (SIproc, PMC5386839) | 1.2-1.7× across layouts on local NVMe; 0.980 s for three bands out of a `.bip` product against 0.059 s out of `.bsq` | measure these three — they decide "keep the formats, convert nothing" and explain C's RGB-imagery waste |
| **D**, the other two patterns | a stride costs what it skips (Drepper, 2007, §6.4); GDAL pays per window it opens (GDAL block model) | nothing a later sentence uses, because MassiPipe does neither — and the map's layout-mismatch penalty is already D3's one-band row (0.002 s against 0.060 s) | **cut** — 36 of the 90 cells, parked in `raw/interleave-unreported.why` |
| **E** | cgroup v2 `memory.max` (kernel documentation) | the survival ladder 1.1× / 1.5× / 2.5× | measure the ladder, cite the semantics |
| **Scaling**, the 500 / 1 000 / 2 000-line sweep | cost growing with volume is arithmetic | no reader overtakes another between 0.54 and 2.16 GB, and each reader's slope is the residency rule | **keep** — see below |
| a second compiled implementation | Milla & Rucci measure exactly this comparison | — | cut, and never run |

**Three of the four cuts the first draft of this table proposed survived; one did not, and this
is what was applied.** D's two unused patterns are cut. The second compiled implementation was
never run and stays that way. The line sweep is **kept**, and the reason it was proposed for
cutting is wrong: "cost grows with volume" would be arithmetic, but that is not what the table
shows — it shows that no reader overtakes another between 0.54 and 2.16 GB, which is a result
that could have failed and is the licence for every number A reports at one cube size.

**A and B are kept whole, which is the part worth saying plainly.** Neither is a re-measurement
of a paper: A's table is five readers MassiPipe can actually be pointed at and B's is five
converters it actually ships, so in both cases the rows are alternatives a reader of this
thesis has to choose between, and the ordering is the finding. What changes is what the two
experiments may claim — A no longer claims to discover that a map is zero-copy and B no longer
claims to discover that a kernel beats a loop; those are cited, and each experiment keeps the
multiplier it supplies. Neither can be re-measured where this document was written, either:
A's whole-cube cells are killed by a 3.9 GB box before they write a row
(`raw/stage-1000-lines.why`) and B's corpus lives on the machine that holds the images, so
where a reader wants A or B repeated, the citation and the rows already on disk are not a
shortcut — they are what exists.

**Three kinds of run, and only one of them is a result.**

| kind | what it establishes | where it goes |
|---|---|---|
| **instrument** | the harness works, the arm is byte-exact, the accounting closes | `raw/*.why`, beside the file and never quoted here — `radiance-synthetic-0.25gb.why`, `stage-1000-lines.why` and `radiance-matrix.why` are three of these |
| **mechanism** | a documented property is present here too | the citation in the table above |
| **magnitude** | a number a later sentence consumes | a row in a results table |

The failure this prevents is a mechanism run dressed as a magnitude, which is what an
experiment reproducing a paper's result looks like from the outside — and it is the failure
`check_doc.py` now refuses to let back in: a parked pattern cannot be re-quoted in this
document without the check failing.

### The citations this leans on

Cited, and not re-measured anywhere in this document:

- **The interleave rule** — ENVI file-format specification; Library of Congress format
  descriptions of [BSQ](https://www.loc.gov/preservation/digital/formats/fdd/fdd000306.shtml),
  [BIL](http://international.loc.gov/preservation/digital/formats/fdd/fdd000304.shtml) and
  [BIP](http://international.loc.gov/preservation/digital/formats/fdd/fdd000305.shtml); and
  its measured magnitude on local and networked storage — [NV5, "Pixel
  Interleave", 2015](https://www.nv5geospatialsoftware.com/Learn/Blogs/Blog-Details/ArtMID/10198/ArticleID/15508/Pixel-Interleave-Why-You-Should-Care-and-How-To-Handle-It).
- **Format conversion is I/O-bound, not CPU-bound** — SIproc, *Biomedical Optics Express*
  ([PMC5386839](https://pmc.ncbi.nlm.nih.gov/articles/PMC5386839)).
- **Compiled kernels against CPython loops, and against each other** — A. Milla and E. Rucci,
  "Performance Comparison of Python Translators for a Multi-threaded CPU-bound Application",
  [arXiv:2203.08263](https://arxiv.org/abs/2203.08263); published version
  [doi:10.1007/978-3-031-05903-2_2](https://doi.org/10.1007/978-3-031-05903-2_2).
- **A kernel's ceiling is bytes moved, not cores** — S. Williams, A. Waterman and D. Patterson,
  "Roofline: an insightful visual performance model for multicore architectures",
  *Communications of the ACM* 52(4):65-76, 2009,
  [doi:10.1145/1498765.1498785](https://doi.org/10.1145/1498765.1498785).
- **The machine's sustainable bandwidth, and why more cores do not create it** — J. McCalpin,
  "Memory Bandwidth and Machine Balance in Current High Performance Computers", *IEEE TCCA
  Newsletter*, December 1995, and the STREAM benchmark
  ([cs.virginia.edu/stream](https://www.cs.virginia.edu/stream/)); U. Drepper, "What Every
  Programmer Should Know About Memory", Red Hat, 2007, §6.4.3 (bandwidth) and §7.5 (page
  faults) ([PDF](https://people.redhat.com/drepper/cpumemory.pdf)).
- **Zero-copy mapping** — `mmap(2)`; POSIX.
- **GDAL's block cache and its default size** — GDAL documentation; and bounded memory from
  windowed reads — rasterio and xarray/Zarr documentation.
- **What resident memory is made of** — `proc(5)`; `/proc/self/status`.
- **cgroup v2 `memory.max`** — kernel documentation.


## The method, shared by all of them

The machine, once, rather than in every section: one Linux box, 12 cores, 30 GB of RAM of
which about 10 GB was free while measuring, Ubuntu on kernel 7.0, the cubes and the corpus
on a second NVMe (a WD SN550, not the boot drive it started on). Absolute seconds belong to
that box; the shares and the per-image ratios are what travel.

1. **The cube is the unit of analysis.** Ten images are ten independent
   observations. Repetition steadies a cell; it does not create evidence.
2. **A cell is one process, one image, one configuration** — measured three
   times, interleaved, with the cell order rotated each rep so no configuration
   always runs first. Writes evict the page cache, so run order is a real bias
   and rotation is what removes it.
3. **The corpus is twenty cubes per configuration**, each at the Pika L ceiling
   of 2000 × 900 × 300 (1.08 GB as uint16), not a round number chosen for
   convenience.
4. **Correctness before timing.** Every implementation is proven identical to a
   reference implementation before a clock touches it. A benchmark whose two
   arms compute different numbers measures nothing.
5. **Hot and cold are separate, and cold is certified.** Cold means the kernel
   reports zero resident pages for the file (mmap + `mincore`), never that
   `posix_fadvise` was called — inside a container the host cache survives and
   "cold" silently measures warm.
6. **Report the median, and the range it came from.** One number per
   configuration: the median over every measured run of every image, with the
   smallest and largest measurement beside it. That is the whole report. A
   difference smaller than that range is not described as a difference — when two
   configurations' ranges overlap, the text says they are no different. **No
   significance test**, because the configurations are deterministic transforms of
   the same input: there is nothing to infer beyond what was measured.

7. **Every number in the write-up is machine-checked** against the JSONL it came
   from, before it is quoted.

### How peak memory is measured

**In one paragraph.** The number is the highest resident memory the process reached — *peak RSS*,
in MiB — read from the kernel's own high-water mark (`VmHWM` in `/proc/self/status`) by the
process doing the work, so nothing is sampled or estimated. The window is one cell: A, B, D and E
measure each cell in a fresh process, and C, which runs all five stages in one process, restarts
the mark at each stage boundary (`5` → `/proc/self/clear_refs`) and reports the peak, the memory
the stage started from, and what it added. Because resident memory counts the file pages a stage
has mapped, every peak is split into anonymous (memory the process must hold) and file-backed
(cache the kernel may drop) — which is why a memory-mapped read reports about the file's size
without needing it. Every configuration is measured three times and reported as the median with
its range.

**Four things to keep in mind when reading one.**

- `peak_mb` belongs to that window; `added_mb` is what the stage allocated above what it
  inherited, floored at zero, so a stage that only frees memory reads 0. Neither is "what the
  stage needs".
- The file-backed half of a peak is cache, not a requirement: the kernel drops it under pressure,
  which C and E exploit rather than suffer.
- A peak that moves between repetitions is a fact about the machine, not about the code, and a
  single window can only attribute a peak to the phase that reached it if that phase is given
  its own window: experiment B marks the process between the read and the conversion, so "the
  stage peaked at 6.48 GB" and "the conversion added 1.1 GB" are two different measurements and
  only the second one separates the implementations.
- Units: process memory is MiB (`/proc` kB ÷ 1024), file sizes are decimal MB in A and D and MiB
  in B — a 4.9 % split, so a ratio of a peak to an input size is good to two figures.

**Where the environment is the variable** (E), the peak is the cgroup's own `memory.peak` for a
group held at a fixed `memory.max` with swap off, so "how much can this run with" is measured
rather than inferred; the ladder is in the next section. No heap profiler is used anywhere — it
answers *which line* allocated, distorts the timing of the same cell, and cannot see the mapped
page cache that dominates a mapped read's peak.

**In the thesis.** *Peak memory is the highest resident set size a process reached in one
measured cell, read from the kernel's high-water mark inside the process that did the work; for
the pipeline, which runs in a single process, the mark is restarted at every stage so each stage
gets its own peak. Resident memory includes file-backed pages, so every peak is reported split
into anonymous memory — which the process must hold — and file-backed cache, which the kernel may
reclaim; a memory-mapped read therefore reports roughly the input's size without requiring it.
Peaks are medians of three runs, reported with their observed range.*

### Making the peak a controlled factor

The rules above still leave one hole: a peak measured on a machine with RAM
to spare is a measurement of *code times machine state*. Nothing forced the kernel
to reclaim the mapped input, so it stayed resident and the figure counted it. On a
box under memory pressure the same stage would report a lower peak and run slower,
and neither number would be wrong — which is exactly why a single peak cannot be
read as "what this stage needs".

The fix is to stop letting the machine choose. Every cell runs inside its own
cgroup v2 with a fixed `memory.max`, so the amount of memory available is a
**factor of the experiment**:

| what | how |
|---|---|
| pressure | `memory.max` = 3.0 / 2.5 / 2.0 / 1.5 / 1.25 / 1.1 × the cube, plus uncapped |
| swap | `memory.swap.max = 0` in every cell, so a lower peak can only come from reclaiming file pages — never from paging out the anonymous ones |
| peak | `memory.peak`, the kernel's own high-water mark for the cgroup, not a sampling of `VmHWM` |
| split | `memory.stat` sampled during the run (`anon`, `file`, `file_mapped`, `workingset_refault_file`), because it resets to zero when the cgroup empties |
| failure | `memory.events` `max` / `oom` / `oom_kill` — a cell that hit its cap and a cell that was killed are different results |
| host state | `MemAvailable`, `SwapTotal`/`SwapFree` and load average, recorded per row, because a swapping host makes its peaks incomparable |

The workload is not reimplemented: `bench_memory_budget.py` imports
`bench_stage.run_cell` and calls it unchanged, so a cell here is byte-identical to
the matrix it hardens.

Five hypotheses are fixed before the run, because they decide how the memory figure
may be quoted at all:

- **H1** The anonymous peak is invariant to the budget. What a stage must keep is
  decided by the code, not by the machine.
- **H2** The mapped input's residency falls as the budget tightens, and the peak
  follows the cap once the cap binds.
- **H3** Time rises with refault volume, and the stage still *completes* at a
  budget just above its anonymous requirement.
- **H4** CPU contention changes time, not peak memory.
- **H5** With swap allowed inside the cgroup the anonymous half is paged out and
  the peak falls below the reported `2×`. This is why every cell sets
  `memory.swap.max = 0` — and why a peak from the benchmark box, which ran with
  7 of 7 GB of swap in use, is not comparable with one from a non-swapping box
  until both are re-measured under this protocol.

The matrix is 5 configurations × 7 budgets × 3 reps = 105 cells, order rotated per rep
as in A, and it takes about 8 minutes on the 2.16 GB cube. The driver takes
`HSI_CONFIGS` and `HSI_BUDGETS` from the environment, appends every row, and resumes at
the next missing combination; it needs root, because cgroup children live under
`/sys/fs/cgroup`, so it is run as `sudo … bench_memory_budget.py run 2` after a one-time
`… setup`.

### Results

Five readers, seven budgets, three reps. The budget is a cgroup v2 `memory.max` on the
cell's own process, with `memory.swap.max = 0`, so nothing can be paged out and counted
as free. The table reports, per reader, the tightest budget it survived, what its peak and
its anonymous half were there, and what they were with no budget at all:

<!-- BEGIN table:budget -->
| reader | smallest cap it survived | peak there | of which anonymous | stage there | peak uncapped | stage uncapped | killed at |
|---|---|---|---|---|---|---|---|
| memory map | 1.10× (smallest tested) | 4.32 GB | 2.16 GB | 1.65 s | 4.32 GB | 1.49 s | - |
| rasterio, 1/32-image chunks | 1.10× (smallest tested) | 0.40 GB | 0.33 GB | 3.06 s | 1.88 GB | 3.76 s | - |
| rasterio, ½-image chunks | 1.50× | 2.47 GB | 2.36 GB | 3.32 s | 3.90 GB | 3.27 s | 1.25× and below |
| rasterio | 2.50× | 4.52 GB | 4.45 GB | 3.47 s | 4.98 GB | 3.49 s | 2.00× and below |
| spectral | 2.50× | 4.32 GB | 4.32 GB | 6.06 s | 4.32 GB | 5.79 s | 2.00× and below |

<!-- END table:budget -->

**E1 — the peak was an occupancy, not a requirement.** Squeeze the budget and the readers
that can stream simply stream: `rasterio` in 64-line chunks peaks at 0.40 GB under the
tightest budget against 1.88 GB with no budget at all, and its anonymous half falls to
0.33 GB. Nothing about the code changed; what changed is that the kernel could take back
the pages it had been leaving resident. Any peak measured on a box with RAM to spare is
therefore an upper bound on what a stage *uses*, not a statement about what it *needs*.

**E2 — the requirement boundary is two to two and a half cubes for a whole-cube reader,
about one for a chunked one.** `spectral` and whole-cube GDAL both die at 2.00× and need
2.50×; GDAL in 1 000-line chunks needs 1.50×; both a memory map and GDAL in 64-line chunks
survive the smallest budget tested, 1.10× of the file. The ordering is exactly A's
ordering of peaks, which is what makes it a property of the code rather than of the
machine.

**E3 — for a memory map the requirement is the output, not the input.** The map's
anonymous half is 2.16 GB at every budget — one cube, which is the product it allocates
and writes — while its resident peak stays 4.32 GB, i.e. the whole input as the file's own
pages. Its cgroup peak never exceeds the budget, so half of what it touches is cache the
kernel drops under pressure. This is the clearest single statement of why a memory map
reads as `1×` the file: the read is the file's pages, and they are reclaimable.

**E4 — the budget costs completion, not speed.** Stage time barely moves with the cap —
1.65 s against 1.49 s for the map, 3.06 s against 3.76 s for 64-line chunks, 6.06 s
against 5.79 s for `spectral` — so a stage either fits or is killed; it does not get
slowly worse. That is the practical argument for a chunked stage, and it is about
*completing* rather than about being fast.

**E5 — what this arm does not measure.** `file_mapped_max_mb` and `refault_mb` read 0 in
every row, so *how* a materialising reader released memory — GDAL's block cache first,
then clean input pages — is an inference from the numbers above rather than a
measurement, and it is stated as such. H4 (CPU contention) was not run, and H5 is enforced
by `swap.max = 0` rather than tested.


## The cube, and the three fields in its header

**Question.** Before any reader can be swapped, one thing has to be settled: is a
memory map a *format* — something the pipeline would have to migrate to, convert to,
or write differently — or is it a way of *opening the file that already exists*?

It is the second. A MassiPipe image is a pair of files: a text header and a block of
bytes with no internal structure except the order of its three axes. Every reader
does the same three things with those bytes — find where the data starts, decide
which axis varies fastest, and decide how to pair bytes into numbers — and they
differ only in *who* does it. `spectral` parses the header in Python and copies the
bytes into a new array. GDAL does the same work in C. A memory map does neither: it
tells the kernel "these bytes are my array", and the array is the file.

So a map is not a format. Nothing on disk changes, no product is rewritten, and every
other tool in the project still reads the same files. What a map needs is that the
header be parsed *correctly*, by whoever sets up the mapping.

### What the header has to say

Six fields decide the mapping, and three of them are the ones that get forgotten:

| field | why the mapping needs it | if it is ignored |
|---|---|---|
| `samples`, `lines`, `bands` | the shape of the array | wrong shape, wrong everything |
| `data type` | ENVI's number for the element type: 12 = `uint16`, 4 = `float32`, 5 = `float64` | wrong element size, silently misaligned after the first element |
| `interleave` | which axis varies fastest on disk: `bsq` bands, `bil` lines, `bip` samples | reads the right bytes in the wrong order — a plausible-looking cube |
| `byte order` | `0` little-endian, `1` big-endian | every value byte-swapped |
| `header offset` | bytes to skip before the first value | the whole cube shifted by that many bytes |

The failure mode is what makes this worth a section: **none of these mistakes raises
anything.** NumPy maps the file, reads numbers from the wrong places, and returns
them. `scripts/check_mmap_header.py` demonstrates it on the real Pika-L image that
ships with MassiPipe (25 lines × 900 samples × 300 bands, uint16, BIL) and on two
deliberately awkward variants of it:

| file | spectral | careful map | naive map |
|---|---|---|---|
| as delivered (offset 0, little-endian) | mean 604.104 | equal | equal |
| a header offset of 1 024 bytes | mean 604.104 | equal | **differs, mean 604.103** |
| big-endian (`byte order = 1`) | mean 604.104 | equal | **differs, mean 25 697.204** |

No exception in any row; the middle row is the dangerous one, because a reader who
did not check would have accepted an array that differed from the truth in the third
decimal of its mean. The rule that follows is not "do not memory-map" but "parse the
header, and prove the parser on files with a nonzero offset and big-endian values" —
which is what the script does, and what the reader in
`massipipe/utils.py` would have to do before a map can be trusted on data from
another provider.

### What Pika-L's `.bil` means for a map

Pika-L writes interleaved-by-line (`.bil`) raw files and MassiPipe writes its products
by-pixel (`.bip`), so a reader that maps files has to be right for both. It is the same
code: the header says `interleave = bil`, the map is created over the same flat bytes, and
the array that comes back is `(lines, bands, samples)` — the order the bytes are in. To
hand a stage the pipeline's `(lines, samples, bands)` there is one `np.moveaxis`, which is
a *view* (a change of strides) and not a copy, so a `.bil` file is mapped correctly and for
nothing.

What the interleave does change is the cost of touching the result, and that is experiment
D: every step that streams (a sum, a slice, one band) is indifferent to strides, while a
step that must rearrange the whole cube pays it.

There is one more consequence, and it decides who should use a map. A *contiguous* float32
array in `(lines, samples, bands)` is the layout an operation wants, and whether a map gives
it for free depends on the product, not on the format: a BIP float32 product
(`reflectance`, `reflectance_gc`) is already exactly that, so `np.ascontiguousarray` is a
no-op and costs nothing; a BIP uint16 product (`radiance`, `radiance_gc`) is contiguous but
the wrong dtype, so it costs one cast; and any `.bil` file costs a full copy, because the
view is strided. That is why the answered question is "which products can be mapped for
free", not "can ENVI be mapped" — two of MassiPipe's four products, and the two biggest. So Pika-L's `.bil` is not a reason to
avoid a map; it is a reason to keep a stage either streaming or chunked, which C's rows do.
The two header fields that would break a map silently — a nonzero `header offset` and
big-endian `byte order` — are `0` and `0` in every Pika-L and MassiPipe header measured
here, which is exactly why they have to be read from the file rather than assumed.

### What can be memory-mapped at all

ENVI is the easy case, in every interleave. Other containers are not:

| container | memory-mappable | why |
|---|---|---|
| ENVI, `.bsq` / `.bil` / `.bip`, uncompressed | yes | the data is a flat block of values; only a strided *view* changes with the interleave |
| GeoTIFF, striped and uncompressed | yes | `tifffile.memmap` succeeds, but returns TIFF's own axis order, so a permutation is still needed |
| GeoTIFF, tiled, or DEFLATE | no | `ValueError: image data are not memory-mappable`: tiles and compression mean the stored bytes are not the array |
| NetCDF4 / HDF5 with chunks or compression | no | same reason; a NetCDF migration keeps zero-copy only through Zarr or uncompressed NetCDF |
| Zarr | yes | one file per chunk, and a chunk is the unit of reading anyway |

That table is the honest boundary of this work. The win below is measured on the
files MassiPipe writes and reads today — uncompressed ENVI — and it does not
transfer for free to a container that compresses or tiles its blocks.

**And what a map costs.** One number explains every "the memory map uses the file's size"
result in this document: a map allocates nothing to read. At the load boundary a mapped
stage has 0.00 GB of anonymous memory and the input's 1.08 GB of its own pages in the page
cache (finding A2); by the end of the stage it holds 1.08 GB of anonymous memory and 1.15 GB
of page cache, and the gigabyte it allocated is the *output cube* it had to produce, not the
input it read. A copying reader instead allocates 4.32 GB for the same 1.08 GB file, because
`spectral` copies it in float32 twice. The page-cache half is reclaimable at any moment and costs the process nothing when
the kernel takes it — which is why a map's resident peak can read as one file size, why
that is not the same as needing one file size, and why a shared machine makes the number
move (B2 measures exactly that movement: 4.38 to 6.49 GB across implementations that
differ by 11.6× in conversion time).


## Experiment A — a cube read, computed on and written

**Question.** Does swapping the reader change what a stage costs — in time, in memory, and
in *which kind* of memory?

**What it is.** A cell is a fresh process that runs the whole stage MassiPipe runs, not a
bare read: open the cube, `out = cube + 1`, write `out` as an ENVI BIP product in 64-line
blocks, `fsync`. The cube is **one raw camera image exactly as the Pika L wrote it** —
2 000 × 900 × 300 **uint16 BIL**, 1 080 000 000 bytes = 1.08 GB — because that is the file the
first stage of every flight actually opens. The product carries the input's dtype, so the
stage reads and writes the same number of bytes in every configuration and the only thing that
varies is the read; the harness casts, so a reader that promotes to float32 pays for the
promotion in its own array *and* in the cast the writer then does.

| factor | values |
|---|---|
| reader | `spectral` as `read_envi` ships it; rasterio whole-cube; rasterio in 1 000-line chunks; rasterio in 64-line chunks; a memory map |
| cache state | hot (the cube was read immediately before), and cold (`os.sync` + `POSIX_FADV_DONTNEED`, certified by `mincore` reporting 0.0 MB resident before the cell starts) |
| reps | 5, cell order rotated each rep so no configuration is always first |
| held fixed | the cube (1.08 GB uint16 BIL), the output dtype (uint16, the input's), the writer and its block size, and the disk (a second NVMe, a WD SN550, not the boot drive) |

One cell is one process, so a peak belongs to that cell alone. Cold is *certified* rather
than assumed: a cell that cannot prove the cube is out of page cache aborts instead of
measuring. Every field the read depends on — dtype, byte order, `header offset`, interleave —
is parsed from the cube's own `.hdr`, by the harness *and* by the memory map.

**What the stage costs.** Hot and cold, with the memory split into what the process
allocated and what is the input file's own page cache:

<!-- BEGIN table:stage-time -->
| reader | hot stage | cold stage | hot read | hot write | peak resident | of which it allocated | of which the file's pages | after the read: allocated | after the read: resident |
|---|---|---|---|---|---|---|---|---|---|
| spectral | 4.04 s | 4.35 s | 2.66 s | 1.14 s | 4.39 GB | 4.32 GB | 0.07 GB | 2.16 GB | 4.32 GB |
| rasterio | 3.06 s | 4.80 s | 1.97 s | 0.96 s | 2.29 GB | 2.22 GB | 0.08 GB | 1.14 GB | 2.24 GB |
| rasterio, ½-image chunks | 2.89 s | 4.42 s | 1.79 s | 0.98 s | 2.31 GB | 2.26 GB | 0.06 GB | n/a | n/a |
| rasterio, 1/32-image chunks | 3.17 s | 4.73 s | 1.81 s | 1.25 s | 1.29 GB | 1.23 GB | 0.06 GB | n/a | n/a |
| memory map | 1.10 s | 1.80 s | 0.04 s | 0.93 s | 2.23 GB | 1.08 GB | 1.15 GB | 0.00 GB | 1.08 GB |

<!-- END table:stage-time -->

![What a stage costs](figures/figA1-stage-time.svg)
![Peak resident memory, and whose it is](figures/figA2-stage-memory.svg)
![Faster than the reader used today](figures/figA3-stage-speedup.svg)

Each reader keeps its colour in all three figures (`spectral` blue, rasterio orange, memory
map green), and the two chunked rasterio rows are a lighter tint of the rasterio colour. All
three use the same five rows in the same order.

The memory figure has one bar per reader and one metric: **the peak of the stage**, split into
the only two places a process's memory can be. A program that reads a file either copies the
bytes into memory it owns — `read_envi` and GDAL both do — or maps them and lets the page cache
hold them. So a bar is *program allocations* (solid, the reader's colour) plus *the file's
pages, as the page cache holds them* (hatched) — the kernel's cached copy of the file's bytes,
which the process can read but cannot free. That second part is non-empty only where the reader
does not copy the input in, and there it is only part of the bar: the map's 2.23 GB is 1.08 GB
of the product it wrote (its own, solid) plus 1.15 GB of the input as the page cache holds it,
which it never copied and does not own. `spectral`'s 4.39 GB is entirely its own, and it is two
copies of a *float32* cube.

Three things carry the reading, and none of them needs the table:

- **Every number beside a bar is a multiple of the raw image on disk, 1.08 GB**, placed right
  after the bar it belongs to, as the speedup figure places its own. The two pale rows at the
  top are the scale it is measured against — *raw image (uint16)* at 1.0× by definition and
  *raw image, promoted (float32)* at 2.0×, neither of them a measurement. No row prints an
  absolute size: the bar is the size, read against the axis.
  Both memory figures name their references with those same two phrases, because the geometry
  is fixed at the Pika-L ceiling of 2 000 lines throughout and only the dtype and the size
  change. So `spectral` peaks at 4.1× the file, everything GDAL does at 2.1×, and only the
  smallest-chunk reader gets close to it at 1.2×.
- **The spread is a dtype fact before it is a reader fact.** Two readers hold a uint16 cube
  and two hold float32 cubes for the same file, and A2 shows which is which.
- **The chunked rows are two buffers each**, and the figures name a chunk by the share of the
  image it holds rather than by a line count, because the share is what the bar is made of:
  **½ image** (1 000 lines; 2 × 1.08 GB, which is the whole file in bytes) or **1/32 image**
  (64 lines; 2 × 0.07 GB, 6 % of it). That is what chunking bounds and nothing else — GDAL's
  own block cache is a second, larger term, and capping it takes the 1/32-image stage to
  0.20 GB (finding A4). The ½-image row still does not fit below the cube, because its
  buffers alone are twice the file. The exact line counts are in the table, which keeps them
  because the code has to choose one.

**What the table says.**

**A1. The read is 57-66 % of the stage for every reader except the map.** `spectral` spends
2.66 s of its 4.04 s stage in the read (66 %), GDAL's whole-cube read 1.97 s of 3.06 s
(64 %), in 1 000-line chunks 1.79 s of 2.89 s (62 %), in 64-line chunks 1.81 s of 3.17 s
(57 %). The memory map's read is 0.04 s of 1.10 s (4 %) — and that is not a faster read, it is
*no read at all*: the map creates a view, and its paging happens later, inside `cube + 1`, so
for the map the read cost is hiding in the compute column. For the four materialising readers
the load column is the whole read; for the map it is a pointer.

**A2. The three libraries return different things, and on this file that is what decides the
multiple.** Measured on the real image, with the file's own header:

| | returns | dtype | shape it gives back | allocated at the load boundary | resident at the load boundary |
|---|---|---|---|---|---|
| `spectral` (`read_envi`) | a copy, twice | **float32, always** (`ImageArray.format`) | `(lines, samples, bands)`, strided | 2.16 GB | 4.32 GB |
| rasterio (`src.read()`) | a new array, de-interleaved by GDAL | the file's own — **uint16** | `(bands, lines, samples)`, permuted to band-last for free | 1.14 GB | 2.24 GB |
| a memory map | a view | the file's own — **uint16** | `(lines, samples, bands)`, strided because the file is BIL | 0.00 GB | 1.08 GB |

`spectral`'s `load()` promotes any non-complex data to float32 and returns a copy of it, and
`read_envi` copies that again — 2.06 GB per copy from a 1.08 GB file — so its stage peaks at
4.1× the file while GDAL's and the map's peak at 2.1×. Rasterio never promotes: `src.read()`
allocates the file's own dtype. **Neither behaviour is an accident of the benchmark**: the
pipeline's own products are uint16 (`radiance`) and float32 (`reflectance`), so a reader that
silently reinterprets what is on disk changes both the arithmetic and the memory — and only
`spectral` does.

**A3. A reader either owns the file or borrows it.** Of the five configurations, four copy the
input into memory they own — `spectral` 4.32 GB, rasterio 2.22 GB (array plus GDAL's block
cache), the chunked rows 2.26 and 1.23 GB — and the fifth borrows it. Read the chunked rows by
what they hold, not by their line count: two buffers of **½ image** (1 000 of the 2 000 lines)
are 2 × 1.08 GB, which is exactly the whole uint16 file in bytes, so that configuration cannot
finish below the whole-cube read (2.31 against 2.29 GB); two buffers of **1/32 image** (64
lines, 3 % of it) are 2 × 0.07 GB, and the rest of that row's 1.23 GB is GDAL's cache. The memory map's bar is
half hatched for exactly that reason: 1.08 GB is the input as the **page cache** holds it and
1.08 GB is the **product it wrote**, because `out = cube + 1` allocates a result that the
writer serialises whatever read it. Both halves are real memory and both are in the peak; they
differ in who can take them back. The hatched half is the kernel's: it may drop those pages at
any moment and re-read them later, which is exact, not rhetorical — E caps a cgroup and the
map completes at 1.1× the file while `spectral` needs 2.5×, because only the solid kind has to
be found.

**A4. Chunking is the only thing that moves the peak, and GDAL's block cache hides most of
what chunking should have saved.** Read in 64-line windows, the stage peaks at 1.29 GB (1.2×
the file) instead of 2.29 GB; with `GDAL_CACHEMAX=64` the same row peaks at **0.20 GB — 0.19×
the file it is processing** — and gets 0.3 s faster. The 1 000-line row drops from 2.31 GB to
1.19 GB and from 2.89 s to 2.56 s. The default cache is 5 % of physical RAM (about 1.6 GB on
this 30 GB machine), and it is anonymous memory GDAL allocates, so it lands in the same peak as
the reader's own buffers and, at 64 lines, is nine times bigger than them. So the memory
argument for writing stages as loops is stronger than the uncapped numbers suggest, and it has
two terms: the buffers you choose, and the cache you forgot to choose.

**A4a. Chunking buys no speed, and the two chunked rows are not slower for the reason one would
guess.** The 1 000-line stage (2.89 s) is as fast as the whole-cube read (3.06 s) and the
64-line stage is 0.11 s slower, so the block size changes memory by 1.8× and time by 10 %.
Windowed reads save no I/O here: GDAL's ENVI driver exposes one line per block
(`block_shapes = (1, 900)`, which rasterio reports for this driver on both the BIL and BIP
interleaves), so a whole-cube read and a windowed read issue the same per-line block reads — and the 1 000-line read is in fact 0.18 s *faster* than the
whole-cube one (1.79 against 1.97 s), because it reads into a reused buffer instead of
allocating a 1.08 GB array (the same allocation effect as F11 in the appendix). The 64-line
row's extra time is all in its write phase (0.87 s against 0.58-0.60 s) and this experiment
does not establish why: the branch differs from the whole-cube one in that it interleaves
writes with reads rather than writing after all reads finish, and its buffer is band-first
(GDAL windows are band-first) where every whole-cube reader hands back a band-last array. It is
reported here as a measured difference and not explained.

**A5. Cold does not equalise the readers, it reverses two of them.** Certified cold, the map's
1.10 s becomes 1.80 s (1.64×) and stays 2.4× faster than `spectral`; `spectral` goes 4.04 →
4.35 s (1.08×); GDAL's whole-cube read goes 3.06 → 4.62 s (1.51×) and its windowed reads
2.89 → 4.41 s and 3.17 → 4.73 s, so **cold, GDAL is no faster than the reader MassiPipe ships
with** (0.91-0.98×) even though hot it is 1.27-1.40× faster. The mechanism is the interleave:
on a `.bil` file GDAL de-interleaves, which touches the file in 300 band-strided passes, and
that costs little when the pages are already in cache and a lot when every pass has to fault
its own pages in. `spectral` reads the file once, sequentially, into one buffer and then
rearranges it in memory — which is why its read costs almost nothing extra cold. A map's
advantage, by contrast, is a *warm-cache* advantage: it turns a read into page faults on a
file that is already resident.

**A6. The same five readers on a float32 product peak at 2.0-2.3×, not 4.1-2.1×.** The stage
was also run on the cube this experiment used first — the same geometry as float32, 2.16 GB,
BIP, which is what a reflectance product is — and every reader's multiple of the file halves,
because a float32 file is already the dtype `spectral` promotes to. Those rows
(`raw/stage-f32-bip.jsonl`) are why the residency rule has to be stated per dtype rather than
per reader: **a reader that promotes holds two float32 cubes, which is 2× a float32 file but
4× the uint16 raw it came from**, and a reader that does not holds one plus its cache.
Experiment B sees the same rule on 20 real raw files (4.32 GB against 1.03 GB), and experiment
C sees it again in the pipeline's own first stage.

**In the thesis.** On a real raw image, reading faster is worth 1.3-1.4× at best when the file
is in page cache, and on a cold file the reader the software already ships is as fast as a GDAL
read. What is *not* limited is memory: that reader holds two float32 copies of a uint16 file,
four times the bytes on disk, and every later stage inherits the same rule. Reading in 64-line
blocks with a bounded GDAL cache brings the whole stage down to a fifth of the file. The dtype
each library returns is not a detail to be normalised away in a benchmark — it is the
difference between 4.1× and 2.1×, and it is what the pipeline code then computes on.

### The map, the ENVI header, and what has to be true first

A memory map is not a library feature; it is the kernel mapping a file, so the mapping is
only correct if the *file's own header* is honoured. Three fields decide that:

| header field | what a map has to do about it | what happens if it does not |
|---|---|---|
| `header offset` | start the mapping at that byte offset | every value is shifted: a cube at offset 1 024 reads back silently wrong |
| `byte order` | map as `>u2` / `>f4` when the file is big-endian | values are byte-swapped: a mean of 604 becomes 25 697 |
| `interleave` | `.bip` maps to (lines, samples, bands) directly; `.bil` and `.bsq` give a transposed or strided view | a wrong assumption about order reads the cube transposed |

`scripts/check_mmap_header.py` measures exactly this on the shipped Pika L file plus an
offset-1 024 variant and a big-endian variant: the map that parses the header equals
`spectral` on all three (mean 604.104), and the naive map that assumes offset 0 and
little-endian equals it on the as-delivered file but silently differs on the other two
(604.103 and 25 697.204) — **no exception is raised in any case**, which is why this is
checked rather than assumed.

For experiment A the question does not arise in a hard form: the cube is `max_f32_bip`,
written by this project, with `header offset = 0`, `byte order = 0` and `interleave = bip`,
and the map reads those three fields from the header rather than assuming them. BIP is also
the one interleave that maps to the pipeline's own (lines, samples, bands) layout with no
permutation. **So: not a problem for A, measured rather than asserted — and a real problem
for any third-party file whose header says something else.**

**In the thesis.** *A stage costs about two whole cubes of memory whatever reads it, because
the product it writes is the other one. What the reader can change is the third cube:
`spectral` holds two copies of the input as well, which is why it is both the slowest and the
largest. A memory map avoids the input copy entirely and is 4.0× faster hot, but only 2.1×
cold, because mapping a file turns reading it into page faults, and page faults do not care
that the data is on the same disk. Chunking is the only setting that changes how many cubes
are held: 64-line chunks cost 3 % more than a whole-cube GDAL read hot, 3 % more cold,
and peak below the size of the file.*

### Why the reference reader costs what it costs

The row that surprises people is `spectral`: the library is the slowest reader and it is
the one MassiPipe ships with. It is not a slow library. It is a reader that produces two
copies of the cube, and the difference is measurable step by step. Each step below is
measured in a fresh process, because a high-water mark never comes back down:

<!-- BEGIN table:spectral-steps -->
`max_f32_bip` (2.06 GB on disk, bip)

| step | what it does | time | resident after | of which the process allocated |
|---|---|---|---|---|
| `import` | import spectral | 0.000 s | 0.03 GB | 0.02 GB |
| `open` | parse the header, no data | 0.001 s | 0.03 GB | 0.02 GB |
| `load` | `load()` - float32 whatever the file holds | 4.098 s | 2.19 GB | 2.18 GB |
| `np.array(load())` | the copy `read_envi` adds on top | 4.172 s | 4.35 GB | 4.34 GB |

`max_u16_bip` (1.03 GB on disk, bip)

| step | what it does | time | resident after | of which the process allocated |
|---|---|---|---|---|
| `import` | import spectral | 0.000 s | 0.03 GB | 0.02 GB |
| `open` | parse the header, no data | 0.001 s | 0.03 GB | 0.02 GB |
| `load` | `load()` - float32 whatever the file holds | 2.828 s | 2.19 GB | 2.18 GB |
| `np.array(load())` | the copy `read_envi` adds on top | 3.101 s | 4.35 GB | 4.34 GB |

<!-- END table:spectral-steps -->

`load()` is the promotion: whatever the file holds comes back float32, which for a uint16
cube doubles it. The `np.array()` that `read_envi` wraps around it (`utils.py:140`) then
copies that array again — and because `np.array` defaults to `order='K'`, the copy keeps
the *strided* layout of a BIL cube, so it pays for a copy and buys no contiguity. Dropping
it is a one-line change with no downside, and it is the first item in what this entails.

**Why the reference reader is "messy", in four sentences.** It is not a slow library; it is
a reader that makes copies for reasons that stopped being reasons. (1) `load()` returns
float32 whatever the file holds, so a 1.03 GB uint16 cube becomes a 2.06 GB array before
anything else happens. (2) the read itself throws the cheap path away: `load()` stages the
whole file through `array.array('b').fromfile()` and then `.tobytes()` — two full byte
buffers and a plain `fromfile` on the file object, with the memmap the object already holds
unused (`SpyFile.load`) — and this is also the line where the interleave becomes an axis
order, `transpose([0, 2, 1])` for `.bil` and `[1, 2, 0]` for `.bsq` (D's reader table). (3) `read_envi` copies that again with `np.array()`, and with `order='K'` that copy
preserves the non-contiguous strides of a BIL cube, i.e. it pays a full pass and produces
an array that is *still* strided — the one combination with no benefit at either end. (4)
the handle has no `close()`, so the promoted array stays allocated until the object is
collected. One caveat on (2), because `pyproject.toml` does not pin the library: `load()` has
two implementations in it — the staging-buffer read in `SpyFile.load` and a memmap copy in
`BilFile.read_subregion` — and which one a version routes to changes the number, not the shape
of the argument: either way the cube is copied at least twice and promoted once. The
result is a reader that holds 4.34 GB of memory it allocated itself for a
1.03 GB file (4.2×), and that is the whole explanation for the 4.3× peak the quicklook
stage shows in C while reading files of 1.03 GB.

## Experiment B — radiance in isolation

**Question.** The first per-pixel step of a flight is radiometric calibration. Does making
that arithmetic faster change what the stage costs — and if not, what fraction survives?

**What it is.** MassiPipe exposes four drop-in converters, chosen by
`runtime_context.radiance_converter`, and this experiment adds a fifth. Before timing
them, read what they are, because the name of one of them is misleading:

| name in the code | what actually runs | design |
|---|---|---|
| `RadianceConverter` | `(raw − dark) * frame`, then mask, then `.astype(uint16)` | whole-cube NumPy |
| `NumpyOptimisedRadianceConverter` | the reference's arithmetic, verbatim, in `_np_common` | whole-cube NumPy |
| `NumpyOptimisedThreadedRadianceConverter` *(added here)* | the same expression, 64-line blocks, 4 blocks per worker in a thread pool | NumPy on threads |
| `NumbaOptimisedRadianceConverter` | one fused loop per line; reads the cube once, writes the output once | compiled kernel |
| `NumbaOptimisedParallelRadianceConverter` | the same loop with `prange` over lines | compiled kernel, parallel |

So there are five implementations of one arithmetic. `optimised` keeps the same arithmetic
and changes one line: the reference zeroes negative values with

```python
radiance_image[radiance_image < 0] = 0        # builds a boolean mask, then a fancy write
```

while `optimised` uses

```python
np.maximum(radiance_image, 0, out=radiance_image)   # one in-place pass, no mask
```

The mask costs a boolean array the size of the cube plus an indexed scatter; `np.maximum`
with `out=` does not. Measured on 20 images at 1.03 GB each, `optimised` against `reference` is **1.00×**
(median of 60 paired ratios, range 0.83–1.23, faster in 29 of 60 pairs); on a 205 MB cube it
is 1.28×. At this size the cube's own memory traffic dominates the mask it saves, which is
the same conclusion B4 draws from the kernel side.

The threaded implementation is here because the obvious first answer to "make NumPy faster"
is threads, and a recommendation for fused kernels that has not been compared against
threaded NumPy is a recommendation made without its nearest competitor.

A cell is a fresh process running the whole stage for one image, cold: `mpu.read_envi` of
the raw cube, `prepare_calibration_data`, the conversion, the ENVI write, `fsync`.

| factor | values |
|---|---|
| implementation | the five implementations above |
| images | the 20 raw Pika L images, 2 000 × 900 × 300 uint16 BIL, 1.03 GB each |
| cache state | cold only: raw data is the first thing a flight reads, and on a real flight it came off a camera card |
| reps | 3, image and implementation order rotated |
| held fixed | the reader (`read_envi`, whole cube, no chunking) and the shape (the whole cube) |
| correctness | every implementation is proven element-identical to the reference before a clock touches it |

<!-- BEGIN table:radiance -->
| implementation | load | convert | write | stage | stage range | × today | peak of the cell |
|---|---|---|---|---|---|---|---|
| NumPy reference | 3.00 s | 3.187 s | 1.59 s | 7.75 s | 7.51-8.32 s | 1.00× | 6.48 GB |
| NumPy optimised | 3.00 s | 3.167 s | 1.58 s | 7.78 s | 7.53-8.05 s | 1.00× | 6.48 GB |
| NumPy threaded | 3.00 s | 1.325 s | 1.61 s | 5.95 s | 5.90-6.03 s | 1.30× | 6.48 GB |
| Numba | 3.02 s | 0.992 s | 1.27 s | 5.29 s | 5.25-5.65 s | 1.46× | 6.48 GB |
| Numba parallel | 3.00 s | 0.275 s | 1.27 s | 4.58 s | 4.52-5.11 s | 1.69× | 6.48 GB |

<!-- END table:radiance -->

The two figures carry all five implementations, because the flat pair at the top is the
result: the one genuine optimisation the repository offers measures 1.00× against the code it
was written to replace, and a figure that hid that row would be hiding the answer.

![Where a radiance image goes](figures/figB1-radiance-time.svg)
![What the conversion adds, on top of the image it was handed](figures/figB2-radiance-memory.svg)

The memory figure answers the question a stage peak cannot, because `VmHWM` is a high-water
mark: it marks the process twice, once when the read has finished and once after the
conversion, resetting the mark at the boundary. It is drawn to the same recipe as the memory
figure of experiment A, down to the labelling: two pale scale rows at the top — *the file on
image (uint16)* at 1.0× and *raw image, promoted (float32)* at 2.0×, the latter being what every
reader actually hands the conversion — a dashed line carrying the file's size down through every
bar, one bar per implementation, and the multiple of the file beside each bar.
Every row prints only that multiple — the scale rows included — because the bar itself is the
size, read against the axis. The multiples are of the file, while the reason every bar starts
above 2 GB is the promotion.
The hatched part of each bar is what
the converters all receive — one float32 copy of the 1.03 GB image, 2.4 GB — and the solid part
is what each converter allocates on top of it; the hue marks the family (NumPy blue, Numba
orange) and the `+` label gives the added size, which is the only part of a radiance stage's
memory an implementation controls. Unlike the stage peak it differs: **+4.3 GB in the two
whole-cube NumPy rows, +2.3 GB with a thread pool, +1.1 GB in the two fused kernels**, which
is 6.5×, 4.6× and 3.4-3.5× the raw file.

**B1 — an 11.6× kernel is a 1.69× stage, and that is the whole result.** The conversion goes
from 3.19 s to 0.28 s between the first and last row; the stage goes from 7.75 s to 4.58 s.
The cold stage is 39 % read, 41 % convert, 21 % write, so the ceiling for *any* amount of
conversion work is 1/(1 − 0.41) = 1.69×, and the parallel kernel delivers exactly 1.69×.
Half a billion elements are converted in a quarter of a second and the image still takes
4.6 s, because reading it cold and writing the product cost more than the arithmetic. If the
thesis reported kernel time it would be reporting a 11.6× improvement in a step that is 41 %
of a stage — which is why every number here is a stage.

**B2 — `optimised` measures the same as `reference`, and the overlap is the evidence.** 7.78 s against 7.75 s, ranges 7.53-8.05 and 7.51-8.32: the ranges
overlap, so by this document's own reporting rule the difference is not described as a
difference. The change itself is real — `np.maximum(..., out=)` in place of
`radiance_image[radiance_image < 0] = 0`, which spares a cube-sized boolean mask and an
indexed scatter — and it does measure 1.28× on a 205 MB cube. At 1.03 GB per image it buys
nothing (1.00× over 60 paired ratios, range 0.83-1.23, faster in 29 of 60), because the
memory traffic the two implementations share dominates the mask it saves. Two useful
consequences: an earlier run of the same matrix reported 1.38× between these two rows, which
is what a shared machine does to a single-run comparison of two near-identical timings, and
why the table carries a range per row; and **anyone speeding up MassiPipe should read what the
converter actually does, because the name on the class is not the measurement.**

**B3 — the NumPy answer to "make it faster" is buffers first, threads second.** The
threaded row converts **2.41×** faster than the whole cube (1.325 s against 3.187 s) and takes
the stage to 5.95 s, **1.30×**. That 2.41× is not what threads bought: measured inside one
session on one image, the same block code on **one** thread is already 2.58× faster than the
whole cube, and going to 12 threads adds **1.19×** on top. What bought most of it is writing
through `out=` into a reused `float32` slab instead of letting the expression allocate
whole-cube temporaries; and what stops threads from adding more is measured in the next
subsection. It costs nothing in memory and needs no dependency beyond the standard library,
so the ladder for a NumPy codebase is: buffers, then threads, then a compiled kernel only
where the arithmetic is a large share of the stage.

**B4 — the kernels win on memory traffic, not on parallelism.** This is the roofline model's
statement that a kernel's ceiling is bytes moved rather than cores available (Williams,
Waterman & Patterson, 2009); what is ours is where *this* kernel sits against that ceiling.
Single-threaded numba
converts 3.21× faster than NumPy while using one core; the parallel kernel is 3.6× faster
again than single-threaded numba, which takes it to 11.6×. So of that 11.6×, 3.6× is the
cores and the remaining 3.2× is removing whole-cube temporaries — read the cube once, write
the output once, in uint16. This is why threading NumPy captures 2.41× and not 11.6×:
threads divide the arithmetic, but every thread still pushes the same number of bytes
through the same memory bus.

**B5 — fusing also makes the step steadier on a shared machine.** The reference stage ranged
7.51-8.32 s per image over this run while the parallel kernel ranged 4.52-5.11 s: an
implementation that moves five or six cube-sized arrays degrades more when the machine is
busy than one that moves two. The measurement machine is not an idle box (see *What this cannot claim*), so
this is a property of the two designs and also the reason absolute seconds shift between
runs of this matrix while the ordering and the per-image ratios do not.

**B6 — the stage peak belongs to the read; what the conversion adds is where the
implementations differ.** A stage-level `VmHWM` cannot separate the two phases, and the
matrix above shows the consequence: all five rows report 6.48 GB, so it looks as though
memory does not care which converter runs. It does. Marking the process at the boundary
between the read and the conversion (`scripts/probe_radiance_memory.py`, one process per
cell, `VmHWM` reset through `/proc/self/clear_refs`, reset verified in every row) gives:

<!-- BEGIN table:radiance memory -->
| implementation | image on disk | peak after the read | held when the conversion starts | the conversion adds | peak of the conversion |
|---|---|---|---|---|---|
| NumPy reference | 1.03 GB | 4.32 GB | 2.42 GB | **4.32 GB** | 6.74 GB |
| NumPy optimised | 1.03 GB | 4.32 GB | 2.42 GB | **4.32 GB** | 6.74 GB |
| NumPy threaded | 1.03 GB | 4.32 GB | 2.42 GB | **2.12-2.37 GB** | 4.71 GB |
| Numba | 1.03 GB | 4.32 GB | 2.42 GB | **1.13 GB** | 3.55 GB |
| Numba parallel | 1.03 GB | 4.32 GB | 2.42 GB | **1.14 GB** | 3.56 GB |

<!-- END table:radiance memory -->

**B6a — the read hands over one float32 copy and peaks at two.** The image is 1.03 GB on
disk as uint16; `spectral`'s `load()` promotes it to float32 (2.06 GB) and `read_envi` copies
that array again with `np.array()`, so the read's own transient is 4.32 GB and what survives
into the conversion is 2.42 GB. That transient is why the stage peak is the same everywhere:
it is set before any converter is called.

**B6b — the conversion then adds 4.3, 2.3 or 1.1 GB, and that is a 3.9× difference between
implementations.** The two whole-cube NumPy rows materialise a float32 intermediate the size
of the image (2.16 GB) plus the uint16 product (1.03 GB) on top of the array they were handed
(2.42 GB), which is the measured 4.32 GB. The threaded row pays that intermediate one 69 MB
block at a time instead of all at once (2.1-2.4 GB, the spread is allocator tail), and the
fused kernels write straight into the uint16 product, so they add only the product itself
(1.13 GB). The reference's conversion therefore allocates 3.8× more than the fused kernel
(4.32 GB against 1.13 GB) and takes 3.2× longer (3.187 s against 0.992 s), a conversion-phase
peak of 6.74 GB against 3.55 GB: the bytes the NumPy path allocates are the bytes it then has
to move.

**B6c — and the honest caveat, because the earlier stage numbers disagree.** The stage
matrix in the table above reports 6.48 GB for every row, on a machine that was busy, where
the read's transient plus whatever page-cache pages were resident at that moment set the
mark for all five. The phase-marked probe on a quiet box (`load1` 0.12-0.37, 22.9 GB
available) separates them, and gives a conversion-phase peak of 6.74 GB for the whole-cube
rows — above the 6.48 GB the busy machine reported for the *whole* stage. Both numbers are
what `VmHWM` said; they answer different questions, and a thesis must not mix them. The number
to plan against is the conversion-phase one, because it is the part that repeats once per
image and the part a design change can move.

This also **withdraws** an earlier reading. On a 256 MB cube in the sandbox the NumPy paths
peaked at 1 541 MB against numba's 1 082 MB, which was taken as "removing the intermediate is
worth ~460 MB per image" and then cancelled when the stage medians showed 6.48 GB for
everything. The truth is between the two: the intermediate costs exactly the 2.16 GB its
dtype and shape imply, it is simply invisible in a stage peak that the read has already
taken. Any claim about a converter's memory has to be made at the size the pipeline sees and
*inside the phase the converter is responsible for*.

**B7 — the kernels also save faster, for a reason this experiment does not establish.** Write
is 1.58-1.61 s on the three NumPy rows and 1.27 s on the two kernels, for an output that is
uint16 of identical shape in all five. The likely cause is the allocator state their larger
working set leaves behind (the fresh-buffer fault effect measured in A), but that is an
inference and it is reported as a measured difference with the inference named.

### Why `numpy threaded` does not reach numba

The threaded row is the closest NumPy comes to the kernels, and it is still 3.6× behind
`numba parallel`. Three numbers say why, and none of them is about NumPy being slow.

**It moves about six times the bytes.** The threaded path is already allocation-free — it
writes through `out=` into one recycled per-thread slab — but it is still five separate
passes over the image, and each pass reads or writes the whole thing:

<!-- BEGIN table:radiance passes -->
| pass, serial, into one slab | seconds | share | MB touched | achieved GB/s |
|---|---|---|---|---|
| `sub` | 0.440 s | 37.5% | 4,320 | 9.8 |
| `mul` | 0.134 s | 11.4% | 4,320 | 32.3 |
| `max` | 0.190 s | 16.2% | 4,320 | 22.8 |
| `sat_any` | 0.146 s | 12.4% | 3,240 | 22.2 |
| `sat_write` | 0.001 s | 0.1% | 2,160 | — |
| `cast` | 0.264 s | 22.5% | 3,240 | 12.3 |
| **the whole image** | **1.174 s** | **100%** | **21,600** | **18.4** |

<!-- END table:radiance passes -->

21.6 GB of traffic to produce a 4.32 GB array. `numba parallel` reads the raw value and writes
the uint16 output in one loop per line: about 3.2 GB, so 6.75× less. The measured time gap is
3.56×, not 6.75×, because the slab between passes is 44 MB and the later passes find part of it
still in cache — the byte count over-states the traffic, so it is used here as a direction and
the timings as the number. The `sat_write` row has no rate for the same kind of reason: it
writes only saturated pixels, and **this corpus contains none** (0 of 540 000 000 elements reach
4095), so the mask costs 0.146 s to compute and 0.001 s to apply.

The pass table also prices the two stages one might blame first: the strided read of the `.bil`
array costs **nothing** (the contiguous-input variant is 1.00× against the strided one — a 41-line
block walked band-inner reuses each line's 540 KB image across its 900 samples), and the
saturation test costs **13 %** (0.900 s against 1.037 s with it disabled), which is worth
removing but is not the gap.

**The machine's memory bandwidth is used up by one core.** That a single core can saturate a
machine's memory bus is what the STREAM benchmark was built to measure (McCalpin, 1995), and
it is why bandwidth, not core count, is the ceiling for a stream of NumPy passes (Drepper,
2007, §6.4.3). Measured on this box: a plain `np.copyto` of 2 GB runs at
29.3 GB/s on one thread and 27.8 GB/s on twelve; a read-only reduction goes 25.4 to 29.0; a
write-only fill 14.3 to 13.6. Adding cores adds no bandwidth on this box, and every one of
NumPy's passes is a bandwidth-shaped operation (`mul` achieves 32.3 GB/s, `max` 22.8, `sat_any`
22.2 — all near the ceiling). So threads cannot help them much, and measured they do not:

<!-- BEGIN table:bandwidth -->
| streaming case | 1 thread | 12 threads |
|---|---|---|
| copy | 29.3 GB/s | 27.8 GB/s |
| read | 25.4 GB/s | 29.0 GB/s |
| write | 14.3 GB/s | 13.6 GB/s |

<!-- END table:bandwidth -->

**A fused kernel is the only variant that is not bandwidth-bound per core**, because the
arithmetic happens in registers between one read and one write. Single-threaded numba achieves
only about 3 GB/s of traffic — it is core-bound, not bus-bound — so it is the one shape that
scales with cores: 1.054 s on one thread, 0.291 s on twelve, 3.56×, while the NumPy path gains
1.19× (1.234 s to 1.037 s) from the same twelve threads.

<!-- BEGIN table:radiance variants -->
| variant | convert | against 12-threaded NumPy |
|---|---|---|
| shipped, 1 thread | 1.234 s | 0.84× |
| shipped, 12 threads | 1.037 s | 1.00× |
| no sat, 12 threads | 0.900 s | 1.15× |
| contiguous in, 12 threads | 1.037 s | 1.00× |
| numba, 1 thread | 1.054 s | 0.98× |
| numba parallel, 12 threads | 0.291 s | 3.56× |

<!-- END table:radiance variants -->

Put together: `numpy threaded` is not slower than `numba` because NumPy is interpreted or
because threads are hard in Python. It is slower because it cannot express "read once, write
once" — the expression has to make several passes — and this machine has no spare bandwidth for
threads to spend. That is the arithmetic B4 draws from the kernels' side, now measured from
NumPy's side as well.

### What the thread pool actually does, and how it is defended

`NumPy threaded` is the software's own answer to "make NumPy faster with threads":
`NumpyOptimisedThreadedRadianceConverter` keeps the reference arithmetic and hands the line
loop to a `ThreadPoolExecutor`. The design is stated here rather than assumed, because a
thread-pool row is only evidence if the pool is doing real work:

- **Block rule.** `block = max(1, lines // (workers × 4))`, so on a 2 000-line image with
  12 workers a block is 41 lines and the image is **49 blocks** — four blocks per worker on
  average, which is the code's own hedge against an uneven machine.
- **Distribution.** `pool.map` over that list means each worker takes the next block when it
  finishes the last one, so the split is dynamic rather than a static partition and a slow
  worker cannot be handed a fifth block while a fast one idles. Measured: **4-5 blocks per
  worker**, median 4.
- **No locking, no shared write.** Every block is a disjoint slice of one pre-allocated
  `uint16` result, and each worker builds its own contiguous copy of its own lines, so the
  pool never serialises on a lock and the only shared resource is memory bandwidth — which
  is the point of the measurement.

The table below is the pool watched from outside: a spy around the per-block function
records which worker ran each block and when, on one 1.03 GB image, three conversions.

<!-- BEGIN table:thread pool -->
| worker | blocks | busy | span | busy share of span | window |
|---|---|---|---|---|---|
| worker 2 | 4 | 1.06 s | 1.44 s | 74 % | 0.01-1.45 s |
| worker 1 | 4 | 1.05 s | 1.47 s | 71 % | 0.00-1.47 s |
| worker 4 | 4 | 1.03 s | 1.45 s | 71 % | 0.06-1.51 s |
| worker 10 | 4 | 1.03 s | 1.43 s | 72 % | 0.08-1.51 s |
| worker 8 | 4 | 1.01 s | 1.54 s | 66 % | 0.01-1.55 s |
| worker 3 | 4 | 1.01 s | 1.39 s | 73 % | 0.03-1.42 s |
| worker 5 | 5 | 0.97 s | 1.57 s | 62 % | 0.01-1.57 s |
| worker 11 | 4 | 0.96 s | 1.40 s | 69 % | 0.11-1.51 s |
| worker 0 | 4 | 0.96 s | 1.42 s | 67 % | 0.01-1.43 s |
| worker 7 | 4 | 0.95 s | 1.50 s | 63 % | 0.05-1.55 s |
| worker 6 | 4 | 0.91 s | 1.36 s | 67 % | 0.02-1.38 s |
| worker 9 | 4 | 0.84 s | 1.41 s | 60 % | 0.16-1.56 s |
| **12 workers** | **4-5** | **0.84-1.06 s** | **wall 1.67 s** | **7.0 on a block at once** | **59 % of the pool** |

<!-- END table:thread pool -->

Three numbers come out of it. The work is **balanced** — 4-5 blocks each, busy time 0.84-
1.06 s per worker, which is within one block of flat. The pool is **genuinely concurrent** —
11.8 s of worker-busy time inside 1.67 s of wall time is **7.0 workers inside a block at
once**, 59 % of the pool, so NumPy's loops are overlapping and the GIL is not serialising
them. And each worker is inside NumPy for only **60-74 % of its own window**: the rest is the
block copy and the hand-off between blocks, work that happens outside the timed function.

That is the defence, and it cuts both ways. The row is a fair implementation of "just use
threads" — the pool overlaps, the split is dynamic and the writes are disjoint — and it still
buys only 1.19× over the same block code run on one thread, because per-pass NumPy already
runs at **25-30 GB/s** on a single core: the machine has no spare bandwidth for a second
worker to spend. Threads are not the lever; bytes moved are. The fused kernel is the only
shape that scales (3.56× over its own single-thread version) because it moves 6.75× less
data — which is why the ranking in this experiment is a ranking of memory traffic wearing the
names of libraries.

### Tuning the thread pool, to see how much of the gap is tuning

The obvious objection to the previous subsection is that a thread pool nobody tuned is not an
answer. So the pool was tuned: two knobs, the thread count and the block granularity (blocks
queued per worker, which sets the block length as `lines ÷ (threads × blocks per worker)`), one
image, one reader, the unchanged conversion arithmetic, three reps per configuration with the
order rotated between reps, and every row checked against the reference array before its time
was kept. The question is narrow: **how much of the gap to `numba` is configuration?**

One cube at a time: every configuration parallelises *the same image* across threads, and
nothing in this experiment processes two images at once. The parallel `numba` row is the same
shape — `prange` across the lines of one image — so the comparison is between ways of
spreading one conversion, never between batch designs.

<!-- BEGIN table:thread pool tuning -->
| configuration | threads | lines per block | blocks | convert | range | x numba |
|---|---|---|---|---|---|---|
| numba parallel | 12 | - | - | **0.241 s** | 0.237-0.248 | 0.25 |
| numba | 1 | - | - | **0.966 s** | 0.950-0.980 | 1.00 |
| numpy threaded, 16 per worker | 4 | 31 | 65 | **1.317 s** | 1.312-1.320 | 1.36 |
| numpy threaded, 16 per worker | 2 | 62 | 33 | **1.345 s** | 1.338-1.350 | 1.39 |
| numpy threaded, 16 per worker | 6 | 20 | 100 | **1.347 s** | 1.333-1.360 | 1.40 |
| numpy threaded, 16 per worker | 12 | 10 | 200 | **1.418 s** | 1.407-1.432 | 1.47 |
| numpy threaded, 8 per worker | 12 | 20 | 100 | **1.438 s** | 1.434-1.444 | 1.49 |
| numpy threaded, 4 per worker | 12 | 41 | 49 | **1.649 s** | 1.628-1.649 | 1.71 |
| numpy threaded, 16 per worker | 1 | 125 | 16 | **1.671 s** | 1.665-1.687 | 1.73 |
| numpy threaded, 2 per worker | 12 | 83 | 25 | **1.680 s** | 1.675-1.691 | 1.74 |
| numpy threaded, 1 per worker | 12 | 166 | 13 | **1.878 s** | 1.824-1.923 | 1.95 |

<!-- END table:thread pool tuning -->

Four things come out of it, and the first two are the useful ones.

**Tuning buys 1.25× inside NumPy, and 0.20× of the gap.** The shipped configuration (12
threads, 4 blocks per worker, 41-line blocks) measures 1.649 s; the best configuration in the
sweep (4 threads, 16 blocks per worker, 31-line blocks, 65 tasks) measures 1.317 s. Against
`numba` at 0.966 s that is 1.71× improved to 1.36× — so about a fifth of the gap to the
single-threaded kernel is configuration, and the rest is what the code does to memory.

**More threads is worse, not better.** 12 threads measure 1.418 s where 4 threads measure
1.317 s on the identical block code, and 1 thread measures 1.671 s. This is the bandwidth wall
from the previous table seen from the other side: one core already runs per-pass NumPy at
25-30 GB/s, so beyond about four workers the pool only adds contention around the same
bandwidth. Asking "how many threads should NumPy use" therefore has the answer *fewer than you
think*, and it is a measurement, not a preference.

**Finer blocks help until they stop mattering.** One block per worker (166-line blocks, 13
tasks) is the worst row at 1.878 s, because the pool finishes in two waves and the tail idles;
10-line blocks (200 tasks) reach 1.418 s and 31-line blocks reach 1.317 s. Below about 20 lines
per block the per-task overhead cancels the balance gained.

**The ceiling is a factor, not a slope.** The best tuned NumPy configuration is still 1.36×
behind the single-threaded fused kernel and 5.5× behind the parallel one (0.241 s). No
arrangement of threads and blocks closes that, because the difference is 6.75× more bytes
moved (21.6 GB against 3.2 GB), and bytes do not care how they are scheduled.

**What this is worth to the software, and what it is not.** `NumpyOptimisedThreadedRadianceConverter`
ships `NUMPY_BLOCKS_PER_WORKER = 4`. Setting it to 16 and the pool to about four workers
measures 20 % off its own conversion (1.649 → 1.317 s here; 1.325 s in the stage table is the
same converter on a quieter machine). The stage consequence is bounded by B1's read share: a
20 % cut of a 41 % share is ~8 % of the conversion's own time and ~4 % of a stage, which is a
defensible one-constant change and not a result. It is reported and not proposed, because the
pipeline ships `RadianceConverter` by default and this experiment's job is to say what the
converter shapes cost, not to pick one.

A note on the absolute seconds: this sweep ran on a busier machine than the stage table, where
the same converter measured 1.325 s. Its shipped-configuration row here is 1.649 s, about 1.25×
higher, so only the ratios in this table are used. The ranking is the same in both.

### The other ways to speed up NumPy, and why they are not rows here

NumPy has no OpenMP, so "NumPy with threads" has to mean a thread pool over blocks — which
is the row measured above. Three other options exist and are named rather than measured:

- **`numexpr`**, which compiles an expression and evaluates it in threads without
  temporaries. It would remove the same intermediate the threaded row avoids, but it cannot
  fuse the saturation mask or the uint16 write, so it would still leave two passes over the
  cube, and it adds a dependency to a project whose dependency list is already the reason a
  pipeline ships with four converters.
- **Cython / C / Rust**, one compiled kernel by another name: the numba rows already measure
  what fusing buys, and a second compiled implementation would answer "which compiler"
  rather than "does fusing help".
- **numba with threads inside the pixel loop** rather than across lines. Numba's own thread
  layer is `prange`, which the parallel row already uses — across lines. Putting it across
  the 300 channels of one pixel instead would hand each thread 300 bytes and a
  synchronisation point, far below the granularity at which threading pays anything; the
  parallel row is the useful direction, and it is 3.6× faster than the single-threaded
  kernel.
- **CuPy on a GPU**, which the roadmap proposes for a different reason (many embarrassingly
  parallel steps). That is a separate experiment with a different bottleneck — transfer
  over PCIe — and it is not claimed here.

The literature already covers the translator question thoroughly. An independent comparison
of CPython, PyPy, Numba and Cython on a CPU-bound N-body problem reports Numba at 1 018× and
Cython at 1 050× over the best CPython implementation, with threading layers worth a further
9 %, and finds that threads only pay when the workload is genuinely compute-bound
(arXiv:2203.08263). That is the paper to cite for *"a compiled kernel is orders of magnitude
faster than Python loops"*, so this thesis does not need to establish it again. What that
paper cannot say is what this experiment says: that in MassiPipe the conversion is **memory**
-bound, so threading NumPy buys 2.41× rather than 12×, and the stage keeps 1.69× of the
11.6× the kernel delivers. Citing the translator result and measuring the stage is both
shorter and more honest than re-measuring "is numba faster than NumPy".

**In the thesis.** *The radiometric conversion is 41 % of a cold radiance stage, so no
rewrite of its arithmetic can make that stage more than 1.69× faster — and the fastest
available kernel reaches exactly that. NumPy threaded over line blocks recovers 1.30× with
no new dependency, a single-threaded fused kernel 1.46×, and the parallel fused kernel
1.69×; the gain is dominated by not materialising a float32 intermediate, which is what
makes the step memory-bound rather than compute-bound. The conversion's own footprint
follows the same ranking — +4.3, +2.3 and +1.1 GB on top of the image it is handed — while the
*stage* peak is the read's 6.48 GB in every row and therefore hides the difference. The
converter named "optimised" in the source contains no measurable optimisation at this image
size.*

## Experiment C — the pipeline as it ships

**Question.** Where does a real run spend its time and its memory, and does the answer look
like what A and B predict?

**What it is.** Instrumentation only. About 15 lines in `scripts/profile_pipeline.py`
bracket each stage, sampling `ru_maxrss` and `ru_majflt` and resetting `VmHWM` at the
boundary (`/proc/self/clear_refs`), so a peak belongs to the stage that reached it: the
five stage functions plus the three steps they call that do their own I/O (the radiance
RGB imagery export and the glint-correction steps), which are measured as children of the stage
that calls them. Nothing in `massipipe/` changes: stage times already come from `timing.py`
(`data_load`, `data_compute`, `data_save` and the named stages), and `root_call_id` already
groups events per image.

**One configuration, deliberately.** This is the pipeline as it ships, and the arm is the
smallest run that still contains one of every kind of step:

| | what runs | cache state at the start | reps |
|---|---|---|---|
| run 1, 2, 3 | the pipeline as it ships, glint correction on the radiance product only, the radiance RGB imagery export kept and its glint-corrected twin off | raw and calibration files evicted, `mincore` certifies 0.0 MB resident | 3 |

**What is deliberately off, and why.** Two things, both because a second copy of the same
work answers nothing about where a run's time goes. The Hedley glint correction is applied
to the radiance product and not again to its reflectance twin, which would double the
largest step; and the glint-corrected radiance is not exported to RGB imagery, because that
export is the identical read-keep-three-bands-write step already measured on the radiance
product. The mechanism is the effective config:
`HSI_SKIP_PRODUCTS="radiance_gc_rgb reflectance_gc reflectance_gc_rgb"` flips the three `create` flags, every
row records `skip_products`, and a reader can therefore prove that the measured runs differ
from a full-product run in exactly those products and nothing else. The consequence is
visible in the table rather than in a footnote: the glint row has 40 products, not 160, and
there is no reflectance-glint bracket and no glint-imagery row because neither step ran.

**Why a run starts cold and the stages inside it do not.** Three levels, decided once:

| level | decision | why |
|---|---|---|
| between stages inside a run | **not evicted** | stage N+1 reads what stage N just wrote, so those files are warm by construction. Evicting between stages would make every stage look I/O-bound and would replace a measured share with an artefact of the harness |
| before each run, for the raw and calibration inputs | **evicted, and certified** | this is the first read of a flight, from files nothing has touched. It is measured in the same way in B, so "cold" means one thing in both places |
| products | **irrelevant** | every run overwrites them, and the cold start already excludes them |

**No warm-up run.** There is nothing to discard: with the raw inputs certified cold before
every run, the first measured run starts from the same state as the third. What genuinely
is once per dataset and is not page cache — the config template exported on first setup,
and each calibration pack unzipped into its frame directory on first use — is paid
explicitly by a `--prepare` step that is not measured, so it is removed rather than hidden
inside a discarded run.

**The product count is the gate, and it earned its place immediately.** MassiPipe catches
stage errors and logs them rather than raising, so a failed stage is otherwise
indistinguishable from a free one. Each bracket therefore counts the files *written during
that stage* (by `st_mtime_ns`, not by an absolute count, so yesterday's leftovers cannot
make today's abort look healthy), and the run fails with exit code 3 if any stage wrote
none. On the first instrumented run `run_glint_correction` reported `0.00 s` and `0.0 MB`
because `radiance_gc.reference_image_numbers` was empty in the exported template and glint
aborted; the log said `No reference images for sun glint correction specified - aborting`,
and the product count is what caught it. `--prepare` now sets a reference image number
once, outside any measurement. A second caught error appeared in the same logs — `Too low
data quality: Less than 3 absorption lines found` while calibrating irradiance wavelengths
— because the generated downwelling spectra had no absorption features to calibrate
against; the generator now writes them and the measured runs log no such warning. C claims
cost, not radiometric fidelity of synthetic products, and both errors are named here so
that nobody reads a cost table as a validation.

```
python scripts/make_synthetic_dataset.py --out DATASET --images 20 --size-gb 1.006
python scripts/profile_pipeline.py --prepare DATASET
export HSI_SKIP_PRODUCTS="radiance_gc_rgb reflectance_gc reflectance_gc_rgb"
for run in 1 2 3; do
  python scripts/profile_pipeline.py --evict-cache --profile-output run-$run.jsonl DATASET
done
python scripts/analyse_matrix.py raw/pipeline-stages.jsonl --stage-matrix
```

Each run writes `*-stages.jsonl` beside the usual `timing.py` event log: one row per stage
carrying `wall_s, cpu_s, peak_mb, inherited_mb, added_mb, rss_end_mb, reset_ok, majflt,
minflt, products`.

### Results

Six rows, three runs, 20 images, and the raw files evicted and certified cold before every
run. `--prepare` is not measured, so the one-time config export and the unzipping of
`.icp` / `.dcp` stay outside every number below. The three runs took **846.7, 931.1 and
895.8 s** — a 9.4 % spread, which is what the extra runs buy and why a single run is not
reported as a point value. Every row is a median over the three runs; the bracket table's
total is the sum of its row medians (894.1 s) and the steps table's is the median run
(895.8 s). A median of sums is not the sum of medians, so the two differ by 1.7 s, and
neither is offered as the exact cost of a flight.

This batch is the pipeline on the products the report is about: radiance → reflectance,
glint correction on the radiance product only, and the radiance RGB imagery export. Two
products are switched off with `HSI_SKIP_PRODUCTS` — `radiance_gc_rgb` (the same export
from a product the run already has) and the two reflectance-glint products — so no row
below measures them. Every row of `raw/pipeline-stages.jsonl` records the exact string, so
the configuration travels with the numbers.

<!-- BEGIN table:pipeline -->
| step | what it does | wall | CPU | share | load | compute | save | other | peak resident | products |
|---|---|---|---|---|---|---|---|---|---|---|
| Quicklook | reads each raw image, writes PNG previews | 76.8 | 73.2 | 8.6 % | 68.5 | 0.0 | 6.8 | 1.5 | 4.60 GB | 20 |
| Radiance | raw → uint16 radiance + irradiance | 177.3 | 167.3 | 19.8 % | 63.6 | 83.1 | 31.6 | 0.0 | 6.75 GB | 80 |
| Radiance RGB imagery | reads radiance, keeps 3 bands, writes an RGB GeoTIFF | 79.7 | 70.9 | 8.9 % | 73.2 | 0.0 | 0.0 | 6.5 | 4.71 GB | 20 |
| Reflectance | radiance + irradiance → float32 reflectance | 297.0 | 280.0 | 33.2 % | 66.6 | 187.6 | 44.3 | 0.0 | 8.25 GB | 40 |
| Glint correction radiance | Hedley glint correction on the radiance product | 260.9 | 374.1 | 29.2 % | 68.4 | 157.3 | 34.5 | 0.7 | 6.41 GB | 40 |
| Mosaic | one 8-bit GeoTIFF per product | 2.4 | 2.0 | 0.3 % | 0.0 | 0.0 | 0.0 | 2.4 | 1.60 GB | 1 |
| **whole run** | | **894.1** | **967.4** | 100 % | **340.3** | **428.0** | **117.2** | **11.1** | | |

<!-- END table:pipeline -->

Wall, CPU, load, compute, save and other are seconds over the whole run; shares are of the
wall total. `load`, `compute` and `save` are the pipeline's own `timing.py` tags,
so they are the time *inside* profiled calls, and `other` is everything else — a bucket
for time that is not loading, computing or saving, which in this table means the
GeoTIFF writes and georeferencing that carry no phase tag. The difference between the
two instruments is what makes the row add up to its own bracket.
`peak resident` is the high-water mark reached inside that row, reset at its boundaries.

The same run as one row per step, which is what the chart below draws:

<!-- BEGIN table:steps -->
| step | what it does | wall | CPU | share | load | compute | save | other |
|---|---|---|---|---|---|---|---|---|
| **whole run** |  | 895.8 | 968.8 | 100.0 % | 340.3 | 428.0 | 117.2 | 14.5 |
| Reflectance | radiance ÷ irradiance → float32 reflectance | 295.6 | 278.9 | 33.0 % | 66.6 | 187.6 | 44.3 | 0.0 |
| Glint correction radiance | Hedley glint correction on the radiance product | 260.9 | 374.1 | 29.1 % | 68.4 | 157.3 | 34.5 | 0.7 |
| Radiance | raw → uint16 radiance | 177.1 | 167.1 | 19.8 % | 63.6 | 83.1 | 31.6 | 0.0 |
| Radiance RGB imagery | re-reads radiance, keeps 3 of 300 bands, writes an RGB GeoTIFF | 79.7 | 70.9 | 8.9 % | 73.2 | 0.0 | 0.0 | 6.5 |
| Quicklook | reads each raw image, writes PNG previews | 76.8 | 73.2 | 8.6 % | 68.5 | 0.0 | 6.8 | 1.5 |
| Mosaic | one 8-bit GeoTIFF per product | 2.4 | 2.0 | 0.3 % | 0.0 | 0.0 | 0.0 | 2.4 |
| Irradiance | downwelling spectrum → irradiance curve | 0.1 | 0.1 | 0.0 % | 0.0 | 0.0 | 0.0 | 0.0 |

<!-- END table:steps -->


The whole run splits **38 % loading, 48 % computing, 13 % writing and 2 % everything
else**. Loading and writing together are just over half of it, so a change that removes a
read or a write still meets a step that has to compute the result.

![Where a run spends its time, and its CPU](figures/figC1-pipeline-time.svg)
![Peak resident memory per step](figures/figC2-pipeline-memory.svg)

The time figure carries both instruments in one axis: each step has its **wall** bar on top
and its **CPU** bar below, split by the pipeline's own `timing.py` tags, and the two bars
of the first row are labelled `wall time` and `CPU time` so the encoding is read off the
picture rather than off a caption. A step whose CPU bar overhangs its wall bar is doing two
things at once — that is the whole visual answer to "is anything here parallel" — and a
shaded tail on either bar is **I/O wait**: wall time inside that block during which the
thread had no CPU on it, which in this pipeline means blocked on the filesystem — a read, a
write, an `fsync`, or a page fault bringing in a mapped page. It is tinted rather than
measured separately because the pipeline's own tags record wall and CPU per `data_load` /
`data_compute` / `data_save` block and nothing finer; the difference of the two is the tint.
Two
figures instead of one was the earlier arrangement and it made the reader compare step *n*
in one picture with step *n* in another.

The chart is drawn by the repository's own `scripts/visualise_benchmark.py`, not by a copy of
it: that script already plots wall over CPU per profiled step with the load / compute / save
segments and the shading, so the report passes it the median summaries, the printed width,
the names used here and the legend title. One consequence is the row set: the chart rows are
the steps *as the code tags them* (seven of them, plus the whole run). The table above keeps
the bracket rows because peak memory and product counts belong to a bracket — a peak cannot
be split between two steps inside one — and the steps table gives the per-step numbers so
nothing is only in the picture. The two glint-reflectance steps have no row in either:
`reflectance_gc` is switched off in this batch, which is what `skip_products` in every row
of `raw/pipeline-stages.jsonl` records.

The memory figure uses the same rows in the same order and under the same names, so the two
are read side by side: the run first, then its steps in pipeline order. Two things differ by
necessity. **A step with no bracket of its own has no peak**, so `Irradiance` — which runs
inside `Radiance` — is absent rather than drawn as zero. And the top bar, `Pipeline`, is the
highest of the steps rather than a separate measurement: the high-water mark is reset at
every step boundary, so the run's resident peak is exactly the tallest step's, and no bar in
this figure is an estimate.

**Why these rows, and what is inside the fifth.** The five pipeline stages are a code
structure, not a cost structure, so two adjustments are made and both are visible in the
table rather than in a footnote. The radiance RGB imagery export is its own row because it
is a different kind of work — read a whole product, keep three bands, write a GeoTIFF — and
it is the one place where the code reads 21 times what it writes; the code runs it inside
`run_secondary_processing`, so the reflectance row above is that stage *netted* of it.
Glint correction is one row because it is now one step: with `radiance_gc_rgb` switched off
the family has a single bracketed child, `glint_correct_radiance_images`, and its wall time
is identical to its parent's (260.9 s both, which the rows confirm rather than assume).

**C1 — the RGB imagery export is a tenth of the run, and it exists to throw the payload
away.** 79.7 s of 895.8 s, and 73.2 s of that is `data_load`: the export calls
`mpu.read_envi` on a whole product (`georeferencing.py:729`) and then keeps three bands out
of 300. The run reads **22.7 GB** of radiance — 20 products of 1.03 GB — to write **1.07 GB**
of GeoTIFFs, 20 files of 53.5 MB. The read is 21× the write and it discards 99 % of what it
reads. This is the clearest case in the pipeline of a read done for a small part of what is
read, and it is the one place where the export path is worth changing.

**C2 — glint correction on radiance is the largest single step and the only parallel
work.** 260.9 s of 895.8 s (29.1 %), the biggest single thing the pipeline does. It is also
the only row where CPU time exceeds wall time — 374.1 s of CPU in 260.9 s of wall, 1.43× —
because the Hedley fit and correction are the one part of MassiPipe written for more than one
core. Every other row sits near 1.0, i.e. single-threaded: reflectance 278.9/295.6,
radiance 167.1/177.1, the RGB export 70.9/79.7, quicklook 73.2/76.8. **The pipeline's only
existing parallelism is in its largest step**, which is the reason C is not a story about
parallelising more.

**C3 — the peak belongs to reflectance, at 8.25 GB.** Reflectance reads a 1.03 GB uint16
product, promotes it to float32, converts, and writes a 1.81 GB float32 product; 8.25 GB is
4.6× that output and 8.0× the radiance it read. The RGB export is the cheapest row in the
dimension that matters here — 4.71 GB — and every row's peak is comparable with its
neighbours' only because each is measured in its own bracket, with the high-water mark
reset at the boundary (`/proc/self/clear_refs`). Without the reset the numbers form a
staircase that only ever rises and report zero for whatever follows the largest stage.

**C4 — the mosaic stage writes one file where two were configured, because one line names
the wrong directory.** `mosaic_radiance_gc_geotiffs` (`pipeline.py:1046`) unpacks
`(product_paths.radiance_rgb, product_paths.mosaic_rad)` and merges them, so the "glint
corrected" mosaic is built from the *plain* radiance RGB imagery and written over
`mosaic_rad`. `radiance_gc_rgb` and `mosaic_rad_gc` are never used, so the glint-corrected
mosaic does not exist and the same merge runs twice. With reflectance glint switched off
the configured set is two mosaics, and the directory holds one fresh file (the second file
there is left over from an earlier full-product batch, and the product count correctly
ignores it because only files written *during* the stage are counted). The stage costs
2.4 s here and would cost more per flight. It is a defect in `massipipe`, not in the
measurement, and it is reported because a step that defines three products and writes one
is exactly what the product count is for.

**C5 — the GeoTIFF write shows as `other`, not as `save`.** `write_geotiff` carries no
`@profiled` decorator, so the GeoTIFF write is untagged while every other write in the
pipeline is `data_save`. The 6.5 s of `other` in the RGB imagery row is that write, not
slack. Tagging it would mean changing `massipipe`, so it is named here instead.

**C6 — absolute seconds move between batches, so the shares are the durable number.** The
same configuration measured 830.6 s earlier and 895.8 s now (8 %), and within this batch
the three runs span 846.7-931.1 s. The box is shared, so a reader should compare the *within
a run* shares and the CPU/wall ratio, not the seconds of one session against another's.


**In the thesis.** *A 20-image flight is 896 s, and it is not dominated by the arithmetic
the roadmap hoped to accelerate: 33 % is reflectance and 29 % is glint correction, the only
genuinely parallel family in the run, while 9 % re-reads the whole radiance product to write
a three-band image that discards 99 % of the bytes it reads. Reflectance sets the memory
peak at 8.25 GB for a 1.8 GB product (4.6×), which is the reader's copy plus the product,
not something reflectance itself allocates. Loading and writing together are 51 % of the run,
so the read/write work of the pipeline is as large a target as the compute in it.*

## Experiment D — the interleave: per-band, per-line, per-pixel

**Question.** The pipeline's raw files are `.bil` and its products are `.bip`. Is that
a good choice, a historical accident, or something that costs real time? Put
differently: does the order the bytes sit in on disk change what a reader or a stage
costs?

**Conclusion: the interleave decides nothing about this pipeline, and no file should ever be
converted to improve it.** Four numbers settle the whole experiment. Between the two layouts
MassiPipe actually uses — `.bil` raw in, `.bip` product out — a whole-cube or blocked read
costs **1.2-1.5×** more in the worse of the two; across all three layouts it is **1.2-1.7×**;
changing the *reader* costs **4-5×** (a memory map against GDAL); changing the *converter* is
worth **1.69×** (B). The interleave is therefore the third lever of three, and it is one the
pipeline cannot get wrong in a way that matters, because every reader in use normalises it
away before any code sees it — GDAL de-interleaves to `(bands, lines, samples)`, `spectral` to
`(lines, samples, bands)`, which is exactly what `.bip` already is. So: **`.bil` in, `.bip`
out, `.bsq` offered by the writer and never needed, and no conversion stage anywhere.** The one
access pattern where the layout does decide the cost is a single band, and the answer to that
is in the stage (read a band range, or take the band from a map) rather than in the file —
D4 states the rule, and nothing in this section justifies rewriting an archive.

Why the magnitude is ours rather than cited: the rule itself is old and documented — BIP for
spectral access, BSQ for spatial, BIL the compromise (ENVI; Library of Congress) — and its
consequences have been measured by other people too: NV5 timed the three layouts at
0.750 / 0.706 / 0.738 s locally in 2015, and SIproc found the conversion to be I/O-bound
([PMC5386839](https://pmc.ncbi.nlm.nih.gov/articles/PMC5386839/)). What none of them can give
is the size of the effect on *this* disk with *these* readers — the four numbers above — and
the answer is that it is small enough that the pipeline's format choice is free.

**The cell.** One cube, one set of values, written three times — `.bsq` (band
sequential), `.bil` (line sequential), `.bip` (pixel sequential). Each cell reads one
file with one access pattern and writes nothing, so what is measured is the read.

- The three files hold **identical numbers**: the script checks that every access
  pattern returns the same fingerprint from all three, and refuses to report timings if
  they disagree. A timing on files that are not the same cube is not a comparison.
- Access patterns rather than interleaves alone, because "does the format matter" only
  has an answer once you say *what the stage does with the cube*: read all of it, read it
  in 64-line chunks, read one band. MassiPipe does all three. Two further patterns it does
  **not** do — walking the bands one at a time, and reading individual pixel spectra — were
  measured once on the same cells and are **parked, not reported**: see *Mechanism or
  multiplier* above and `raw/interleave-unreported.why`.
- Two readers: GDAL (which de-interleaves as it reads and can seek to a band) and a
  memory map (which cannot de-interleave at all — the interleave *is* the array's
  strides).

### Before the numbers: what is known, and what rasterio does about it

The qualitative rule is old and uncontested: **BSQ is the best layout for spatial access,
BIP for spectral access, and BIL is the compromise in between** — because with BIP a
pixel's whole spectrum is one contiguous run, and with BSQ a band's whole raster is. That
is stated in the ENVI file-format documentation and in the Library of Congress's format
descriptions of [BSQ](https://www.loc.gov/preservation/digital/formats/fdd/fdd000306.shtml),
[BIL](http://international.loc.gov/preservation/digital/formats/fdd/fdd000304.shtml) and
[BIP](http://international.loc.gov/preservation/digital/formats/fdd/fdd000305.shtml), and
it is the basis of the same advice given by ENVI's own engineers.

What is much less often quantified is **how much** it matters when the data is local and
the process is streaming — and the honest answer from the two published measurements that
exist is *"about 5 % locally, and a factor of two over a network share"*. NV5's own
experiment runs one spectral-angle algorithm over the same scene stored three ways and
reports 0.750 / 0.706 / 0.738 s (BIP / BIL / BSQ) on a local disk, against
1.417 / 0.730 / 1.671 s on a network share
([NV5, "Pixel Interleave"](https://www.nv5geospatialsoftware.com/Learn/Blogs/Blog-Details/ArtMID/10198/ArticleID/15508/Pixel-Interleave-Why-You-Should-Care-and-How-To-Handle-It),
2015). The explanation they give is the one that matters here: BSQ on a network share costs
one seek *per band*, while BIP costs one per scanline, and seeks are what storage latency
prices. A second, independent source makes the same point from the other direction: SIproc
found that converting between interleaves is **I/O-limited on almost every machine it ran
on**, which is why it converts only when an algorithm would otherwise be prohibitively slow
([SIproc, *Biomedical Optics Express* / PMC5386839](https://pmc.ncbi.nlm.nih.gov/articles/PMC5386839)).

**What rasterio does.** GDAL's ENVI driver de-interleaves during the read, so
`src.read()` returns `(bands, lines, samples)` on all three files and the caller never sees
the file's interleave — it is invisible to code that streams or reads whole cubes through
rasterio. It also *writes* any interleave you ask for (`profile["interleave"] = "bip"`), so
"make the pipeline write BIP" is a one-line change and not a conversion step. Two
consequences that this experiment measures rather than assumes: rasterio's cost is the same
whether the file is BSQ, BIL or BIP **for whole-cube and block reads** (because it is
de-interleaving anyway), and its cost explodes for a *single band*, because there the
de-interleaving has nothing to amortise it over.

A memory map is the opposite kind of tool: it cannot de-interleave, so the file's layout
becomes the array's strides, which is why the interleave question is a question at all for a
map and mostly not for GDAL.

**What each reader forces on you.** None of the three arguments *requires* a format — so this
experiment cannot be asked "which layout does the pipeline have to use", and it is not what is
measured below. What each reader does instead is constrain the *processing*, and that is the
part a format recommendation would get wrong:

| reader | reads | hands back | cannot do | what it costs |
|---|---|---|---|---|
| rasterio / GDAL | any interleave, plus every container it has a driver for | `(bands, lines, samples)`, de-interleaved, whatever the file says | nothing MassiPipe asks of it: it is the only one of the three that resamples, reprojects, applies masks and nodata, reads overviews and converts dtype on read | de-interleaves *during* the read, so its cost is per byte and per window opened: 1.12-1.88 s for a whole cube, 0.98 s to keep three bands of one |
| `spectral`, as `read_envi` ships it | any interleave: `envi.open` dispatches on the header's `interleave` to `BilFile`, `BipFile` or `BsqFile` — and silently treats an unrecognised value as BSQ, which is the one place the format is "enforced" and it enforces the wrong one | `(lines, samples, bands)` and **float32**, always, as a copy — it normalises the file's layout away before the caller sees it | return any other axis order, any other dtype, or a view: every read goes through `load()` | 4× the file resident: 1.03 GB of uint16 in, 2.06 GB of float32 out, twice over |
| `numpy.memmap` | exactly one layout, the file's own, and nothing else | the file's bytes as strides, at the file's dtype | no cast, no scaling, no resampling, no mask, no nodata, no overview, no reprojection — the moment a stage wants one of those it is a rasterio stage again | the fastest whole-cube read (0.31-0.37 s), and 30× the cost for the one pattern the layout does not suit (one band, D3) |

The map row is the drawback worth naming, because it is a drawback of *how you process*, not of
the map: a map cannot rearrange anything, so the layout has to match the access pattern
*before* the file is written, and a per-band stage on a `.bip` product is the wrong pairing by
a factor of 30. The pipeline's own answer is already the safe one for the read that dominates:
whole cubes and 64-line chunks sit within 1.2-1.7× across all three layouts. The one pattern it
does that the layout dislikes is the RGB imagery export, and that turns out not to be a
format problem at
all — which is the last paragraph here, and the reason the formats can stay as they are.

**The library does enforce an order, and it is BIP.** So the answer to "does the reader care
about the interleave" is not "no, it reads anything" — it reads anything and then *normalises*:
`SpyFile.load()` reshapes every file to `(lines, samples, bands)`, which for `.bip` is a bare
reshape, for `.bil` is `transpose([0, 2, 1])` and for `.bsq` is `transpose([1, 2, 0])`
(`spectral/io/spyfile.py`, 0.26). The three readers therefore differ only in *what they
normalise to*: **GDAL hands back `(bands, lines, samples)`, `spectral` hands back
`(lines, samples, bands)`, and a memory map hands back the file's own bytes and no opinion.**
That is a third argument for the current formats, and it has nothing to do with the seconds in
the table below: MassiPipe writes `.bip` products, which is the array order its shipped reader
normalises *to*, so those are read with no rearrangement; its raw files are `.bil`, so every
open of one is transposed on the way through.

Which costs what depends on the dtype, and this is the part that generalises badly from the
map measurements. The transpose is a *view*, so it only materialises when something copies
the array for another reason — and `load()` always copies for its float32 cast, which means a
uint16 `.bil` pays nothing extra and arrives contiguous. A float32 `.bil` has no cast to fold
the transpose into, so `load()` returns a **strided** array and leaves the rearrangement to
every operation downstream, which is the one outcome with a cost but no benefit. The same
holds inside the library: `read_subregion()` takes the other route — `np.array()` of its own
memmap slice and *then* `.transpose()`, so it pays a full copy and still returns strides
(`BilFile.read_subregion`). Two paths through one reader, and only the byte layout decides
which one a stage is on.

**And the format is downstream of the stage order, which is where this meets C.** The only
reported pattern where the layout bites is C's RGB imagery export: it runs *after* the
product is written, reads the whole `.bip` product to keep 3 of 300 bands — 22.7 GB read to write 1.07 GB
(C1) — and that read is D3's 0.98 s. Three answers, in increasing order of how much code they
need, and none of them about formats: write the imagery's three bands in the same pass that
writes the product (the stage producing it has the whole cube in hand, so the read disappears
rather than getting faster), read the product through a map instead of through GDAL (0.060 s
against 0.980 s), or keep the imagery's three bands in a small sidecar. What the pipeline does
today is the most expensive of the three: the imagery step calls `read_envi` on a whole
`.bip` product — `spectral`, float32, copied twice — for 73.2 s of C's run (C1).
The format answer is the fourth, and it is the worst of them: storing the products in a
"better" layout buys at most 1.2-1.7× on the read that dominates the run, where the reader
choice buys 5× — D2's ordering, applied to the one stage where the layout would have had to
matter.

<!-- BEGIN table:interleave -->
`rasterio`: seconds to perform one access pattern, median of the reps

| what the stage asks for | `.bsq` | `.bil` | `.bip` | fastest | does MassiPipe do this? |
|---|---|---|---|---|---|
| everything, one read | 1.115 | 1.883 | 1.243 | `.bsq` | yes, every stage |
| 1/32-image chunks, buffer reused | 1.156 | 1.829 | 1.224 | `.bsq` | not yet: this is the recommendation |
| one band (692 nm) | 0.059 | 0.063 | 0.980 | `.bsq` | yes, the RGB imagery keeps 3 of 300 |

`memmap`: seconds to perform one access pattern, median of the reps

| what the stage asks for | `.bsq` | `.bil` | `.bip` | fastest | does MassiPipe do this? |
|---|---|---|---|---|---|
| everything, one read | 0.344 | 0.366 | 0.314 | `.bip` | yes, every stage |
| 1/32-image chunks, buffer reused | 0.277 | 0.291 | 0.216 | `.bip` | not yet: this is the recommendation |
| one band (692 nm) | 0.002 | 0.010 | 0.060 | `.bsq` | yes, the RGB imagery keeps 3 of 300 |

<!-- END table:interleave -->

**What the table says.**

**D1. Each reader wants the layout its own output has, and neither gets it for free.**
GDAL returns `(bands, lines, samples)`, so it is fastest on the file already in that
order — `.bsq`, 1.12 s for a whole cube — and slowest on `.bil` at 1.88 s, 1.7× worse,
because a band-major read of a line-major file is the one combination that has to
rearrange every byte it touches. A memory map returns the file's own bytes as strides,
so it is fastest on `.bip`, 0.31 s against 0.34 s on `.bsq` and 0.37 s on `.bil`. The
pipeline's stored formats sit on opposite sides of that: **`.bil` raw files are the worst
case for GDAL and `.bip` products are the best case for a map**, which is the opposite
of what a single "convert everything to one format" recommendation would give.

**D2. The map is 3-5× faster than GDAL at every interleave, and the interleave is
second-order next to that.** Whole-cube reads: 0.31-0.37 s mapped against 1.12-1.88 s
through GDAL. The layout choice moves a read by 1.7×; the reader choice moves it by 5×.
That ordering is why A ranks readers before formats, and why the `.bil` penalty above is
a footnote rather than a reason to convert a 100 GB archive.

**D3. Band-wise access is where the format is not a footnote.** Reading one band
(692 nm, the middle one): 0.06 s from `.bsq` or `.bil` through GDAL, 0.98 s from
`.bip` — 16× — because one band in a pixel-sequential file is one value every 600 bytes.
A memory map shows the same shape more cheaply (0.002 / 0.010 / 0.060 s). The pipeline
reads whole products today, so this costs nothing now, but it is the pattern a per-band
operation would use (a glint correction that needs only the NIR band), and it says
plainly: on `.bip`, read a band *range*, never a band.

**D4. What follows for the code, stated once.** Keep the formats — `.bil` in, `.bip` out,
nothing converted, no new export, no re-import of the archive. Read whole cubes or blocks: for
both, the layout is 1.2-1.7×, second-order to the 4-5× that the choice of reader moves and to
the 1.69× that the converter is worth, and block reads additionally cost a fraction of the
memory (A). When a stage needs one band, do not ask for it out of `.bip` through GDAL — take a
band range, or take the band from a memory map, where the interleave stops being an obstacle
and becomes a stride: one band is 16× worse through GDAL on `.bip` than on `.bsq` (0.980 s
against 0.059 s) and 30× worse through a map (0.060 s against 0.002 s). Both numbers are
documented mechanisms rather than curiosities of this box — a stride the CPU cannot predict is
one it cannot prefetch (Drepper, 2007, §6.4), and GDAL pays per window it opens rather than per
byte it moves (its block model) — which is why the interleave earns a sentence in this document
and never a conversion: **a format change pays only where access is selective, and none of
MassiPipe's access is selective.**

**In the thesis.** *Band-sequential storage is best for spatial access and pixel-interleaved
for spectral access — the classic rule, documented by ENVI and the Library of Congress, and
NV5's own timings put the local difference between the three at a few per cent. What this
experiment adds is the magnitude for a pipeline that reads in blocks on local storage: 1.2-1.5×
between the two layouts MassiPipe uses, 1.2-1.7× across all three, against the 4-5× the choice
of reader is worth and 1.69× for the converter. MassiPipe writes `.bil` raw files and `.bip`
products, which is one of the better available combinations rather than an accident: GDAL
de-interleaves both into the same array, and a memory map gets its contiguous layout from the
`.bip` products. So nothing is converted, and the format section of this work ends in a
non-decision — deliberately. The interleave decides cost only where access is selective: one
band out of a `.bip` product is 0.980 s through GDAL against 0.059 s out of `.bsq`, and 0.060 s
through a map. The rule that follows is for the code, not the archive: read a band range, or
read through a map.*

## Scaling — what actually changes when the data grows

**Question.** The numbers so far are one 2.16 GB cube and one 20-image flight. How do
they move when the data moves? There are two ways to grow data and they are not the
same axis:

| the axis | what a per-image stage does | what it costs |
|---|---|---|
| **more images** | repeats, unchanged | run time grows linearly, per-image time does not move. The exceptions are the steps that see all images at once — the mosaic — and the page cache, which a long run fills so that a later image's input is already resident |
| **a bigger cube** | grows with the cube | peak memory grows linearly with the cube, by a factor set by the *reader*: about 4× the file for `spectral` on uint16, 2× for GDAL, 1× for a memory map — until a stage is chunked, when the peak becomes a chunk plus one output cube and stops tracking the input at all |

Both axes are measured here rather than argued.

**S6. Why there is no 30-image point, and what would earn one.** A third count would cost
another 30 GB of corpus and another 20-minute run to answer a question the 10-versus-20
pair already answers for every per-image stage: per-image cost is flat (S4), so a straight
line through two counts is the model and a third point only tightens its slope by a percent
or two. The axis that is *not* settled is the mosaic, and adding images would not settle it
— what is missing there is a full product set (four mosaics, not one) and a corpus large
enough for `rasterio.merge` to bind. So the useful experiment is not "30 images" but "a
20-image run with every product enabled, mosaic included", and it is worth doing only if
the mosaic gets a share of the run big enough to matter.

### A bigger cube

The same cell as experiment A, the same readers, hot cache, at 500, 1 000 and 2 000
lines — 0.54, 1.08 and 2.16 GB. Nothing else changes: 900 samples, 300 bands, float32,
BIP, and a write in 64-line chunks. 2 000 lines is where a Pika-L image stops, so this
is the whole range the pipeline can be handed. This axis is deliberately the *float32*
product geometry, not the raw uint16 file of experiment A: the question here is how cost
scales with the number of lines, and one dtype keeps that question free of A's.

<!-- BEGIN table:scaling lines -->
| lines | on disk | reader | stage time | peak resident | of which the process allocated |
|---|---|---|---|---|---|
| 500 | 0.54 GB | `memmap` | 0.43 s | 1.08 GB | 0.54 GB |
| 500 | 0.54 GB | `rasterio` | 1.04 s | 1.24 GB | 1.10 GB |
| 500 | 0.54 GB | `spectral` | 1.56 s | 1.08 GB | 1.08 GB |
| 1000 | 1.08 GB | `memmap` | 0.84 s | 2.16 GB | 1.08 GB |
| 1000 | 1.08 GB | `rasterio` | 2.02 s | 2.32 GB | 2.18 GB |
| 1000 | 1.08 GB | `spectral` | 3.07 s | 2.16 GB | 2.16 GB |
| 2000 | 2.16 GB | `memmap` | 1.60 s | 4.32 GB | 2.16 GB |
| 2000 | 2.16 GB | `rasterio` | 3.50 s | 4.98 GB | 4.98 GB |
| 2000 | 2.16 GB | `spectral` | 5.85 s | 4.32 GB | 4.32 GB |

<!-- END table:scaling lines -->

**S1. Time scales with the cube, and the ranking never changes.** Doubling the lines
doubles the bytes and, within the noise, doubles the stage for every reader: 0.38 → 0.74
→ 1.60 s for a map, 1.03 → 1.98 → 3.54 s for GDAL, 1.47 → 2.90 → 5.57 s for `spectral`.
There is no size at which one reader overtakes another, which is what makes it legitimate
to measure one size carefully and report it.

**S2. Peak memory is a straight line through the origin, and its slope is the whole
stage rather than the reader.** Every row costs about twice the file, because a stage
holds its input *and* its output at once — that is the pipeline's structure, not a
reader's flaw. What the reader changes is *what kind* of memory that is, and the table's
last two columns are the point: a memory map's input half is the file's own pages
(1.08 GB of the 2.16 GB at 2 000 lines is file-backed and reclaimable), `spectral`'s and
GDAL's are copies the process allocated and must keep. Same number, different answer to
"can I afford this?". GDAL is the one reader that adds a third term, its block cache:
4.98 GB at 2 000 lines, 2.3× the file.

**S3. The chunked stage is the only one that breaks the line.** Its peak is a chunk
buffer plus the output, so the input's size leaves the equation — 1.79 GB at the 2 000-line
cube in A, against 3.72-4.75 GB for the whole-cube readers, and the chunk sweep showed
that peak flat from 16 to 2 000 lines per chunk. This is the argument for writing stages
as loops over lines, and it is about memory rather than speed: the chunked GDAL reader is
the slowest row in A's table, and still the one that fits.

### More images

The same pipeline, on the same machine and disk, with 10 of the same images instead of
all 20 — the ten raw files copied from the 20-image corpus, the same calibration, the same
`--prepare` and the same `HSI_SKIP_PRODUCTS`, so the only thing that differs between the
two columns is how many images there are. One run at 10 images against the median of the
three at 20, which is the price of the comparison rather than a hidden assumption: a
difference of a few percent here is inside the spread a single run carries.

<!-- BEGIN table:scaling images -->
| stage | 10 images: total | 10 images: per image | 20 images: total | 20 images: per image | change |
|---|---|---|---|---|---|
| `run_secondary_processing` | 193.8 s | 19.38 s | 376.7 s | 18.83 s | -3 % |
| `run_glint_correction` | 123.6 s | 12.36 s | 260.9 s | 13.05 s | +6 % |
| `run_raw_data_processing` | 80.9 s | 8.09 s | 177.3 s | 8.86 s | +10 % |
| `create_radiance_rgb_geotiff` | 35.9 s | 3.59 s | 79.7 s | 3.98 s | +11 % |
| `run_quicklook` | 38.9 s | 3.89 s | 76.8 s | 3.84 s | -1 % |
| `run_mosaics` | 1.3 s | 0.13 s | 2.4 s | 0.12 s | -7 % |

<!-- END table:scaling images -->

**What these rows are.** Seven brackets per run, and the same configuration on both sides:
`raw/pipeline-stages.jsonl` holds three 20-image runs and
`raw/pipeline-stages-10images.jsonl` one 10-image run, all with
`HSI_SKIP_PRODUCTS="radiance_gc_rgb reflectance_gc reflectance_gc_rgb"`. The 10-image
numbers are therefore one run per stage, not a median of three, and the table's own
`skip_products` column is what proves the two sides match.

**S4. Per-image cost does not depend on how many images there are.** Every per-image
stage costs the same per image at 10 images as at 20, to within a single run's spread:
quicklook -1 %, secondary processing -3 %, mosaics -7 %, glint correction +6 %, radiance
+10 %, and the RGB imagery export +11 %. Both sides of that comparison are the *same
configuration* — the 10-image dataset was re-run with the identical `HSI_SKIP_PRODUCTS`, so
no row compares one product set with another. The rows that move most are the ones that read
a whole product to keep three bands, which is the direction to expect if anything is
growing: they are the most exposed to a fuller page cache. Nothing grows super-linearly, so
a flight of 60 images is 3× a flight of 20 rather than worse. Two caveats a reader should
carry: the 10-image side is one run, so its per-image number has no range of its own, and
the 20-image numbers here are bracket medians, which is why `run_secondary_processing`
reads 18.83 s per image while the reflectance *step* in the table above reads 295.6 s
(14.8 s per image) — the bracket includes the RGB imagery export it calls.

**S5. One stage is not per-image, and this corpus is too small to see it.** The mosaic
consumes the whole flight at once, so its cost should grow with the count and so should its
peak — but measured here it is 0.21 s per image at 10 and 0.20 s at 20, because
`rasterio.merge` is given a `dst_path` instead of assembling the mosaic in memory and
because three of the four mosaics a full-product run would write are missing (C4). Its peak
is 1.60 GB, far below every other stage. So the mosaic is *flat* in this corpus for two
reasons that a bigger flight would remove, and the honest statement is that this axis is
measured only where it currently binds: the mosaics need a corpus and a product set that
make them bind before their scaling can be reported. This is the only place
where "how many images" changes the answer, and it is why the mosaic is reported as a
stage of its own rather than folded into the glint correction that feeds it.

**S6. The page cache is the one thing that improves with size.** Within a single long
run, a later image's input product is often still resident from the stage that wrote it.
That is why the pipeline is measured *as one unit* and not stage-by-stage with eviction
between stages: eviction between stages would delete a cache hit that the real pipeline
gets for free, and would make every stage after the first look I/O-bound.

**In the thesis.** *Cost per image does not grow with the number of images — 10 images and
20 images cost the same per image to within a few percent — so a flight's run time is its
image count times a constant, and that constant is what experiments A-C measured. Memory
grows with the cube, and its slope is set by the reader: two float32 copies for the
spectral library, one array plus GDAL's cache for GDAL, and the input's own pages for a
memory map — and for a chunked stage with a bounded cache it stops depending on the
input's size at all. The one stage that sees all images at once is the
mosaic, and this corpus is too small for it to show.*

## The raw rows

Every number in every table above comes from one of these files, and `check_doc.py`
recomputes the tables from them. Nothing here is a summary typed by hand.

| file | rows | what it backs |
|---|---|---|
| `raw/stage.jsonl` | 50 | A — 5 readers × 2 cache states × 5 reps on the raw uint16 `.bil`, one cell per process |
| `raw/stage-f32-bip.jsonl` | 50 | A's second condition — the same five readers and reps on a float32 BIP product (2.16 GB), the cube the experiment used before it was moved onto the real raw file |
| `raw/cachemax-u16.jsonl` | 18 | A4 — the three GDAL readers with `GDAL_CACHEMAX=64` on the raw cube, 3 reps × 2 cache states |
| `raw/cachemax.jsonl` | 30 | the same cap sweep on the float32 cube (GDAL's cache, before A moved to the raw file) |
| `raw/spectral-steps.jsonl` | 2 | A's step-by-step cost of `spectral`, one fresh process per step |
| `raw/radiance-matrix.jsonl` | 300 | B — 5 implementations × 20 images × 3 reps, cold and certified |
| `raw/pipeline-stages.jsonl` | 21 | C — 7 brackets × 3 runs, the six-row table and its peaks |
| `raw/pipeline-stages-10images.jsonl` | 7 | scaling in image count (one 10-image run, same `skip_products`) |
| `raw/run-1.jsonl`, `run-2.jsonl`, `run-3.jsonl` | 472 each | C's `timing.py` event logs, the source of the load / compute / save split |
| `raw/interleave.jsonl` | 90 | D — 3 interleaves × 2 readers × 5 patterns × 3 reps; 54 rows (3 patterns) reported, 36 parked in `raw/interleave-unreported.why` |
| `raw/scaling.jsonl` | 54 | scaling in cube size — 3 line counts × 3 readers, two runs of 3 reps |
| `raw/memory-budget.jsonl` | 105 | E — 5 readers × 7 caps × 3 reps |
| `raw/numpy-passes.json` | 1 | B's account of where the threaded NumPy path spends its time: six passes, six variants |
| `raw/numpy-threads.json` | 1 | B's thread pool watched from outside: 12 workers, 49 blocks, per-worker busy time and windows |
| `raw/radiance-memory.jsonl` | 15 | B's phase-marked memory probe: 5 implementations × 3 reps, `VmHWM` reset at the read/conversion boundary |
| `raw/numpy-pool.jsonl` | 33 | B's thread-pool tuning sweep: 11 configurations × 3 reps, one image, every row verified identical to the reference |
| `raw/bandwidth.json` | 1 | the machine's streaming ceiling, 1 thread against 12 |
| `raw/radiance-medians.json`, `raw/radiance-memory-medians.json`, `raw/pipeline-stage-medians.json` | — | the medians the figures are drawn from, written by `plot_results.py` |

Three rules kept these files honest, and each of them caught something: append and flush
one row at a time, so an interrupted run keeps what it finished and a second run adds
rather than replaces; derive and never transcribe, which is what `check_doc.py` enforces;
and check that a median recomputes from its raw rows, which is how a stale medians file
was found naming fields its raw rows no longer carried.

## Readiness gates

| gate | A | B | C |
|---|---|---|---|
| outputs prove equal to a reference | n/a (same reader) | **pass** — `bench_radiance.py verify`, byte-identical on all five implementations on the corpus; it is what caught the float64 bug | n/a (nothing changes) |
| cell runs in one process, whole stage | pass | **pass** — 300 rows on the corpus (5 × 20 × 3), one cell per image | **pass** — 7 brackets × 3 runs, 20 images |
| every stage actually ran | n/a (loader only) | **pass** — `verify` compares bytes, not presence | **pass** — `products` per bracket (20 / 80 / 20 / 40 / 80 / 1); it caught glint silently aborting for want of a reference image number, and the mosaic step writing 1 file where 2 were configured (C4) |
| cold certified by residency | pass | **pass** — aborts if not cold | **pass** — `--evict-cache`, aborts if not cold |
| twenty cubes exist | pass (`max_u16_bip`) | **pass** — 20 × 1.03 GB = 20.1 GB, generated once | **pass** — same corpus, reused |
| statistics defined | pass | pass (median and range, `analyse_matrix.py`) | pass (median and range over three runs) |
| the data says what the table says | pass | pass | pass (`check_doc.py` regenerates every table from the raw rows) |

Everything is code: `scripts/bench_stage.py` (A), `scripts/bench_radiance.py` (B,
cell / run / verify), `scripts/bench_interleave.py` (D), `scripts/bench_scaling.py`
(scaling), `scripts/bench_memory_budget.py` (the cap arm), `scripts/check_mmap_header.py`
(the header traps) and `instrument_stages()` in `scripts/profile_pipeline.py` (C).
`scripts/run_all.sh` runs them in the order this document presents them, and
`scripts/check_doc.py` regenerates every table below from the raw rows and refuses a
number in this file that is not in the data.

Gate 1 is also why the threaded implementation exists rather than being assumed away:
`verify` runs all five implementations over a real image and compares bytes before any
clock is read, so "threads are just as correct" is established rather than hoped for.

The fix that gate 1 produced: the two numba kernels computed the product in
float64 while NumPy computes it in float32, so they differed from the reference
by one microflick on about one pixel in six million — invisible on a clean cube,
and invisible to the existing test because it only ever passed `float32` data,
where both paths agree. `massipipe/radiance.py` now casts to float32 and
`tests/test_processors.py` has a case built from an exact truncation boundary;
that case fails without the cast and passes with it.

## What this cannot claim

Stated plainly, because a measured number invites a wider reading than it earns.

- **One machine, one disk, one file system.** All timings come from a 12-core Linux
  box and its WD SN550 NVMe over ext4. The *method* transfers; the *ratios* do not.
  The same benchmark on the same box's other drive changed a stage by 1.6–2.5×, and
  a device that writes at 300 MB/s rather than 2 GB/s changes them again. Every table
  therefore reports seconds and never a speedup alone.
- **Synthetic data.** The cubes are random with a plausible illumination gradient:
  they say nothing about compression (there is none, by construction) and nothing
  about the spectral structure real data has. They do have the right shape, dtype and
  header, which is what the readers and the arithmetic care about.
- **Warm and cold are measured, "in between" is not.** A page cache that holds part of
  a file is the realistic state of a long run and cannot be pinned down; the two ends
  are reported instead, and a real run sits between them.
- **A peak is resident memory, not a requirement.** Half of a memory map's peak is the
  input's own pages, which the kernel may drop; a peak measured on a box with RAM to
  spare is occupancy, not a minimum. Experiment E turns it into one: under a fixed
  `memory.max` a stage survives a cap of 1.1× the cube (mapped, or 64-line chunked) and
  2.5× (whole-cube readers), and those describe what the code needs rather than what the
  machine gave it.
- **`VmHWM` never comes down** except where it is reset explicitly, so a peak belongs
  to the bracket that was open when it was reached. Every row in C is such a bracket,
  including the glint family's three internal steps, and the glint row's peak is the
  per-run maximum over its parts because a family has no single allocation point of its
  own. A reader who wants the un-reset number can have it from the raw rows; what the
  table reports is always the one named in its caption.
- **Nothing here is a claim about end-to-end product quality.** The products of the
  measured runs are not compared against a reference pipeline output for radiometric
  correctness; that is a different thesis. What is compared is *bytes* where two
  implementations of the same arithmetic should agree (B), and fingerprints where two
  readers should return the same cube (A, D).
- **The mosaic stage barely binds at this corpus size.** It is 0.5 % of the run and flat
  between 10 and 20 images, for the two reasons given in S5, so this corpus cannot show
  what it costs on a real flight. Its share is a property of this corpus, not of the code.
- **Three reps, and one corpus.** The stage matrix, the radiance matrix and the cap
  sweep are medians over three or five reps; the three pipeline runs give a range; the
  10-image comparison is a single run and rests on the consistency of twenty per-image
  stages rather than on repetition. Everything is measured on one synthetic corpus, so
  flights differ only in image count and cube geometry.
- **The machine is shared, and one column of B shows it.** The box also runs docker
  workloads, and the absolute conversion time moved by ~1.8× between two full runs of the
  same radiance matrix (reference 1.81 s then 3.19 s for the same 1.03 GB image). The
  ordering and the per-image ratios are stable across both runs, the absolute seconds are
  not, and the median-of-many-cells table is what is reported because a single cell on a
  busy box is a sample of the machine as much as of the code. The one place where the
  contention is *evidence* rather than noise is B1b: a conversion that moves 5-6
  cube-sized arrays per image degrades measurably more than a fused one when the machine
  is busy, and that difference is visible as the range (7.51-8.32 s against 4.52-5.11 s).
- **This is measurement, not optimisation.** No pipeline code was changed to produce
  any number here — with the single exception of the threaded radiance converter, which
  was *added* as a fifth measured implementation (B1a) and changes nothing that ships:
  `runtime_context.radiance_converter` still defaults to `RadianceConverter`. The one
  source change to existing code is a correctness fix in the numba radiance kernels, made
  because the measurement found it, and it makes those kernels agree with the reference
  rather than faster.

## Reproducing

Everything runs from the worktree on the measurement machine, in one sequence, with
the raw rows landing in `raw/`. The two directories are the only machine-specific part of
this, so they are variables: they were `$HOME/hsibench-corpus` and `$HOME/hsibench-data`
on the box that measured it, on a second NVMe rather than the boot disk (the difference
between the two is finding A's device paragraph). The rest is the same on any Linux box
with enough RAM to hold two cubes and access to `cgroup` for experiment E.

```sh
export HSI_DATASET=$HOME/hsibench-corpus    # the 20-image corpus (experiments C, B)
export HSI_DATASET10=$HOME/hsibench-corpus10 # 10 copied images, for the image-count axis
export HSI_DATA=$HOME/hsibench-data          # the 2000-line cubes (experiments A, D, E)
RAW=$HSI_DATASET/0_raw/flight01/flight01_Pika_L_1.bil

# the corpus, then the gate that runs before any measurement
python scripts/make_synthetic_dataset.py --out "$HSI_DATASET" --images 20 --size-gb 1.006
python scripts/preflight.py "$HSI_DATASET"

# C: prepare once, then three measured runs from certified cold raw inputs
python scripts/profile_pipeline.py --prepare "$HSI_DATASET"
export HSI_SKIP_PRODUCTS="radiance_gc_rgb reflectance_gc reflectance_gc_rgb"
for run in 1 2 3; do
  python scripts/profile_pipeline.py --evict-cache --profile-output runs/run-$run.jsonl \
      "$HSI_DATASET"
done

# A: the stage, five readers, hot and cold, on the raw uint16 .bil and on a product
HSI_CUBE=$RAW python scripts/bench_stage.py run --reps 5
HSI_CUBE=$HSI_DATA/max_f32_bip python scripts/bench_stage.py run --reps 5
HSI_CUBE=$RAW HSI_CONFIGS=rasterio,rasterio-1000,rasterio-64 GDAL_CACHEMAX=64 \
    python scripts/bench_stage.py run --reps 3              # A4, the capped GDAL cache
python scripts/probe_spectral_steps.py                      # why spectral costs what it costs
python scripts/coldread.py cube_u16_bip                     # mmap against read() against O_DIRECT
python scripts/check_mmap_header.py                         # the header traps

# B: the conversion, five implementations
python scripts/bench_radiance.py run --dataset "$HSI_DATASET" --reps 3
python scripts/probe_radiance_memory.py run --dataset "$HSI_DATASET" --reps 3
python scripts/bench_numpy_pool.py run --dataset "$HSI_DATASET" --reps 3
python scripts/probe_numpy_passes.py                        # where the NumPy path spends it
python scripts/probe_numpy_threads.py --reps 3               # the pool watched from outside
python scripts/probe_bw.py                                  # the machine's streaming ceiling

# D, the size axis, and E
python scripts/bench_interleave.py run --reps 3
python scripts/make_cube.py --out $HSI_DATA/l500_f32_bip --lines 500   # 1000 likewise
python scripts/bench_scaling.py run
sudo python scripts/bench_memory_budget.py run 2            # needs cgroup access

# the gate and the figures
python scripts/check_doc.py --check                         # every table against its rows
python scripts/plot_stage_figures.py                        # figures A1-A3
python scripts/plot_results.py                              # figures B1-B2, C1-C2
```

`scripts/cache_control.py` is not run: it is the shared module that owns page-cache state
(eviction, and the `mincore` certification that makes a cold claim checkable) and is
imported by `bench_radiance.py` and `profile_pipeline.py`.

`scripts/run_all.sh` runs the same sequence in one go, in the order this document
presents it, and each step is allowed to fail so a dead experiment does not take the batch
with it. Two of its steps have their own wrapper: `scripts/run_corpus_runs.sh` runs the
pipeline N times from certified-cold raw inputs and copies the bracket rows out, and
`scripts/run_radiance_only.sh` is the same batch in the configuration the C tables report
(glint correction on radiance only, its RGB export off). Both take the interpreter as an
argument and default to `python3`, so a virtualenv is a choice at the call site rather
than a path baked into the script.

`check_doc.py --check` is the anti-drift gate: each table in this document sits between
`<!-- BEGIN table:name -->` and `<!-- END table:name -->` markers, and the script
recomputes all nine from `raw/` and fails if any differs by a character. `--write` is
how they were produced; nothing in a table is typed by hand.

The corpus itself is generated by `scripts/make_synthetic_dataset.py`, which writes a
Pika-L-shaped dataset — raw `.bil` images with their `.hdr`, `.times` and `.lcf`
companions, downwelling spectra, a radiometric `.icp` and an irradiance `.dcp` — that
MassiPipe accepts without modification:

```sh
python scripts/make_synthetic_dataset.py --out "$HSI_DATASET" --images 20 --size-gb 1.006
python scripts/preflight.py "$HSI_DATASET"     # 16 checks, before any measurement
```

`scripts/preflight.py` is the gate that runs before measuring: it checks the file
sizes against the declared geometry, the header fields a memory map depends on, one
timestamp per line, a seven-column `.lcf` per image, exactly one `.icp` and one `.dcp`,
a 900 × 600 gain frame carrying `gain` and `shutter`, a glint reference image number in
the config, free disk against a 9× corpus estimate, and enough RAM. On the 20-image
corpus it passes all sixteen checks.

Two smaller rigs reproduce the argument without a 20 GB corpus:

```sh
# experiment B on 23 MB cubes, for the shape of the answer rather than its size
python scripts/bench_radiance.py verify --dataset /tmp/small
python scripts/bench_radiance.py run --dataset /tmp/small --reps 1

# the header traps, on the Pika-L image that ships with MassiPipe
python scripts/check_mmap_header.py
```

