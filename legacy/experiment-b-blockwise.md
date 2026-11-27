Five implementations of the radiance conversion on 2 synthetic images of 256 MB, to
prove the arm and the kernel on the machine at hand. NOT the corpus matrix.

The 30 rows are not kept: they were a smoke arm on 256 MB cubes and every number they
carry is below. This note is the record of what was run and what it showed.

Why it is not raw/radiance-matrix.jsonl. That file is 20 real Pika L images at
1.03 GB each; the dataset is not in this sandbox and one cell peaks at 6.2 GB
(Experiments B2), against 3 989 MB of RAM and no swap here. The corpus rows can only
be produced on the machine that holds ~/hsibench-data.

What it is. `scripts/make_synthetic_dataset.py --images 2 --size-gb 0.25` (480 lines x
900 samples x 300 bands uint16 BIL, plus Pika L calibration packs), then
`scripts/bench_radiance.py run --dataset ... --reps 3`, 30 cells, 2 workers
(HSI_RADIANCE_WORKERS=2, the whole VM), one fresh process per cell, 3 rotated reps.
Every row carries certified cold state (`cold: true`, resident_after 0.0 MB), host
state (MemAvailable 3048-3460 MB, loadavg1 0.48-0.66) and its thread count.

    scripts/bench_radiance.py verify --dataset /tmp/synth
        reference, numpy-opt, numpy-threaded, numba, numba-parallel
        identical to reference: PASS   (this is the rewritten in-place slab kernel)

Medians, 6 cells per implementation (convert range in brackets):

    reference        1 thread     convert 0.209 s  (0.198-0.428)   stage 0.55 s
    numpy-opt        1 thread     convert 0.219 s  (0.187-0.225)   stage 0.47 s
    numpy-threaded   2 threads    convert 0.101 s  (0.094-0.129)   stage 0.44 s
    numba            2 threads    convert 0.133 s  (0.131-0.332)   stage 0.43 s
    numba-parallel   2 threads    convert 0.071 s  (0.067-0.394)   stage 0.39 s

So at 256 MB on 2 threads the threaded NumPy kernel is 2.2x the serial NumPy kernel and
its range does not overlap numpy-opt's - whereas on the corpus (1.03 GB images) the two
were 1.326 s and 1.311 s apart by 0.014 s inside a 0.57 s spread. That is consistent
with the 60 corpus rows having been contaminated by host pressure, as
raw/radiance-matrix.why records, and with the sandbox micro-benchmark in which
the same block function scaled 1.97x on 2 threads.

What it does not say. Not the corpus answer: a 1.03 GB cube moves 4x the traffic at the
same 8.3x kernel-to-stage dilution, so the threaded arm's corpus number can still be
anything between 0.11 s and 1.31 s, and the numba arms here are 2-thread numbers on a
shared VM, not the 112-thread OpenMP story the paper reports. Its job is to show the arm
runs, is byte-exact, and is worth re-measuring on the real box.
