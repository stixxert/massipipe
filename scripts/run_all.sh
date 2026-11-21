#!/bin/sh
# Everything, in one quiet sequence, on one machine and one disk.
#
# The order matters and is the order the document uses: the pipeline runs first (it
# is the longest and the only one whose stages must not overlap anything else), then
# the cube stage, then the interleave, then the reader dissection, then the scaling
# sweep, then the memory-cap sweep, then the radiance matrix, then the pipeline at a
# smaller image count.
#
# Each step is allowed to fail without stopping the rest: a failed step leaves its
# log line in the batch log and an empty or short raw file, which is visible rather
# than silent.
#
# Usage: sh scripts/run_all.sh [dataset-20] [dataset-10]
set -u
DATASET=${1:-$HOME/hsibench-corpus}
DATASET10=${2:-$HOME/hsibench-corpus10}
# The interpreter that has massipipe's dependencies; any venv will do.
PYTHON=${PYTHON:-python3}
cd "$(dirname "$0")/.." || exit 1
PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPATH
export HSI_DATA=${HSI_DATA:-$HOME/hsibench-data}
# The measured product set for experiment C: glint correction on the radiance product
# only, and one RGB imagery export. Read by scripts/profile_pipeline.py.
export HSI_SKIP_PRODUCTS=${HSI_SKIP_PRODUCTS:-"radiance_gc_rgb reflectance_gc reflectance_gc_rgb"}
mkdir -p runs raw

step() {
    name=$1
    shift
    echo "=== $name starting at $(date +%H:%M)"
    if "$@"; then
        echo "=== $name ok at $(date +%H:%M)"
    else
        echo "=== $name FAILED at $(date +%H:%M) with status $?"
    fi
}

# 0. the gate that runs before any measurement
step preflight "$PYTHON" scripts/preflight.py "$DATASET"

# 1. the pipeline, three times, each from a certified cold start
step pipeline sh scripts/run_corpus_runs.sh "$DATASET" 1 3

# 2. the cube stage: five readers, hot and cold, three interleaved reps, on a real
#    raw camera file (uint16 BIL), which is what the first pipeline stage opens
step stage env REPS=3     HSI_CUBE="$DATASET/0_raw/flight01/flight01_Pika_L_1.bil" "$PYTHON" scripts/bench_stage.py

# 3. the interleave: three files holding the same cube, five access patterns
step interleave env REPS=3 "$PYTHON" scripts/bench_interleave.py

# 3b. the same stage with GDAL's block cache capped: the term chunking does not bound
step stage-capped env REPS=3 HSI_CONFIGS=rasterio,rasterio-1000,rasterio-64 GDAL_CACHEMAX=64 \
    HSI_CUBE="$DATASET/0_raw/flight01/flight01_Pika_L_1.bil" "$PYTHON" scripts/bench_stage.py

# 3c. cold, three ways: a memory map, a buffered read, and O_DIRECT
step coldread "$PYTHON" scripts/coldread.py cube_u16_bip

# 3d. the header traps: what a memory map that does not read the header gets wrong
step headers "$PYTHON" scripts/check_mmap_header.py

# 4. why the reference reader costs what it costs, step by step
step spectral "$PYTHON" scripts/probe_spectral_steps.py \
    --cube "$HSI_DATA/max_f32_bip" --cube "$DATASET/0_raw/flight01/flight01_Pika_L_1.bil" \
    --out raw/spectral-steps.jsonl

# 5. scaling: the same stage at 500, 1 000 and 2 000 lines
step cubes "$PYTHON" scripts/make_cube.py --out "$HSI_DATA/l500_f32_bip" --lines 500
step cubes "$PYTHON" scripts/make_cube.py --out "$HSI_DATA/l1000_f32_bip" --lines 1000
step scaling env REPS=3 "$PYTHON" scripts/bench_scaling.py

# 6. the same stage under a memory cap, which turns a peak into a requirement
step budget env CACHE=hot "$PYTHON" scripts/bench_memory_budget.py run 2

# 7. radiance: five implementations, whole cube, cold
step radiance "$PYTHON" scripts/bench_radiance.py run --dataset "$DATASET" \
    --reps 3 --output raw/radiance-matrix.jsonl

# 7b. B's memory, in its own window: the peak after the read, then the peak the
# conversion alone reaches once VmHWM is reset at the boundary between them.
step radiance-memory "$PYTHON" scripts/probe_radiance_memory.py run \
    --dataset "$DATASET" --reps 3 --output raw/radiance-memory.jsonl

# 7b2. where the threaded NumPy path spends its time, pass by pass, and the machine's
# streaming ceiling that explains why threads cannot fix it
step numpy-passes "$PYTHON" scripts/probe_numpy_passes.py
step numpy-threads "$PYTHON" scripts/probe_numpy_threads.py --dataset "$DATASET" --reps 3
step bandwidth "$PYTHON" scripts/probe_bw.py

# 7c. B's thread pool, tuned: the thread count and the block granularity, so the
# claim "tuning does not reach a fused kernel" is measured rather than assumed.
step numpy-pool "$PYTHON" scripts/bench_numpy_pool.py run \
    --dataset "$DATASET" --reps 3 --output raw/numpy-pool.jsonl

# 8. the pipeline at ten images, for the count axis. Same skip list as step 1: the
# only thing that may differ between the two sides of the comparison is the count.
step pipeline10 env HSI_SKIP_PRODUCTS="$HSI_SKIP_PRODUCTS" \
    sh scripts/run_corpus_runs.sh "$DATASET10" 21 21
if [ -f runs/run-21-stages.jsonl ]; then
    cp runs/run-21-stages.jsonl raw/pipeline-stages-10images.jsonl
    rm -f runs/run-21-stages.jsonl runs/run-21.jsonl
fi

# 9. the gate and the figures
step check-doc "$PYTHON" scripts/check_doc.py --check
step figures-a "$PYTHON" scripts/plot_stage_figures.py
step figures-bc "$PYTHON" scripts/plot_results.py

echo "=== all done at $(date +%H:%M)"
