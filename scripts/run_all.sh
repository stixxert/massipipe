#!/bin/sh
# Everything, in one quiet sequence, on one machine and one disk.
#
# The order matters: the interleave, scaling, memory-cap and radiance experiments run
# on a clean disk, then the pipeline runs last because it writes about 80 GB of
# products and would change the fsync cost of anything measured after it.
#
# A failed step stops the batch. Continuing after a failure produces a raw/ that is
# partly from one code state and partly from another, which is worse than no batch.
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
# A batch owns its rows: appending to a previous batch would mix two code states in
# one file. The tracked *.why explanations are not touched.
rm -f raw/*.jsonl raw/*.json

step() {
    name=$1
    shift
    echo "=== $name starting at $(date +%H:%M)"
    if "$@"; then
        echo "=== $name ok at $(date +%H:%M)"
    else
        status=$?
        echo "=== $name FAILED at $(date +%H:%M) with status $status"
        exit "$status"
    fi
}

# 0. provenance, then the gate that runs before any measurement
step environment "$PYTHON" scripts/record_env.py --out raw/environment.json \
    --dataset "$DATASET" --dataset "$DATASET10" --data "$HSI_DATA" --hash
step preflight "$PYTHON" scripts/preflight.py --dataset "$DATASET" --images 20

# 3. the interleave: three files holding the same cube, five access patterns
step interleave env REPS=3 "$PYTHON" scripts/bench_interleave.py

# 5. scaling: the same stage at 500, 1 000 and 2 000 lines
step cubes "$PYTHON" scripts/make_cube.py --out "$HSI_DATA/l500_f32_bip" --lines 500
step cubes "$PYTHON" scripts/make_cube.py --out "$HSI_DATA/l1000_f32_bip" --lines 1000
step scaling env REPS=3 "$PYTHON" scripts/bench_scaling.py

# 6. the same stage under a memory cap, which turns a peak into a requirement.
# The parent cgroup is created once; setup is idempotent and needs sudo.
step cgroup "$PYTHON" scripts/bench_memory_budget.py setup
step budget env CACHE=hot "$PYTHON" scripts/bench_memory_budget.py run 3

# 7. radiance: five implementations, whole cube, cold
step radiance "$PYTHON" scripts/bench_radiance.py run --dataset "$DATASET" \
    --reps 3 --output raw/radiance-matrix.jsonl

# 7b. B's memory, in its own window: the peak after the read, then the peak the
# conversion alone reaches once VmHWM is reset at the boundary between them.
step radiance-memory "$PYTHON" scripts/probe_radiance_memory.py run \
    --dataset "$DATASET" --reps 3 --output raw/radiance-memory.jsonl

# 7b2. where the threaded NumPy path spends its time, pass by pass, and the machine's
# streaming ceiling that explains why threads cannot fix it
step numpy-passes env HSI_DATA="$DATASET" "$PYTHON" scripts/probe_numpy_passes.py --json raw/numpy-passes.json
step numpy-threads "$PYTHON" scripts/probe_numpy_threads.py --dataset "$DATASET" --reps 3 --json raw/numpy-threads.json
step bandwidth "$PYTHON" scripts/probe_bw.py --json raw/bandwidth.json

# 7c. B's thread pool, tuned: the thread count and the block granularity, so the
# claim "tuning does not reach a fused kernel" is measured rather than assumed.
step numpy-pool "$PYTHON" scripts/bench_numpy_pool.py run \
    --dataset "$DATASET" --reps 3 --output raw/numpy-pool.jsonl

# 8. the pipeline, three times, each from a certified cold start. It runs last:
# it writes about 80 GB of products, and fsync cost moves when the disk is that
# full, so every other experiment is measured on the cleaner disk.
step pipeline sh scripts/run_corpus_runs.sh "$DATASET" 1 3 "$PYTHON"
# The three C runs write one stages file each; the document's step table is the
# concatenation, and check_doc reads exactly this name.
step pipeline-stages sh -c 'cat runs/run-1-stages.jsonl runs/run-2-stages.jsonl runs/run-3-stages.jsonl > raw/pipeline-stages.jsonl'
step pipeline-runs sh -c 'cp runs/run-1.jsonl runs/run-2.jsonl runs/run-3.jsonl raw/'

# 9. the pipeline at ten images, for the count axis. Same skip list as step 8: the
# only thing that may differ between the two sides of the comparison is the count.
step pipeline10 env HSI_SKIP_PRODUCTS="$HSI_SKIP_PRODUCTS" \
    sh scripts/run_corpus_runs.sh "$DATASET10" 21 21 "$PYTHON"
if [ -f runs/run-21-stages.jsonl ]; then
    cp runs/run-21-stages.jsonl raw/pipeline-stages-10images.jsonl
    rm -f runs/run-21-stages.jsonl runs/run-21.jsonl
fi

# 10. the gate and the figures
step tests "$PYTHON" -m pytest -q
# Tables are generated from raw/: rewrite them first, then check that a second
# regeneration is a no-op. A batch that only ran --check would fail on its own
# new numbers before the figures were drawn.
step check-doc-write "$PYTHON" scripts/check_doc.py --write
step check-doc "$PYTHON" scripts/check_doc.py --check
step figures-bc "$PYTHON" scripts/plot_results.py

echo "=== all done at $(date +%H:%M)"
