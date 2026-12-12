#!/bin/sh
# Everything, in one quiet sequence, on one machine and one disk.
#
# The order matters: the radiance experiment runs on the cleanest disk, then the
# pipeline runs last because it writes about 80 GB of products and would change the
# fsync cost of anything measured after it.
#
# A failed step stops the batch. Continuing after a failure produces a raw/ that is
# partly from one code state and partly from another, which is worse than no batch.
#
# Usage: sh scripts/run_all.sh [dataset]
#
# The reported workload is twenty images, which is what scripts/prepare_data.sh
# builds by default. A smaller HSI_IMAGES is a smoke test of the batch, not a
# measurement the report quotes: the tables follow whatever rows are in raw/.
set -u
DATASET=${1:-$HOME/hsibench/corpus}
# The interpreter that has massipipe's dependencies; any venv will do.
PYTHON=${PYTHON:-python3}
cd "$(dirname "$0")/.." || exit 1
PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPATH
IMAGES=${HSI_IMAGES:-20}
LINES=${HSI_LINES:-2000}
# The report quotes twenty images of 2000 lines. A smaller corpus is a smoke test of the
# batch: its rows are real, but they are not the measurement, so the report's tables and
# figures are left alone rather than rewritten with smoke numbers.
REPORTED_IMAGES=20
REPORTED_LINES=2000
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
        status=$?
        echo "=== $name FAILED at $(date +%H:%M) with status $status"
        exit "$status"
    fi
}

# 0. the gate first, before anything on disk changes: a machine that cannot carry
# the batch (a truncated corpus, a full disk, an empty glint setting) is refused
# with the committed rows still in place. Deleting them first meant a refused
# batch left no raw/ to check, and the check then blamed the document.
step preflight "$PYTHON" scripts/preflight.py --dataset "$DATASET" \
    --images "$IMAGES" --lines "$LINES"

# A batch owns its rows: appending to a previous batch would mix two code states in
# one file. What it replaces is kept in runs/previous/ (git-ignored) until the batch
# succeeds, so a failure halfway does not cost the batch before it.
mkdir -p runs/previous
for kept in raw/*.jsonl raw/*.json; do
    [ -e "$kept" ] && cp "$kept" runs/previous/ 2>/dev/null
done
rm -f raw/*.jsonl raw/*.json

# 1. provenance: the inputs are hashed where they are read
step environment "$PYTHON" scripts/record_env.py --out raw/environment.json \
    --dataset "$DATASET" --data "$DATASET/0_raw" --data "$DATASET/calibration" --hash

# 2. radiance: the five implementations must agree element for element before a
# clock touches them; the timing run below also checks each cell's fingerprint.
step radiance-verify "$PYTHON" scripts/bench_radiance.py verify --dataset "$DATASET"
step radiance "$PYTHON" scripts/bench_radiance.py run --dataset "$DATASET" \
    --reps 3 --output raw/radiance-matrix.jsonl

# 3. B's memory, in its own window: the peak after the read, then the peak the
# conversion alone reaches once VmHWM is reset at the boundary between them.
step radiance-memory "$PYTHON" scripts/probe_radiance_memory.py run \
    --dataset "$DATASET" --reps 3 --output raw/radiance-memory.jsonl

# 4. the pipeline, three times, each from a certified cold start. It runs last:
# it writes about 80 GB of products, and fsync cost moves when the disk is that
# full, so every other experiment is measured on the cleaner disk.
step pipeline sh scripts/run_corpus_runs.sh "$DATASET" 1 3 "$PYTHON"
# The three C runs write one stages file each; the document's step table is the
# concatenation, and check_doc reads exactly this name.
step pipeline-stages sh -c 'cat runs/run-1-stages.jsonl runs/run-2-stages.jsonl runs/run-3-stages.jsonl > raw/pipeline-stages.jsonl'
step pipeline-runs sh -c 'cp runs/run-1.jsonl runs/run-2.jsonl runs/run-3.jsonl raw/'
# Every stage catches its own exception, so a full disk during reflectance is logged
# and the run still exits 0. A stage that wrote no product did not measure the stage.
step pipeline-products "$PYTHON" -c "import json,sys; \
rows=[json.loads(line) for line in open('raw/pipeline-stages.jsonl') if line.strip()]; \
empty=[r['stage'] for r in rows if not r['products']]; \
print(f'{len(rows)} stage rows, {len(empty)} wrote no product'); sys.exit(1 if empty else 0)"

# 5. the gate and the figures
step tests "$PYTHON" -m pytest -q
if [ "$IMAGES" != "$REPORTED_IMAGES" ] || [ "$LINES" != "$REPORTED_LINES" ]; then
    echo "=== smoke run: $IMAGES images of $LINES lines. raw/ holds this run's rows;"
    echo "    the report's tables and figures are left as they are."
    echo "=== all done at $(date +%H:%M)"
    exit 0
fi
# Tables are generated from raw/: rewrite them first, then check that a second
# regeneration is a no-op. A batch that only ran --check would fail on its own
# new numbers before the figures were drawn.
step check-doc-write "$PYTHON" scripts/check_doc.py --write
step check-doc "$PYTHON" scripts/check_doc.py --check
step figures-bc "$PYTHON" scripts/plot_results.py

echo "=== all done at $(date +%H:%M)"
