#!/bin/sh
# Run the pipeline three times, one after another, on the corpus.
#
# Each run is a fresh process that starts from certified-cold raw inputs (the flag
# asks for eviction and the script aborts if mincore still reports pages resident),
# so the three runs differ only by machine noise. Nothing is discarded: a certified
# cold start is a better control than throwing the first run away.
#
# Usage: sh scripts/run_corpus_runs.sh <dataset> <first-run> <last-run> [python]
set -eu
DATASET=${1:-$HOME/hsibench-corpus}
FIRST=${2:-1}
LAST=${3:-3}
# The interpreter that has massipipe's dependencies (numpy, spectral, rasterio, numba,
# pyproj, pyresample). Any venv will do; it defaults to the one on PATH.
PYTHON=${4:-python3}
# The measured product set: one glint-corrected radiance chain, not every
# reflectance product. run_all exports this too, but a standalone C run must
# measure the same pipeline.
export HSI_SKIP_PRODUCTS=${HSI_SKIP_PRODUCTS:-"radiance_gc_rgb reflectance_gc reflectance_gc_rgb"}
cd "$(dirname "$0")/.."
# massipipe is imported from this checkout, not installed: say so here rather than
# relying on whoever started the batch to have exported it.
PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPATH
mkdir -p runs
# The box must be quiet: two pipeline processes reading and writing the same disk
# would make every stage row a measurement of the contention. Wait for any run
# already in progress before starting the first one of this batch.
while pgrep -f "profile_[p]ipeline" >/dev/null 2>&1; do sleep 15; done
# A batch owns its files: rows from an earlier batch would be appended to, and a
# half-written run would be read as a short one.
for i in $(seq "$FIRST" "$LAST"); do rm -f "runs/run-$i-stages.jsonl" "runs/run-$i.jsonl"; done
for i in $(seq "$FIRST" "$LAST"); do
    echo "run-$i starting at $(date +%H:%M)"
    "$PYTHON" scripts/profile_pipeline.py --evict-cache \
        --profile-output "runs/run-$i.jsonl" "$DATASET" > "runs/run-$i.log" 2>&1
    echo "run-$i finished at $(date +%H:%M)"
done
echo chain-done
