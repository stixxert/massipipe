#!/bin/sh
# Experiment C, final configuration: glint correction on radiance only, and only the
# radiance RGB preview is kept. The glint-corrected radiance preview is switched off
# because it is the same work on a product the run already has, so measuring it twice
# says nothing new about the pipeline.
#
# HSI_SKIP_PRODUCTS is read by scripts/profile_pipeline.py and passed to the pipeline
# as the products not to create; nothing else about the software changes.
set -eu
cd "$(dirname "$0")/.."
export HSI_SKIP_PRODUCTS="radiance_gc_rgb reflectance_gc reflectance_gc_rgb"
exec sh scripts/run_corpus_runs.sh "${1:-$HOME/hsibench-corpus}" 1 3
