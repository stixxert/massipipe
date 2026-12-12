#!/bin/sh
# Build every input the experiments read, from one seed, in one place.
#
#   sh scripts/prepare_data.sh [root]
#
# root defaults to $HOME/hsibench and gets:
#   corpus/     20 raw flight images, 2000 x 900 x 300 uint16 BIL, plus calibration
#
# The seed and the calibration stamp are fixed so the same command produces the same
# filenames and the same bytes on any day. Set HSI_FORCE=1 to delete and rebuild the
# corpus instead of reusing images whose size already matches.
set -eu
ROOT=${1:-$HOME/hsibench}
PYTHON=${PYTHON:-python3}
SEED=${HSI_SEED:-20260101}
IMAGES=${HSI_IMAGES:-20}
LINES=${HSI_LINES:-2000}
FLIGHT=${HSI_FLIGHT:-flight01}
FORCE=${HSI_FORCE:-0}
CORPUS="$ROOT/corpus"
cd "$(dirname "$0")/.."
PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPATH

if [ "$FORCE" = 1 ]; then
    rm -rf "$CORPUS"
fi
"$PYTHON" scripts/make_synthetic_dataset.py --out "$CORPUS" --images "$IMAGES" \
    --lines "$LINES" --seed "$SEED" --stamp "$SEED" --skip-existing

export HSI_SKIP_PRODUCTS=${HSI_SKIP_PRODUCTS:-"radiance_gc_rgb reflectance_gc reflectance_gc_rgb"}
"$PYTHON" scripts/profile_pipeline.py --prepare "$CORPUS"
echo "prepared $CORPUS"
