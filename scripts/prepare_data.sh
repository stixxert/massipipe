#!/bin/sh
# Build every input the experiments read, from one seed, in one place.
#
#   sh scripts/prepare_data.sh [root]
#
# root defaults to $HOME/hsibench and gets:
#   corpus/     20 raw flight images, 2000 x 900 x 300 uint16 BIL, plus calibration
#   corpus10/   the first ten images hardlinked, for the image-count comparison
#   data/       the fixed cubes the stage, interleave, scaling and budget arms read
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
CORPUS10="$ROOT/corpus10"
DATA="$ROOT/data"
cd "$(dirname "$0")/.."
PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPATH

if [ "$FORCE" = 1 ]; then
    rm -rf "$CORPUS"
fi
"$PYTHON" scripts/make_synthetic_dataset.py --out "$CORPUS" --images "$IMAGES" \
    --lines "$LINES" --seed "$SEED" --stamp "$SEED" --skip-existing

# corpus10 is only a view of the first ten images. Rebuild it every time so it can
# never point at a half-regenerated corpus.
rm -rf "$CORPUS10"
mkdir -p "$CORPUS10/0_raw/$FLIGHT" "$CORPUS10/calibration"
for i in $(seq 1 10); do
    for suffix in .bil .bil.hdr .bil.times .lcf; do
        ln "$CORPUS/0_raw/$FLIGHT/${FLIGHT}_Pika_L_${i}${suffix}" \
           "$CORPUS10/0_raw/$FLIGHT/${FLIGHT}_Pika_L_${i}${suffix}"
    done
    for suffix in .spec .spec.hdr; do
        ln "$CORPUS/0_raw/$FLIGHT/${FLIGHT}_downwelling_${i}_pre${suffix}" \
           "$CORPUS10/0_raw/$FLIGHT/${FLIGHT}_downwelling_${i}_pre${suffix}"
    done
done
cp -al "$CORPUS/calibration/." "$CORPUS10/calibration/"

mkdir -p "$DATA"
# The stage, interleave and budget cubes: one uint16 and one float32 at the full
# geometry, one per layout, plus the two shorter float32 cubes the scaling sweep
# compares.
"$PYTHON" scripts/make_cube.py --out "$DATA/max_u16_bip" --lines "$LINES" --dtype u2 --interleave bip --seed "$SEED"
"$PYTHON" scripts/make_cube.py --out "$DATA/max_f32_bip" --lines "$LINES" --dtype f4 --interleave bip --seed "$SEED"
for layout in bsq bil bip; do
    "$PYTHON" scripts/make_cube.py --out "$DATA/cube_u16_$layout" --lines "$LINES" --dtype u2 --interleave "$layout" --seed "$SEED"
done
"$PYTHON" scripts/make_cube.py --out "$DATA/l500_f32_bip" --lines 500 --dtype f4 --interleave bip --seed "$SEED"
"$PYTHON" scripts/make_cube.py --out "$DATA/l1000_f32_bip" --lines 1000 --dtype f4 --interleave bip --seed "$SEED"

export HSI_SKIP_PRODUCTS=${HSI_SKIP_PRODUCTS:-"radiance_gc_rgb reflectance_gc reflectance_gc_rgb"}
"$PYTHON" scripts/profile_pipeline.py --prepare "$CORPUS"
# corpus10 is the same flight, so it starts from the same effective config. Copy it
# after the corpus is prepared, not before (a fresh corpus has no config until then).
cp "$CORPUS/config.seabee.yaml" "$CORPUS10/config.seabee.yaml"
"$PYTHON" scripts/profile_pipeline.py --prepare "$CORPUS10"
echo "prepared $CORPUS, $CORPUS10 and $DATA"
