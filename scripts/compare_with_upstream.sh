#!/bin/sh
# Run this branch and an upstream checkout on the same input and compare the products.
#
# The two trees are given their own copy of the dataset, both named "corpus", so the
# product file names match. Everything is compared except the glint-corrected products:
# Hedley glint correction trains on a random half of the reference image's pixels and
# massipipe/utils.py seeds no generator, so those files differ between two runs of
# upstream itself and no byte comparison can cover them.
#
# Usage: sh scripts/compare_with_upstream.sh <upstream checkout> <prepared dataset> [python]
#
# <upstream checkout> is a clone or worktree of github.com/mh-skjelvareid/massipipe with
# its own dependencies installed; <prepared dataset> is one that scripts/profile_pipeline.py
# --prepare has already configured.
set -eu
UPSTREAM=$1
DATASET=$2
PYTHON=${3:-python3}
BRANCH=$(cd "$(dirname "$0")/.." && pwd)
WORK=${WORK:-$(mktemp -d)}
mkdir -p "$WORK/branch" "$WORK/upstream"
cp -a "$DATASET" "$WORK/branch/corpus"
cp -a "$DATASET" "$WORK/upstream/corpus"
for copy in branch upstream; do rm -rf "$WORK/$copy/corpus/logs"; done

# Each run starts in its own tree: the current directory precedes PYTHONPATH, so a
# checkout left as the working directory would run the wrong massipipe.
echo "=== this branch"
( cd "$BRANCH" && PYTHONPATH="$BRANCH" "$PYTHON" -m massipipe "$WORK/branch/corpus" >/dev/null )
echo "=== upstream $UPSTREAM"
( cd "$UPSTREAM" && PYTHONPATH="$UPSTREAM" "$PYTHON" -c "
import sys
from massipipe import Pipeline
Pipeline(sys.argv[1]).run()" "$WORK/upstream/corpus" >/dev/null )

list_products() {
    (cd "$1/corpus" && find . -type f \
        \( -name '*.bip' -o -name '*.hdr' -o -name '*.spec' -o -name '*.tiff' \
           -o -name '*.png' -o -name '*.json' -o -name '*.yaml' \) \
        ! -path './0_raw/*' ! -path './calibration/*' ! -path './logs/*' \
        ! -path './1b_*' ! -path './2b_*' \
        ! -name '*rad_gc*' ! -name '*refl_gc*' | sort | while read -r f; do
            echo "$(md5sum "$f" | cut -d' ' -f1) $f"
        done)
}
list_products "$WORK/branch" > "$WORK/branch.md5"
list_products "$WORK/upstream" > "$WORK/upstream.md5"

if diff -u "$WORK/upstream.md5" "$WORK/branch.md5" > "$WORK/diff.txt"; then
    echo "identical: $(wc -l < "$WORK/branch.md5") products, glint-corrected ones excluded"
    echo "work: $WORK"
    exit 0
fi
echo "different:"
cat "$WORK/diff.txt"
echo "work: $WORK"
exit 1
