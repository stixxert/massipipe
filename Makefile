# The experiment batch, in the order it has to run.
#
#   make data      build the twenty-image synthetic corpus, about 22 GB (once)
#   make measure   run every experiment; writes raw/, then the tables and figures
#   make check     fail if a table in EXPERIMENTS.md disagrees with raw/
#   make figures   redraw figures/ from raw/
#   make test      the test suite
#
# raw/ is written by the batch and is not part of the package, so `make check` and
# `make figures` need a batch first: they refuse clearly rather than guessing.
#
# The corpus goes in $(HOME)/hsibench/corpus. Put it on another disk with
#   make data ROOT=/srv/fast/hsibench
#   make measure ROOT=/srv/fast/hsibench
# and name the interpreter that has the dependencies with PYTHON=/path/to/python.
#
# The pipeline itself is installed separately (see the README): GDAL and rasterio
# come from conda, the rest from pip.

PYTHON ?= python3
ROOT ?= $(HOME)/hsibench
DATA ?= $(ROOT)/corpus

.PHONY: data measure check figures test

data:
	PYTHON="$(PYTHON)" sh scripts/prepare_data.sh "$(ROOT)"

measure:
	PYTHON="$(PYTHON)" sh scripts/run_all.sh "$(DATA)"

check:
	"$(PYTHON)" scripts/check_doc.py --check

figures:
	"$(PYTHON)" scripts/plot_results.py

test:
	"$(PYTHON)" -m pytest -q
