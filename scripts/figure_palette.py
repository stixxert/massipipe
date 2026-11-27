"""Colours shared by the experiment figures.

The radiance and pipeline figures both split a bar into load / compute / save.
Keeping the colours here means the same word keeps the same colour in both, and
the implementation-family colours in the memory figure stay outside the phase
palette.
"""
from __future__ import annotations

SPAN_COLORS = {
    "data_load": "#4C78A8",
    "data_compute": "#F58518",
    "data_save": "#54A24B",
}
REMAINDER_COLOR = "#BAB0AC"
SPAN_KEYS = (*SPAN_COLORS, "other")

PHASE = {
    "load": SPAN_COLORS["data_load"],
    "compute": SPAN_COLORS["data_compute"],
    "save": SPAN_COLORS["data_save"],
}
FAMILY = {
    "numpy": "#6A4C93",
    "numba": "#167D6E",
}
