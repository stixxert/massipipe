# Experiment A — legacy

This experiment is not part of the thesis. It is kept as a record of the reader and stage measurements that preceded the final design. Its raw rows remain under `legacy/experiment-a/raw/`; its figures are under `legacy/experiment-a/figures/`.

## A. Where a cube's time and memory go

**Question.** For the three readers MassiPipe can point at a raw cube — spectral's
`read_subregion`, rasterio's `src.read()`, and a NumPy memory map — what does a
stage cost, and which part of the cost is the reader?

**Design.** 3 readers × 3 shapes (whole cube, 1 000 lines, 64 lines) × 2 cache
states × 3 reps = 54 cells, plus a reader × writer crossing at the whole cube. The
input is one real 2 000-line uint16 BIL image; the product is uint16 BIP; every
cell is checked by md5. The whole-cube spectral row writes with `save_image`, the
whole-cube rasterio row with GDAL, and every chunked row and the memory map with
the same 64-line block writer. The memory figure fixes the writer at the block
writer so the reader is the only thing that changes along a line.

<!-- BEGIN table:stage-time -->
| reader | hot stage | cold stage | hot read | hot write | peak resident | of which it allocated | of which the file's pages | after the read: allocated | after the read: resident |
|---|---|---|---|---|---|---|---|---|---|
| spectral, whole cube | 1.48 s | 3.22 s | 0.27 s | 1.09 s | 3.24 GB | 3.24 GB | 0.00 GB | 1.08 GB | 2.16 GB |
| spectral, 1/2 chunk | 1.41 s | 2.75 s | 0.28 s | 0.96 s | 2.18 GB | 1.10 GB | 1.08 GB | n/a | n/a |
| spectral, 1/32 chunk | 1.67 s | 2.94 s | 0.27 s | 1.24 s | 1.18 GB | 0.11 GB | 1.07 GB | n/a | n/a |
| rasterio, whole cube | 3.01 s | 4.55 s | 1.50 s | 1.39 s | 2.27 GB | 2.24 GB | 0.02 GB | 1.15 GB | 1.23 GB |
| rasterio, 1/2 chunk | 2.47 s | 4.51 s | 1.39 s | 0.96 s | 1.27 GB | 1.25 GB | 0.02 GB | n/a | n/a |
| rasterio, 1/32 chunk | 2.86 s | 4.49 s | 1.51 s | 1.24 s | 0.24 GB | 0.22 GB | 0.02 GB | n/a | n/a |
| memory map, whole cube | 1.08 s | 2.27 s | 0.04 s | 0.89 s | 2.23 GB | 1.15 GB | 1.08 GB | 0.00 GB | 1.08 GB |
| memory map, 1/2 chunk | 1.17 s | 2.34 s | 0.02 s | 0.98 s | 1.69 GB | 0.61 GB | 1.08 GB | n/a | n/a |
| memory map, 1/32 chunk | 1.41 s | 2.32 s | 0.02 s | 1.24 s | 1.18 GB | 0.10 GB | 1.07 GB | n/a | n/a |

<!-- END table:stage-time -->

<!-- BEGIN table:stage-writers -->
| reader | writer | write, hot | write, cold | stage, hot | stage, cold | peak resident | of which it allocated | after the read: contiguous |
|---|---|---|---|---|---|---|---|---|
| spectral, whole cube | the floor: 64-line blocks | 0.54 s | 0.53 s | 1.33 s | 2.35 s | 2.23 GB | 2.23 GB | no |
| spectral, whole cube | `spectral.envi.save_image` | 0.90 s | 0.88 s | 1.48 s | 3.22 s | 3.24 GB | 3.24 GB | no |
| spectral, whole cube | GDAL's ENVI writer | 1.26 s | 1.25 s | 2.39 s | 3.07 s | 3.34 GB | 3.32 GB | no |
| spectral, 1/2 chunk | the floor: 64-line blocks | 0.59 s | 0.59 s | 1.41 s | 2.75 s | 2.18 GB | 1.10 GB | n/a |
| spectral, 1/32 chunk | the floor: 64-line blocks | 0.87 s | 0.87 s | 1.67 s | 2.94 s | 1.18 GB | 0.11 GB | n/a |
| rasterio, whole cube | the floor: 64-line blocks | 0.59 s | 0.56 s | 2.62 s | 4.09 s | 2.32 GB | 2.29 GB | no |
| rasterio, whole cube | `spectral.envi.save_image` | 0.92 s | 0.92 s | 2.94 s | 4.71 s | 3.33 GB | 3.31 GB | no |
| rasterio, whole cube | GDAL's ENVI writer | 1.01 s | 1.00 s | 3.01 s | 4.55 s | 2.27 GB | 2.24 GB | no |
| rasterio, 1/2 chunk | the floor: 64-line blocks | 0.59 s | 0.58 s | 2.47 s | 4.51 s | 1.27 GB | 1.25 GB | n/a |
| rasterio, 1/32 chunk | the floor: 64-line blocks | 0.86 s | 0.86 s | 2.86 s | 4.49 s | 0.24 GB | 0.22 GB | n/a |
| memory map, whole cube | the floor: 64-line blocks | 0.52 s | 0.53 s | 1.08 s | 2.27 s | 2.23 GB | 1.15 GB | no |
| memory map, whole cube | `spectral.envi.save_image` | 0.89 s | 0.90 s | 1.43 s | 2.65 s | 3.24 GB | 2.16 GB | no |
| memory map, whole cube | GDAL's ENVI writer | 1.27 s | 1.25 s | 1.83 s | 3.01 s | 3.34 GB | 2.24 GB | no |
| memory map, 1/2 chunk | the floor: 64-line blocks | 0.59 s | 0.59 s | 1.17 s | 2.34 s | 1.69 GB | 0.61 GB | n/a |
| memory map, 1/32 chunk | the floor: 64-line blocks | 0.87 s | 0.86 s | 1.41 s | 2.32 s | 1.18 GB | 0.10 GB | n/a |

<!-- END table:stage-writers -->

![Where a stage's time goes, hot and cold](experiment-a/figures/figA1-stage-time.svg)
![What a stage must allocate, and what the shape does to it](experiment-a/figures/figA2-stage-memory.svg)

**A.1 The write is the larger half for the two readers that do not read slowly.**
The memory map spends 0.89 s of its 1.08 s writing and flushing and 0.04 s reading
(82 % against 4 %); spectral 1.09 s of 1.48 s (74 %) and 0.27 s (18 %); rasterio is
the exception, 1.39 s of 3.01 s writing (46 %) against 1.50 s reading (50 %).
Rasterio's read is the whole reason its stage is the slow one.

Across the nine cells the read ranges from 0.02 s to 1.51 s, while the stage ranges
from 1.08 s to 3.01 s. The write is not constant either: 0.89–1.39 s, and the
quickest is the map's, because it hands the block writer an array already in the
order the writer wants.

**A.2 Only one reader returns the file; the other two return a copy.**
After the read, spectral has allocated 1.08 GB, rasterio 1.15 GB, and the memory
map 0.00 GB — the map's array is the file's own pages. With the writer each method
uses, the stage peaks at 3.24, 2.27 and 2.23 GB. Spectral's `save_image` makes a
third cube-sized copy; GDAL writes from the array rasterio already returned, so
rasterio holds two; the map's peak is its output plus the input's file pages.

**A.2a The shipped `load()` default costs one cube and 0.7 s.** The same reader,
compute and writer, with and without `dtype=`:

<!-- BEGIN table:spectral-dtype -->
| call | writer | the array it returns | read | turn it into BIP | write | flush | stage | peak resident | of which it allocated |
|---|---|---|---|---|---|---|---|---|---|
| `load()`, as `read_envi` calls it | A's 64-line blocks | float32, 2.16 GB | 2.50 s | 0.49 s | 0.25 s | 0.37 s | 3.86 s | 4.43 GB | 4.34 GB |
| `load(dtype=...)`, the file's own dtype | A's 64-line blocks | uint16, 1.08 GB | 2.12 s | 0.28 s | 0.26 s | 0.37 s | 3.15 s | 2.27 GB | 2.18 GB |
| `load()`, as `read_envi` calls it | `save_image` | float32, 2.16 GB | 2.50 s | in the library | 1.06 s | 0.37 s | 4.20 s | 6.52 GB | 4.34 GB |
| `load(dtype=...)`, the file's own dtype | `save_image` | uint16, 1.08 GB | 2.14 s | in the library | 0.88 s | 0.38 s | 3.51 s | 3.28 GB | 2.18 GB |

<!-- END table:spectral-dtype -->

With the block writer, telling `load()` the file's dtype takes the stage from
3.86 s / 4.43 GB to 3.15 s / 2.27 GB; the allocated half falls from 4.34 to
2.18 GB. With `save_image` it takes 4.20 s / 6.52 GB to 3.51 s / 3.28 GB. The
shipped pair is 2.8× the stage and twice the memory of a pair built from
`read_subregion` + `save_image` (1.48 s / 3.24 GB). The repair is conditional:
`load()` divides by the header's scale factor after the cast, so pass the file's
dtype only when there is no scale factor.

The second half of the same cost is the call itself: with the dtype already fixed,
`load()` still spends 1.9 s where `read_subregion` spends 0.27 s on the same file.

**A.3 The shape sets the ladder; whether the reader copies sets where it starts.**
With one writer for every row, the allocated peak runs 2.23 → 1.10 → 0.11 GB for
spectral, 2.29 → 1.25 → 0.22 GB for rasterio, and 1.15 → 0.61 → 0.10 GB for the
memory map, as the stage holds the whole cube, a thousand lines, sixty-four lines.
That is a factor of ten to twenty. The two copying readers start about a gigabyte
above the map; rasterio stops at 0.22 GB at 1/32 because GDAL's buffers sit on top
of the window. The map's ladder is only its output buffer — 1.08, 0.54 and
0.035 GB — which is all chunking can change for a reader that never copies.

Bounding GDAL's cache is part of this premise: at 1/32 the stage peaks at 1.32 GB
with GDAL's default cache and 0.24 GB with a 64 MB cap, and the capped stage is
also faster (3.23 → 2.92 s). Every A row is measured with the cap on.
