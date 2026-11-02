# Minimum Cell Size — Results

**Status: limits measured, no fix started.** Investigated on 2026-10-30 at
`9ad5ee3`, on the `feat/solver-accuracy-fixes` branch. These figures come from
the code and an offline simulation of vertex rounding, not from solver runs.

## Answer

About 1 m with the current coordinates. The code's own checks allow about
10 µm, but `float32` vertex rounding distorts cells long before that.

| Limit | Where | Smallest square cell side |
| --- | --- | --- |
| `build_geometry` rejects area ≤ 1e-10 m² | `MIN_CELL_AREA` in `inundation/tuning.py` | about 10 µm |
| Run aborts when dt is below one 2^-20 s tick | "CFL bound below one tick" in `gpu_resident_batch.py` | about 50 µm at 10 m/s, CFL 0.8 |
| `float32` vertices, never recentred | `inundation/mesh/loader.py` | **about 1 m at Nysa coordinates** |

The clock limit comes from dt = CFL × dx / (4 × speed) for a square cell. The
1 m figure is a judgement call: it is where RMS area error reaches about 1 %.

## Float32 rounding

The float32 spacing at Nysa's coordinates is 1/32 m (3.1 cm). The Nysa mesh
already shows it: its shortest edge is 2.96875 m, an exact multiple of 1/32.

Relative area error of rotated squares after rounding their vertices to
`float32`. Each row is 50 000 cells with random position and rotation, placed in
a 500 m patch at (380 388, 290 254) for raw coordinates and at (-14 000, -18 000)
for centred ones.

| Cell side (m) | Raw RMS | Raw p99.9 | Centred RMS | Centred p99.9 |
| --- | --- | --- | --- | --- |
| 10.3 | 0.124 % | 0.43 % | 0.006 % | 0.02 % |
| 3.1 | 0.402 % | 1.47 % | 0.020 % | 0.07 % |
| 1.07 | 1.18 % | 4.13 % | 0.059 % | 0.19 % |
| 0.53 | 2.27 % | 7.87 % | 0.120 % | 0.38 % |
| 0.31 | 3.81 % | 13.6 % | 0.206 % | 0.63 % |
| 0.17 | 8.21 % | 25.0 % | 0.353 % | 1.16 % |
| 0.11 | 11.9 % | 37.2 % | 0.582 % | 1.89 % |
| 0.07 | 15.2 % | 79.4 % | 0.933 % | 2.96 % |
| 0.04 | 34.4 % | 144 % | 1.57 % | 4.96 % |

Subtracting an origin would bring usable cells down to about 5–10 cm by the same
test, which is what [the plan](plan.md) proposes.

Use rotated cells and sizes that are not multiples of 1/32 m when repeating this.
A first attempt with axis-aligned 0.25, 0.5 and 1 m squares showed 0.000 % error
because those sizes survive the rounding exactly. That result was an artifact.

Not measured:

- Edge length and normal errors. Both are snapped to the same grid, so they
  should degrade in a similar way.
- Volume conservation. Shared vertices snap identically, so cells should still
  fit together and conserve mass, but no solver run tested it.
- Bed elevation precision and thin-film behaviour at small cell sizes.

## Nysa mesh

Read from the geometry cache in `flood-24-cache`.

| Quantity | Min | P1 | Median | Max |
| --- | --- | --- | --- | --- |
| Cell area (m²) | 2.93 | 36.0 | 209 | 4 677 |
| Edge length (m) | 2.97 | 3.22 | 10.8 | 82.3 |

The mesh has 2 345 140 cells and 6 128 606 edges. The smallest cell has a square
root of area of about 1.7 m and the median about 14.5 m. Benchmark meshes were
not checked.

## Run time

One dt covers the whole mesh, so the smallest wet cell sets the step for every
cell, and halving it roughly doubles the step count. Active-set skipping does
not change that. Nysa's mean dt is about 0.074 s (1.17 M steps over 24 h).

A 17 cm cell in fast flow would need about 10× more steps, so roughly 2 hours
instead of 13 minutes. This is a scaling estimate. A uniformly fine mesh costs
far more, because the cell count grows too.
