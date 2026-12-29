# 58 — EA Tests 8A and 8B (Glasgow, 2 m urban) — Results

**Status: done (8A and 8B).** See [plan.md](plan.md). Measured on 2026-12-22 on an
Apple M1 Max through MoltenVK, `gpu_resident_batch`, the GPU shared with other runs.

## Data

`just benchmark-data ea-test8` was run into an empty folder: both zips downloaded from
Zenodo record 15256842, sizes and SHA-256 matched the manifest, 10 and 13 files unpacked.

| File | Bytes | SHA-256 |
| --- | --- | --- |
| `Test8A_dataset_2010.zip` | 2 342 624 | `7f3555b3…5c1380` |
| `Test8B_dataset_2010.zip` | 2 490 890 | `83f521d6…aadb09` |

## Test 8A

Command: `python -m inundation.bench.urban_rain_source --gif` (two runs per order).
Harness: `inundation/bench/urban_rain_source.py`.

### Setup as run

- 95 719 cells of 2 m (HEC-RAS used 95 719), 0.383 km²; 14 745 road cells at n 0.02.
- In: 7 657.5 m³ of rain (20 mm) and 4 291.9 m³ from the point, 11 949.4 m³ in all.
- The cells' mean beds at the points lie within 0.08 m of the 0.5 m DEM pixel at the point
  (largest: point 9, 24.773 against 24.70 m).

### Hard gates

| Gate | First order | MUSCL | Threshold |
| --- | --- | --- | --- |
| Balance, relative | 8.2e-9 | 1.3e-8 | < 1e-6 |
| Injected against the tables | equal | equal | 1e-6 |
| Smallest depth | 4.7e-9 m | 4.7e-9 m | ≥ 0 |
| Positivity clamp | 0 m³ | 0 m³ | reported |
| Repeat runs | bit-identical | bit-identical | |
| Steps, wall time | 137 114, 70 s | 139 547, 241 s | reported |

All pass.

### Package envelope (report only; bands fixed in plan.md before the first run)

| Point | Quantity | Band | First order | MUSCL |
| --- | --- | --- | --- | --- |
| 1 | peak level, rain | 27.60–27.67 | 27.630 | 27.625 |
| 1 | peak level, source | 27.64–27.78 | 27.668 | 27.668 |
| 1 | final level | 27.52–27.58 | 27.522 | 27.522 |
| 2 | peak level, source | 28.71–28.82 | **28.822** (+0.002) | **28.822** (+0.002) |
| 2 | final level | 28.53–28.59 | 28.578 (dry) | 28.578 (dry) |
| 2 | peak speed, rain | 0.45–0.82 | 0.572 | 0.576 |
| 2 | peak speed, source | 0.60–1.00 | 0.815 | 0.835 |
| 3 | final level | 24.34–24.42 | 24.385 | 24.386 |
| 6 | final level | 26.87–27.03 | 27.001 (dry) | 27.001 (dry) |
| 6 | peak speed | 0.5–2.0 | 0.833 | 1.126 |

Nine of ten inside at both orders. Point 2's second peak is 2 mm over the top of the
envelope. At 5 h points 2 and 6 hold under 1 cm of water: their "final level" is their bed,
so those two rows test the ground, not the flow. Point 1 sits at the bottom edge of its
final band (27.522 against 27.52).

### HEC-RAS 2D full momentum at 2 m (report only)

Differences, run minus HEC-RAS (RD-51 Figs 162–167 as read in `rd51.md`):

| Point | Rain peak | Source peak | Final | Speed peaks |
| --- | --- | --- | --- | --- |
| 1 | +0.010 / +0.005 | +0.013 / +0.013 | — | — |
| 2 | +0.019 / +0.008 (band ± 0.04: in) | +0.016 / +0.016 (in) | +0.028 (dry) | +0.012 / +0.016 rain; −0.035 / −0.015 source |
| 3 | — | — | −0.005 / −0.004 | — |
| 4 | +0.017 / +0.007 (in) | +0.012 / +0.003 (in) | +0.020 | — |
| 5 | +0.015 / +0.013 | — | −0.005 / −0.004 | — |
| 6 | +0.005 / +0.007 | −0.001 / +0.002 | +0.054 (dry) | −0.267 / +0.026 |

First order / MUSCL. All four banded rows are inside. Every level is within 0.03 m of
HEC-RAS except point 6's final level, where the cell is dry and its bed (27.001 m, the
mean of 16 pixels) is 0.054 m above HEC-RAS's value. MUSCL is closer to HEC-RAS on most
rows; the largest change is point 6's peak speed, 0.83 m/s at first order and 1.13 m/s
with MUSCL against HEC-RAS's 1.10 m/s.

### After the merge and the shared band shape

Re-run after merging `validation-benchmarks` (measured-flood harnesses, mesh verdict gate,
two performance changes) and after moving the bands into
`benchmark_assets/Test8 envelope/Test8Aenvelope.csv` (shared shape of effort 57): the hard
gates, every point value, the step counts (137 114 and 139 547) and every band value are the
same as above. `summary.json` now counts 12 inside, 2 below and 4 above at first order (12,
1, 5 with MUSCL) over 18 rows. Five of those rows are HEC-RAS point values with
low = high, which can only be above or below, and are read by `minus_reference`; of the 13 real bands, 12 are inside at both orders and point 2's source peak is 2 mm above.

### What this does not show

- No measurement: the comparison is with other models only.
- Peak-level and peak-depth rasters are written as maps, not compared.
- Points 7, 8 and 9 have no published band; their series are in `summary.json` and the
  plots.

## Test 8B

`just benchmark-urban-surcharge` (or `python -m inundation.bench.urban_surcharge`); the
output went to `.tmp/t8b3`.

### Setup as run

- The 8A mesh, less the buildings: 8 575 cells removed, 87 144 left.
- The 1400 mm pipe as eight nodes at the report's chainages and inverts, n = 0.017, with
  a free outfall. Every node except the manhole is sealed (rim 100 m above its invert).
  The manhole is node 1 at (264896, 664747), plan area 1 m², rim 2 m above its invert
  (31.46 m), on the cell with bed 31.2575 m.
- One hour of spin-up at 1.6 m³/s into the top node, then the pipe hydrograph as 60 s
  phases through `SimulationPhase.network_inflow_m3s`. Times are given from the end of
  the spin-up. While the street is dry the solver steps at `dt_init` = 0.5 s.
- Two-way exchange, a known deviation from the specification (see below).
- First order and MUSCL, each run twice.

### Hard gates

| Gate | First order | MUSCL |
| --- | --- | --- |
| street volume minus water returned by the manhole (relative) | 1.3e-9 | 7.7e-9 |
| network balance, inflow minus outfall minus held minus returned (relative) | 4.8e-15 | 2.8e-15 |
| inflow equals the phases | yes | yes |
| street dry during the spin-up | yes | yes |
| outfall at the end of the spin-up | 1.5999998 m³/s | 1.5999998 m³/s |
| min h, clamp | 0, 0 | 0, 0 |
| repeat runs bit-identical | yes | yes |
| steps, wall time | 104 681, 243 s | 107 111, 178 s |

Over the run 57 239 m³ went into the pipe, 51 483 m³ left at the outfall (first order)
and 827 m³ was held at the end.

### Manhole and points (report only; bands fixed in plan.md before the first run)

| Row | Band | First order | MUSCL | One-way reference |
| --- | --- | --- | --- | --- |
| volume onto the street [m³] (Table 4.11) | 4 954–5 840 | 4 929 below | 4 974 inside | 5 904 above |
| peak discharge [m³/s] | 2.0–2.2 | 1.991 below | 2.018 inside | 2.278 above |
| start of outflow [min] | 80–88 | 89 above | 89 above | 89 above |
| peak time [min] | about 120 | 119 | 118 | 120 |
| end of outflow [min] | about 155 | 154.5 | 154.5 | 156 |
| P1 peak level [m] | 27.61–27.645 | 27.613 inside | 27.620 inside | |
| P2 peak level [m] | 28.72–28.755 | 28.751 inside | 28.746 inside | |
| P3 final level [m] | 24.20–24.28 | 24.229 inside | 24.232 inside | |
| P3 peak speed [m/s] | 0.35–0.75 | 0.611 inside | 0.623 inside | |

The start of outflow is 89 min in all three. The one-way reference has no street, so the
pipe alone fills the manhole one minute after the last package start. The 5 040 to
5 400 s window of the input table decides this, not the exchange.

### Two-way deviation (report only)

The specification says the manhole spills whatever the street holds over it. Here the
exchange is two-way: water over the rim pushes back. While the manhole flows the street
stands up to 0.98 m over the rim at first order (0.92 m with MUSCL). Where the discharge
plateaus (about 1.7 m³/s at 110 to 117 and 125 to 135 min), the street head over the
manhole limits it.

To size the deviation, the harness runs the same pipe and phases a third time in the
float64 reference network with no street (`one_way_reference`), so water over the rim
leaves whatever is above it. The one-way run spills 5 904 m³ at up to 2.278 m³/s. That
is 64 m³ above the package band, against 25 m³ below it at first order. The two-way run
gives 975 m³ less at first order (930 m³ less with MUSCL).

| Quantity | First order | MUSCL |
| --- | --- | --- |
| street over the rim, highest [m] | 0.983 | 0.920 |
| one-way volume [m³] | 5 904 | 5 904 |
| two-way minus one-way volume [m³] | −975 | −930 |

### What 8B does not show

- One-way spilling into the street. The solver has no one-way exchange, and the brief
  rules out changes to numerics, so the reference run stands in for it.
- The manhole's own losses. The packages differ on them, and the band covers that spread.
