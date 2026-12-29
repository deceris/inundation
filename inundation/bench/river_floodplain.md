# EA Test 7: River Severn at Upton, river and floodplains (fully 2D)

EA SC120002 Test 7 (Néelz and Pender 2013, §4.8, pp. 83-99): a 72 h flood of the River
Severn at Upton-upon-Severn overtops the banks and embankments of three floodplains. The
test asks for a 1D river linked to a 2D floodplain. This solver has no 1D river, so the
river is 2D as well, as SOBEK did over most of the reach (SC120002 App. C). RD-51 does not
say whether HEC-RAS ran the river in 1D or 2D.
Harness: [river_floodplain.py](river_floodplain.py). Effort:
[docs/implementation/70-ea-test7/](../../../docs/implementation/70-ea-test7/plan.md).

## What it validates

A river flood where the floodplain levels depend on when and where the banks overtop.
It exercises a river channel cut into a grid, wetting and drying behind embankments, a
culvert link, an inflow open boundary, and a stage boundary that the harness updates
every phase to follow a rating curve.

## Data

| What | Where | Licence |
| --- | --- | --- |
| `Test7_dataset_2010.zip` in the EA's `Benchmarking_Model_Data.zip` (GOV.UK): 1 m LiDAR DEM, 42 cross-sections M013-M054 with their locations, bank and floodplain breaklines, floodplain outlines, upstream hydrograph, downstream rating, culvert and bridge sheets, 18 output points | fetched by `just benchmark-data ea-test7` into `benchmark_assets/_external/ea-test7/`; unpacked on first use into `Test7/` | none stated, kept out of git |
| SC120002 report PDF, for the packages' final-depth maps (Fig 4.39, p. 93) | the `ea-test6a-lab` entry (`LIT_8570_a3d694.zip`), `just benchmark-data ea-test6a-lab` | © Environment Agency, kept out of git; without it the extent is not compared |
| Bands of the packages | `benchmark_assets/ea_test7/bands.csv`, written by hand before the first full run | numbers read from the cited figures |

The EA zip that `ea-test6a-lab` pins holds only the report and summary PDFs, not the
model data, so Test 7 has its own entry.

## Setup

| Parameter | Value |
| --- | --- |
| Grid | 20 m regular grid over the river and the floodplains; 10 m with `--dx 10`. Cell counts per run are in `summary.json` under `grid` |
| River | cross-sections trimmed to their bank tops and resampled bank top - thalweg - bank top (240 points), so that blending pairs thalwegs; interpolated every dx/4 along a centreline from each section's middle to the next: the Catmull-Rom curve through the middles, snapped every 20 m onto the middle of the 1 m LiDAR's gap over the water (the gap nearest the curve, 15 m to 1.5 bank-top widths long, its middle at most 0.6 widths away; smoothed over 5 points). The snap moves the sections' own middles too, by up to 33 m (M040), all but M013 and M054; the DEM ends at y 237 000, so M047-M054 keep the curve; the cell bed is the mean of the samples in it; a strip one cell wide along the thalweg is burned in where it is deeper; Manning n 0.028 |
| River ends | the channel continues straight for 3 cells past M013 and M054 with the end section's shape; the open boundaries are the outward faces of those ends (11 and 10 faces at 20 m) |
| Floodplains | FP1-FP3 (outer polyline closed by the nearest bank breakline) and the strip between FP1 and FP3 at M030/M031; the mean of the 1 m DEM where it covers half the cell, else the nearest river bed; n 0.04 |
| Breaklines | bank and floodplain lines raise the cells they cross to the line's level nearest the cell centre; a river cell more than 1 m below the line is kept and its floodplain neighbours are raised; the breakline 7 point at (385068.1, 240140.2) is left out, as the EA asked the packages |
| Openings | A4104: the breakline 7 cells within 20 m of the bridge point set to 11.4 m; sluice: the cell at (384606, 242489) and a one-cell drain to the M030 thalweg set to 10 m |
| Culvert | Pool Brook as a link: circular, 5 m diameter, 10 m long, invert 6.25 m, n 0.025, entry loss 0.5, no flap; river cell to the nearest FP3 cell |
| Elsewhere | walls ("glass walls" along the river where no floodplain is modelled) |
| Initial state | level 9.8 m wherever the bed is lower, at rest |
| Upstream | `Inflow` open boundary, each 300 s phase at the exact mean of the linear hydrograph (200 to 1000 m³/s), energy slope 1.3e-4 |
| Downstream | `Stage` open boundary updated each phase from the rating (see below) |
| Run | 72 h; the 22 output locations sampled every 60 s; batch backend, deterministic |

### The rating curve

The solver's open boundaries are wall, free outflow, normal depth, stage (with a linear
ramp over a phase) and inflow
([29-open-boundaries](../../../docs/implementation/29-open-boundaries/plan.md)). None
of them is a stage-discharge rating: effort 21 left rating curves out, and effort 29
left out a rating over a whole stretch because the solver would need the stretch's
stage at every stage of every step. The harness wraps the solver (`Controller`)
and, before each 300 s phase, reads the cumulative volume out of the outlet, takes the
mean discharge over the previous phase, and ramps the outlet stage over the new phase
from where it ended half way to the rating's level for that discharge
(`RATING_RELAXATION` 0.5). The first phase ramps to the rating's level of the first
inflow. The full step was tried first: it is stable only while the outflow answers a
1 m stage change by less than 1 m of rating level, and at 10 m it oscillated phase by
phase between 17 and 27 h. Half steps are stable up to three times that response. The
rating is therefore met with a lag of about two phases. `summary.json` records how far each phase's mean stage was from the rating's
level of the flow that left during it (`rating_residual`), and `rating-<run>.png`
plots it.

## What is compared

- Level at the 18 points and at sections M015, M025, M035 and M045 (the lowest cell
  within one cell of the section's deepest point, moved with the section): peak, time of peak, level at 40 h and 70 h, and final level.
  A floodplain point's peak and final level count only while it is at least 1 cm deep.
- River profile: bed, peak and final level of the 2D river at all 42 sections (the
  lowest cell within one cell of each section's deepest point), against a steady 1D
  backwater through the same sections at the final inflow (200 m³/s;
  `standard_step`: energy equation from the rating's level at M054, mean conveyance,
  the 1D model's section spacing, glass walls above the bank tops). The 1D check uses
  only the test's data, so it separates the river data and rating from the 2D grid.
  At 200 m³/s it gives M015 9.93, M025 9.29, M035 8.66 and M045 7.75 m, inside the
  packages' 40 h envelope at all four.
- Final extent: the floodplain cells at least 1 cm deep at 72 h, taken onto the 20 m
  grid. Compared are the wet area of each floodplain and the critical success index
  against the cells that at least four of the six packages show wet in Fig 4.39.
  `read_extent_maps` reads those maps from the six JPEG panels in the PDF. It registers
  each panel on its 18 black output-point markers (all 18 found, 0.27-0.43 px RMS, about
  9.8 m per pixel; SOBEK's panel 9.1 m), and counts a cell wet when at least half its
  pixels are coloured.

## Checks

Every comparison is a check that passes or fails, and a failed check fails the benchmark;
a known failure carries its written explanation in the harness and still fails
([72-checks-and-explanations](../../docs/implementation/72-checks-and-explanations/plan.md)).
They are built in `run_checks`.

Every run:

- volume: `|V_end − V_0 − (in − out) − clamp| / (V_0 + inflow) ≤ 1e-5`, with in and
  out the open-boundary volumes (the culvert moves water inside the domain);
- the volume that came in upstream within 1e-6 of the hydrograph's;
- every depth finite and not negative;
- repeat runs bit-identical (depth at the end and the sampled series), when the run was
  repeated; a single run is listed as "not checked".

A run on the 20 m grid of the specification, at either order: each of the 42 values of
`bands.csv` against the envelope of InfoWorks ICM, ISIS 2D, MIKE FLOOD, SOBEK, TUFLOW and
XPSTORM, read from SC120002 Figs 4.32-4.36 (pp. 84-90) and the text of pp. 95-96, widened
by the reading uncertainty. ISIS Fast is left out, as the report leaves it out of the
comparison. The extent bands are the six packages' range. Each row names its figure and
page; the HEC-RAS 2D full-equation value of RD-51 (Figs 104-140, pp. 73-81) is shown
beside it as the reference. One of the 42 is context, not a check: the peak at point 1,
which is known from HEC-RAS alone.

A run on another grid (`--dx 20,10`) is a sensitivity run: its 42 values are context,
and its health is checked. Without the SC120002 PDF the four extent values are listed as
"not checked" with the fetch hint.

### Known failures at 20 m

Of the 41 checks against the packages, 12 pass at first order: the end level of
floodplain 3 at six points, a level at point 8, the time of the peak at M015, the three
flooded areas and the overlap score of the final extent. The other 29 fail.

| Checks | Value against the packages | Explanation in the harness |
| --- | --- | --- |
| river level at M015, M025, M035, M045: peak and at 40 h (8) | 1.1 to 4.1 m high | `RIVER_TOO_HIGH`: a regular grid without subgrid terrain cannot carry a channel 2.5 to 5.5 cells wide that runs diagonally ([effort 70, section 4.3](../../docs/implementation/70-ea-test7/results.md)); deferred, it changes the solver |
| peak level at 11 floodplain points | 1.2 to 1.9 m high | `FLOODPLAIN_PEAK_TOO_HIGH`: the floodplains fill from that river |
| time of the peak at M045 | 19.1 h against 15.5 to 17.0 h ± 0.5 | none: no cause recorded |
| floodplain levels while they drain, at 40 h or 70 h (7 points) | 0.2 to 1.4 m high | none: no cause recorded |
| final level at point 1 | 12.64 m against 12.13 ± 0.05 | none: effort 70 names the one-cell sluice drain and says the cause was not isolated |
| final level at point 7 | 12.556 m against 12.50 ± 0.05 | none: no cause recorded |

Each explanation carries the run's value on the day it was written, and the check
reports "moved" when the level differs from it by more than 0.05 m. The second-order
values were written from the December 2026 run on the code before the merge, the only
second-order run there is.

`summary.json` holds the check list under `checks` and the verdict under `passed`.

## Run

```sh
just benchmark-data ea-test7
just benchmark-data ea-test6a-lab              # for the extent comparison
just benchmark-river-floodplain                # 20 m, 72 h, two runs
just benchmark-river-floodplain --dx 20,10 --schemes fv1_heun,muscl_heun --gif
just benchmark-river-floodplain --t-end 3600 --repeats 1   # a quick look
```

The runs vary one factor at a time around the first of each list: `--dx 20,10
--schemes fv1_heun,muscl_heun` gives dx20 (run `--repeats` times), dx10 and
dx20-muscl_heun.

Outputs in `.tmp/river-floodplain-bench/`: `summary.json`, `levels.png` (level against
time at the 22 locations with the bands), `river-profile.png` (the long section of
every run with the 1D steady level), `maps-<run>.png` (peak depth, final depth
with the packages' majority outline, peak speed), `rating-<run>.png`, and
`rasters/<run>/` with the specification's floodplain rasters as ESRI ASCII grids:
`peak_level`, `peak_depth`, `peak_speed`, `final_level`, `final_depth`.

With `--gif` (the report suite passes it) the first run of the first case also writes
`river-floodplain-<run>-depth.gif`: depth over a hillshade of the floodplains every
30 min for 72 h (145 frames, `common.save_raster_depth_gif`), with the 22 output
locations marked. Depth colours saturate at 4 m. The frames are copies of the depths
the run already samples, so the run is the same with or without `--gif`.
