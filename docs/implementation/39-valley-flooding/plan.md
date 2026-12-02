# 39 — EA Test 5 Valley Flooding — Plan

**Status: implemented, see [results.md](results.md).** Adds Test 5 of the UK Environment Agency's 2D benchmark set
(Néelz and Pender, 2013, report SC120002): a dam-failure wave down a real valley.

## The test

A valley about 0.8 km wide and 17 km long, slope about 0.01 at the top easing to 0.001.
An inflow enters along a 260 m line at the upper end: zero until minute 5, 3 000 m³/s
from minute 10 to 20, falling to zero at minute 100 (9.45 million m³ in all). Dry bed,
all other boundaries closed, Manning's n 0.04, grid 50 m (about 7 600 cells in the
19.02 km² modelled area), run to 30 hours. Seven output points.

## Data

`Test5 dataset 2010` from the Environment Agency's published archive: `Test5DEM.asc`
(10 m raster, 10.7 MB), `Test5BC.csv`, the active-area polygon, the inflow line and the
output points. The raster is the size of the Test 2 raster already in the repo (10 MB), so it sits in
`benchmark_assets/` beside it.

## How it runs

- Mesh: the 10 m raster block-averaged to 50 m, cells kept where the centre lies in the
  active-area polygon.
- Inflow: the published line lies 16 m inside the modelled area, not on its edge, so the
  discharge enters as five equal volume sources along the line, as Test 2 does. The
  hydrograph is piecewise linear and is applied as 60 s phases at mid-phase values,
  which integrates it exactly.
- Levels and speeds at the seven points every 60 s; rasters of peak level, depth, speed.

## What it is compared with

The published archive holds inputs only. The other packages' results exist as figures and
as these statements in the report, which are used as gates on the spread of full
shallow-water models:

| Quantity | Report |
|---|---|
| Travel time to point 5 | almost 3 h, packages within about 30 min |
| Peak levels at points 1, 3, 7 | packages within about 0.4 m |
| Peak speed at point 4 | 1.5 to 2.2 m/s |
| Peak speed at point 7 | 1.2 to 1.6 m/s |
| Final level at point 5 | packages within 0.4 m |

The report gives ranges, not centre values, for the levels. Levels are therefore reported
and compared with values read from the report's figures, stated as read from a figure and
with the reading error, not gated tighter than that.

## Gates

| Gate | Threshold |
|---|---|
| Balance | final volume within 1e-6 of 9.45 million m³ (closed, dry start) |
| Arrival at point 5 | between 2.5 h and 3.5 h |
| Peak speed at points 4 and 7 | inside the report's ranges widened by 10 % |
| Lower pond at rest | speed at point 5 below 0.01 m/s at 30 h |
| Positivity, finite state, repeat-run agreement | as in Test 2 |

## Deliverables

`inundation/bench/valley_flooding.py` and `.md`, a `just` recipe, results in `results.md`,
a ledger row.
