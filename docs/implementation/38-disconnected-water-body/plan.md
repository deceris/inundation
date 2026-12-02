# 38 — EA Test 1 Disconnected Water Body — Plan

**Status: implemented, see [results.md](results.md).** Adds the first test of the UK Environment Agency's 2D benchmark set
(Néelz and Pender, 2013, report SC120002) as a suite beside Tests 2, 3 and 4.

## The test

A 700 m by 100 m sloping floodplain with one depression. A water level is applied along
the whole left-hand side: 9.7 m, raised to 10.35 m between minute 5 and hour 1, held to
hour 11, lowered to 9.7 m by hour 12, run to hour 20. The start is still water at 9.7 m.
Manning's n is 0.03, the grid 10 m (700 cells). The water fills the depression and, when
the boundary falls, stays behind in it at the level of its sill.

The report states the expected outcome: a peak level of about 10.35 m and a final level
of about 10.25 m at both output points, with packages up to 0.01 m above that final level.

## Data

`Test1 dataset 2010` from the Environment Agency's published archive
(`Benchmarking_Model_Data.zip` on GOV.UK): `test1DEM.asc` (2 m raster with a 20 m apron),
`Test1BC.csv`, `Test1output.csv`. Three small files, committed to `benchmark_assets/`
beside the Test 2 to 4 files.

## How it runs

- Mesh: the 2 m raster block-averaged to 10 m over x 0..700, y 0..100
  (`bench/common.block_average_grid`), as in Test 2.
- Boundary: one `OpenBoundary` on the left side, a `Stage` per phase. The published
  level table is piecewise linear; it is applied as 60 s phases at the mid-phase level.
  All other sides are walls.
- Initial state: still water at 9.7 m wherever the bed is lower.
- Backend `gpu_resident_batch`, levels at the two points every 60 s.

## Gates

| Gate | Threshold | Why |
|---|---|---|
| Peak level at points 1 and 2 | within 0.01 m of 10.35 m | the report's expected outcome |
| Final level at points 1 and 2 | within 0.01 m above and 0.005 m below the sill | the report's outcome and the spread of the packages |
| Final surface in the pond is level | points 1 and 2 within 0.002 m | water at rest |
| Sill from the terrain | `depression_basin` on the 10 m bed gives the level the pond must settle at | not taken from the report alone |
| Balance | stored change equals what crossed the boundary, to 1e-6 of the volume in | conservation with an open side |
| Positivity, finite state, repeat-run agreement | as in Test 2 | |

The sill gate uses the sill of the 10 m bed the run actually sees, and the report's
10.25 m is checked against it within the grid's rounding.

## Deliverables

`inundation/bench/disconnected_water_body.py` and `.md`, a `just` recipe, a host test of
the hydrograph phases and the mesh, results in `results.md`, a ledger row.
