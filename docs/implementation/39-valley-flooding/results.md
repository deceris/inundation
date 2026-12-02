# 39 — EA Test 5 Valley Flooding — Results

**Status: passing, not committed.** The suite of [plan.md](plan.md) is built and passes
its gates on MoltenVK on the local machine, on the working tree over `f7d6fee`.

## What was built

- `inundation/bench/valley_flooding.py` and
  [its description](../../../inundation/bench/valley_flooding.md); `just benchmark-valley`;
  registered in `inundation/bench/report.py`, so the HTML report carries its tables, the
  level and speed plots at the seven points and a depth animation of the valley.
- `benchmark_assets/Test5 dataset 2010/`: the raster (10.7 MB), the inflow table, the
  outline of the modelled area, the inflow line and the output points.
- `tests/unit/test_bench_valley_flooding.py`: 7 tests without a GPU (the inflow table as
  phases holding its volume, the mesh the raster and outline give, the inflow points,
  each gate naming what failed).

Nothing in the solver changed.

## Result

7 643 cells of 50 m (19.11 km²; the specification says about 7 600 in 19.02 km²),
30 hours, `gpu_resident_batch`, two runs at each order.

| Gate | First order | Second order (`muscl`) | Threshold | Source |
|---|---|---|---|---|
| Arrival at point 5 | 3.33 h | 3.32 h | 2.5 to 3.5 h | report: almost 3 h, packages within about 30 min |
| Peak speed at point 4 | 1.71 m/s | 1.84 m/s | 1.36 to 2.42 m/s | report: 1.5 to 2.2 m/s, widened by a tenth |
| Peak speed at point 7 | 1.53 m/s | 1.43 m/s | 1.09 to 1.76 m/s | report: 1.2 to 1.6 m/s, widened by a tenth |
| Volume short at the end, of 9 450 000 m³ | 0.26 m³ | 0.25 m³ | 1e-6 | closed, dry start |
| Speed in the lower pond at 30 h | 0.0005 m/s | 0.0005 m/s | 0.01 m/s | |
| Volume made by the positivity clamp | 0 | 0 | | |
| Two runs | bit-identical | bit-identical | | |

Per point, first order / second order (arrival is the first 60 s output with 0.05 m of
water):

| Point | Arrival | Peak level | Peak depth | Peak speed | Final level |
|---|---|---|---|---|---|
| 1 | 0.45 / 0.45 h | 174.78 / 174.86 m | 3.46 / 3.54 m | 2.04 / 2.28 m/s | 172.26 / 172.26 m |
| 2 | 0.72 / 0.72 h | 166.25 / 166.20 m | 3.60 / 3.55 m | 1.74 / 1.89 m/s | 162.65 / 162.65 m |
| 3 | 0.95 / 0.93 h | 156.02 / 155.94 m | 5.34 / 5.26 m | 1.84 / 2.07 m/s | 152.55 / 152.56 m |
| 4 | 1.53 / 1.50 h | 152.30 / 152.30 m | 5.77 / 5.77 m | 1.71 / 1.84 m/s | 150.26 / 150.27 m |
| 5 | 3.33 / 3.32 h | 148.68 / 148.67 m | 4.20 / 4.19 m | 0.54 / 0.72 m/s | 148.68 / 148.67 m |
| 6 | 0.52 / 0.52 h | 173.77 / 173.74 m | 1.49 / 1.46 m | 2.36 / 2.72 m/s | 172.28 / 172.28 m |
| 7 | 1.03 / 1.02 h | 155.78 / 155.75 m | 2.94 / 2.90 m | 1.53 / 1.43 m/s | 152.84 / 152.84 m |

105 729 steps at first order and 106 559 at second (109 s and 142 s per run, measured
while a storm run used the same GPU).

## What it shows

- Peak speeds at the two points the report quotes are inside its ranges.
- The wave reaches the bottom of the valley at 3.3 h at both orders. The report says
  "almost 3 h" with the packages within about 30 minutes of each other, so this is at
  the late end, and the order of the scheme is not the reason. The inflow here carries
  no momentum (volume sources); that was not varied.
- The two orders agree on peak levels within 0.09 m and on arrival within 2 minutes.
  Peak speeds differ more, by up to 0.36 m/s at point 6.
- All the inflow is still in the valley at the end, and the lower pond is at rest.

## Changed against the plan

- The inflow is volume sources and not an `Inflow` boundary: the published line lies
  16 m inside the modelled area.
- The first version gated every cell at rest at 30 h. That failed: 7 cells high in the
  valley still drain from one hollow to the next at 0.05 to 0.11 m/s, and 69 cells
  (1 % of the volume) move faster than 0.01 m/s. The gate is on the pond at point 5,
  as the plan said; the valley-wide figure is reported.

## First order against second order

| Quantity | Reference | First order | Second order | Closer |
|---|---|---|---|---|
| Arrival at point 5 | almost 3 h (report) | 3.33 h | 3.32 h | no difference (1 minute apart) |
| Peak speed at point 4 | 1.5 to 2.2 m/s (report) | 1.71 m/s | 1.84 m/s | both inside |
| Peak speed at point 7 | 1.2 to 1.6 m/s (report) | 1.53 m/s | 1.43 m/s | both inside |

Neither is closer: the report's figures for this test are ranges, and both orders fall
inside them. The harness writes this table to `summary.json` and the HTML report shows it.

## Not done

- Peak and final levels are not gated: the report gives their spread between packages
  (about 0.4 m), not centre values, and no values were read from its figures.
- The rasters of peak level, depth and speed that the specification lists are not written.
- One grid only.
