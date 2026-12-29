# 38 — EA Test 1 Disconnected Water Body — Results

**Status: passing, not committed.** The suite of [plan.md](plan.md) is built and passes
its gates on MoltenVK on the local machine, on the working tree over `f7d6fee`.

## What was built

- `inundation/bench/disconnected_water_body.py` and
  [its description](../../../inundation/bench/disconnected_water_body.md);
  `just benchmark-water-body`.
- Registered in `inundation/bench/report.py`, so `just benchmark-report` (or
  `--suites disconnected_water_body`) puts its gates, tables and the level plot in the HTML
  report at `.tmp/bench-report/report.html`.
- `benchmark_assets/Test1 dataset 2010/`: the three published input files (195 kB).
- `tests/unit/test_bench_disconnected_water_body.py`: 7 tests without a GPU (the level
  table as phases, the 10 m bed and its sill, each gate naming what failed).

Nothing in the solver changed. The level boundary is the `Stage` condition that
`bench/open_boundary.py` already exercises.

## Result

Grid 70 by 10 at 10 m, 20 hours, `gpu_resident_batch`, two runs at each order.

| Quantity | First order | Second order (`muscl`) | Expected | Gate |
|---|---|---|---|---|
| Peak level, points 1 and 2 | 10.3514, 10.3515 m | 10.3517, 10.3519 m | about 10.35 m (report) | within 0.01 m |
| Final level, both points | 10.2508 m | 10.2576 m | sill of the 10 m bed, 10.2493 m | 0.005 m below to 0.01 m above |
| Final level above the sill | 1.6 mm | 8.4 mm | the report's packages: up to 10 mm | |
| The two points at the end | 0.001 mm apart | 0.00003 mm apart | | 2 mm |
| Volume in through the boundary | 25 315.5 m³ | 25 592.4 m³ | | |
| Volume out through the boundary | 15 381.1 m³ | 15 341.6 m³ | | |
| Volume at the end | 9 998.8 m³ | 10 315.2 m³ | the pond holds 9 856.4 m³ at its sill | |
| Balance | 1.9e-9 of the volume in | 1.3e-9 | | 1e-6 |
| Volume made by the positivity clamp | 0 | 0 | | |
| Two runs | bit-identical | bit-identical | | |
| Steps | 86 708 | 87 510 | | |

The sill of the 10 m bed is 0.7 mm below the report's 10.25 m (gate 5 mm).

The level series behaves as the report describes for the packages: a sheet flow a few
centimetres deep reaches point 1 at about 1 hour, the pond rises between about 2 and
3.5 hours, and the two points agree from then on.

Three things to read with the table:

- The peak is 1.4 to 1.9 mm above the 10.35 m of the boundary, a small overshoot as the
  pond fills, gone by hour 5.
- The pond is still draining slowly at 20 hours: the water above the sill is a film
  running over the crest, not an error in the sill.
- Before commit `64d9f40` (see [the last section](#second-order-after-commit-64d9f40)):
  second order ends 8.4 mm above the sill against 1.6 mm at first order, and holds
  316 m³ more. It passes the 10 mm the report's packages span, with little room. Why the
  film over the crest drains more slowly at second order was not looked into.

Wall times (82 to 368 s per run) were measured while storm runs used the same GPU and
are not clean timings.

## First order against second order

| Quantity | Reference | First order | Second order | Closer |
|---|---|---|---|---|
| Final level above the sill, both points | 0 | 1.6 mm | 8.4 mm | first order |
| Peak level above the boundary's, point 1 | 0 | 1.4 mm | 1.7 mm | no difference (under 0.5 mm apart) |
| Peak level above the boundary's, point 2 | 0 | 1.5 mm | 1.9 mm | no difference |

First order is closer here: the water left behind drains to its sill sooner. Both pass.
This table is from before commit `64d9f40`; the
[last section](#second-order-after-commit-64d9f40) has today's values.
The harness writes this table to `summary.json` and the HTML report shows it.

## Not done

- One grid only; the specification allows an alternative resolution and none was run.
- The slower draining of the crest at second order is reported, not explained.

## Second order after commit 64d9f40

Measured on 2026-12-28 after the merge of `main`. Second order now ends 1.8 mm above the
sill (1.76 mm at both points; 8.4 mm before) and holds 309 m³ less at the end; first
order is unchanged at 1.6 mm. The peak levels moved by 0.003 mm. So the two orders now
differ by 0.2 mm in the final level and "first order is closer" no longer holds.

Cause: commit `64d9f40` makes the second-order gradient skip a face where the lower water
surface is less than 1 mm above the higher bed, so the film running over the crest is
computed at first order and drains as first order does. That answers the open point
above, why the film drained more slowly at second order: the old gradient across the
crest held it back. Evidence: removing only that line from the merged code returns
8.36 mm; details in
[effort 56](../56-rain-analytical/results.md#second-order-after-commit-64d9f40).
