# Rising Stage Inflow — Results

**Status: implemented. A rising `Stage` no longer drives the inflow without bound.**

## L4 lower Odra, the case that failed

The first 30 min of the Trzebież surge run (2.85 M cells, MUSCL, warm start, stage
0.176 to 0.432 m), on the Mac (M1 Max, MoltenVK):

| | Before | After |
| --- | --- | --- |
| Steps, mean dt | 126 551, 0.0142 s | 36 570, 0.0492 s |
| Cells over 10 m/s | 709 | 0 |
| Fastest edge cell | 68.5 m/s | 1.63 m/s |
| Edge-row level, min to max | -1.92 to 0.58 m | 0.31 to 0.45 m |
| Edge-row level, median | 0.437 m | 0.414 m |
| Edge-row level plus velocity head, median | 0.507 m | 0.431 m |

The edge row is the 891 wet cells within 15 m of the line. After the fix the cells
that set dt are 9 to 10 m² cells in the 12.6 m deep fairway, not edge cells.

The onset before the fix, from snapshots every 60 s: the edge cell at x 206515,
y 653999 (23 m², bed -1.11 m) drew water in at 0.41, 0.62, 0.96 and 1.97 m/s at 420,
480, 540 and 600 s, still subcritical (Froude number 0.54 at most), then at 31 m/s at
660 s. `1/v` fell about linearly, so `dv/dt ~ v^2`. Cells 10 to 50 m inside stood 1 to
3 cm above the stage as the inflow sped up. First order on the same window: mean dt
0.0496 s, fastest edge cell 0.76 m/s.

## Small reproduction

A 400 m wide basin of triangles, 5 m cells, bed -1.1 m at the edge, -2.5 m 25 m
inside, -4 m 1 km inside, starting at rest at 0.176 m:

| Basin, edge, reconstruction | Before | After |
| --- | --- | --- |
| 4 km long, stage ramp 1.42e-4 m/s, MUSCL | 10.2 m/s at 1800 s, levels -0.54 to 0.55 m | 0.66 m/s at most |
| same, first order | 0.77 m/s at most | not run |
| same with 10 m cells and a flat bed at -1.2 m, 900 s, MUSCL | 0.28 m/s at most | not run |
| same, `Inflow` of 230 m³/s, MUSCL | 0.39 m/s at most | not run |
| 1 km long, ramp 5.7e-4 m/s, MUSCL (the new test) | 11.7 m/s at 1200 s | under 1.5 m/s |

A 20 m wide quad channel with the same sill stayed stable before the fix, and a 400 m
wide one blew up later (about 1400 s). The edge must be wide for the flow to pick a
place.

## Tests

- `tests/unit/test_gpu_stage_inflow.py`, new: the 1 km basin. It fails before the fix
  (3.48 m/s against the 1.5 m/s limit) and passes after, in 11 s.
- `tests/unit/test_gpu_open_ghost.py`: the stage ghost holds the stage's head on the
  outgoing characteristic for inflow, is critical at most, keeps the stage's depth
  for outflow, and fills a dry cell at critical depth. 24 passed.
- `tests/unit/test_gpu_stage_ramp.py`: the mouth of the surge channel now follows
  the stage in level plus velocity head. Its level lags the stage by up to 4.6 cm in
  mid-ramp, where the rise is 1 m in 600 s. 8 passed.
- Also passed after the fix: `test_gpu_open_boundaries.py` (30),
  `test_gpu_atmosphere.py` (18), `test_gpu_muscl.py` (11), `test_gpu_long_cells.py`
  (11), `test_open_boundaries.py` (38), `test_bench_gates.py` (31),
  `test_bench_dambreak_building.py` (6, 3 skipped).

## Open-boundary bench

`python -m inundation.bench.open_boundary`: all ten cases pass before and after. Only
`stoker-stage` changes: reflection 1.38 to 1.06, volume in through the stage 69 to
45 m³. The backwater profile errors below a stage move by 1e-6 at most.
