# Level Rise — Results

**Status: implemented.** `PolygonSource` and `run_level_rise` as designed
in [plan.md](plan.md). Figures are from MoltenVK on the local M1 Max, on the working tree
over `0667f1a`, except the Świnoujście run below.

## What was built

- `PolygonSource` and `select_cells_in_rings` in `inundation/workflow.py`;
  `SimulationPhase.sources` takes either kind, in `SWEWorkflow.run` and in the coupling
  driver alike.
- `inundation/level_rise.py`: `LevelRiseConfig`, `run_level_rise`, `LevelRiseResult`,
  `read_frames`, `restart_state`.
- `SWEWorkflow.initial_depth`: the depth a run starts from, which the driver needs
  before the first window.
- No kernel, buffer or cache change.

## Tests

Host, `tests/unit/test_workflow_sources.py`, 7 new: even-odd selection with a hole and a
separate ring; agreement with the per-point reference on 4 000 random points and a
concave ring; invalid cells; discharge spread by area on a mesh far from the origin, and
beside a point source; three refusals of bad rings.

GPU, `tests/unit/test_gpu_level_rise.py`, 5 new, on a 30 by 6 mesh whose file rows are
scrambled:

- A slope filled until every cell is wet: one frame just above each multiple of 0.1 m,
  no two frames more than a step and a window apart, the arrays in the file's row order.
- The volume in every frame is the injected volume to 1e-5, and the discharge lies
  between the rate over the source area and the rate over the wet area.
- A sill: without local frames the far side rises more than 0.2 m between frames; with
  them it gets frames of its own and the 99th percentile of the rise falls.
- A run stopped at 0.3 m and restarted to 0.6 m: frames, time and volume carry on.
- Frames in centimetres are the float32 frames rounded, the restart state keeps the full
  depth, and a run stops once its files pass `max_output_bytes`.

## Cost of the windows

A synthetic 490 000-cell mesh of 5 m squares, a third of it water at 0 m, the rest
rising to 20 m with 0.5 m bumps, filled at 0.6 m/h:

| Window | Steps per window | Per step | Outside `solver.run` per window |
|---|---|---|---|
| 10 s | 26 | 2.59 ms | 2.4 ms |
| 30 s (default) | 124 | 0.93 ms | 3.0 ms |
| 120 s | 450 | 0.84 ms | 4.4 ms |

- The three rows are 60 to 90 s of wall time each and reached different levels, so the
  per-step figures are not for the same water; they show the trend only.
- A window costs about 50 ms whatever it holds (see Deep water below). With over a hundred steps
  in it that is a few percent. In deep water the time step is short and a 30 s window
  holds many hundreds of steps.
- Reading the depth, finding the level and the wet area: 2 to 4 ms per window.
- 90 s of wall time reached 3.8 m: 40 frames, 22 980 s simulated, 94 730 steps. Volume in
  the last frame 17 752 147.6 m³ against 17 752 148.0 m³ injected.

On that mesh the largest rise of a wet cell between two frames was 0.21 m and the 99.9th
percentile 0.18 m, against a step of 0.1 m: the bumps are hollows that fill fast once
water reaches them. That is the case the local frames are for.

## Frame size

A float32 frame is 4 bytes per cell: 8.6 MB at 2.16 M cells. The same frames as
compressed int16 centimetres, on the synthetic meshes: 0.55 MB for a 2.16 M-cell frame
with every cell wet (16 times smaller) and 9 times smaller for a 160 000-cell frame at
34 m. Synthetic ground is smooth and compresses better than terrain will; the figure
for a real mesh is unmeasured. Compressing a 2.16 M-cell frame takes 0.1 s.

## Deep water

The same kind of mesh at 160 000 cells, the ground rising to 60 m, filled at 30 m/h for
400 s of wall time:

- Reached 34.7 m: 349 frames, 4 171 s simulated, 55 435 steps, no frame more than
  0.105 m above the one before.
- Volume in the frames against injected: 5e-8 at worst, 2e-8 at the end.
- The surface of the last frame lies between 34.65 and 34.72 m, at fifty times the rate
  meant for a real run.
- At this rate the default window is 0.6 s and holds 8 steps, and the run spent 7 ms per
  step: the fixed cost of a window, about 50 ms, took nearly all of it. Keep a window at
  a hundred steps or more. At 0.6 m/h the default window is 30 s.

This is the deepest water the solver has run. It is a smooth synthetic slope, not terrain.

## Świnoujście, part 1 (0 to 10 m)

pavé mesh `mesh10` of the county, 2 153 823 cells, 200.9 km², smallest area over perimeter
0.7 m on the ground. Source: 21 rings, 617 173 cells, 92.08 km². 0.6 m/h, 30 s windows,
local frames at 0.1 m over 1 ha, frames in centimetres. M1 Max, 2026-12-05.

- Reached 10.004 m in 63 240 s simulated and about 80 min of wall time over three legs.
- 1 030 frames: 100 by level, 929 local. 2.4 MB a frame on average, 2.46 GB in all.
- Volume in the last frame against injected: 4e-10.
- Between two frames the reference level never rose more than 0.065 m. Over the cells
  already wet, the 99.9th percentile of the rise was 0.056 m at the median frame and
  0.116 m at worst; the single worst cell rose 0.45 m at the median frame.
- The local frames follow the flooding of land: 128 frames below 2 m, 347 from 2 to 4 m,
  258 from 4 to 6 m, 227 from 6 to 8 m, 70 from 8 to 10 m. From 2 to 4 m nearly every
  window wrote one.

## Świnoujście, part 2 (10 to 57.47 m)

Continued in the same directory at 3 m/h, 12 s windows, local frames at 0.1 m over 50 ha.
2026-12-06.

- Every cell wet at 57.470 m, 120 216 s simulated. About 5 h of wall time over seven
  legs, against an estimate of 1.9 h: 320 s a metre at 26 m, 510 s a metre at 56 m.
- 537 frames: 474 by level, 62 local (all but one below 15 m), one at the end. 3.0 MB a
  frame. The whole run is 1 567 frames and 4.1 GB.
- Volume in the last frame 11.308 km³, against injected to 1.4e-9. Its surface lies
  between 57.452 and 57.486 m, its deepest water is 58.44 m.
- Over the cells already wet, the 99.9th percentile of the rise between two frames was
  0.100 m at the median frame and 0.315 m at worst.
- The frames either side of each restart are a step apart like any other two.

## The device stops running work

The run stopped eight times, twice in part 1 and six times in part 2, with
`GPU-resident run made no time progress`. Each time it was continued from its last frame
with `continue_run`, from the fourth time on by a loop around the process; no frame was
lost or written twice.

- It is not the water. The state saved at the second stop is finite, its fastest water
  2.8 m/s, and a new run from exactly that state steps at 0.062 s.
- It is not the CFL bound. The control block at a stop holds a start and a stop 12 s
  apart, a bound of 0.018 to 0.023 s and its limits intact, and a planned step of zero.
- The device no longer runs what is submitted. `run()` now writes a marker over the bound
  before it computes the bound again; the prologue always overwrites it, and at every
  stop since, the marker came back. Nothing raised and nothing was logged, by Kompute or
  MoltenVK. A new process works again at once.
- When: 20 to 72 min into a process, after 336 to 1 685 windows and 225 000 to 670 000
  steps. No count is the same twice. One process ran 16 min and another 55 min without
  it.
- Not memory: the process holds 1.96 GB and 1 480 graphics regions, flat over two
  minutes of a leg.
- Not found: why. Each window is a new `solver.run`, which records new command sequences
  that Kompute keeps for the life of the manager, and the driver reads the state back
  after every window; an ordinary run does neither thousands of times. Whether an
  ordinary run of more than twenty minutes can stop the same way is not known. The
  24 h Nysa runs take 14 to 30 min in one `run` and have not.
- `run()` computes the bound again up to `STALL_RETRIES` times, prints the control block,
  counts in `stall_retries`, and says so when the marker comes back. The driver writes
  `failed_state.npz` when the solver raises.

## Open

- Why the device stops running submitted work, and whether reusing the recorded
  sequences across windows avoids it.
- The rate. On the test slope at 3.6 m/h the water up the slope lies up to 4 cm below
  the reference level. How level the surface is at 0.6 m/h on real ground is unmeasured.
