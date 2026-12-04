# Level Rise — Results

**Status: implemented.** `PolygonSource` and `run_level_rise` as designed
in [plan.md](plan.md). Figures are from MoltenVK on the local M1 Max, on the working tree
over `0667f1a`. No real terrain has been run yet: the Świnoujście mesh does not exist.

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

## Open

- A run on real terrain, and to the depth the Świnoujście run needs (57.65 m): the
  deepest so far is 34.7 m on a synthetic slope.
- The rate. On the test slope at 3.6 m/h the water up the slope lies up to 4 cm below
  the reference level. How level the surface is at 0.6 m/h on real ground is unmeasured.
