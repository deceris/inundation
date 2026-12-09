# Level Rise — Results

**Status: implemented.** `PolygonSource` and `run_level_rise` as designed
in [plan.md](plan.md). Figures are from MoltenVK on the local M1 Max, on the working tree
over `0667f1a`, except the Świnoujście run below. That tree still held the two-way basin
coupling, which `main` has since dropped. The coupling had also made a fresh solver run
start at its `t_start`; without it a fresh run starts at zero, so the driver now counts
the solver's clock from the start of each call. With that, the tests pass on `ac6a400`.

## What was built

- `PolygonSource` and `select_cells_in_rings` in `inundation/workflow.py`;
  `SimulationPhase.sources` takes either kind, in `SWEWorkflow.run` and in
  `inflow_phases` alike.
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

## Świnoujście, rivers only

pavé mesh `mesh10-rivers`: the county without the open Baltic and the lagoon, whose shores
are walls. 1 635 754 cells, 121.4 km². Water goes in through `source_cells`, the mesh
column `river_source`: 98 074 cells, 12.9 km². Otherwise as the first run, with local
frames over 50 ha in both parts. 2026-12-07.

- Every cell wet at 57.469 m, 124 788 s simulated, 5 h 23 min of wall time: 1 h to 10 m,
  the rest above. 6.746 km³, against injected to 1.5e-9.
- 904 frames, 1.9 GB: 574 by level, 327 local (254 of them below 10 m), and two where a
  leg ended.
- Per step 4.5 ms at 32 to 36 m and 8 to 10 ms above 43 m, with other programs on the
  GPU. The time step at 44 m was 0.0167 s, where the 0.7 m floor gives 0.027 s: a cell
  under the floor sets it, most likely the roof cell of 0.402 m.
- **Below about 8 m the water inland lies well under the level in the rivers.** With the
  rivers at 2 m the median wet cell outside them stands at 1.48 m and a tenth of them
  under 0.69 m; at 3 m the median is 2.48 m; at 5 m it is 4.95 m and one cell in a
  hundred is under 1.64 m. At 8 m and above all are within a few centimetres. All the
  water has to cross the land from the channels, and at 0.6 m/h it cannot keep up.
- So the land catches up in jumps. Below 10 m the 99.9th percentile of the rise of wet
  cells between two frames was 0.229 m at the median frame (0.056 m in the first run,
  with local frames over 1 ha and the sea feeding every shore). Above 10 m it was
  0.100 m.

## The device stops running work

The first Świnoujście run stopped eight times, twice in part 1 and six times in part 2,
with `GPU-resident run made no time progress`. Each time it was continued from its last
frame with `continue_run`, later by a loop around the process; no frame was lost or
written twice.

**Cause, found on the rivers run with `MVK_CONFIG_LOG_LEVEL=2`:**

```text
[mvk-error] VK_ERROR_OUT_OF_DEVICE_MEMORY: Lost VkDevice after MTLCommandBuffer
"vkQueueSubmit MTLCommandBuffer on Queue 0-0" execution failed (code 1): Discarded
(victim of GPU error/recovery) (00000005:kIOGPUCommandBufferCallbackErrorInnocentVictim)
```

- macOS recovered the GPU after a fault in another process and discarded the command
  buffer this process had in flight. MoltenVK then holds the Vulkan device lost and
  drops every later submission.
- Nothing raised, because the patched Kompute does not look at the result of
  `vkQueueSubmit` or of the fence wait (`Sequence.cpp`).
- It has nothing to do with the solver, the driver or the water, which is what the
  earlier checks showed: the state at a stop is finite and steps normally in a new
  process, the control block the host sent is right, the process does not grow, and no
  count of windows or steps repeats. Any run on this machine can meet it; a run of 14 to
  30 min in one `run()` has simply been short enough.
- The rivers run met it once in 5.4 h, the first run eight times in 6.3 h. Which program
  faults the GPU is not known.

What the code does about it:

- `run()` computes the bound again when a graph makes no progress, writing a marker over
  the bound first. The prologue always overwrites it, so a marker that comes back means
  the device ran nothing, and `run()` says so. It prints the control block and counts in
  `stall_retries`.
- The level-rise driver writes `failed_state.npz` when the solver raises.
- A run that must finish is started in a loop that runs it again with `continue_run`
  while the error is this one (`run_swinoujscie_rivers.sh` beside the run output).

Not done:

- Kompute should raise on a failed submit or wait, so the error names itself.
- `MVK_CONFIG_RESUME_LOST_DEVICE=1` keeps the device after such an error. Not used: the
  discarded buffer holds up to 200 steps and may have run in part, and the host would
  then repeat steps the device had already taken.

## Source groups

`LevelRiseConfig.source_groups` and `group_band_m`, as in [plan.md](plan.md#source-groups),
with `nearest_group` and `split_by_group` in `inundation/level_rise.py`. Figures from
MoltenVK on the local M1 Max.

Host, `tests/unit/test_level_rise_groups.py`, 8 tests: nearest group through wet
cells, ties and dry source cells; a winding path of 1 600 cells split evenly between
its ends; shares by need for groups apart and touching; ground below the target
counted up to a crest; the band; one group by area; the config refusals.

GPU, `tests/unit/test_gpu_level_rise.py`, 4 more, on 30 by 6 cells, from a still fill
at 0.1 m passed as `initial_state_source` in file order. West: a river and a slope.
East: a lake 0.4 m deep with about three times the area. Gap between the two groups' levels
(west minus east) at each 0.1 m frame up to 0.6 m:

| Basins | By area (`source_cells`) | By group |
|---|---|---|
| Apart, behind a 5 m wall | 0.09 to 0.32 m | under 0.007 m |
| Joined by a channel one cell wide | 0.08 to 0.19 m | 0.026 m at most, 0.002 m at the top |
| Apart, stopped at 0.3 m and continued | — | under 0.01 m |

- Through the channel some of the west's water drains east, which a split set at the
  start of a step cannot know.
- Counting only the wet cells, as the first offline rule did, left the west 2.5 to
  3 cm behind on every step of the apart basins.
- One group gives the frames of `source_cells` to the bit.

Cost: no kernel changed, so a solver step costs what it did. The split runs on the
host once per level step, with two groups or more. A 0.12 M-cell grid takes 31 ms when
90 % wet; 2.1 M cells, 0.57 s, about 3 % of a level step of the Świnoujście run.
Each round of the search costs about 13 µs, so a river 10 000 cells long adds about
0.13 s. A first version that scanned every wet edge each round took 7 s at 0.12 M cells.
`INUNDATION_GPU_TIMESTAMPS=1` gives no pass times for a level-rise run: each window
is one graph, which it counts as warm-up.

Limit: the split assumes the water spreads over a group's ground within a step. On a
3 km basin with a sheet 5 cm deep at 3.6 m/h it cannot. The group with the sheet then
gets its share, the water piles up on its river cells, and their level runs ahead (0.68
against 0.33 m), while sharing by area leaves the sheet dry. At the 0.1 m/h of the
Wyspa Pucka runs the offline split kept the rivers within about 1 cm.

## Open

- A rivers-only fill keeps the land level with the rivers only if it is slower below
  8 m, or it needs local frames over a smaller area there.
- The rate. On the test slope at 3.6 m/h the water up the slope lies up to 4 cm below
  the reference level. How level the surface is at 0.6 m/h on real ground is unmeasured.
