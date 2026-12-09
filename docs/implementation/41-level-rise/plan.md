# Level Rise — Plan

**Status: implemented, see [results.md](results.md).** A run that is read by water level
instead of by time: a closed basin is filled until every cell is wet, and a frame is
written each time the water has risen another step.

## Why

Deceris needs a screening run for Świnoujście: water goes into the Świna, the channels
and the lagoon until the highest ground of the county is under it, and the user reads the
result with a slider of water level in 10 cm steps at a point picked afterwards. The
request and its decisions are in the Deceris spec `water-rise` (2026-12-04): the solver
all the way to the top, no chosen gauge point, a closed domain.

Two things were missing:

- A source spread over an area. Several km³ through `PointSource` circles pile up a
  mound and collapse the time step.
- Frames by level. `SWEWorkflow.run` writes at fixed simulated times, keeps every frame
  in host memory and resets the state at each call.

## Polygon source

`PolygonSource(discharge_m3s, rings)` beside `PointSource`, in `SimulationPhase.sources`.

- A cell belongs to the source when its centroid lies inside an odd number of rings. One
  rule covers a hole (a ring inside another) and separate areas (rings apart).
- The discharge is spread over the selected cells by area, so every cell gets the same
  depth per second.
- Rings are in the mesh file's coordinates, closed with or without the first point
  repeated.
- Each ring edge is tested only against the cells in its span of y, found by a binary
  search in the cells sorted by y. A ring of 5 000 points over 2 M cells takes 0.5 s.

## Source by a mesh column

`LevelRiseConfig.source_cells` takes one flag per cell in the mesh file's cell order,
such as a boolean column of the mesh, instead of rings or beside them. The flagged cells
take water in proportion to their areas and are the cells the reference level is read
over. It is on the driver and not a source kind of `SimulationPhase`, because only the
workflow knows how file rows map to solver cells.

## Source groups

Some meshes cut a river into systems that connect only outside them: on Wyspa Pucka
the Odra in the west and the Regaliczka and Rybny Kanał in the east. Shared by area,
the system with more floodplain to fill falls behind, by up to 0.4 m there. In reality
both follow one river level.

`LevelRiseConfig.source_groups` takes one integer per cell in the mesh file's order: 0
for no source, 1..k for the river system the cell belongs to. It goes alone, without
`sources` or `source_cells`.

- **Split.** Before each climb of one level step (at the start, and at each frame that
  moves the next multiple up) every cell the climb covers goes to the group nearest to
  it through such cells sharing an edge, and each group gets the volume its cells need
  to reach that multiple: the area times the shortfall below it, plus 1 m³ so that a
  group already there keeps a trickle. The climb covers the wet cells and the cells
  with their bed below the multiple; a crest above it stops the search. A group's own
  source cells are its own even when dry. Each
  group's share is spread over its source cells by area, and the total discharge is the
  same as without groups.
- **Touching groups.** The split stays by need when the water of two groups touches.
  A narrow channel between them cannot carry enough to keep them level; on Wyspa Pucka
  falling back to shares by area once they touched at the north tip left the east 0.8 m
  behind. Frames still say whether they touch (`groups_joined`).
- **Band, optional.** With `group_band_m`, a group's cells whose surface lies more than
  that below its river level (the mean surface of its wet source cells) do not count
  toward its need. A polder filling slowly through an outlet sits far below the river
  and would otherwise pull the inflow to the group it touches: on the open-outlet
  Pucka run the east ended 0.16 m above the west at 1.0 m. Off by default; the closed
  hero run matched its rivers within about 1 cm without it.
- **Ground about to flood.** Counting only the wet cells, as the first offline rule
  did, leaves out the ground a step floods. A group with more of it then falls behind
  by that much each step and catches up the next: 2.5 to 3 cm on the test basins at
  3.6 m/h, under 0.6 cm with that ground counted.
- **Nearest.** All groups grow at once from their wet source cells, one ring of covered
  cells per round, in numpy alone; a cell two groups reach in the same round goes to
  the smaller id. Water or ground that no group reaches, such as a pond behind a levee
  higher than the target, belongs to none.
- **One group** is `source_cells`, to the last bit.
- **Reference level.** Unchanged: the mean over all source cells, every group's.
- **One call.** The split changes only the source rate between windows; the solver is
  never made again, so a run needs one Vulkan instance however many steps it climbs.
- **Restart.** The split depends only on the state, so `continue_run` computes it again
  from the restart state.

The split was first run outside the driver, in legs of one level step with a patched
private source builder (`level_split.py` beside the Wyspa Pucka runs); this moves the
same rule into the driver.

## Driver

`run_level_rise(workflow, LevelRiseConfig)` in `inundation/level_rise.py`, on a prepared
`SWEWorkflow`. It advances the solver in short windows, each a resumed `solver.run`, and
between windows reads the depth and decides.

- **Reference level.** The area-weighted mean water surface (bed plus depth) over the
  source cells. A mean over a fixed body of water follows the volume in it, so a wave
  crossing the basin moves it far less than it moves any single cell. The mean level of
  the wet cells was not used: it jumps whenever high ground gets wet.
- **Frames.** One at the start, then one each time the reference level reaches the next
  multiple of `level_step_m`, and one at the end.
- **Discharge.** For each window, `rise_rate_m_per_h` times the area that is wet when the
  window begins, and never less than the rate times the source area. The level then
  rises at the rate while the wet area is steady and a little slower while it grows. The
  discharge is set from the state, with no feedback on the measured rise, so a wave
  cannot set it swinging. The sources' own discharges are only shares of the total.
- **Window.** A twentieth of the time one step should take, unless `window_s` is given.
  A frame's level is therefore at most a twentieth of a step above its multiple.
- **Stop.** Every cell wetter than `wet_depth_m`, or `top_level_m`, `max_sim_s` or
  `max_wall_s`.
- **Local frames, off by default.** With `local_rise_m` and `local_rise_area_m2`, a frame
  is also written when that much area of the cells that were wet at the last frame has
  risen more than `local_rise_m` since. Ground behind a sill fills faster than the
  reference level rises once the sill is passed; this gives it frames of its own.
- **Restart.** `state.npz` holds depth and momentum at the last frame in float32,
  whatever the frame format. `restart_state(output_dir)` is that state as an initial
  state; `continue_run=True` then appends, with frame numbers, time and injected volume
  carried on. With another `output_dir` a new run starts from it.
- **Size.** `frame_format="int16_cm"` writes each frame compressed, in whole
  centimetres. `max_output_bytes` stops the run once the files in `output_dir` take
  more.

## Output

In `output_dir`, every per-cell array in the mesh file's cell order:

| File | Content |
|---|---|
| `run.json` | settings, cell count, file names, source cell count and area |
| `bed.npy` | bed elevation per cell [m], float32 |
| `frame_NNNNN.npy` | depth per cell [m], float32 |
| `frame_NNNNN.npz` | with `int16_cm` instead: `depth_cm`, whole centimetres, int16, compressed |
| `state.npz` | `h`, `hu`, `hv` at the last frame, float32 |
| `failed_state.npz` | only if the solver raised: what it held then, and when the window began |
| `frames.jsonl` | one JSON object per frame, appended when the frame is written |

A frame's record: `frame`, `file`, `level_m`, `t_s`, `trigger` (`start`, `level`,
`local`, `end`), `discharge_m3s` of its last window, `wet_cells`, `wet_area_m2`,
`volume_m3`, `injected_m3`, `steps_total`, `wall_s`, and for the cells that were wet at
the frame before: `newly_wet_cells`, `rise_max_m`, `rise_p99_m`, `rise_p999_m`.
With `source_groups`, also `group_levels_m` (each group's mean water surface over its
own source cells, by group id), and the split of the climb from this frame on:
`group_shares` (by group id) and `groups_joined` (the water of two groups touches). `run.json` then holds
`source_groups`: the source cell count of each group.

A frame file is written under another name and renamed, so a reader never sees half of
one. Water level at a cell is its depth plus its bed.

## Not done

- The driver does not control the rise by feedback. If the level must hold the rate
  exactly while large areas flood, the discharge needs the area about to get wet as well.
- Nothing here changes a kernel, so the time step in deep water is what it was.
