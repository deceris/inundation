# Update Pass Fixes — Results

**Status: changes 1 to 3 implemented; change 4 dropped; the long-cell pre-gather
measured as a prototype here and built in by [effort 45](../45-long-cell-gather/plan.md).** Per [plan.md](plan.md), on the cluster's
GTX 1660 SUPER, 2026-12-09. Before is `7ffee0b`, after is that commit with this change.

## Speed

A step with 90 mm/h on every cell, the model edge open, culvert links and infiltration,
6 min at free dt, `INUNDATION_GPU_TIMESTAMPS=1`:

| ms per step | 0.23 M before | 0.23 M after | 0.81 M before | 0.81 M after |
| --- | --- | --- | --- | --- |
| Flux, stage 0 / 1 | 0.173 / 0.129 | 0.127 / 0.128 | 0.556 / 0.408 | 0.398 / 0.406 |
| Update, stage 0 / 1 | 0.277 / 0.332 | 0.258 / 0.315 | 0.728 / 0.882 | 0.689 / 0.851 |
| Source | 0.175 | 0.139 | 0.504 | 0.407 |
| **Step** | **1.141** | **1.022 (−10.4 %)** | **3.233** | **2.903 (−10.2 %)** |

The 30 min runs below, with the flag off: 74 → 66 s on the 0.23 M mesh (64 913 steps)
and 126 → 114 s on the 0.81 M mesh (39 014 steps).

The figures match what effort 43 measured for the same three changes in its scratch
tree (1.020 and 2.909 ms).

## Physics: before against after

30 min of 90 mm/h on every cell, snapshots every 5 min, flag off, free dt. Compared as
SHA-1 of each array's bytes and as the printed float64 values:

| | 0.23 M | 0.81 M |
| --- | --- | --- |
| `h`, `hu`, `hv` at 7 snapshots | identical | identical |
| `h_final` | identical | identical |
| Link volumes | identical | identical |
| Infiltrated, stored | identical (1 984.5622688750589, 40 023.519134232716 m³) | identical (93 061.48199433465, 974 840.7451928047 m³) |
| Stretch volumes | identical (edge out 5 998.283517830801, Bukowa in 899.9999741511419 m³) | identical (edge out 52 948.6610155646 m³) |
| Steps | 64 913 both | 39 014 both |

The 6 min timing runs of the table above are identical before and after as well.

## Change 4, the "touched" marks: dropped

Effort 43 measured the marks as a cost of 1.8 % to 2.2 % of the step where every cell
is wet. The other case, on the 0.23 M mesh: one hour of the Bukowa inflow with no rain,
so that most cells of the active blocks are dry (80 679 steps, 0.103 ms per step),
with effort 43's scratch variants:

| ms per step | Shipped | No marks | Changes 1 to 3 | Changes 1 to 3, no marks |
| --- | --- | --- | --- | --- |
| Update, stage 0 / 1 | 0.0109 / 0.0109 | 0.0128 / 0.0131 | 0.0106 / 0.0106 | 0.0129 / 0.0133 |
| Flux, stage 0 / 1 | 0.0216 / 0.0184 | 0.0215 / 0.0188 | 0.0215 / 0.0182 | 0.0214 / 0.0194 |
| Step | 0.103 | 0.108 | 0.102 | 0.108 |

Without the marks the update is 18 % to 20 % slower there and the step 5 %: a dry cell
next to nothing wet now tests every neighbour. The marks stay. Changes 1 to 3 do not
lose in this run (0.102 against 0.103 ms), and all four columns give the same state.

## Long cells: the pre-gather prototype

Not in the tree. On top of changes 1 to 3, cells with more than L edges take their
contributions from a buffer that a pass before each update fills, one thread per row
entry (see [plan.md](plan.md#long-cells)). 80 s of rain at `dt_max = 0.01 s`:

| ms per step | 0.23 M: update 0 / 1 | pre-gather 0 / 1 | step | 0.81 M: update 0 / 1 | pre-gather 0 / 1 | step |
| --- | --- | --- | --- | --- | --- | --- |
| Changes 1 to 3 | 0.259 / 0.315 | | 1.024 | 0.689 / 0.850 | | 2.903 |
| L = 8 | 0.189 / 0.232 | 0.009 / 0.009 | 0.890 (−13.1 %) | 0.574 / 0.707 | 0.042 / 0.045 | 2.732 (−5.9 %) |
| L = 16 | 0.190 / 0.233 | 0.008 / 0.009 | 0.892 | 0.613 / 0.757 | 0.023 / 0.025 | 2.783 |
| L = 32 | 0.197 / 0.242 | 0.007 / 0.007 | 0.905 | 0.643 / 0.796 | 0.013 / 0.014 | 2.832 |

- The state is the same as without it for every L on both meshes, and so are the link
  volumes, the infiltrated and stored volume and the stretch volumes; at free dt (6 min,
  L = 8) the step counts match too (7 231 and 4 935) and the step is 0.890 and
  2.733 ms.
- L = 8 moves 356 cells and 14 461 row entries on the 0.23 M mesh, 6 488 cells and
  112 795 entries on the 0.81 M mesh. The lower the threshold the better, down to 8;
  lower was not tried.
- With changes 1 to 3 it brings the step to 0.890 ms from 1.141 ms (−22 %) on the
  0.23 M mesh and to 2.733 ms from 3.233 ms (−15.5 %) on the 0.81 M mesh.
- Cost if built in: one kernel, three buffers (two words per long row entry, one word
  per cell, four words per long row entry), one dispatch and one barrier per stage.
- Not measured for it: MUSCL, a mostly dry model, the RTX 2060.

## Tests

`pytest` on the GTX 1660 SUPER, before and after. The cluster image has no pytest; it ran
from a copy of the local environment's.

- One process for the whole suite aborts inside `kp.Manager()` after about 220 tests, on
  both trees, and so do `test_gpu_open_boundaries.py` and `test_gpu_step_parity.py` each
  run as one process: the NVIDIA driver there stops handing out devices to a process
  that has created many. Those two files were therefore run one test per process, and
  the other 46 files one process per file.
- After: 647 passed, 61 skipped, 0 failed. The skips are the EA benchmark dataset (not
  in the staged tree) and the SWASHES extra.
- Before: the same per file, less the one new test (`cell_row_neighbours`), and one
  failure: `test_a_wall_stretch_behaves_like_no_stretch` failed once on the unchanged
  tree. Run five more times on each tree it passed every time. Its message was not
  kept; it is recorded here as seen, not explained.

Ruff is clean on the tree; pyright (strict) reports nothing in the changed source files.

## Gate suite

`inundation.bench.report --skip-unit-tests` on the M1 Max (MoltenVK), allowed by Robert
for this check, before then after, each from a frozen copy of its tree. On the cluster
image the harnesses do not start: the staged tree had no EA benchmark dataset.

| Suite | Before | After | Values compared, wall times aside |
| --- | --- | --- | --- |
| `dambreak` | pass | pass | 34 identical |
| `radial_dambreak` | pass | pass | 22 identical |
| `disconnected_water_body` | pass | pass | 94 identical |
| `floodplain_depressions` | pass | pass | 57 identical |
| `momentum_obstruction` | pass | pass | 30 identical |
| `flood_propagation` | pass | pass | 67 identical |
| `valley_flooding` | pass | pass | 177 identical |
| `dambreak_building` | fail | fail | 116 identical |
| `parabolic_bowl` | pass | pass | 23 identical |
| `open_boundary` | pass | pass | 167 identical |
| `swashes` | error | error | none: SWASHES is not installed |

- The same verdict in every suite, and every metric of every case the same before and
  after. `dambreak_building` fails as in
  [effort 40](../40-dambreak-building/results.md), case 6A at first order.
- The suite took three runs: a 30 min limit cut the first one off after seven suites,
  and `dambreak_building` on the after tree hung for an hour in the second (the machine
  had been asleep; the cluster was unreachable in the same half hour) and was run again.

### Speed on the Mac

The suite's median wall times leaned slower after the change (`floodplain_depressions`
+6.9 %, `flood_propagation` +5.0 %, `dambreak` +3.5 % and −0.9 %, `radial_dambreak`
+2.5 %, `momentum_obstruction` +2.0 %, `parabolic_bowl` −4.2 %, the `open_boundary`
cases between −35 % and +33 %), with the two trees run half an hour to two hours apart.
So the three trees were then run in turn, three rounds, on the same evening: the two
Szczecin meshes with 6 min of rain and pass timing, and two gate cases with one repeat.
Other sessions used the GPU during it, and one tree's runs differ by 15 % to 30 %:

| Mean of 3 rounds | `7ffee0b` | Effort 44 | Effort 45 |
| --- | --- | --- | --- |
| Szczecin 0.23 M, ms per step | 1.72 (1.61 to 1.85) | 1.71 (1.52 to 1.92) | 1.51 (1.37 to 1.63) |
| Szczecin 0.81 M, ms per step | 3.67 (3.56 to 3.85) | 3.77 (3.38 to 4.44) | 3.74 (3.32 to 4.01) |
| `floodplain_depressions`, s | 42.5 (35.9 to 52.4) | 45.1 (40.7 to 50.4) | 40.7 (34.4 to 46.3) |
| `flood_propagation`, s | 49.1 (44.4 to 55.3) | 35.8 (32.8 to 41.0) | 40.1 (34.0 to 50.5) |

- The change of this effort makes no measurable difference on MoltenVK, either way:
  every figure of its column is inside the spread of the column before it, and the gate
  cases that leaned slower in the suite go both ways here. The 5 % the whole-record flux
  write gains on the NVIDIA cards does not show on the Mac.
- All nine runs of a mesh give the same state hash and step count across the three
  trees: the results are bit-identical on MoltenVK as well.
- Effort 45's column is discussed in [its results](../45-long-cell-gather/results.md).

Log: `~/.cache/deceris/solver-snapshots/ab45/ab.log`.

## Files

- `inundation/vulkan/shaders/resident.py`: `_FLUX_CFL_GATHER` and `_FLUX_CFL_ATOMIC`
  (change 1), `_NBR_BINDING` and the dry test of `_UPDATE_SUM_GATHER` (change 2),
  `SOURCE_RESIDENT_GLSL` (change 3).
- `inundation/vulkan/gpu_resident_batch.py`: `t_cell_nbr`, `t_cell_len` and their
  bindings.
- `inundation/mesh/blocks.py`: `cell_row_neighbours`; its test in
  `tests/unit/test_mesh_blocks.py`.
- Gate suite: `~/.cache/deceris/solver-snapshots/gates44/` (`gates.log`, `out/`,
  `compare.py`).
- Logs: `~/.cache/deceris/solver-snapshots/update-fixes/verify.log` (physics, timings,
  dry run, long cells, tests) and `verify-rtx.log`; the jobs are in `verify.sh` to
  `verify3.sh`, the driver is `verify_run.py`, the prototype `apply_long.py`.
