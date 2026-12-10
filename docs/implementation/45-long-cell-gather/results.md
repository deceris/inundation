# Long-Cell Gather — Results

**Status: implemented.** Per [plan.md](plan.md), on the cluster's GTX 1660 SUPER,
2026-12-09. Before is effort 44 (`551bd57`, before the rebase onto `main`), after is that
tree with this change. A first version lost GPU work on the Mac on meshes with no long
cell; it was fixed before this change reached `main` ([On the Mac](#on-the-mac)).

## Speed

GPU time per step, `INUNDATION_GPU_TIMESTAMPS=1`, free dt. The first three columns are
6 min of 90 mm/h on every cell with the model edge open, culvert links and infiltration;
the fourth is one hour of the Bukowa inflow with no rain, where most cells of the active
blocks are dry.

| ms per step | 0.23 M | 0.81 M | 0.23 M, MUSCL | 0.23 M, mostly dry |
| --- | --- | --- | --- | --- |
| Update 0 / 1, before | 0.258 / 0.314 | 0.689 / 0.851 | 0.258 / 0.314 | 0.0106 / 0.0107 |
| Update 0 / 1, after | 0.189 / 0.232 | 0.573 / 0.707 | 0.188 / 0.232 | 0.0107 / 0.0110 |
| Long gather 0 / 1, after | 0.009 / 0.010 | 0.042 / 0.046 | 0.009 / 0.010 | 0.0030 / 0.0031 |
| **Step, before** | **1.020** | **2.904** | **1.792** | **0.102** |
| **Step, after** | **0.892 (−12.5 %)** | **2.734 (−5.9 %)** | **1.659 (−7.4 %)** | **0.110 (+8 %)** |

- Long cells: 356 cells and 14 461 row entries on the 0.23 M mesh, 6 488 cells and
  112 795 entries on the 0.81 M mesh.
- The 30 min runs below: 66 → 58 s on the 0.23 M mesh, 114 → 107 s on the 0.81 M mesh.
- With effort 44, against the kernels of that morning: 1.141 → 0.892 ms (−22 %) and
  3.233 → 2.734 ms (−15 %).
- **The mostly dry run is slower.** There the update has almost nothing to do, and the
  two new dispatches still cost their fixed 0.003 ms each: 0.008 ms on a step of
  0.10 ms. It is the price of any pass on this card (the block dilate and the step
  control cost 0.003 ms each as well). The whole one-hour run, 80 679 steps, takes 8 to
  9 s either way. Where rain wets every cell the pass saves 0.13 to 0.17 ms per step.

## Physics: before against after

Compared as SHA-1 of each array's bytes and as the printed float64 values, flag off for
the 30 min runs.

| Run | `h`, `hu`, `hv` at every snapshot | Link, infiltrated, stored, stretch volumes | Steps |
| --- | --- | --- | --- |
| 0.23 M, 30 min of rain, 7 snapshots | identical | identical | 64 913 both |
| 0.81 M, 30 min of rain, 7 snapshots | identical | identical | 39 014 both |
| 0.23 M, 6 min of rain, MUSCL | identical | identical | 10 261 both |
| 0.23 M, one hour of inflow, no rain | identical | identical | 80 679 both |
| 0.23 M and 0.81 M, 6 min of rain (the timing runs) | identical | identical | 7 231 and 4 935 both |

The 30 min hashes are also those of [effort 44](../44-update-pass-fixes/results.md)'s
before tree (`7ffee0b`): `h_final` `38e4f89d84872cd6` on the 0.23 M mesh and
`ac1f0d0c77e9b886` on the 0.81 M mesh.

## Tests

`tests/unit/test_gpu_long_cells.py`: a 24-sided cell inside three rings of
quadrilaterals, long cells on against off, in four cases (a dry roof beside wet and dry
cells, the same on flat ground, a pond on the roof, rain on every cell), each at first
order and with MUSCL. `h`, `hu`, `hv` at every snapshot and the step count are
bit-identical in all eight; a ninth test checks that water does pass through the long
cell, and a tenth that the mesh has exactly one. Host tests for `long_cell_rows` and for
the pass's push constants.

`pytest` on the GTX 1660 SUPER, one process per file and one per test for the two files
that exhaust the driver's devices (see effort 44):

- After: 663 passed, 61 skipped, 0 failed (662 on the GTX 1660 SUPER before the Mac
  fix, then all of them again with it on the RTX 2060, and its one new test). The skips
  are the EA benchmark dataset (not in the staged tree) and the SWASHES extra.
- Before: 646 passed, 62 skipped, 0 failed: the same per file, less the new tests, and
  one test of `test_gpu_open_boundaries.py` skipped where it passed on the after tree (a
  skip there means the Vulkan probe failed for that process).

Ruff is clean on the tree; pyright (strict) reports nothing in the changed source files.

## On the Mac

Run on the M1 Max (MoltenVK) with Robert's leave, the same evening.

**A fault, found by the gate suite.** On the first version of this change
`valley_flooding` stopped with "GPU-resident run made no time progress" in four runs of
five, each at a different time (26 s to 7 min of wall time), while the tree before it
passed four of four in turn with it. The valley mesh has no cell over 4 edges, so the
pass is not even recorded there. The cause: with no long cell the buffer of values was
padded to one entry, and the update's long branch, never taken on such a mesh, reads
from it at the cell's first entry onwards. Metal evidently performs those reads for
cells that do not take the branch, and a read past a buffer's end makes macOS drop the
whole command buffer. The NVIDIA driver does not mind, so neither the cluster's tests
nor its runs showed it. Fix: the buffer always holds at least one cell's worth of
entries from position zero (`max(long entries, largest edge count)`). With it
`valley_flooding` passed three runs of three and then again in the suite below, with
every metric as before. Nothing changes on a mesh with long cells, where the buffer was
already larger.

**Gate suite**, fixed tree against effort 44's run of the same day:

| Suite | Effort 44 | This effort | Values compared, wall times aside |
| --- | --- | --- | --- |
| `dambreak` | pass | pass | 34 identical |
| `radial_dambreak` | pass | pass | 22 identical |
| `disconnected_water_body` | pass | pass | 94 identical |
| `floodplain_depressions` | pass | pass | 57 identical |
| `momentum_obstruction` | pass | pass | 30 identical |
| `flood_propagation` | pass | pass | 68 identical |
| `valley_flooding` | pass | pass | 177 identical |
| `dambreak_building` | fail | fail | 116 identical |
| `parabolic_bowl` | pass | pass | 23 identical |
| `open_boundary` | pass | pass | 167 identical |
| `swashes` | error | error | none: SWASHES is not installed |

**Speed**, the three trees in turn, three rounds (range in brackets; other sessions used
the GPU, and one tree's runs differ by 15 % to 30 %):

| Mean of 3 rounds | `7ffee0b` | Effort 44 | Effort 45 |
| --- | --- | --- | --- |
| Szczecin 0.23 M, ms per step | 1.72 (1.61 to 1.85) | 1.71 (1.52 to 1.92) | 1.51 (1.37 to 1.63) |
| Szczecin 0.81 M, ms per step | 3.67 (3.56 to 3.85) | 3.77 (3.38 to 4.44) | 3.74 (3.32 to 4.01) |
| `floodplain_depressions`, s | 42.5 (35.9 to 52.4) | 45.1 (40.7 to 50.4) | 40.7 (34.4 to 46.3) |
| `flood_propagation`, s | 49.1 (44.4 to 55.3) | 35.8 (32.8 to 41.0) | 40.1 (34.0 to 50.5) |

- On the 0.23 M mesh the update pass falls from 0.37 / 0.46 ms to 0.19 / 0.23 ms per
  stage in every round, and the long gather costs 0.05 ms per stage, five times what it
  costs on the NVIDIA cards: the step is 13 % shorter.
- On the 0.81 M mesh and on the two gate cases, which have no long cell, nothing can be
  told apart from the spread.
- The state hash and step count of a mesh are the same in all nine of its runs: the
  results are bit-identical on MoltenVK across the three trees. (These runs were made
  with the first version; the Szczecin meshes have long cells, so the fix does not touch
  them.)

## Not measured

- Per-pass timings on the RTX 2060 (only the tests ran there).
- Thresholds below 8.
- The Mac on a quiet machine.

## Files

- `inundation/tuning.py`: `LONG_CELL_EDGES`.
- `inundation/mesh/blocks.py`: `long_cell_rows`.
- `inundation/vulkan/shaders/resident.py`: `LONG_GATHER_GLSL`, `_LONG_BINDINGS`, the long
  branch of `_UPDATE_SUM_GATHER`, `long_edges` in the update kernels' push constants.
- `inundation/vulkan/gpu_resident_batch.py`: the three buffers, the pass and its
  barrier, `long_cell_edges`.
- `tests/unit/test_gpu_long_cells.py`, and additions to `test_mesh_blocks.py` and
  `test_push_constants.py`.
- Mac: `~/.cache/deceris/solver-snapshots/ab45/` (`ab.log`; `out/gates-e45fix`, the
  failing runs in `out/gates-e45*` and `out/valley2-*`, the fixed ones in
  `out/valley3-*`).
- Logs: `~/.cache/deceris/solver-snapshots/long-cells/verify.log` (from the `RESTART`
  line of 18:32 for the runs above; the test run of the after tree is the job started at
  17:50), `out/<job>/gpurun.log`, jobs in `verify.sh`, driver `verify_run.py`.
