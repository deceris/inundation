# Source dt Bound on the Face Depth — Results

**Status: implemented.** Per [plan.md](plan.md), on the cluster's GTX 1660 SUPER,
2026-12-15. Before is `main` at `4c8d765`, after is that tree with this change.

Rain runs take 1.66 to 2.23 times fewer steps and 1.49 to 2.04 times less wall time.
Their results are no longer bit-identical to before: depths differ by under 0.1 mm RMS.
Runs without a source are unchanged bit for bit.

## The diagnostic

From the saved 30 min, 90 mm/h runs of effort 42 on the two Szczecin meshes, each
cell's bound recomputed on the host in float64 from `h`, `hu`, `hv` at every snapshot:
the flux bound (the kernels' `face_states` and `hllc_speeds`) and the source kernel's
bound as it was (`c` from the cell's whole depth).

| t [s] | 0.23 M flux | 0.23 M source | 0.81 M flux | 0.81 M source |
| --- | --- | --- | --- | --- |
| 300 | 55.5 ms | 48.7 ms | 188.2 ms | 50.3 ms |
| 600 | 50.9 ms | 25.7 ms | 117.7 ms | 44.5 ms |
| 900 | 45.8 ms | 24.0 ms | 94.5 ms | 44.1 ms |
| 1200 | 43.4 ms | 24.0 ms | 83.2 ms | 43.9 ms |
| 1500 | 42.5 ms | 24.0 ms | 78.2 ms | 39.5 ms |
| 1800 | 40.6 ms | 24.0 ms | 75.6 ms | 36.9 ms |

- The source bound set dt at every snapshot on both meshes. The runs took 64 913 and
  39 014 steps; dt following these samples gives 56 500 and 35 100 steps for
  300 to 1800 s, so the host model matches the runs to about 5 %.
- The cells that bind are small pits holding still water. On the 0.23 M mesh from
  600 s on: a three-edge cell of 0.35 m², 0.58 to 0.66 m deep, speed 0.01 m/s, with a
  flux bound of 120 to 135 ms against its source bound of 24 ms. On the 0.81 M mesh:
  three-edge cells of 2.6 to 3.2 m², 1.0 to 2.0 m deep, flux bound 140 to 750 ms.
  Their beds lie 0.2 to 1.8 m below their faces.
- The source bound was the lower of the two on 23 % to 38 % of the source cells
  (0.23 M) and 16 % to 30 % (0.81 M).

The same recomputation with the bound of this effort (face depths) puts it within 5 %
of the flux bound at every snapshot on both meshes, a little below it because it keeps
`|u|` where the flux takes the normal speed, and predicts 33 500 and 15 800 steps for
300 to 1800 s.

## Steps and speed

30 min of 90 mm/h on every cell with the model edge open, culvert links and
infiltration (the effort 42 setup; the 0.23 M mesh also has the Bukowa inflow), free
dt, snapshots every 5 min. Wall time is the solver's, without the per-pass timing.

| | 0.23 M before | 0.23 M after | 0.81 M before | 0.81 M after |
| --- | --- | --- | --- | --- |
| Steps | 64 913 | 39 158 (1.66x fewer) | 39 014 | 17 467 (2.23x fewer) |
| Wall time | 58.5 s | 39.3 s (1.49x) | 108.0 s | 52.8 s (2.04x) |
| Wall per step | 0.901 ms | 1.004 ms | 2.768 ms | 3.024 ms |

GPU time per step, `INUNDATION_GPU_TIMESTAMPS=1`, 6 min of the same rain:

| ms per step | 0.23 M before | 0.23 M after | 0.81 M before | 0.81 M after |
| --- | --- | --- | --- | --- |
| Source | 0.140 | 0.246 | 0.405 | 0.644 |
| Link bound | 0.0071 | 0.0076 | 0.0101 | 0.0106 |
| Every other pass, together | 0.751 | 0.749 | 2.337 | 2.335 |
| **Step** | **0.902** | **1.007 (+12 %)** | **2.756** | **2.994 (+9 %)** |

The step is the timed run's wall time per step, which also holds the barriers between
passes. A step costs more, because the bound now reads four words per row entry and not two.
The steps saved outweigh it.

### What the source pass costs, and why

The source pass on the 0.23 M mesh, the same run with the loop of the bound changed
(timing only, the variants marked are not correct bounds):

| Loop of the bound | Source pass [ms/step] |
| --- | --- |
| Before: whole depth, neighbour and length in two buffers | 0.140 |
| Face depth, the steps in a third buffer (first version) | 0.314 |
| Face depth, one record of four words per entry (this effort) | 0.245 |
| The same, the neighbour's depth not read where the face depth is zero | 0.318 |
| The same without the square root (not a bound) | 0.318 |
| The same without the neighbour's depth (not a bound) | 0.298 |
| No bound at all (not safe) | 0.020 |

- The loop over the row is the whole pass: without it the pass costs 0.020 ms.
- The square root per entry is free.
- Skipping the neighbour's depth on faces the water does not reach saves reads and
  still makes the pass slower (0.318 against 0.245 ms): threads of a work group that
  take different branches wait for one another.
- One record per entry beats three buffers (0.245 against 0.314 ms).
- All three face-depth versions give the same state bit for bit, on both meshes.
  The dry, polygon-source and MUSCL runs below were made with the version that
  skips the neighbour's depth; the rain runs and the tests with the final one.

### A bound with no loop (proposed, not built)

The pass is 0.02 ms without the loop, and under rain the loop finds almost nothing:
the source adds about a micrometre per step. A bound from the increment alone would
do the same job. Adding a depth `inc` raises the wave speed on any face by at most
`sqrt(g * inc)`, whatever the face depth was, since
`sqrt(a + b) <= sqrt(a) + sqrt(b)`, and it lowers `|u|`. So with `P` the cell's
perimeter:

```text
r_i  = 2 * sqrt(g * inc_i) * P_i / (cfl * A_i)      per source cell, no loop
1/dt = 1/dt_flux + max_i r_i                        in step control
```

For a point source into a dry cell this is the old bound. Under 90 mm/h it shortens
dt by under 1 %. It needs the perimeter over area of each source cell (one more word
in the source list), a slot in the dt buffer and a change in step control. Estimated
from the figures above, not measured: a step of about 0.78 ms and 2.38 ms, so a wall
gain of about 1.9x (0.23 M) and 2.6x (0.81 M) against before. Robert chose on
2026-12-15 to ship the face-depth bound in this effort and keep this as a follow-up.

## Physics: before against after

The state is no longer bit-identical in a run with sources, because the steps differ.
Depth differences per snapshot, over all cells (after minus before):

| t [s] | 0.23 M max | 0.23 M RMS | Over 1 cm / 1 mm | 0.81 M max | 0.81 M RMS | Over 1 cm / 1 mm |
| --- | --- | --- | --- | --- | --- | --- |
| 300 | 0.6 mm | 2.2e-6 m | 0 / 0 | 5.8 mm | 2.7e-5 m | 0 / 42 |
| 600 | 3.0 mm | 1.4e-5 m | 0 / 3 | 7.7 mm | 4.1e-5 m | 0 / 93 |
| 900 | 4.4 mm | 2.2e-5 m | 0 / 5 | 7.1 mm | 4.8e-5 m | 0 / 153 |
| 1200 | 4.1 mm | 2.5e-5 m | 0 / 9 | 16.8 mm | 6.3e-5 m | 5 / 162 |
| 1500 | 5.7 mm | 4.7e-5 m | 0 / 35 | 18.4 mm | 7.0e-5 m | 8 / 181 |
| 1800 | 4.0 mm | 3.5e-5 m | 0 / 33 | 6.7 mm | 5.6e-5 m | 0 / 195 |

Of 227 742 and 809 887 cells. Among wet cells the median difference is 2e-6 m and the
99.9th percentile 0.25 mm (0.23 M) and 0.56 mm (0.81 M). Speeds differ by under
6e-4 m/s RMS.

Volumes at 1800 s [m³]:

| | 0.23 M before | 0.23 M after | 0.81 M before | 0.81 M after |
| --- | --- | --- | --- | --- |
| Rain | 47 106.365 | 47 106.365 | 1 120 850.887 | 1 120 850.887 |
| Stored | 40 023.519 | 40 024.645 (+2.8e-5) | 974 840.745 | 974 860.236 (+2.0e-5) |
| Infiltrated | 1 984.562 269 | 1 984.562 265 | 93 061.481 99 | 93 061.482 10 |
| Out through the edge | 5 998.284 | 5 997.158 (−1.9e-4) | 52 948.661 | 52 929.169 (−3.7e-4) |
| In at Bukowa | 900.000 | 900.000 | none | none |
| Links, inlet to outlet | 24.185 | 24.194 | 4 314.568 | 4 318.135 |
| Links, back | 0 | 0 | 527.347 | 527.315 |
| Balance | +9.2e-5 | −2.6e-5 | −7.8e-4 | +1.7e-4 |

The balance is rain plus inflow minus outflow, infiltration and storage. It closes to
under a litre before and after. The largest change of any one link is 0.009 m³
(0.23 M) and 0.87 m³ (0.81 M). Repeating the before runs gave the same state bit for
bit.

### Mostly dry: the Bukowa inflow alone

One hour of the inflow on the 0.23 M mesh, no rain. No source list, and no link
moves water, so neither bound runs: 80 681 steps before and after, `h`, `hu`, `hv`
bit-identical at every snapshot, every volume the same, 0.108 against 0.109 ms per
step.

### A strong source on dry ground

A `PolygonSource` over a 12 m square (the lowest ground cell in the middle of the
0.23 M mesh and its neighbours), dry start, clamp mass tracked. This is the case the
bound exists for.

| | 20 m³/s, 10 min before | after | 500 m³/s, 5 min before | after |
| --- | --- | --- | --- | --- |
| Steps | 11 002 | 11 002 | 18 790 | 18 789 |
| Clamp mass [m³] | 0 | 0 | 0 | 0 |
| Stored [m³] | 12 286.685 | 12 286.685 | 150 127.455 73 | 150 127.455 83 |
| Balance, of stored | −1.14e-7 | −1.14e-7 | −1.13e-7 | −1.14e-7 |
| State | | bit-identical | | max depth difference 0.57 mm, none over 1 mm |

At 20 m³/s the flux bound of the spreading front sets every step in both, and the
source bound never binds. At 500 m³/s (3.5 m/s of depth on the square) it does, the
states differ slightly, and no cell is driven below zero in either.

### MUSCL

The 0.23 M rain run with `reconstruction="muscl"`: 70 623 → 48 702 steps (1.45x
fewer), 129.6 → 98.0 s (1.32x). Stored 40 009.826 → 40 014.314 m³ (+1.1e-4), out
through the edge −7.5e-4, balance +5e-5 → +8e-7 m³.

Local differences are larger than at first order: up to 0.02 to 0.03 m until 600 s,
then up to 0.24 to 0.32 m in single cells, with 36 to 67 cells over 1 cm and about 600
over 1 mm. RMS 1.5e-4 to 1.4e-3 m. They sit in 12 to 18 tiles of 20 m, around a
handful of cells that run fast in both runs: from 900 s on, 5 to 7 cells over 3 m/s
before and 4 to 6 after, peaking at 10.6 m/s before and 13.1 m/s after at 900 s. The
largest depth is the same in both to 1 mm at every snapshot, and all the cells over
1 cm together differ by 7 to 16 m³.
So the fast, unsteady spots are there before this change, and a different sequence of
steps moves them. They are a property of the MUSCL rain run, not of the bound, and
are not looked into here.

## Tests

On the cluster's RTX 2060, one process per file (`test_gpu_step_parity.py` one per
test), `test_gpu_open_boundaries.py` left out (it coincided with an NVIDIA Xid on
2026-12-09).

After: 778 passed (748 in the 55 files run whole, 30 in `test_gpu_step_parity.py`),
14 skipped (`test_bench_swashes.py`, as on `main`), none failed.

New:

- `test_still_water_below_the_rim_of_a_pit_does_not_hold_the_step_down`
  (`tests/unit/test_gpu_source_bound.py`): 1.5 m of still water in a 2 m pit under
  light rain, 60 s. Before: 2 303 steps, fails. After: passes (the test asks for fewer than 576).
- `test_a_point_source_that_fills_a_pit_over_its_rim_creates_no_clamp_mass`: passes
  before and after.
- `test_cell_row_steps_gives_each_entry_its_own_step_then_the_neighbours`
  (`tests/unit/test_mesh_blocks.py`).

`just check`: the dev image is not built on the machine this was written on, so
`just up` fails there. `ruff check`, `ruff format --check`, `pyright` and `pymarkdown`
were run with the same arguments from the solver's own environment, and `pytest` on
the cluster as above.

## Gate suite

`inundation.bench.report`, the whole suite, on the cluster's RTX 2060, before then
after. The same verdict for every case, at first order and with MUSCL.

| Suite | Before | After | Metrics |
| --- | --- | --- | --- |
| `dambreak` (2 cases) | pass | pass | identical, 1 001 steps each |
| `radial_dambreak` | pass | pass | identical, 175 steps |
| `parabolic_bowl` | pass | pass | identical, 4 648 steps |
| `disconnected_water_body`, first order and MUSCL (8 cases) | pass | pass | identical |
| `dambreak_building` 6A first order | fail | fail | identical (the known gate of effort 40) |
| `dambreak_building` 6A MUSCL, 6B both | pass | pass | identical |
| `flood_propagation` | pass | pass | identical, 76 221 steps |
| `floodplain_depressions` | pass | pass | 112 550 → 112 549 steps; point depths to 2e-7 m; volume drift 2.32e-9 → 2.30e-9 |
| `momentum_obstruction` | pass | pass | 4 130 steps; point depths to 2e-7 m; volume drift 2.7e-8 → 2.6e-8 |
| `valley_flooding`, first order (9 cases) | pass | pass | 105 729 → 105 725 steps; peak depths to 8e-7 m, peak speeds to 2e-5 m/s; volume error 2.50e-8 → 2.56e-8 |
| `valley_flooding`, MUSCL (9 cases) | pass | pass | 106 559 → 106 549 steps; peak depths to 2.2e-5 m, peak speeds to 1e-4 m/s, final depths to 5.2e-5 m; volume error 2.61e-8 → 2.55e-8 |
| `open_boundary` | error | error | no verdict on this card, see below |
| `swashes` | error | error | SWASHES is not installed (as since 2026-12-03) |

- The four suites whose metrics move are the four that feed the solver through a
  source. `flood_propagation` has one too, and its flux bound sets every step.
- `open_boundary` aborts on the NVIDIA cards before and after: the harness opens many
  Vulkan instances in one process, and the loader ends with
  `vkEnumeratePhysicalDevices: Invalid instance` (the per-process limit the unit tests
  avoid by running one process per file). Its cases have no source and no link, so
  neither changed kernel runs in them.
- The cluster image has no matplotlib or pillow, which every harness needs for its
  animation. They were installed at job start without their dependencies: with them,
  pip puts a second numpy on the path and the solver's check of its compensated
  arithmetic fails.
- The gate suite takes 17 min per tree on the RTX 2060.

## Side findings

Recorded from the diagnostic, not acted on.

- **Small cells.** No handful of slivers holds dt. With the flux bound setting dt,
  raising every cell to an area over perimeter of at least 0.2 m (1.6 % of the cells)
  gains 1.05x on the 0.23 M mesh, and at least 0.3 m (3.1 %) gains 1.58x. On the
  0.81 M mesh at least 0.5 m (6 %) gains 1.36x. A minimum-size rule in pavé helps
  only if it moves several percent of the cells.
- **Local time stepping.** The ceiling at 1800 s, as an ideal count with no
  overheads: 7.3x fewer cell updates with power-of-two levels up to 8x, 13 to 14x
  with levels unbounded, on both meshes. Not planned.
- **MUSCL under rain** has a few cells at 6 to 13 m/s on the 0.23 M mesh (above).

## Files

- `inundation/vulkan/shaders/resident.py`: the loops of `SOURCE_RESIDENT_GLSL` and
  `_LINK_BOUND_MAIN`; the source kernel's bindings.
- `inundation/mesh/blocks.py`: `cell_row_steps`.
- `inundation/vulkan/gpu_resident_batch.py`: `t_cell_row` replaces `t_cell_len` and
  takes the source kernel's binding 26.
- `tests/unit/test_gpu_source_bound.py`, `tests/unit/test_mesh_blocks.py`.
