# Infiltration — Results

**Status: implemented, not committed.**
`gpu_resident_batch` takes water out of every cell with an `infiltration_mm_h` rate in
the mesh file. The design is in [plan.md](plan.md). All figures are from MoltenVK on the
local machine, on the working tree over `f7d6fee`, which also holds
[effort 35](../35-culvert-links/results.md).

## What was built

- `INFILTRATION_RESIDENT_GLSL` in `inundation/vulkan/shaders/resident.py`, dispatched
  after the source kernel and before the link kernels; `set_infiltration` and
  `download_infiltrated` on `SWESolverGpuResidentBatch`.
- `load_mesh_infiltration` in `inundation/mesh/loader.py`: the column in file order,
  empties as zero, building cells set to zero and counted, a negative or infinite value
  refused with its row.
- `WorkflowConfig.use_infiltration`; `WorkflowResult.infiltrated_m3`,
  `infiltrated_snapshots_m3`, `infiltrated_depth_m`; a `[prepare] infiltration:` log line.
- Constants in `tuning.py`: `INFILTRATION_COLUMN`, `MM_PER_HOUR`,
  `INFILTRATION_BACKENDS`.
- `infiltration_step` in `tests/unit/_cpu_step.py`: the kernel in float64.

The rule is a constant rate: a cell loses `rate x dt` or all it holds, whichever is
smaller, for as long as it holds any water, during the rain and after it. No capped
total and no Green-Ampt; the cap is the next step (plan.md).

Nothing was added to the geometry cache or its key: the key hashes the mesh file, so a
changed column is already another key (`test_a_changed_column_changes_the_geometry_cache_key`).

## Tests

`tests/unit/test_infiltration.py`, 13 tests, no GPU: the column read in file order with
empties as zero; the rates reaching the solver in its own cell order (ids and rows
shuffled); a negative and an infinite rate refused with the row; building cells zeroed
and counted; the switch; a column of zeros handing the solver nothing; the other
backends refusing a rate; the log line; the cache key;
the float64 reference on hand numbers.

`tests/unit/test_gpu_infiltration.py`, 13 tests on the device:

| what | result |
|---|---|
| a flat wet basin, one step | every cell with a rate loses `rate x dt` to 1e-6, the others nothing |
| the same over 64 steps | the tally is `rate x time` on the eight cells to 1e-6; stored plus tally is the start to 2e-7 |
| a basin run dry | depth and momentum exactly zero, the whole start volume in the tally, clamp mass zero |
| a cell holding less than a step takes | emptied to exactly zero, tally no more than it held |
| rain at 30 mm/h under a rate of 60 | every snapshot exactly dry; infiltrated equals the rain to 1e-6 |
| rain above the rate, and rain then none over two phases | stored and infiltrated match the rates; the balance gap is under 1e-6 of the rain; the series is cumulative across the resume |
| GPU against the float64 reference, 8 steps, alone and with a link in the mesh | depth to 2e-6 m, momentum to 2e-5, the per-cell tally to 2e-6 m; the case has cells emptied in a step |
| water leaves with its velocity | the speed after a step equals the speed without the loss to 1e-5 |
| a cell left under `dry_tol` | keeps water and no momentum |
| no rate | a mesh with a column of zeros, and one with rates and the switch off, are bit-identical to the mesh without the column; the rates do change the bits |
| building cells | keep their water |
| repeat runs | bit-identical in state and tally, on a new solver and on the same one |

A mutation check broke the kernel and its wiring fifteen ways (never emptying, momentum
kept, the tally skipped or wrong, twice the rate, the kernel after the links, the tally
not reset, rates in file order or through the inverse permutation, buildings
infiltrating, the switch ignored, the unit wrong). Fourteen failed a test at once. The
fifteenth, momentum kept in a cell left under `dry_tol`, passed all 26 tests, so the test
of that case was added and it fails with it.

## The storm runs

Wuppertal-Cronenberg, 90 mm in one hour as block rain and one hour more, on pavé's
`infil1m_r025` mesh (1 m, thin cells merged, roughness per land-use class,
`infiltration_mm_h` on the classes pavé's table takes as vegetated). Links off. Roof rain
goes to the ground cells within 2 m of the roof. Outputs, drivers and analysis scripts:
`~/.cache/deceris/starkregen/wuppertal-cronenberg/run1m/`.

### The whole window

3 620 110 cells, the window's edge open. Pond 1 behind the old railway embankment, over
a fixed footprint of 13 973 m²:

| | volume at 1 h | volume at 2 h | largest volume | largest level | largest depth |
|---|---|---|---|---|---|
| no infiltration | 53 300 m³ | 53 485 m³ | 58 802 m³ | 182.04 m | 10.20 m |
| 15 mm/h | 45 170 m³ | 53 163 m³ | 55 696 m³ | 181.82 m | 9.98 m |
| 30 mm/h | 37 051 m³ | 50 245 m³ | 50 306 m³ | 181.40 m | 9.56 m |
| city of Wuppertal | | | 43 869 m³ | 180.88 m | 9.48 m |
| state map | | | 42 957 m³ | 180.81 m | 9.41 m |
| our 2 m mesh, no infiltration | | | 58 440 m³ | 182.02 m | 10.03 m |

**Pond 1 stays high at 30 mm/h.** Without infiltration the 1 m mesh gives the 2 m
mesh's pond: it peaks at 4 200 s, overtops the embankment and settles at 181.65 m. At
15 mm/h it still overtops. At 30 mm/h it no longer does, is still rising slowly at 2 h,
and holds 6 400 m³ more than the city: infiltration on this list of classes closes 57 %
of the gap at its upper rate. The pond does not land between the two rates.

Over the window the picture is the reverse: the sum of largest depths over ground pixels
is 163 491 m³ without infiltration, 154 935 m³ at 15 mm/h and 145 131 m³ at 30 mm/h,
against the city's 156 222 m³ and the state map's 147 383 m³. So 15 mm/h matches the
city over the window and 30 mm/h undershoots it, while pond 1 is still too full. The
loss the pond's catchment needs is larger than the loss the window as a whole needs.
That catchment is at least 91 ha (the 75 ha of the terrain flood and pond 5's 16 ha,
which overflows into it) and 47 % of the terrain part is not vegetated by pavé's list:
housing, streets, roofs. The city's model has a sewer there and these runs have none.

Our depth minus the city's over ground pixels: within 5 cm on 95.7 %, 95.8 % and 95.9 %
of them; mean +0.2 cm, -0.03 cm and -0.3 cm. Deeper than 10 cm: ours 16.8, 16.1 and
15.4 ha against the city's 14.2 ha, with 87 %, 85 % and 83 % of the city's area wet in
ours too.

The other four ponds, largest volume:

| | no infiltration | 15 mm/h | 30 mm/h | city | state map |
|---|---|---|---|---|---|
| 2 (369306, 5674069) | 834 m³ | 834 m³ | 833 m³ | 238 m³ | 550 m³ |
| 3 (369345, 5673975) | 1 939 m³ | 1 939 m³ | 1 939 m³ | 1 343 m³ | 1 744 m³ |
| 4 (368546, 5673262) | 420 m³ | 178 m³ | 153 m³ | 221 m³ | 526 m³ |
| 5 (368939, 5673651) | 1 558 m³ | 1 498 m³ | 1 433 m³ | 1 385 m³ | 1 532 m³ |

Ponds 2 and 3 stand against buildings in built-up ground with no vegetated cell above
them, so infiltration does not touch them.

| | rain | infiltrated | of it after the rain | stored at 2 h | left the window | gap | steps | wall |
|---|---|---|---|---|---|---|---|---|
| no infiltration | 360 000 m³ | 0 | | 88 111 m³ | 271 889 m³ | -0.020 m³ | 316 839 | 5 984 s |
| 15 mm/h | 360 000 m³ | 45 675 m³ (12.7 %) | 8 438 m³ | 86 236 m³ | 228 088 m³ | -0.014 m³ | 311 329 | 5 647 s |
| 30 mm/h | 360 000 m³ | 86 940 m³ (24.1 %) | 12 465 m³ | 81 880 m³ | 191 180 m³ | -0.015 m³ | 303 365 | 5 458 s |

About a sixth of the infiltrated volume left after the rain stopped: the part a capped
total would reduce.

The mean time step is 0.023 s and is set by 1 m cells in deep water, estimated from the
frames with the solver's wave-speed bound and matching the logged step: a pit under
3.4 m at E 368502.5 N 5674488.5 at 600 s, a cell under 6.6 m at E 369142.5 N 5673650.5
until about 1 800 s, and from 2 400 s the floor of pond 1 (E 368664.5 N 5673303.5 and
E 368668.5 N 5673300.5, up to 10.06 m of water, 0.020 s). On the earlier `infil1m` mesh
thin cells along walls (area over perimeter 0.058 m) held the step at 0.011 s by 650 s
and cost three times the steps.

### Pond 1's terrain catchment, cut out of the mesh: not the pond's real inflow

Three runs on a cut of the mesh: the pond's terrain catchment by a priority flood of the
bed (75.5 ha) grown by 5 m, plus everything within 80 m of the pond; 703 921 cells, every
outer edge open.

| | pond 1 at 1 h | at 2 h | level at 2 h | infiltrated | of it after the rain | steps | wall |
|---|---|---|---|---|---|---|---|
| no infiltration | 36 512 m³ | 49 515 m³ | 181.35 m | 0 | | 302 238 | 3 359 s |
| 15 mm/h | 31 159 m³ | 42 335 m³ | 180.76 m | 7 874 m³ (10.7 % of 73 474 m³ of rain) | 1 517 m³ | 294 608 | 3 246 s |
| 30 mm/h | 25 835 m³ | 35 660 m³ | 180.15 m | 15 087 m³ (20.5 %) | 2 373 m³ | 286 718 | 3 156 s |

**These pond volumes are not the real pond's.** The whole-window run holds 9 300 m³
more at its peak without infiltration than the cut does at 2 h. In it a net 21 000 m³ crosses the cut's
outline inwards at pond 5 (E 368950..369000, N 5673600..5673650): pond 5 fills and
overflows towards pond 1, while the terrain flood routes that overflow elsewhere, so the
cut left pond 5's catchment (16 ha) out and drained its water through the open boundary.
The run at 15 mm/h sits on the references' level (180.76 m against 180.88 and 180.81 m),
and that agreement is on a domain missing a fifth of its inflow: it says nothing about
the real pond.

What the three runs do show, because they share one domain: the balance closes to
0.003 m³ with infiltration on real terrain; about a sixth of the infiltrated volume
left after the rain stopped, which is the part a capped total would reduce; and the pond
lost more inflow (28 % at 30 mm/h) than the rain-hour loss on its vegetated ground alone
(18 %), because water running over vegetated ground on its way down keeps losing.

The time step (mean 0.024 s) is set by 1 m cells in deep water: until about 2 400 s a
cell under 6.7 m at E 369142.5 N 5673650.5, afterwards the floor of pond 1 under 9.4 m
(estimated from the frames with the solver's wave-speed bound; it matches the logged
step).

An earlier cut on the `infil1m` mesh selected cells by the pixels they cover and dropped
the thin cells along walls; water drained through the holes and that run was discarded.

## Known limits

- **Constant rate.** A pond on vegetated ground loses water at the full rate for the
  whole run. The storm results report the volume at the end of the rain and at the end
  of the run so that the part a cap would stop can be read off.
- **One backend.** `baseline` and `fixed_dt_batch_barrier` refuse a mesh with a rate.
- **A geometry cache artifact without `mesh_source`** has no column to read and runs
  without infiltration; the log says so.
