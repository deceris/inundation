# Decaying Infiltration — Results

**Status: implemented, not committed.** `gpu_resident_batch` lets a cell's loss rate fall
from `infiltration_mm_h` toward `infiltration_final_mm_h` as the cell takes water, over
the depth `infiltration_scale_mm`. The design is in [plan.md](plan.md). Figures are from
MoltenVK on the local machine, on the working tree over `f7d6fee`, which also holds
efforts 35 and 36.

## What was built

- The kernel `INFILTRATION_RESIDENT_GLSL` reads four words per listed cell (cell, rate,
  final rate, one over the scale) and, where the final rate is below the rate, uses
  `final + (rate - final) * exp(-taken / scale)` for the step, with `taken` the depth the
  cell has lost so far (the tally effort 36 already kept). No new buffer and no new state.
- `set_infiltration(rate, final=None, scale_m=None)` on `SWESolverGpuResidentBatch`.
- `load_mesh_infiltration_decay` in `inundation/mesh/loader.py`; the reading of an
  optional number column is now one helper used for all three columns.
- `prepare()` hands the solver the two arrays in solver order (mm/h to m/s, mm to m) and
  logs `[prepare] infiltration: N decay, to a to b mm/h over c to d mm`.
  `SWEWorkflow.infiltration_final` and `infiltration_scale_m`.
- Constants `INFILTRATION_FINAL_COLUMN` and `INFILTRATION_SCALE_COLUMN` in `tuning.py`.
- `infiltration_step` in `tests/unit/_cpu_step.py` takes the same rule in float64.

Results, the balance and the geometry cache are unchanged: the tally is still the depth
each cell lost.

## Tests

48 infiltration tests pass: the 27 of effort 36 unchanged, and 21 new.

Host, `tests/unit/test_infiltration.py`, 15 new: a mesh with only the rate does not
decay; the final rate and the scale reach the solver in its cell order and units; an
empty final rate is the rate; a final rate equal to the rate everywhere hands the solver
the constant form; seven refusals, each naming the column and the row; a final rate
without a scale column; a building cell has no final rate; the log line; the float64
reference against the closed form (22.4 mm in the first hour for 30 and 6 mm/h over
30 mm).

GPU, `tests/unit/test_gpu_infiltration.py`, 6 new:

| Test | What it shows |
|---|---|
| A basin kept wet follows the closed form | per cell, uneven rates, final rates and scales, 512 steps: within 0.2 % of `F(t)` |
| A cell wetted again resumes where its soil stands | rain that all infiltrates, a dry spell, rain above the rate: the second rain takes what a soil that already took the first would, within 0.5 %, and a fresh soil would take over 1.3 times as much; the balance closes to 1e-6 |
| Rain below the final rate leaves a decaying cell dry | every snapshot is zero, the tally equals the rain |
| Decaying steps match the reference | a surge, uneven decay, cells that do not decay and a cell that runs dry: depth to 2e-6 m, momentum to 2e-5 m²/s, tally to 2e-6 m |
| A final rate equal to the rate runs bit-identical | the mesh with the two columns equal to the mesh without them, bit for bit; a real decay differs |
| Repeat runs with a decaying rate are bit-identical | |

## Mutation check

14 changes to the new code, each run against the new tests: the kernel ignoring the
decay, decaying the wrong way, decaying to zero, decaying the whole rate; the solver
handing no scale or the rate as the final rate; the scale read in centimetres; the final
rate or the scale not in solver order; a final rate above the rate, a negative one and a
zero scale accepted; a building keeping its final rate; an empty final rate read as zero.
All 14 are caught.

## Checks

`ruff check` and `ruff format --check` clean, `pyright` 0 errors, `mdlint` clean. The
whole test suite was not rerun for this effort; the 48 infiltration tests and the
benchmark report tests were.

## Storm runs

Wuppertal-Cronenberg, 90 mm in one hour and one hour more, whole 2 km window on
`infil1m_r025` (3 620 110 cells), links off, with the roughness adopted after the
roughness test (forest 17, built-up ground 25). The meshes are pavé's: initial rate
30 mm/h on vegetated ground, final rate the soil map's saturated conductivity (4.5 to
7.5 mm/h), and the scale from the soil map's air capacity, once over the top 4 dm
(4.7 to 10 mm) and once over the rooting depth (13 to 110 mm). The wet valley-floor
soils are treated like the others. The constant 15 mm/h run on the same roughness is
the comparison.

| | Constant 15 mm/h | Decaying, top 4 dm | Decaying, rooting depth | City | State |
|---|---|---|---|---|---|
| Infiltrated | 45 537 m³ (12.6 %) | 43 403 m³ (12.1 %) | 72 911 m³ (20.3 %) | | |
| Of it while it rained | 37 237 m³ | 37 431 m³ | 62 866 m³ | | |
| Of it after the rain | 8 299 m³ | 5 972 m³ | 10 045 m³ | | |
| Left the window | 228 950 m³ | 230 607 m³ | 202 616 m³ | | |
| Stored at 2 h | 85 513 m³ | 85 990 m³ | 84 473 m³ | | |
| Balance gap | -0.015 m³ | -0.014 m³ | -0.013 m³ | | |
| Pond 1 at 1 h | 45 931 m³ | 45 496 m³ | 39 917 m³ | | |
| Pond 1 at 2 h | 52 998 m³ | 53 087 m³ | 52 473 m³ | | |
| Pond 1, largest | 55 637 m³ | 55 730 m³ | 52 717 m³ | 43 869 m³ | 42 957 m³ |
| Pond 2, largest | 737 m³ | 737 m³ | 736 m³ | 238 m³ | 550 m³ |
| Pond 3, largest | 1 964 m³ | 1 964 m³ | 1 964 m³ | 1 343 m³ | 1 744 m³ |
| Pond 4, largest | 172 m³ | 179 m³ | 160 m³ | 221 m³ | 526 m³ |
| Pond 5, largest | 1 480 m³ | 1 498 m³ | 1 448 m³ | 1 385 m³ | 1 532 m³ |
| Window, sum of largest depths | 150 629 m³ | 151 958 m³ | 145 674 m³ | 156 222 m³ | 147 383 m³ |
| Area deeper than 10 cm | 15.3 ha | 15.4 ha | 14.9 ha | 14.2 ha | |
| Steps | 313 685 | 313 150 | 307 946 | | |

What the runs show:

- With the storage of the top 4 dm the rule takes what the constant 15 mm/h took while
  it rained (37 431 against 37 237 m³) and 28 % less afterwards. The ponds are the same
  within 100 m³ at pond 1. A rule resting on the soil map's own final rate and storage
  reproduces the constant that had been chosen to match the city's total.
- With the storage of the rooting depth the rate hardly falls within the storm and the
  run sits between the constant 15 and 30 mm/h runs of effort 36: 20 % of the rain
  infiltrates, pond 1 is 3 000 m³ lower at its largest and still 8 800 m³ above the
  city's. The window's sum of largest depths falls 7 % below the city's.
- Neither moves pond 1 to the references, and ponds 2 and 3 do not move at all. The
  excess there lies below sealed ground, which no rule on vegetated ground reaches.

The wall times of these runs (7 252 and 7 657 s against 5 666 s for the constant run)
are not a cost of the decay: benchmark suites used the same GPU during both.

## Known limits

- The storm runs compare with another model's map, not with measurements, and the
  initial rate of 30 mm/h is an assumption.
- The initial rate and which soil storage sets the scale are assumptions the soil map
  does not settle (plan.md, "Values for the storm run").
- With a final rate of zero the rate never reaches zero; a hard cap is still separate.
- The rate of a step is evaluated at the step's start. Where one step takes a large part
  of the scale (rate times step near the scale) that is a first-order error; in a storm
  run the ratio is about one in a million.
- `gpu_resident_batch` only, as effort 36.
