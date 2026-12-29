# 70 — EA Test 7: River Severn at Upton, fully 2D — Results

**Status: done; the hard gates pass, the floodplains' end state and extent fall inside
the packages' range, and the river runs 1.4 to 3.6 m too high.** Four sets of 72 h runs
on 2026-12-23: GPU-resident batch solver, deterministic, on this Mac with MoltenVK, each
set alone under the shared GPU lock. The reported set is set 4. Setup and the rules
fixed before the first full run: [plan.md](plan.md). Harness:
[`inundation/bench/river_floodplain.md`](../../../inundation/bench/river_floodplain.md).

## 1. What was run

Every run is the full 72 h event (259 200 s), 300 s phases, CFL as the harness default.
`dx20` is the specification's grid. `dx10` and `dx20-muscl` are one-factor sensitivity
runs. Each set ran the three cases one after another, with two bit-identical 20 m runs.

| Set | Change from the previous set | dx20 | dx10 | dx20-muscl |
| --- | --- | --- | --- | --- |
| 1 | first full runs; rating at the full step | 22 417 cells, 653 815 steps, 390 s | 86 828, 1 330 118, 792 s | 22 417, 661 469, 464 s |
| 2 | rating at the half step (section 3) | 22 417, 653 812, 385 s | 86 828, 1 328 799, 790 s | 22 417, 661 466, 407 s |
| 3 | river geometry: centreline snapped onto the LiDAR gap, thalweg-paired sections, thalweg strip (section 4) | 22 432, 710 245, 364 s | 87 041, 1 386 857, 767 s | 22 432, 694 334, 411 s |
| 4 | the snap capped (gap length and shift), the sections' middles snapped too, section gauges read at the thalweg cell | 22 415, 704 926, 351 s | 86 990, 1 351 796, 795 s | 22 415, 692 192, 468 s |

Before set 1, two 1 h plumbing runs and one earlier 72 h dx20 run (and one dx20-muscl run)
on the first geometry. After set 2, one 1 h run checked the new grid.
Set 4's first attempt died at t = 226 200 s in its first case with "the device no longer
runs submitted work". It was re-run once, as the GPU rule says, and passed. The numbers
below are from the re-run.

For scale: HEC-RAS 2D Full equations took 12 min 25 s at 20 m (RD-51 Table 9, p. 72),
on other hardware. This solver took 5.9 min at 20 m and 13.3 min at 10 m.

The grid at 20 m has 270 x 740 cells: 22 415 active, 5 273 river, 11 inflow and 10
outlet faces. At 10 m: 535 x 1473, 86 990 active, 18 544 river, 14 and 14 faces.

## 2. Hard gates: all pass in every set

| Run (set 4) | Volume balance | Clamp | Min depth | Repeat |
| --- | --- | --- | --- | --- |
| dx20 | 3.5e-8 | 0 | 0 | 2 runs bit-identical |
| dx10 | 2.6e-8 | 0 | 0 | – |
| dx20-muscl | 4.8e-8 | 0 | 0 | – |

The gate is 1e-5. Sets 1 to 3 range from 2.2e-8 to 4.9e-8, with no clamp and no negative
depth. The outlet passes 79.4, 81.8 and 81.2 Mm³ in 72 h. Pool Brook carries 1.11 Mm³
river to floodplain and 0.27 Mm³ back at 20 m, and 0.48 and 0.45 Mm³ at 10 m.

## 3. The rating: imposed from the harness, half step

The solver has no stage-discharge boundary. The harness updates a `Stage` outlet every
300 s phase from the outflow measured over the phase before (plan.md). The first set
moved the stage the full way to the rating's level each phase. At 20 m that held, but at
10 m it oscillated from 17 to 27 h: largest gap between the outlet level and the
rating's level after the first 6 h, 2.74 m. The loop gain is above the stability limit
of a full step (about 1.2 against 1). Half a step each phase (`RATING_RELAXATION = 0.5`)
removed it:

| Largest gap to the rating after 6 h | dx20 | dx10 | dx20-muscl |
| --- | --- | --- | --- |
| set 1, full step | 0.15 m | 2.74 m | 0.12 m |
| set 2, half step | 0.24 m | 0.18 m | 0.19 m |
| set 4, half step | 0.12 m | 0.17 m | 0.16 m |

The rms gap over 72 h in set 4 is 0.065, 0.074 and 0.069 m. The largest gap, 0.9 to
1.3 m, falls in the first 6 h, while the 9.8 m initial level drains down to the rating.
The half step leaves the 20 m results as they were: the 20 m river profile is set 1's to
within 1 cm. `rating-<run>.png` plots level against discharge at the outlet.

A rating boundary in the solver is therefore not needed for this test, and no Deferred
row is written for it. The cost is the lag of about two phases (plan.md).

## 4. The river levels

### 4.1 The data reproduce the packages' river

`standard_step` runs a steady 1D energy balance on the same 42 sections, the rating at
M054 and n 0.028, at the final inflow of 200 m³/s. It gives M015 9.93, M025 9.29, M035
8.66 and M045 7.75 m. Each of these falls inside the packages' 40 h band: 9.90-10.05,
9.25-9.45, 8.62-8.78, 7.70-7.88. The data, the rating and the roughness are therefore
read right, and at 40 h the packages' river is close to steady at that flow.
`river-profile.png` plots this 1D line under each run's peak and final 2D profile.

### 4.2 Geometry: what was found and fixed

Set 1's 20 m river ended 2 to 3.6 m above the 1D line. A scan of the flow area at 10.5 m
along the grid found three chokes, at 130 to 180 m² against a median of 293 m²: at the
M013 head, M024-M025 and M040-M041. The causes:

- the Catmull-Rom centreline through the sections' middles cut 50 m inside the bend at
  M024-M025, so the floodplain DEM overwrote half the channel there;
- blending sections point by point paired one section's thalweg with the next one's bank;
- where the deep thread was one cell wide and ran diagonally, no face had a deep path,
  because a face takes the higher bed of its two cells.

Set 3 snapped the centreline onto the middle of the gap that the 1 m LiDAR leaves over
the water, resampled each section bank top - thalweg - bank top, and burned a strip one
cell wide along the thalweg. The snap then ran into the marina between M044 and M045
and bent the channel into a hook there (M045's end level +3.12 m against the 1D
line, +2.10 in set 2). Set 4 caps the gap at 1.5 bank widths long, and its middle at
0.6 widths from the curve. It snaps the sections' own middles with the line, by up to
33 m (M040), so the channel stays on the LiDAR channel through each section. The grid's
mean flow area per reach against the sections' at 10.5 m is now 1.09 (median; 0.95 to
1.30) at 20 m and 0.98 (0.88 to 1.02) at 10 m.

### 4.3 The fixed geometry did not lower the levels

Final 2D level minus the 1D steady level, over the 42 sections (upper: M013-M033,
lower: M034-M054):

| Set | Run | Mean | Upper half | Lower half | M054 |
| --- | --- | --- | --- | --- | --- |
| 2 | dx20 | 2.84 m | 3.47 | 2.21 | +0.26 |
| 2 | dx10 | 1.56 | 1.95 | 1.17 | +0.06 |
| 2 | dx20-muscl | 2.40 | 3.06 | 1.75 | +0.22 |
| 3 | dx20 | 3.27 | 3.69 | 2.84 | +0.53 |
| 3 | dx10 | 2.21 | 2.52 | 1.90 | +0.13 |
| 3 | dx20-muscl | 2.46 | 2.85 | 2.06 | +0.35 |
| 4 | dx20 | 2.93 | 3.35 | 2.51 | +0.41 |
| 4 | dx10 | 1.76 | 2.10 | 1.43 | +0.10 |
| 4 | dx20-muscl | 2.36 | 2.75 | 1.98 | +0.32 |

From set 2 to set 4 the mean moved −0.04 to +0.2 m: the lower half rose 0.2 to 0.3 m in
every run, and the upper half fell 0.1 to 0.3 m at 20 m and rose 0.15 m at 10 m. Set 4 is kept as the reported geometry because its channel lies where the LiDAR
shows the water and holds the sections' area, not because it scores better. At 72 h the
floodplains are still draining into the river, so part of the excess at the end is
flow above 200 m³/s (M054 sits 0.1 to 0.4 m above the rating's 200 m³/s level). That
does not explain 2 to 3 m upstream.

The excess follows the grid instead: 20 m to 10 m takes off 1.2 m on average, and MUSCL
at 20 m about 0.5 m. The channel is 50 to 110 m wide, so 2.5 to 5.5 cells at 20 m, and it
runs diagonally across the grid in long stretches. A regular grid without subgrid
terrain has to carry it as a staircase of cells, each face at the higher bed of its two
cells. RD-51 plots HEC-RAS's river at the "one-dimensional cross section locations"
(§8.9.1, p. 73) and does not say whether its river ran in 1D or 2D. It credits its
subgrid property tables per cell and per face for getting the same floodplain levels at
40 m as at 20 m (p. 72). So HEC-RAS is no evidence that a fully 2D 20 m river can match.
The remedy changes the solver, or adds a 1D river, so it is written up under Deferred in
[decisions-for-review.md](../55-benchmark-survey/decisions-for-review.md).

## 5. Levels against the packages and HEC-RAS (report-only)

The bands were written before the first 72 h run (section 7). 42 values per run.

| Run | Inside | Above | Below |
| --- | --- | --- | --- |
| dx20 | 12 | 30 | 0 |
| dx10 | 15 | 27 | 0 |
| dx20-muscl | 14 | 28 | 0 |

The river sections (envelope of six packages from SC120002 Figs 4.32-4.33, pp. 84-85;
HEC-RAS 2D from RD-51 Figs 104-107, pp. 73-74, ±0.03 m):

| Value | Envelope | HEC-RAS | dx20 | dx10 | dx20-muscl |
| --- | --- | --- | --- | --- | --- |
| M015 peak | 14.50-14.82 | 14.85 | 18.96 | 17.14 | 16.97 |
| M025 peak | 13.24-13.55 | 13.52 | 14.67 | 14.12 | 14.39 |
| M035 peak | 12.57-12.67 | 12.62 | 14.47 | 13.78 | 14.18 |
| M045 peak | 12.02-12.30 | 12.10 | 13.74 | 12.81 | 13.55 |
| M015 peak time | 9.5-11.0 h | 10.0 h | 10.4 h | 10.3 h | 10.3 h |
| M045 peak time | 15.5-17.0 h | 17.0 h | 19.1 h | 17.5 h | 18.3 h |
| M015 at 40 h | 9.90-10.05 | – | 14.09 | 12.23 | 13.55 |
| M025 at 40 h | 9.25-9.45 | – | 13.25 | 11.72 | 12.88 |
| M035 at 40 h | 8.62-8.78 | – | 12.74 | 11.06 | 12.19 |
| M045 at 40 h | 7.70-7.88 | – | 12.02 | 9.57 | 11.29 |

The floodplain points (SC120002 Figs 4.34-4.36, pp. 86-90, and the text, pp. 95-96;
HEC-RAS RD-51 Figs 108-140, pp. 75-81):

| Value | Band | dx20 | dx10 | dx20-muscl |
| --- | --- | --- | --- | --- |
| P1 peak | 13.56 | 14.70 | 14.15 | 14.42 |
| P1 final | 12.13 | 12.64 | 12.25 | 12.27 |
| P2 peak | 13.18-13.39 | 14.64 | 14.06 | 14.35 |
| P3-P6 peaks | 13.0-13.3 | 14.62-14.64 | 14.03-14.05 | 14.32-14.34 |
| P6 at 70 h | 10.85-11.55 | 12.26 | 11.90 | 11.68 |
| P7 final | 12.50 | 12.56 | **12.55** | **12.55** |
| P8 peak | 12.33-12.93 | 14.54 | 13.89 | 14.23 |
| P8 at 70 h | 12.33-12.55 | **12.56** | **12.55** | **12.55** |
| P9 at 40 h | 11.36-12.54 | 12.79 | **12.50** | **12.51** |
| P11 at 40 h | 11.30-11.97 | 12.82 | **11.82** | 12.36 |
| P12, P14, P17 peaks | 12.40-12.61 | 14.42-14.45 | 13.66-13.73 | 14.13-14.16 |
| P12-P17 final | 11.45-11.55 | **11.54** | **11.53** | **11.51** |

Bold is inside with the reading uncertainty. Every peak is high, because the
floodplains fill from a river that runs 1 to 4 m too high. The end state of each
floodplain is set by its spill crest, not by the river, and it lands: FP3 (P12-P17) is
inside at every grid, and FP2 (P7, P8) at 10 m and with MUSCL; at 20 m P7 ends 6 mm over
its band (12.556 m against 12.50 ± 0.05 m). FP1 (P1) ends 0.12 and 0.14 m high at 10 m and
with MUSCL, and 0.5 m high at 20 m. The whole table, with each band's source figure, is in `summary.json` under
`checks` (before effort 72: `report_only`), where each row is now a check or context.

## 6. Final extent (report-only)

The six packages' final-depth maps were read from the JPEG panels of SC120002 Fig 4.39
(p. 93). All 18 output-point markers were found on each panel and fitted with an rms of
0.27 to 0.43 px (about 9.8 m per pixel; SOBEK's panel 9.1 m). The reference is the cells
at least four of the six show wet.

| Value | Band (packages' range) | dx20 | dx10 | dx20-muscl |
| --- | --- | --- | --- | --- |
| FP1 wet area | 0.567-1.171 km² | **1.176** | **1.132** | **1.000** |
| FP2 wet area | 1.286-1.509 km² | **1.392** | **1.441** | **1.391** |
| FP3 wet area | 1.898-2.580 km² | **2.178** | **2.057** | **1.970** |
| CSI against the majority | 0.800-0.913 | **0.814** | **0.843** | **0.838** |

FP1 at 20 m is 5 000 m² over the band's top, inside the 0.03 km² uncertainty. The
packages' own CSI against the majority: InfoWorks ICM 0.908, ISIS 2D 0.800, MIKE FLOOD
0.894, SOBEK 0.906, TUFLOW 0.913, XPSTORM 0.836. `maps-<run>.png` draws the majority
outline over the final depth.

## 7. What was fixed beforehand

- The hard gates and the run layout, in plan.md before any run.
- `benchmark_assets/ea_test7/bands.csv`, written on 2026-12-23 after the two 1 h
  plumbing runs. Two changes were made to it before any 72 h run, and are noted in its
  header: the extent bands were reset to the values the harness's own reader takes
  from Fig 4.39, and the floodplain points' peak and final rows got the 1 cm wet rule.
  No band was changed after a 72 h run. One header comment was corrected after the
  runs, with no value changed: it said RD-51 runs the river in 1D, which RD-51 does not
  state (section 4.3).
- After the first 72 h runs, the harness changed and the bands did not: the rating's
  half step, the river geometry, and the section gauges read at the thalweg cell
  instead of the location point (which can fall on the bank).

## 8. Deviations, as run

| Deviation | Effect seen |
| --- | --- |
| River in 2D on the 20 m grid instead of 1D sections | 1.4 to 3.6 m too high at the end, 0.5 to 4 m at the peaks (section 4) |
| Rating imposed from the measured outflow, half step | within 0.12 to 0.17 m of the rating after 6 h, rms 0.07 m (section 3) |
| Pool Brook outlet bed not lowered | the culvert ran both ways in every run (section 2) |
| Sluice drain one cell wide | not isolated; FP1's end level is 0.12 to 0.5 m high |

## 9. Open

- The river: a 1D river linked to the 2D floodplain, or subgrid face conveyance. Under
  Deferred in [decisions-for-review.md](../55-benchmark-survey/decisions-for-review.md).
  Until then this harness's floodplain end state and extent are its useful
  comparisons, and its river levels measure how far a regular grid is from the channel.
- 5 m was not run: about 350 000 cells and 2.7 million steps, roughly 1.8 h on this
  machine, and the 10 m trend says it would still be high.
- The task took HEC-RAS in RD-51 to have run the river fully 2D. RD-51 does not say
  so (section 4.3). Its river values are used as a reference only, as planned.
