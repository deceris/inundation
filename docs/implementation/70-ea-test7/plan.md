# 70 — EA Test 7: River Severn at Upton, fully 2D — Plan

**Status: done, see [results.md](results.md).** EA SC120002 Test 7 (Néelz and Pender
2013, §4.8, pp. 83-99; specification of May 2010) is a 72 h flood of the River Severn
over three embanked floodplains. The test asks for a 1D river linked to a 2D
floodplain. The solver has no 1D river, so this effort builds the fully 2D variant that
the survey proposed ([rd51.md](../55-benchmark-survey/rd51.md), Test 7, and
[ea-sc120002.md](../55-benchmark-survey/ea-sc120002.md)). The channel is burned into the
grid from the supplied cross-sections, the inflow hydrograph is an inflow boundary,
and the downstream rating is a stage boundary that the harness updates. It is the last
EA test without a harness. Harness:
[`inundation/bench/river_floodplain.md`](../../../inundation/bench/river_floodplain.md).

## Data routes, checked 2026-12-23

| What | Route | Licence | In git |
| --- | --- | --- | --- |
| Model data: `Test7_dataset_2010.zip` (48 MB) inside `Benchmarking_Model_Data.zip` (52 456 734 bytes, sha256 `388c2789…bc732`), which holds the data of Tests 1 to 7 | GOV.UK publication "Benchmarking the latest generation of 2D hydraulic flood modelling packages", `assets.publishing.service.gov.uk/media/6033a9bbd3bf7f72182e99ca/` | none stated (EA Geomatics LiDAR, EA benchmark package) | no: manifest entry `ea-test7`, `just benchmark-data ea-test7` |
| The packages' results: figures 4.32-4.39 and the text of pp. 83-99 | SC120002 report in `LIT_8570_a3d694.zip`, already pinned as `ea-test6a-lab` | © Environment Agency | no; numbers read into `bands.csv` with figure and page |
| HEC-RAS 2D results | USACE RD-51 (2018), Test 7, Figs 104-140, pp. 73-81; Table 9 p. 72 for run times | US government work | numbers read into `bands.csv` |

The zip pinned for `ea-test6a-lab` holds only the report and the summary PDFs, so it
has no Test 7 data. The GOV.UK data zip is a separate file and has its own entry.

The Test 7 zip has the 1 m DEM (`Test7DEM.asc`, 3000 x 8000), 42 cross-sections
M013-M054 (`Test7-1DXS.txt`, ISIS format) and their locations, the bank and floodplain
breaklines, the floodplain outlines (shapefile), the inflow hydrograph, the rating
(`Test7-DSRatingCurve.csv`, an Excel 97 file despite its name), the Pool Brook culvert
and A4104 bridge sheets (Excel 97), and the 18 output points. The harness reads the
Excel files itself (`read_xls_cells`, a minimal BIFF8 reader).

## The boundaries the solver has

`inundation/workflow.py` and `tuning.py` (`OPEN_WALL` … `OPEN_INFLOW`) give `Wall`,
`FreeOutflow`, `NormalDepth(energy_slope)`, `Stage(level, end_level)` (ramped linearly
over a phase) and `Inflow(discharge, energy_slope)`. They run on the batch backend
only, with deterministic accumulation. Effort 21 left rating curves out. Effort 29
left out a rating over a whole stretch, because the stage would have to be known
stretch-wide at every stage of every step; `NormalDepth` is its local stand-in.

A rating can still be imposed from the harness, with no solver change. The workflow
calls `solver.set_open_conditions` and then `solver.run(..., resume=True)` once per
phase. A wrapper around the solver (`Controller`, the pattern of Malpasset's recorder)
intercepts both calls. Before each phase it reads the cumulative volume out of the
outlet (`download_open_volumes`), takes the mean discharge over the previous phase, and
ramps the outlet stage from where it ended half way to the rating's level for that
discharge (the full step oscillated at 10 m; results section 3). The rating is met
with a lag of about two phases. The inflow rises by at most 44 m³/s per phase (3.3 to
4.3 h), and the rating rises about 0.005 m per m³/s near 500 m³/s. So the lag is worth
up to about 0.4 m at the boundary while the flood rises, less once the river has
smoothed the wave, and less again 20 km upstream. `NormalDepth` was the
alternative: it would have replaced the rating curve with a slope the test does not
give.

## Setup

- **Grid:** regular, 20 m as the specification asks; 10 m as a sensitivity run. One grid
  carries the river and the floodplains.
- **River:** each section trimmed to its bank tops (the highest point each side of the
  thalweg) and resampled at 240 points, half from the left bank top to the thalweg and
  half on to the right bank top, so that blending two sections pairs their thalwegs.
  The centreline from one section's middle to the next is the Catmull-Rom curve through
  the middles, snapped every 20 m onto the middle of the gap that the 1 m LiDAR leaves
  over the water (a gap 15 m to 1.5 bank widths long, its middle at most 0.6 widths
  away), and smoothed. The sections' middles are snapped with the line. Each section's
  points keep their offset (length and angle) from its middle, blended linearly between two sections every dx/4 along the
  centreline. The cell bed is the mean of the samples in it. A strip one cell wide
  along the thalweg is burned in where it is deeper, so that the deep channel is
  4-connected. n 0.028. The channel continues straight for 3 cells past M013 and M054,
  so the open boundaries close a straight end. Results section 4 shows how the
  centreline snap, the thalweg pairing and the strip came in after the first runs.
- **Floodplains:** inside the outer polylines closed by the nearest bank breakline, and
  the strip between FP1 and FP3 at M030/M031; the 1 m DEM mean where it covers half the
  cell, else the nearest river bed; n 0.04.
- **Breaklines:** every cell a bank or floodplain breakline crosses is raised to the
  line's level at the line point nearest its centre. A river cell more than 1 m below
  a bank line is kept and its floodplain neighbours are raised instead, so the line
  cannot dam the channel where it lies a cell off the interpolated channel. The point
  of breakline 7 at (385068.1, 240140.2) is left out, as the EA asked the packages
  (SOBEK's note, App. C p. 181).
- **Openings:** the A4104 opening is the breakline 7 cells within 20 m of the bridge
  point, set to the 11.4 m invert. The sluice is its cell plus a straight drain one cell
  wide to the M030 thalweg, at 10 m, as SOBEK and TUFLOW describe (App. C pp. 181-183).
- **Pool Brook:** a culvert link (`inundation/links.py`): circular, 5 m, 10 m, invert
  6.25 m, n 0.025, entry loss 0.5, no flap; from the nearest river cell to the nearest
  FP3 cell.
- **Elsewhere:** walls (the specification's glass walls).
- **Initial state:** level 9.8 m, at rest. **Inflow:** `Inflow` at the end past M013,
  each 300 s phase at the exact mean of the linear hydrograph, energy slope 1.3e-4.
  **Outlet:** `Stage` past M054, updated as above.
- **Run:** 72 h, first order, batch backend, deterministic. The 22 output locations are
  sampled every 60 s.

## Fixed before the first full run

- **Hard gates:** volume `|V_end − V_0 − (in − out) − clamp| / (V_0 + inflow) ≤ 1e-5`;
  depth finite and not negative; two 20 m runs bit-identical.
- **Report-only bands** (`benchmark_assets/ea_test7/bands.csv`, written 2026-12-23
  after two 1 h plumbing runs, before the first 72 h run):
  - each band is the envelope of InfoWorks ICM, ISIS 2D, MIKE FLOOD, SOBEK, TUFLOW and
    XPSTORM, read from SC120002 Figs 4.32-4.36 (pp. 84-90) at about 110 px per metre
    (300 dpi), reading uncertainty 0.05 m and 0.5 h. ISIS Fast is left out, as the
    report leaves it out;
  - where the report gives a value in its text instead of a plot (P1 final, P3-P5
    peaks, P7 final, FP3 finals, pp. 95-96), the band is that value;
  - the reference is HEC-RAS 2D full equations at 20 m, RD-51 Figs 104-140, read at
    150 dpi, uncertainty 0.03 m. Its plots end at about 42 h;
  - the final extent: the wet area of FP1, FP2 and FP3 at 72 h and the critical
    success index against the cells at least four of the six packages show wet. Both
    come from the packages' final-depth maps in Fig 4.39 (p. 93), read by
    `read_extent_maps`. The bands are the six packages' range: FP1 0.567-1.171 km², FP2
    1.286-1.509, FP3 1.898-2.580, CSI 0.800-0.913.
- **Rules:** a floodplain point's peak and final level count only while it is at least
  1 cm deep; a section's level is that of its thalweg cell (first the cell holding its location
  point; results section 7); a cell
  is wet at 1 cm.

## Deviations from the test, and their expected effect

| Deviation | Why | Expected effect |
| --- | --- | --- |
| River in 2D at the grid size instead of 1D sections | no 1D solver | A channel 50-110 m wide is 2.5-5.5 cells at 20 m and runs diagonally across the grid in places. Expect conveyance lost to the staircase, so higher river levels than the 1D packages; less at 10 m |
| Rating from the measured outflow of the previous phase | no rating boundary | lag of about two 300 s phases: up to about 0.4 m at M054 on the rising limb, centimetres elsewhere |
| Pool Brook outlet bed not lowered to 6.0 m (SOBEK did) | the specification gives the culvert, not the outlet bed | the culvert can run in both directions only when the FP3 cell is wet |
| Sluice drain one cell wide (20 m at dx 20, 10 m at dx 10) | grid | more conveyance through the sluice at 20 m |

## Deliverables

- `inundation/bench/river_floodplain.py` with its `.md`,
  `tests/unit/test_bench_river_floodplain.py` (CPU), `just benchmark-river-floodplain`,
  and the `river_floodplain` suite in `report.py` (`--gif`: depth over the floodplains
  every 30 min);
- manifest entry `ea-test7`, `benchmark_assets/ea_test7/bands.csv`;
- `write_mesh_parquet(..., ids=)` in `bench/common.py`: the culvert link needs the
  mesh's `id` column;
- this plan and [results.md](results.md).
