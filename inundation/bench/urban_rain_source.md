# Urban rain and point-source benchmark (EA Test 8A)

UK Environment Agency "Benchmarking the latest generation of 2D hydraulic modelling
packages" (Néelz and Pender, 2013), **Test 8A, rainfall and point source in an urban
area**, run from the published May-2010 dataset. Harness:
[urban_rain_source.py](urban_rain_source.py). Effort:
[docs/implementation/58-ea-test8/](../../../docs/implementation/58-ea-test8/).

## What it validates

Rain on the grid and a point inflow over real 0.5 m LiDAR of Cockenzie Street, Glasgow,
modelled at 2 m: very shallow flow along roads, two roughness classes, ponding in the
low streets, and the 5 h settling of the pond.

## Dataset

Not in git (no licence stated). `just benchmark-data ea-test8` downloads
`Test8A_dataset_2010.zip` from Zenodo record 15256842, checks its SHA-256 against
`benchmark_assets/_external/manifest.json` and unpacks it to
`benchmark_assets/_external/ea-test8/Test8A dataset 2010/` (`--dataset-dir` to override).
Without it the harness exits with code 2 and a one-line hint; its data tests skip.

| File | Use |
| --- | --- |
| `Test8DEM.asc` | 1931 × 803 raster at 0.5 m, bare earth |
| `Test8RoadPavement.asc` | 1 on roads and pavements, no data elsewhere |
| `Test8A-rainfall.csv` | 400 mm/h from minute 1 to minute 4 |
| `Test8A-point-inflow.csv` | bell from minute 20 to 55, 5 m³/s at the top, 4 291.9 m³ |
| `Test8A-inflow-location.csv` | the source point |
| `Test8Output.csv` | nine output points |

## Setup

| Parameter | Value | Meaning |
| --- | --- | --- |
| Grid | 2 m, 95 719 cells, 0.383 km² | mean of 16 pixels; a cell with a pixel of no data is left out |
| Manning `n` | 0.02 on 14 745 cells, 0.05 elsewhere | road when at least half the pixels are |
| Rain | 20 mm on every cell, 7 657.5 m³ | specification |
| Point source | 4 291.9 m³ over the cells within 1.5 m of the point (two) | specification |
| Initial state, boundaries | dry, closed | specification |
| End, output | 18 000 s, every 30 s | specification |

Both tables have whole-minute breakpoints and run as 60 s phases at mid-phase values,
which holds their volumes exactly. Each output point reads the cell that holds it; all
nine lie on a vertical cell edge and take the cell to the east. Speed is read where at
least 1 cm of water stands.

## Checks

Every comparison is a check that passes or fails, and a failed check fails the benchmark
([72-checks-and-explanations](../../docs/implementation/72-checks-and-explanations/plan.md)).
They are built in `run_checks`, the same list at each order (22 checks a run).

| Check | Limit | Basis |
| --- | --- | --- |
| volume balance | final volume within 1e-6 of what went in | closed boundaries, dry start |
| injected volume | within 1e-6 of rain depth × area + the hydrograph | the published tables |
| depth finite, not negative | min h ≥ 0 | |
| repeat runs | bit-identical | only with `--repeats` of 2 or more; one run is "not checked" |
| 13 ranges of the packages | inside the range | the report's Figures 4.42 and 4.43, read in the survey |
| 5 single HEC-RAS values | within 0.04 m of HEC-RAS | the spread the report states for the packages' peak levels at points 2 and 4 |

The report has no measurement, only the packages' spread. The ranges are in
`benchmark_assets/Test8 envelope/Test8Aenvelope.csv` (tracked: readings of the report's
figures, not Environment Agency data), in the shared band shape of `bench/common.py`.
Eighteen rows: the package envelope at points 1, 2, 3 and 6, with HEC-RAS 2D full momentum
at 2 m (USACE RD-51) as each row's `reference`; HEC-RAS ± 0.04 m at points 2 and 4 where
the report gives no package band but states that spread; and HEC-RAS alone (low = high)
for the final level at point 4, the rain peak and the final level at point 5 and both
peaks at point 6. A single value cannot be a range, so those five are judged by the
distance from HEC-RAS, with the same 0.04 m. The ranges were fixed before the first run;
see the effort's `plan.md`. Points 7 to 9 have no published range or value and are in
`correctness` as numbers only.

Known failure: the peak level at point 2 while the source runs is 28.822 m at both orders
against 28.71 to 28.82 m. No cause is recorded, so the check carries no explanation.

`summary.json` holds the check list under `checks`, the verdict under `passed`, and first
order against MUSCL under `comparison`.

Each run is made at first order and with `scheme="muscl_heun"`
(`--schemes` to choose).

## Running

```sh
just benchmark-data ea-test8
just benchmark-urban-rain --gif
```

Outputs in `--output-dir` (default `.tmp/urban-rain-source-bench`): `summary.json`,
`test8a-levels.png` and `test8a-speeds.png` (bands as grey boxes), a peak-depth map per
scheme and, with `--gif`, depth animations.
