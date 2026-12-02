# Valley-flooding benchmark (EA Test 5)

UK Environment Agency "Benchmarking the latest generation of 2D hydraulic modelling
packages" (Néelz and Pender, 2013), **Test 5, valley flooding**, run from the published
May-2010 dataset. Harness: [valley_flooding.py](valley_flooding.py). Effort:
[docs/implementation/39-valley-flooding/](../../../docs/implementation/39-valley-flooding/).

## What it validates

A dam-failure wave down a real valley about 17 km long: a steep upper reach with fast,
shallow flow, a flatter lower reach, and a pond at the bottom where the water settles.
It exercises wetting over a dry valley floor, travel time, peak levels and speeds, and
drying behind the wave.

## Dataset

`benchmark_assets/Test5 dataset 2010` (tracked in the repo, `--dataset-dir` to override):

| File | Use |
| --- | --- |
| `Test5DEM.asc` | 1378 x 1224 raster at 10 m (10.7 MB), no data outside the valley |
| `Test5BC.csv` | inflow, minutes against m³/s |
| `Test5ActiveArea_region.*` | outline of the modelled area |
| `Test5BC_backup.txt` | the two ends of the inflow line |
| `Test5output.csv` | seven output points |

## Setup

| Parameter | Value | Meaning |
| --- | --- | --- |
| Grid | 50 m, 7 643 cells, 19.11 km² | `--dx`; cells whose centre lies in the outline |
| Manning `n` | 0.04 | specification |
| Inflow | 3 000 m³/s at its peak, 9.45 million m³ | the published table |
| Initial state | dry | specification |
| Boundaries | closed | specification |
| End | 108 000 s (30 h) | `--t-end` |

Each cell takes the mean of its 25 raster pixels. The published inflow line lies 16 m
inside the modelled area, not on its edge, so the discharge enters as five equal volume
sources along the line, as in Test 2. Volume sources carry no momentum. The table is
piecewise linear with whole-minute breakpoints and is applied as 60 s phases at
mid-phase values, which holds its volume exactly.

## What it is compared with

The published archive holds inputs only. The gates use what the report states in words
for the full shallow-water packages:

- travel time to point 5, at the bottom of the valley: almost 3 hours, the packages
  within about 30 minutes of each other;
- peak speed 1.5 to 2.2 m/s at point 4 and 1.2 to 1.6 m/s at point 7.

Peak and final levels are reported per point. The report gives their spread between
packages (about 0.4 m) and no centre value, so they are not gated.

## Gates

| Gate | Threshold | Notes |
| --- | --- | --- |
| `GATE_VOLUME_REL` | 1e-6 | closed, dry start: all the inflow is there at the end |
| `POINT_5_ARRIVAL_H` | 2.5 to 3.5 h | first output with 0.05 m of water at point 5 |
| `PEAK_SPEED_MS` | 1.36 to 2.42 m/s at point 4, 1.09 to 1.76 m/s at point 7 | the report's ranges widened by a tenth |
| `GATE_POND_SPEED_MS` | 0.01 m/s | the pond at point 5 is at rest at 30 h |
| positivity and finite | min h >= 0 | |
| repeat runs | bit-identical | with `--repeats` of 2 or more |

Higher up the valley a few cells still drain from one hollow to the next at 30 hours.
The largest speed among cells deeper than 0.1 m is reported and not gated.

Each run is made at first order and with `reconstruction="muscl"`
(`--reconstructions` to choose); tables, plots and animations carry both.

## Running

```sh
# In the dev container:
just benchmark-valley --gif

# On the macOS host (patched kp in .venv):
.venv/bin/python -m inundation.bench.valley_flooding --gif
```

## Artifacts

Written under `.tmp/valley-flooding-bench/` (`--output-dir` to change): the mesh,
`summary.json`, `test5-levels.png` and `test5-speeds.png` (the seven points over the
first eight hours) and, with `--gif`, `test5-<order>-depth-2d.gif` (depth from above over the
first eight hours).
