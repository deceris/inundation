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

The published archive holds inputs only. The reference is the spread of the full
shallow-water packages read from the report's Figures 4.16 and 4.17, in
`Test5envelope.csv`: arrival, peak level, level at the end of each plot and peak speed at
points 1, 3, 4, 5 and 7 (the report plots no others), 16 values, with HEC-RAS 5.0.4 from
RD-51 beside them. The file's header names the figure, the page, the packages in each
band and any left out, with the report's reason. Bands and readings:
[57-ea-envelopes](../../docs/implementation/57-ea-envelopes/plan.md).

## Checks

Every comparison is a check that passes or fails, and a failed check fails the benchmark
([72-checks-and-explanations](../../docs/implementation/72-checks-and-explanations/plan.md)).
The checks are built in `run_checks`, for each order that is run:

| Check | Limit | Basis |
| --- | --- | --- |
| the 16 values of the envelope | the band widened by its reading uncertainty | the packages' spread on the figure; fixed on 2026-12-22 before the first run |
| volume balance | 1e-6 of the inflow | closed, dry start: all the inflow is there at the end |
| injected volume | the table's 9.45 million m³, to 1e-6 | the 60 s phases integrate the table exactly |
| speed at point 5 at 30 h | 0.01 m/s | the pond at the bottom is at rest |
| depth finite, not negative | | |
| repeat runs bit-identical | | only with `--repeats` of 2 or more; one run is "not checked" |

The report's sentences (almost 3 hours to point 5, peak speeds of 1.5 to 2.2 m/s at
point 4 and 1.2 to 1.6 m/s at point 7) were the gates before, widened by a tenth. The
bands of the figures at the same three points are narrower, so the sentences are no
separate checks.

Context, without a verdict: arrival, peak level and peak speed at all seven points
beside the LISFLOOD-FP 8.0 gauge series (`Test5lisflood_fp8.csv`: DG2 and FV1, 10 m and
50 m; Zenodo record 4661888, CC-BY-4.0), with the difference from DG2 on 10 m. It is one
research code, not a range, so nothing in it says how far another model may lie from it.
Points 2 and 6 are in no figure of the report and have only this.

Higher up the valley a few cells still drain from one hollow to the next at 30 hours.
The largest speed among cells deeper than 0.1 m is stored and has no limit.

`summary.json` holds the check list under `checks`, the numbers per point under
`correctness`, the LISFLOOD-FP table under `lisflood_fp8` and first order against second
order under `comparison`.

Each run is made at first order and with `scheme="muscl_heun"`
(`--schemes` to choose); tables, plots and animations carry both.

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
