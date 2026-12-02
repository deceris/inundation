# Dam-break-past-a-building benchmark (EA Tests 6A and 6B)

UK Environment Agency "Benchmarking the latest generation of 2D hydraulic modelling
packages" (Néelz and Pender, 2013), **Tests 6A and 6B, dam break**, run from the published
May-2010 dataset. Harness: [dambreak_building.py](dambreak_building.py). Effort:
[docs/implementation/40-dambreak-building/](../../../docs/implementation/40-dambreak-building/).

## What it validates

The isolated-building experiment of Soares-Frazão and Zech (2002): a reservoir empties
through a 1 m opening in a dam into a flume, and the flow meets one building set at an
angle. It exercises shocks, a hydraulic jump in front of the building, the wake behind
it and reflections from the walls. 6A has the laboratory's dimensions; 6B is the same
case 20 times larger with a rougher bed.

## Dataset

`benchmark_assets/Test6 dataset 2010` (tracked in the repo, `--dataset-dir` to override):

| File | Use |
| --- | --- |
| `Test6ADEM.asc` | 2021 x 112 raster at 0.05 m; walls, dam and building are 10 m high |
| `Test6BDEM.asc` | the same at 1 m |
| `Test6Aoutput.csv`, `Test6Boutput.csv` | gauges G1 to G6 |

## Setup

| Parameter | 6A | 6B |
| --- | --- | --- |
| Grid | 0.1 m, 35 353 cells | 2 m, 35 353 cells |
| Water above the dam (x < 0) | level 0.4 m | level 8 m |
| Water below the dam | level 0.02 m | level 0.4 m |
| Manning `n` | 0.01 | 0.05 |
| End | 120 s | 1 800 s |
| Output at the gauges | every 0.1 s | every 1 s |

Two raster pixels make one cell. A pixel above 0.3 m is wall (the banks reach 0.16 m, and
the raster has interpolated values down to 0.4 m on the edges of its walls); a cell with
half or more wall pixels is left out of the mesh, so its neighbours' faces are walls, and
any other cell takes the mean of its open pixels. No boundary is open and there is no
source. Each test runs at first order and with `reconstruction="muscl"`.

## What it is compared with

The published archive holds inputs only, and the laboratory series are not available as
numbers. The comparison values were read from Figure 4.25 of the report, with a reading
error of about 0.005 m:

- the level at G6, above the dam, at seven times in the first minute; every package and
  the measurements lie within about 0.01 m of each other there;
- the arrival of the front at G5, behind the building, and its first peak.

Three files under `digitised/` hold the laboratory levels at G2, G4 and G5, read from
the same figure by `digitised/digitise_ucl.py`. That folder is not in the repo; without
it the scoring is skipped. Each run of 6A is scored against them
by the root-mean-square difference over the first 30 s; the score is in the tables and
plots and is not gated.

## Gates

| Gate | Threshold | Notes |
| --- | --- | --- |
| `GATE_VOLUME_REL` | 1e-6 | closed walls, no source |
| `GATE_G6_LEVEL_M` | 0.02 m | 6A, level at G6 against the figure at 5, 12, 22, 30, 40, 50, 60 s |
| `G5_ARRIVAL_S` | 3 to 5 s | 6A, level 0.01 m above the still water |
| `G5_PEAK_LEVEL_M` | 0.08 to 0.125 m | 6A, largest level in the first 10 s |
| positivity and finite | min h >= 0 | |
| repeat runs | bit-identical | with `--repeats` of 2 or more |

6B is 6A under Froude scaling apart from its rougher bed. Its figures are reported at the
laboratory's lengths and times beside 6A's and are gated on volume, positivity and repeat
runs only.

## Running

```sh
# In the dev container:
just benchmark-dambreak-building --gif

# On the macOS host (patched kp in .venv):
.venv/bin/python -m inundation.bench.dambreak_building --gif

# One test, one reconstruction:
.venv/bin/python -m inundation.bench.dambreak_building --variants 6A --reconstructions muscl
```

## Artifacts

Written under `.tmp/dambreak-building-bench/` (`--output-dir` to change): the meshes,
`summary.json`, `test6A-levels.png` and `test6B-levels.png` (levels at the six gauges for
both reconstructions, with the figure's values at G6) and, with `--gif`, one depth
animation per run of the stretch around the dam and the building.
