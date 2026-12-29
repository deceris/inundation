# Disconnected-water-body benchmark (EA Test 1)

UK Environment Agency "Benchmarking the latest generation of 2D hydraulic modelling
packages" (Néelz and Pender, 2013), **Test 1, flooding a disconnected water body**, run
from the published May-2010 dataset. Harness:
[disconnected_water_body.py](disconnected_water_body.py). Effort:
[docs/implementation/38-disconnected-water-body/](../../../docs/implementation/38-disconnected-water-body/).

## What it validates

A water level applied along one side of a sloping floodplain rises over a sill, fills the
depression behind it, and falls again. The water left behind must stand level at the
sill. This exercises a level boundary that both fills and drains the mesh, wetting and
drying over a crest, and a water body cut off from the boundary.

## Dataset

`benchmark_assets/Test1 dataset 2010` (tracked in the repo, `--dataset-dir` to override):

| File | Use |
| --- | --- |
| `test1DEM.asc` | 371 x 71 raster at 2 m, with a 20 m apron |
| `Test1BC.csv` | water level at the boundary, minutes against metres |
| `Test1output.csv` | two output points in the depression |

## Setup

| Parameter | Value | Meaning |
| --- | --- | --- |
| Domain | 700 m x 100 m | walls on three sides |
| Grid | 70 x 10 | `--dx`, 10 m as specified |
| Manning `n` | 0.03 | specification |
| Boundary | `Stage` on the side x = 0 | the published level table |
| Initial state | still water at 9.7 m | specification |
| End | 72 000 s (20 h) | `--t-end` |

The level table is piecewise linear with breakpoints on whole minutes. A constant stretch
is one phase; a ramp is 60 s phases at the level of each phase's middle.

## Checks

The rule is in
[docs/implementation/72-checks-and-explanations/](../../../docs/implementation/72-checks-and-explanations/plan.md):
every comparison with a reference is a check that passes or fails, and the health checks
decide the verdict in every run. `run_checks` builds the list from the run's numbers. The
limits are those fixed in the plan of effort 38; none was changed.

| Check | Limit | Basis |
| --- | --- | --- |
| every depth finite, smallest depth | yes, >= 0 | health |
| balance | 1e-6 | initial plus in, less out, less final, over the volume in |
| positivity clamp | 0 m³ | the clamp may create no water |
| repeat runs | bit-identical | only with `--repeats` of 2 or more; one run is not judged |
| one sill | yes | both points drain over the same sill of the bed |
| sill of the 10 m bed | 10.25 m ± 0.005 m | the report's figure; the crest is rounded over one cell |
| peak at both points | 10.35 m ± 0.01 m | the level the boundary holds; the report's expected peak |
| final level above the sill, both points | -0.005 to 0.01 m | the report's packages end up to 0.01 m above the sill |
| pond level | 0.002 m | the two points agree at the end: water at rest |

The sill is computed from the bed the run sees (`bench/common.depression_basin`), so the
final-level checks do not rest on the report's rounded figure.

Each run is made at first order and with `scheme="muscl_heun"`
(`--schemes` to choose); tables, plots and animations carry both.

## Running

```sh
# In the dev container:
just benchmark-water-body

# On the macOS host (patched kp in .venv):
.venv/bin/python -m inundation.bench.disconnected_water_body

# As a section of the HTML report:
.venv/bin/python -m inundation.bench.report --suites disconnected_water_body --skip-unit-tests
```

## Artifacts

Written under `.tmp/disconnected-water-body-bench/` (`--output-dir` to change): the mesh, `summary.json`
(the check list under `checks`, the verdict under `passed`),
`levels.png` (level at the two points over time, with the sill) and, with `--gif`,
`test1-<order>-depth-2d.gif` (depth from above) and `test1-<order>-profile.gif` (bed and water surface
along the floodplain). The animations use the first run's own 60 s outputs.
