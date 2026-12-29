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
| `Test6Aenvelope.csv`, `Test6Benvelope.csv` | the packages' bands, read from the report's figures |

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
source. Each test runs at first order and with `scheme="muscl_heun"`.

## What it is compared with

The published archive holds inputs only, and the laboratory series are not available as
numbers. The comparison values were read from Figure 4.25 of the report, with a reading
error of about 0.005 m:

- the level at G6, above the dam, at seven times in the first minute; every package and
  the measurements lie within about 0.01 m of each other there;
- the arrival of the front at G5, behind the building, and its first peak.

The laboratory's level series were read from the same figure once (effort 40) and kept
out of the repo; they are in no checkout, so the harness no longer scores them.

## Checks

Every comparison is a check that passes or fails, and a failed check fails the benchmark;
a known failure carries its written explanation in the harness and still fails
([72-checks-and-explanations](../../docs/implementation/72-checks-and-explanations/plan.md)).
The checks are built in `run_checks` for each run, named `6A-fv1_heun`, `6B-muscl_heun`
and so on.

Every run of both tests:

| Check | Limit | Basis |
| --- | --- | --- |
| volume balance | 1e-6 | closed walls, no source |
| depth finite, not negative | min h >= 0 | |
| repeat runs bit-identical | | only with `--repeats` of 2 or more; one run is "not checked" |

Test 6A, against Figure 4.25:

| Check | Limit | Basis |
| --- | --- | --- |
| level at G6 against the figure at 5, 12, 22, 30, 40, 50, 60 s | within 0.02 m | packages and measurements within about 0.01 m there, plus the reading error |
| front at G5, level 0.01 m above the still water | 3 to 5 s | every package and the measurements |
| largest level at G5 in the first 10 s | 0.08 to 0.125 m | every package and the measurements |

6B is not 6A under Froude scaling: its Manning's n is 0.05, where similarity with 6A's
0.01 would need about 0.0165, so the 6A figure is no reference for it.

### Envelope of the packages, Test 6B

`Test6Benvelope.csv` holds the spread of the packages read from the report's own 6B
figures: arrival, peak level, level at 600 s and peak speed at G2 and G4; arrival, peak
level and level at 600 s at G5; the level at G6 at seven times (Figures 4.27 and 4.28);
and the largest speed along cross-section 1 and the largest depth and speed along
cross-section 2 (Figures 4.30 and 4.31). The report draws the cross-sections on
Figure 4.29 without coordinates; their ends were mapped by fitting the figure to the six
gauges (`CROSS_SECTIONS_6B`). Each of the 21 values is a check: the run must lie inside the
band widened by the reading uncertainty. The file's header names the figure, the page, the
packages in the band and any left out, with the report's reason; the bands were fixed on
2026-12-22, before the first run with them. Bands and readings:
[57-ea-envelopes](../../docs/implementation/57-ea-envelopes/plan.md).

### Velocities of Test 6A

Each 6A run's speed, u and v at the gauges (from `hu`, `hv` and `h`) are held to two
references.

- **The packages' envelope**, `Test6Aenvelope.csv` (tracked; the harness stops without
  it): the peak speed over 0 to 10 s and the speed at 25 s at G2 and G4, read from the
  pixels of Figure 4.26 (reading error 0.03 m/s). The header names the packages left out
  of the G2 peak and why. Four checks.
- **The laboratory's measurements**, read by
  [ea6a_lab_velocity.py](ea6a_lab_velocity.py) from two documents that carry no licence
  for the repo and are fetched by `just benchmark-data ea-test6a-lab`
  (`benchmark_assets/_external/ea-test6a-lab/`, checked by SHA-256):
  - u and v at G3, G4 and G5, acoustic Doppler velocimeter 3.6 cm above the bed, from
    the vector lines of Figures 8, 14 and 17 of the IMPACT benchmark paper (reading
    error 0.02 m/s);
  - the speed at G2 and G4, the magenta diamonds of Figure 4.26 of the report (reading
    error 0.01 m/s).

  The measured series are cut into 2 s windows from 2 to 30 s. A window's band is the
  10th to 90th percentile of the measured values in it, which spans the measured
  oscillation, widened by the reading error; the run's value is its mean over the
  window. For each measured series of u or speed (eight of them) the check is the number
  of windows in which the run lies outside the band, and it must be zero. The three
  series of v are context without a verdict: the papers do not state which way the v
  axis points. `lab_velocity` in `summary.json` holds every window and, per series, the
  RMS and mean of the run minus the measured median. Without the documents this part is
  listed under "not checked" with the fetch hint; it does not pass silently.

`test6A-velocities.png` draws the speed at G2 to G5 and u, v at G5 for both
schemes with the measurements and the packages' bands.

### Known failures

Counts are of the run of 2026-12-28; the explanations stand at the checks in the harness.

| Run | Check | Value | Limit | Explanation |
| --- | --- | --- | --- | --- |
| 6A first order | first peak at G5 | 0.071 m | 0.08 to 0.125 m | first order smears the front behind the building (effort 40) |
| 6A first order | windows outside the measured spread: G2, G4 (speed, u) | 10 of 11 or 12 | 0 | the flow behind the returning hydraulic jump stays too fast (effort 65) |
| 6A first order | windows outside: G5 speed, u | 8 and 1 of 10 | 0 | the wake's eddies are not reproduced (effort 65) |
| 6A first order | windows outside: G3 speed, u | 5 of 13 each | 0 | none: no cause recorded |
| 6A second order | speed at G2 at 25 s | 1.63 m/s | 0.47 to 1.44 m/s | the jump has not come back past G2 by 30 s (effort 65) |
| 6A second order | windows outside: G2, G3, G4 | 8 to 13 | 0 | as first order; at G3 second order is 0.25 m/s too fast |
| 6A second order | windows outside: G5 speed, u | 6 of 10 each | 0 | the wake's eddies have a third to a half of the measured amplitude, out of phase |
| 6B first order | level at G6 at 90 s | 4.567 m | 4.20 to 4.55 m | none: the reservoir drains more slowly than the packages, cause not looked at |
| 6B second order | level at G6 at 60 s | 5.676 m | 5.30 to 5.65 m | none, as above |
| 6B second order | peak speed along cross-section 1 | 9.22 m/s | 8.05 to 9.20 m/s | none: no cause recorded |

## Running

```sh
# In the dev container:
just benchmark-dambreak-building --gif

# On the macOS host (patched kp in .venv):
.venv/bin/python -m inundation.bench.dambreak_building --gif

# One test, one scheme:
.venv/bin/python -m inundation.bench.dambreak_building --variants 6A --schemes muscl_heun
```

## Artifacts

Written under `.tmp/dambreak-building-bench/` (`--output-dir` to change): the meshes,
`summary.json` (the check list under `checks`, the verdict under `passed`), `test6A-velocities.png`, `test6A-levels.png` and `test6B-levels.png` (levels at the six gauges for
both schemes, with the figure's values at G6 for 6A and the packages' bands at G6
for 6B) and, with `--gif`, one depth
animation per run of the stretch around the dam and the building.
