# 65 — EA Test 6A velocities against the laboratory — Results

**Status: done, report-only.** The first comparison of computed velocity with measured
velocity in the repo. Both orders sit inside the packages' envelope on 4 (first order) and
3 (MUSCL) of 4 bands. Against the UCL measurements, first order is closer on 30 of 132
windows and MUSCL on 9, and both keep the flow too fast behind the returning hydraulic jump.
Plan and bands: [plan.md](plan.md). Nothing in the solver changed.

## What was built

- `inundation/bench/ea6a_lab_velocity.py`: reads the measured velocities from the two
  fetched documents into `benchmark_assets/_external/ea-test6a-lab/ucl_velocity.csv`
  (no PDF library; `zlib` and `numpy`), and builds the 2 s window bands.
- `benchmark_assets/_external/manifest.json`: entry `ea-test6a-lab` (IMPACT paper from the
  Wayback Machine, report zip from GOV.UK, both SHA-256 pinned).
  `just benchmark-data ea-test6a-lab` fetched and checked both on 2026-12-22.
- `benchmark_assets/Test6 dataset 2010/Test6Aenvelope.csv`: the packages' bands.
- `inundation/bench/dambreak_building.py`: u, v and speed at the gauges, the rows, the
  RMS summary (`lab_velocity` in `summary.json`; `report_only.lab_velocity_rms` before
  effort 72) and `test6A-velocities.png`.
- `inundation/bench/common.py`: `band_value` takes `u` and `v` and a window `mean`.
- Tests: `tests/unit/test_bench_ea6a_lab_velocity.py` (12, one reads the fetched
  documents), one more in `tests/unit/test_bench_bands.py`.

## What was read

| Source | Gauge | Series | Points | From | Reading error |
| --- | --- | --- | --- | --- | --- |
| IMPACT paper Fig 8 (ADV) | G4 | u, v | 599, 598 | 5.8 to 30 s | 0.02 m/s, 0.03 s |
| IMPACT paper Fig 14 | G3 | u, v | 666 each | 3.1 to 30 s | 0.02 m/s, 0.03 s |
| IMPACT paper Fig 17 | G5 | u, v | 490 each | 10.3 to 30 s | 0.02 m/s, 0.03 s |
| EA report Fig 4.26 | G2 | speed | 340 diamonds | 1.9 to 30 s, none 12 to 18 s | 0.01 m/s, 0.07 s |
| EA report Fig 4.26 | G4 | speed | 303 diamonds | 5.7 to 30 s | 0.01 m/s, 0.07 s |

The EA diamonds and the IMPACT ADV line at G4 are the same record: their window medians
agree within 0.04 m/s in all 12 windows (1.61 against 1.57 m/s at 6 to 8 s, 0.80 against
0.80 at 28 to 30 s), and both start at 5.7 to 5.8 s. That checks the two reading methods
against each other. The reading errors are small next to the measured oscillation (0.2 m/s
at G2 to G4, ±0.7 m/s in v at G5), which the bands carry.

## Runs

`dambreak_building --variants 6A --repeats 1`, 2026-12-23, M1 Max, alone on the GPU. The
gated level numbers are effort 40's to the last digit: G6 error 0.0166 and 0.0119 m, G5
first peak 0.0714 m (first order, still failing its gate) and 0.0891 m.

| Run | Steps | Wall time |
| --- | --- | --- |
| first order | 8 807 | 56 s |
| MUSCL | 9 317 | 68 s |

## Against the packages' envelope (Fig 4.26)

| Band | Packages | First order | MUSCL |
| --- | --- | --- | --- |
| G2 peak speed, 0–10 s | 2.00–2.35 ± 0.03 | 2.146 inside | 2.271 inside |
| G2 speed at 25 s | 0.50–1.41 ± 0.03 | 1.308 inside | **1.634 above** |
| G4 peak speed, 0–10 s | 1.30–1.57 ± 0.03 | 1.440 inside | 1.434 inside |
| G4 speed at 25 s | 0.72–1.55 ± 0.03 | 1.274 inside | 1.147 inside |

The measured G4 peak (about 1.87 m/s) is above every package and both runs.

## Against the measurements

Per run and point: windows inside their band, RMS and mean of (run − measured median) over
the windows.

| Point, quantity | Windows | First order inside | RMS | Bias | MUSCL inside | RMS | Bias |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G2 EA, speed | 11 | 1 | 0.730 | +0.139 | 3 | 0.701 | +0.472 |
| G3 IMPACT, speed | 13 | 8 | 0.142 | −0.080 | 1 | 0.287 | +0.263 |
| G3 IMPACT, u | 13 | 8 | 0.137 | −0.077 | 0 | 0.254 | +0.241 |
| G3 IMPACT, v | 13 | 12 | 0.067 | +0.002 | 8 | 0.213 | +0.104 |
| G4 IMPACT, speed | 12 | 2 | 0.327 | +0.195 | 3 | 0.250 | +0.121 |
| G4 IMPACT, u | 12 | 2 | 0.290 | +0.164 | 3 | 0.229 | +0.106 |
| G4 IMPACT, v | 12 | 4 | 0.257 | −0.215 | 4 | 0.176 | −0.126 |
| G4 EA, speed | 12 | 2 | 0.344 | +0.198 | 2 | 0.267 | +0.123 |
| G5 IMPACT, speed | 10 | 2 | 0.464 | −0.429 | 3 | 0.470 | −0.415 |
| G5 IMPACT, u | 10 | 9 | 0.372 | −0.318 | 3 | 0.593 | −0.544 |
| G5 IMPACT, v | 10 | 9 | 0.351 | −0.006 | 9 | 0.340 | +0.010 |

All bands: first order 63 inside, 39 below, 30 above of 132; MUSCL 42, 30, 60. On the
132 bands first order is closer on 30, MUSCL on 9, the rest tie.

## What it shows

- **The jet through the gate is right.** At G2 the laboratory runs at 2.20–2.27 m/s
  (window medians) from 2 to 10 s. MUSCL holds 2.2–2.27 m/s; first order 2.14, about
  0.1 m/s low, inside the packages' 2.00–2.35.
- **The jump coming back up the flume is the main miss, as in the levels.** At G2 the
  laboratory speed falls from 2.1 to about 0.5 m/s between 11 and 18 s (no diamonds
  12–18 s) and stays at 0.4–0.6 m/s. First order drops at 10 s, then rises again to
  1.0–1.3 m/s; MUSCL never drops by 30 s (1.4–1.9 m/s). Effort 40 found the same in level:
  the jump at G2 at 10 s (first order) and 27 s (MUSCL) against 14–18 s measured.
- **Behind the jump both orders stay too fast.** At G4 after 14 s the laboratory settles at
  0.8 m/s; first order 1.16–1.27, MUSCL 1.1. At G3 first order follows the measured
  median within 0.14 m/s RMS; MUSCL is 0.25 m/s too fast from 4 s on. The packages spread
  0.72–1.55 at G4 at 25 s, so the packages do no better there.
- **The measured G4 peak is missed by everyone.** 1.6 m/s median at 6–8 s (single readings
  to 1.87); runs 1.27; packages' peaks 1.30–1.57.
- **The wake at G5.** The laboratory u and v swing with a period of 4 to 5 s (v ±0.7 m/s).
  First order is smooth and slow (speed 0.43 m/s low on average). MUSCL oscillates with a
  period of about 5 to 6 s and a third to a half of the measured amplitude, out of phase;
  its window means are no closer. This matches the IMPACT paper's note that second-order
  models show the wake eddies but not their phase, amplitude or period.
- **v sign.** At G5 both runs and the measurement average about zero, so the sign of v
  cannot be told apart there. At G4 the measured window medians are −0.20 and −0.13 m/s
  at 6 to 10 s, then −0.09 to +0.01; the runs give −0.06 to −0.15 m/s at 6 to 10 s, the
  same sign, and then grow to −0.35 (MUSCL) and −0.43 m/s (first order) by 25 to 30 s,
  where the laboratory is near zero. The sign agrees where the flow turns round the
  building, so the IMPACT v axis is taken to be the EA dataset's y; this is a reading, not
  a stated convention. The growing negative v at G4 goes with the excess speed there: the
  run's flow past the building keeps a cross-flume component the laboratory loses.
- **First order against MUSCL.** First order is closer on more bands (30 against 9),
  mainly at G3 and G5 u, where MUSCL is too fast or swings too far; MUSCL is closer on the
  G2 jet and at G4.

## What is not measured

- G1 velocity (measured per the report, plotted in neither document) and G2 velocity
  outside the EA figure.
- Velocity before 10.3 s at G5 and before 5.8 s at G4 (not drawn in the IMPACT paper).
- The raw 0.01 s ADV series: only from UCLouvain. With them the windows could shrink and
  the reading error would go.
- The ADV sits 3.6 cm above the bed; the run gives a depth average. In 4–10 cm of water
  the paper takes the two as close; not checked here.

## What would close the gaps (not done here)

The excess speed behind the jump and the late jump in MUSCL are solver behaviour, not
harness behaviour. Written up under "Deferred" in
[decisions-for-review.md](../55-benchmark-survey/decisions-for-review.md).
