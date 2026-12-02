# 40 — EA Tests 6A and 6B Dam Break Past a Building — Results

**Status: built, not committed; second order passes its gates, first order fails one; against the laboratory over time first order is closer.** The
suite of [plan.md](plan.md) runs on MoltenVK on the local machine, on the working tree
over `f7d6fee`.

## What was built

- `inundation/bench/dambreak_building.py` and
  [its description](../../../inundation/bench/dambreak_building.md);
  `just benchmark-dambreak-building`; registered in `inundation/bench/report.py`, so the
  HTML report carries its tables, the gauge plots and four depth animations.
- `benchmark_assets/Test6 dataset 2010/`: the two rasters and the gauge files (4.9 MB).
- `tests/unit/test_bench_dambreak_building.py`: 7 tests without a GPU (pixels to cells,
  the flume, dam opening, building and gauges the rasters give, the initial water, each
  gate naming what failed).

Nothing in the solver changed.

## Result

35 353 cells in both tests, `gpu_resident_batch`, two runs each.

| Run | Largest error at G6 | Front at G5 | First peak at G5 | Volume change | Gates |
|---|---|---|---|---|---|
| 6A first order | 0.017 m | 3.7 s | 0.071 m | 0 | fails the peak |
| 6A second order | 0.012 m | 3.6 s | 0.089 m | 0 | pass |
| 6B first order | 0.023 m | 4.0 s | 0.085 m | 0 | pass |
| 6B second order | 0.020 m | 4.5 s | 0.091 m | 0 | pass |
| Gate (6A only) | 0.02 m | 3 to 5 s | 0.08 to 0.125 m | 1e-6 | |

The 6B figures are given at the laboratory's lengths and times (lengths divided by 20,
times by the square root of 20); at field scale the front arrives at 18 s and 20 s and
the peak is 1.69 m and 1.81 m. Repeat runs are bit-identical in all four cases.

| Run | Steps | Wall time |
|---|---|---|
| 6A first order | 8 807 | 50 s |
| 6A second order | 9 317 | 66 s |
| 6B first order | 19 540 | 87 s |
| 6B second order | 20 014 | 236 s |

The wall times include 1 200 and 1 800 outputs with momentum, and other work used the
GPU during the runs, so they are not clean timings.

## What it shows

- The flow through the dam opening is right: the level above the dam follows the
  report's figure within 0.012 to 0.017 m at laboratory scale, inside the band of the
  packages plus the reading error.
- First order smears the front behind the building: its first peak at G5 is 0.071 m,
  below every package in the figure (0.08 m and up). Second order gives 0.089 m. The
  gate was left where the figure puts it, so the first-order row fails.
- The front reaches G5 at 3.6 to 3.7 s, inside the 3 to 5 s of the packages and the
  measurements.

## Against the laboratory

The laboratory levels at G2, G4 and G5 were read from the report's Figure 4.25: the
files, the script and a note on the method are in
`benchmark_assets/Test6 dataset 2010/digitised/`, which is kept out of the repo
(ignored); without the files the harness skips this scoring. The magenta diamonds
of the laboratory series were binned in half seconds, to 30 s.
Each run is scored by the root-mean-square difference between its level and the
laboratory's median over those bins. The score is reported and not gated.

| Gauge of 6A | Bins | First order | Second order | Closer |
|---|---|---|---|---|
| G2, beside the dam's jet | 33 | 0.039 m | 0.049 m | first order |
| G4, beside the building | 47 | 0.020 m | 0.025 m | first order |
| G5, behind the building | 51 | 0.013 m | 0.014 m | first order (0.002 m apart) |

What the plots show behind those numbers:

- **G2.** The laboratory stands near 0.04 m until a jump comes back up the flume
  between about 14 and 18 s and raises it to about 0.10 m. First order has that jump at
  10 s and overshoots to 0.14 m; second order has it at 27 s and reaches 0.095 m. Both
  miss the time, in opposite directions, and second order misses by more.
- **G4.** The laboratory peaks at 0.128 m at about 6 s; both orders reach about 0.10 m.
  It rises a second time to about 0.10 m at 14 to 15 s; neither order has that second
  rise, and second order falls furthest below it.
- **G5.** Both orders lie inside the scatter of the measurements for most of the 30 s.
  Second order has the higher first peak (0.089 m against 0.071 m) and oscillates more.

The measurements scatter by 0.005 to 0.02 m inside a bin, so a difference of 0.002 m in
the score, as at G5, is not a result.

## First order against second order

| Quantity | Reference | First order | Second order | Closer |
|---|---|---|---|---|
| 6A, largest error of the level at G6 | 0 (Figure 4.25) | 0.017 m | 0.012 m | second order |
| 6A, level at G2 against the laboratory, RMS | 0 | 0.039 m | 0.049 m | first order |
| 6A, level at G4 against the laboratory, RMS | 0 | 0.020 m | 0.025 m | first order |
| 6A, level at G5 against the laboratory, RMS | 0 | 0.013 m | 0.014 m | first order |
| 6A, first peak at G5 | 0.08 to 0.125 m | 0.071 m | 0.089 m | second order (first order is outside) |
| 6A, front at G5 | 3 to 5 s | 3.7 s | 3.6 s | both inside |
| 6B, largest error of the level at G6, laboratory scale | 0 | 0.023 m | 0.020 m | second order |
| 6B, first peak at G5, laboratory scale | 0.08 to 0.125 m | 0.085 m | 0.091 m | both inside |
| 6B, front at G5, laboratory scale | 3 to 5 s | 4.0 s | 4.5 s | both inside |

Against the laboratory over time, first order is closer at all three gauges. Second
order is closer on the flow through the dam opening (G6) and on the first peak behind
the building. The harness writes this table to `summary.json` and the HTML report shows
it.

## Not done

- G1 and G3 have no laboratory series in the report's figure, so they are plotted and
  not scored. G6 was not digitised: the packages' curves cover the points there.
- Why the jump reaches G2 late at second order was not looked into.
- No velocity comparison; speeds at the gauges are computed and not yet reported.
- The peak rasters and the level rasters at set times that the specification lists are
  not written.
