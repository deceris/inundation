# 65 — EA Test 6A velocities against the laboratory — Plan

**Status: done, see [results.md](results.md).** Effort 40
([40-dambreak-building](../40-dambreak-building/results.md)) runs EA Test 6A, the
Soares-Frazão and Zech isolated-building dam break in the UCL flume, and compares water
levels only. This effort adds a report-only comparison of the computed velocity at the
gauges with the measured velocity, at first order and MUSCL, and the packages' envelope of
6A speeds from the EA report. Specification and package spread:
[ea-sc120002.md](../55-benchmark-survey/ea-sc120002.md), Test 6A.

## What measured velocity exists

Checked 2026-12-22 (details and the other cases' routes:
[literature.md](../55-benchmark-survey/literature.md#addition-2026-12-22-data-routes-for-the-laboratory-and-field-cases)).

- `benchmark_assets/Test6 dataset 2010/` and the EA archive hold inputs only; the effort 40
  `digitised/` folder (levels) is in no checkout.
- The IMPACT test-case specification (Soares-Frazão and Zech 2002) says velocity was
  measured by acoustic Doppler velocimeter at the gauges, 3.6 cm above the bed, every
  0.01 s, for 30 s, plus surface velocity by imaging. The numeric series were never
  published; the project site (archived) holds PDFs only.
- The IMPACT benchmark paper (Soares-Frazão, Noël, Spinewine and Zech, IMPACT WP3,
  archived) plots measured **u and v at G3 (Fig 14), G4 (Fig 8) and G5 (Fig 17)** against
  eight models, as vector lines in the PDF.
- The EA report (Fig 4.26, p. 71) plots the measured **speed at G2 and G4** as diamonds over
  the 13 packages' lines. G1 velocity is measured (report p. 68) but plotted nowhere found.
- The 2007 JHR paper and its supplement could not be opened (publisher refuses scripted
  requests).

## Data handling

Neither document carries a licence that lets the repo hold readings of the measurements
(IMPACT: none stated; SC120002: "all rights reserved"). So, as for EA Test 8:

- `benchmark_assets/_external/manifest.json` gets entry `ea-test6a-lab`: the IMPACT paper
  from the Wayback Machine and the report zip from GOV.UK, with size and SHA-256.
- `inundation/bench/ea6a_lab_velocity.py` reads the fetched documents into
  `benchmark_assets/_external/ea-test6a-lab/ucl_velocity.csv` (ignored), with a header
  naming the source, figure, page and reading error. No poppler or PDF library: the PDF's
  Flate streams are inflated with `zlib`.
  - IMPACT: the blue measured line's drawing commands, mapped through the chart's plot box
    (pinned on the file, checked against the grid lines). Reading error 0.02 m/s (half the
    line width) and 0.03 s.
  - EA: the figure's pixels (images found by pixel hash); a diamond centre is a pixel whose
    5-pixel diamond is all magenta with at least 3 of the 4 box corners not, which the
    ISIS 2D GPU line (also magenta, 2 to 4 pixels thick) does not pass. Readings after
    30 s are dropped (UCL measured 30 s). Reading error 0.01 m/s.
- The packages' envelope is a handful of numbers read from the figure, as for 6B, and is
  tracked: `benchmark_assets/Test6 dataset 2010/Test6Aenvelope.csv`.

## Computed velocity

From the gauge cell's `h`, `hu` and `hv` at every 0.1 s output: `u = hu / h`, `v = hv / h`
where `h > 1e-4` m (else 0), speed = `hypot(u, v)`. Axes as in the EA dataset (x
downstream). The measured u is downstream-positive in both documents; the measured v's sign
convention is not stated, so v is compared as drawn and its sign is a finding, not a gate.
The model gives a depth average; the ADV gives one point 3.6 cm above the bed, which the
paper argues is close to the depth average in this flow.

## Bands, fixed before the first run

All report-only (`summary.json` under `report_only`, never failing the harness).

**Measured** (`measured_bands`): each measured series is cut into 2 s windows from 2 to
30 s.

- IMPACT lines are resampled to 0.05 s, not across gaps over 0.5 s; a window is used when
  80 % of it is covered. Quantities `mean_u_ms`, `mean_v_ms` and `mean_speed_ms` (speed
  from u and v where both are drawn). Point names `G3 IMPACT`, `G4 IMPACT`, `G5 IMPACT`.
- EA diamonds: a window is used with 10 or more diamonds. Quantity `mean_speed_ms`, points
  `G2 EA`, `G4 EA`.
- Band: the 10th to 90th percentile of the measured values in the window, widened by the
  reading error. It holds the measured oscillation (about 0.2 m/s, report p. 72) and wake
  eddies (G5 v swings ±0.7 m/s).
- Run value: the time mean of the run's series over the window (`mean`, new in
  `common.band_value`).
- Reference: the measured median in the window. Per run, point and quantity,
  `lab_velocity_rms` reports the RMS and mean of run minus median over the windows and how
  many windows lie inside.

**Packages** (`Test6Aenvelope.csv`, Fig 4.26, every package plotted, read 2026-12-22):

| Point | Quantity | Window | Band (m/s) | ± | Left out |
| --- | --- | --- | --- | --- | --- |
| G2 | peak speed | 0–10 s | 2.00–2.35 | 0.03 | ANUGA, XPSTORM spikes past 2.5 (report: XPSTORM "markedly oscillatory") |
| G2 | speed | 25 s | 0.50–1.41 | 0.03 | none |
| G4 | peak speed | 0–10 s | 1.30–1.57 | 0.03 | none |
| G4 | speed | 25 s | 0.72–1.55 | 0.03 | none |

The measured G4 peak in the same figure is about 1.87 m/s, above every package.

## Runs

Test 6A only, once per order (`--variants 6A --repeats 1`), first order and MUSCL, after the
shared GPU is free; about 1 to 2 minutes each on the M1 Max (effort 40: 50 s and 66 s). The
gated level checks of effort 40 are unchanged, including the first-order G5 peak failure.

## Done when

- The measured file builds from the fetched documents in a fresh checkout; CPU tests cover
  the PDF reader, the diamond finder, the windows and the harness rows.
- `results.md` has both orders against both kinds of band, with the reading uncertainty,
  and what the numbers say about the solver; no band moved after the run.
