# EA Tests 2, 3, 5 and 6B Against the Packages' Envelopes — Plan

**Status: see [results.md](results.md).**

## Why

EA Tests 2, 3, 5 and 6B are gated on invariants and on ranges from the report's prose,
not on the spread of the packages the report plots
([55-benchmark-survey/results.md](../55-benchmark-survey/results.md)). Test 6B is held to
Test 6A's laboratory bands scaled by Froude, although its Manning's n (0.05) is not the
Froude-scaled 6A value (0.01 × 20^(1/6) ≈ 0.0165). The survey found three places where the
solver sits at or past the edge of the packages: the 6B first-order first peak at G5
(1.69 m against about 1.8 to 2.45 m), Test 5 arrivals 5 to 15 % later than HEC-RAS, and
Test 3 point 2 at 9.798 m against 9.79 to 9.835 m.

## Scope

Report-only checks; no solver change, no gate loosened or tightened.

1. Read the envelope of the full shallow-water packages off the report's figures at each
   output point: arrival, peak and final levels, peak speeds, and for 6B the maxima along
   the two cross-sections. Store one small CSV per test beside its dataset, each band with
   its figure, page, reading uncertainty and the HEC-RAS 5.0.4 value from RD-51 where it
   gives one.
2. For Test 5, also derive arrival, peak level and peak speed at the seven points from the
   LISFLOOD-FP 8.0 gauge series (Shaw et al. 2021, Zenodo record 4661888, CC-BY-4.0): DG2
   and FV1 on 10 m and 50 m grids. Only the 28 derived rows go into git.
3. Add the comparison to the four harnesses: each value is placed in its band widened by
   the reading uncertainty, printed, and stored in `summary.json` under `report_only`
   (rows, counts per run, comparison). It never fails the harness.
4. Add point series where the harnesses had none: Test 3 gets an untimed run at the
   spec's 2 s output with momentum snapshots (level at both points, speed at point 1);
   Test 2 an untimed run at the spec's 300 s output. Test 6B already kept momentum.
5. Test 6B: drop the comparison with Test 6A's scaled bands; compare with the 6B envelope.
   Volume, positivity and repeat-run gates stay hard. 6A is unchanged.
6. Unit-test the loader, the quantity extraction, the verdict and each harness's mapping
   on CPU.
7. Run each harness once (first order; MUSCL too where the harness has the switch: Tests 5
   and 6) and record where the solver sits in each envelope.

## Shared band shape

The band loader, the check and the `summary.json` layout are in `bench/common.py` for every
report-only comparison against a published band (section 11 of
[62-shared-bench-helpers](../62-shared-bench-helpers/plan.md)); the rain and EA Test 8
harnesses use the same code.

- Band file: CSV beside the dataset, `#` header naming the document, figure, page, which
  packages or measurements are in the band and when the bands were fixed. Columns
  (`BAND_COLUMNS`): `point, quantity, t_from_s, t_s, low, high, uncertainty, rise_m,
  wet_only, reference, reference_name, figure, page`. `t_from_s` and `t_s` bound the
  window (blank: the run's start or end); `rise_m` is for arrivals; `wet_only` keeps only
  samples at least that deep; `reference` is one value from one named source (HEC-RAS,
  LISFLOOD-FP, a measurement). `load_bands` refuses a band it cannot use.
- Quantities from a point series (`SERIES_QUANTITIES`, taken by `band_value`): peak, value
  at a time, last value and time of peak of the level; arrival; peak and value at a time of
  the depth; peak speed; peak, time of peak and volume (time integral) of a discharge
  hydrograph. Other quantities (a cross-section maximum, an extent score) are computed by
  the harness and placed with `band_row`.
- Row (`band_row`): `run, point, quantity, window, value, low, high, uncertainty, verdict
  (inside, below, above, no value), position, off_by, reference, reference_name,
  minus_reference, source, report_only`. The verdict uses the band widened by its
  uncertainty. There is no `passed` key: an out-of-band row is below or above, never
  passed.
- Summary: `report_only_summary(rows, comparison)` gives `{"rows", "counts" per run,
  "comparison"}` for the `report_only` key. No exit code reads it; `report.py` shows it
  in its own table.

## How the bands were read

- Packages in a band: the full shallow-water packages of Table 3.2 (p. 11), Ceasg
  included. A package is left out only where the report itself says its result departs
  from the spec or is a numerical difficulty at that point (named in each file's header).
- Values read by eye from the PDF page images. The reading uncertainty is about one small
  gridline fraction: ±0.003 to ±0.1 m on levels, ±0.04 to ±0.15 m/s on speeds, ±5 s to
  ±0.5 h on arrivals, depending on the axis.
- Arrival is the first time the level stands a fixed rise above its starting value:
  0.01 m (Tests 2 and 3), 0.05 m (Test 5, the harness's own threshold) and 0.2 m (6B,
  the 6A threshold of 0.01 m scaled by 20).
- The 6B cross-sections are drawn on Figure 4.29 without coordinates. Their ends were
  mapped by fitting the figure's pixels to the six published gauges (residual 0.6 m); the
  mapped lengths (161.8 m and 75.0 m) match the plotted axes (about 158 m and 76 m). Only
  maxima along each line are compared.

The bands were written down and committed before the first run with them and are not
changed after it.

## Out of scope

Changing gates that already exist (other than 6B's scaled comparison, which was report-only
in code already); the inflow as a discharge boundary (the survey's hypothesis for the late
Test 5 arrival); Tests 4, 6A and 7 to 8B.
