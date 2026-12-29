# EA Tests 2, 3, 5 and 6B Against the Packages' Envelopes — Results

**Status: done (report-only). See [plan.md](plan.md).**

## What was fixed beforehand

All 76 bands (Test 2: 32, Test 3: 7, Test 5: 16, Test 6B: 21), the LISFLOOD-FP 8.0 rows of
Test 5, the arrival thresholds (`rise_m`), the reading uncertainties, the 6B cross-section
lines and the code that places a run in a band were committed in `afc070d`, before the
first run with them. No band was changed afterwards. The later move to the shared band
columns (`BAND_COLUMNS`, `t_from_s`, `wet_only`, `reference`, `reference_name`) only
rewrote the file layout; a check against `afc070d` confirmed every point, quantity, time,
low, high, uncertainty, rise and HEC-RAS value is unchanged.

A band is the spread of the full shallow-water packages on the report's figure, widened
on both sides by the reading uncertainty. Position 0 is the band's low edge, 1 its high
edge (not widened).

## Runs

GPU (`gpu_resident_batch`, MoltenVK on macOS), harness defaults. Tests 5 and 6 run first
order and MUSCL. Tests 2 and 3 ran first order only at first; their MUSCL runs, added
later with the `--reconstructions` switch, are in "First order against MUSCL on Tests 2,
3 and 4" below.
Logs and `summary.json` in `.tmp/logs/` and `.tmp/runs/` of the worktree (not in git).

Every hard gate passed in every run (volume, positivity, repeat-run determinism and the
harness's own gates), except the 6A first-order G5 peak-level gate (0.071 m against
0.08-0.125 m), which failed before this work too and is not touched here. 6B now passes:
volume error 7e-11 (first order), no clamp, repeat runs identical at both orders.

All four harnesses were run after merging `validation-benchmarks` (mesh verdict gate, two
bit-identical performance changes); for Tests 2, 3 and 5 every envelope value is the same
to the last digit as in the run before the merge. The Test 6 run before the merge was
stopped in 6B, so its numbers are from after the merge only.

## Summary

| Test | Run | Inside | Below | Above | Note |
|---|---|---|---|---|---|
| 2 | first order | 32 | 0 | 0 | seven final levels within 5 % of a band edge; P2 arrival inside only by the reading uncertainty |
| 2 | MUSCL | 32 | 0 | 0 | final levels off the band edges; arrivals later, P2 and P8 inside only by the reading uncertainty |
| 3 | first order | 6 | 1 | 0 | P2 peak level 9.797 m, band 9.805-9.836 m ± 0.003 |
| 3 | MUSCL | 7 | 0 | 0 | P2 peak level 9.808 m |
| 5 | first order | 16 | 0 | 0 | |
| 5 | MUSCL | 16 | 0 | 0 | |
| 6B | first order | 20 | 0 | 1 | G6 level at 90 s 4.567 m, band 4.30-4.45 m ± 0.1 |
| 6B | MUSCL | 19 | 0 | 2 | G6 level at 60 s; XS1 peak speed 9.22 m/s, band 8.2-9.05 ± 0.15 |

## Test 2 (floodplain depressions)

32 of 32 inside. Points 9 and 13-16 stay dry, as in every package. Values that sit at an
edge of the band:

| Point | Quantity | Value | Band | Position |
|---|---|---|---|---|
| P2 | arrival | 5160 s | 3240-4680 s ± 1800 | 1.33 (inside only by the reading uncertainty) |
| P2 | level at 48 h | 8.870 m | 8.870-8.885 m | 0.02 |
| P3 | level at 24 h | 9.206 m | 9.205-9.220 m | 0.05 |
| P5 | level at 48 h | 8.246 m | 8.130-8.250 m | 0.97 (HEC-RAS 8.185) |
| P6 | level at 48 h | 8.620 m | 8.620-8.630 m | 0.03 |
| P10 | level at 48 h | 8.097 m | 8.050-8.100 m | 0.95 (HEC-RAS 8.095) |
| P12 | level at 24 h | 8.894 m | 8.855-8.895 m | 0.98 |

Final levels sit at the low edge in the upper depressions (P2, P3, P4, P6, P7, P8) and
at the high edge in the lowest ones (P5, P10, P12): slightly more water passes down the
chain of depressions than in the packages' middle.

## Test 3 (momentum over an obstruction)

| Point | Quantity | Value | Band | Verdict | HEC-RAS |
|---|---|---|---|---|---|
| P1 | arrival | 69 s | 60-90 s ± 5 | inside | 65 s |
| P1 | peak level | 9.991 m | 9.980-10.020 m ± 0.005 | inside | |
| P1 | level at 600 s | 9.991 m | 9.975-9.995 m ± 0.005 | inside | 9.980 m |
| P1 | peak speed (to 300 s) | 2.01 m/s | 1.6-2.6 m/s ± 0.05 | inside | 2.05 m/s |
| P2 | arrival | 183 s | 140-185 s ± 5 | inside | 130 s |
| P2 | peak level | 9.797 m | 9.805-9.836 m ± 0.003 | **below** by 0.005 m | |
| P2 | level at 600 s | 9.797 m | 9.800-9.830 m ± 0.003 | inside (at the widened edge) | 9.829 m |

Behind the obstruction the solver ponds 3 to 4 cm less than the packages and 3 cm less than
HEC-RAS, and the water reaches P2 late (183 s against 140-185 s). Upstream (P1) it sits
in the middle of the packages. MUSCL closes the P2 gap (see below).

## Test 5 (valley flooding)

16 of 16 inside at both orders.

| Point | Quantity | Band | First order | MUSCL | HEC-RAS |
|---|---|---|---|---|---|
| P1 | arrival | 1260-1620 s ± 180 | 1620 s (1.00) | 1620 s (1.00) | 1380 s |
| P1 | peak level | 174.60-175.05 m | 174.777 (0.39) | 174.863 (0.58) | 174.70 |
| P1 | level at 12 h | 172.20-172.40 m | 172.277 (0.38) | 172.306 (0.53) | 172.33 |
| P1 | peak speed | 2.00-2.72 m/s | 2.04 (0.05) | 2.28 (0.39) | 2.05 |
| P3 | arrival | 2880-3600 s ± 180 | 3420 s (0.75) | 3360 s (0.67) | 3000 s |
| P3 | peak level | 155.80-156.00 m | 156.019 (1.09) | 155.942 (0.71) | 155.85 |
| P3 | level at 20 h | 152.60-152.80 m | 152.592 (-0.04) | 152.608 (0.04) | 152.80 |
| P3 | peak speed | 1.75-2.45 m/s | 1.84 (0.13) | 2.07 (0.46) | 1.75 |
| P4 | arrival | 4680-5940 s ± 180 | 5520 s (0.67) | 5400 s (0.57) | 5040 s |
| P4 | peak speed | 1.60-2.25 m/s | 1.71 (0.17) | 1.84 (0.37) | 1.70 |
| P5 | arrival | 10080-12060 s ± 360 | 12000 s (0.97) | 11940 s (0.94) | 10980 s |
| P5 | level at 30 h | 148.45-148.85 m | 148.683 (0.58) | 148.672 (0.56) | 148.55 |
| P7 | arrival | 3240-3960 s ± 180 | 3720 s (0.67) | 3660 s (0.58) | 3420 s |
| P7 | peak level | 155.55-155.85 m | 155.785 (0.78) | 155.747 (0.66) | 155.70 |
| P7 | level at 16 h | 152.80-153.00 m | 152.845 (0.22) | 152.845 (0.22) | |
| P7 | peak speed | 1.20-1.60 m/s ± 0.04 | 1.53 (0.82) | 1.43 (0.57) | 1.35 |

Arrivals sit in the late half of the packages (position 0.6-1.0) and 9-17 % later than
HEC-RAS, as the survey said. Against LISFLOOD-FP 8.0 DG2 on 10 m, with the same 0.05 m
threshold applied to its gauge series, the gap is smaller:

| Point | Ours, first order | Ours, MUSCL | LISFLOOD-FP DG2 10 m | First order minus DG2 |
|---|---|---|---|---|
| P1 | 1620 s | 1620 s | 1600 s | +20 s (+1 %) |
| P2 | 2580 s | 2580 s | 2600 s | -20 s (-1 %) |
| P3 | 3420 s | 3360 s | 3300 s | +120 s (+4 %) |
| P4 | 5520 s | 5400 s | 5400 s | +120 s (+2 %) |
| P5 | 12000 s | 11940 s | 11600 s | +400 s (+3 %) |
| P6 | 1860 s | 1860 s | 1900 s | -40 s (-2 %) |
| P7 | 3720 s | 3660 s | 3600 s | +120 s (+3 %) |

Part of the "late against HEC-RAS" is the threshold: HEC-RAS's arrival is read off its
plot where the level starts to rise. Peak levels are within 0.13 m of DG2 at every point.
First-order peak speeds are 0.12-0.36 m/s below DG2 at P1-P6; MUSCL is within 0.25 m/s
everywhere (closer at P1-P4 and P7, faster at P6).

The Test 5 run after the merge gives the same values to the last digit, envelope and
LISFLOOD-FP rows alike. A first attempt of it, run at the same time as Tests 2, 3 and 6,
stopped at 82 s with "the device no longer runs submitted work"; run alone it finished
without a stall.

## Test 6B (dam break through a building, larger scale)

Test 6B is no longer held to Test 6A's laboratory bands scaled by Froude: its Manning's n
is 0.05 against 6A's 0.01, so it is not 6A at a larger scale. It is placed in the envelope
of the packages on the report's own 6B figures (4.27 levels, 4.28 speeds, 4.30 and 4.31
cross-section maxima). Times in seconds after the break; peaks are over 0-600 s.

| Point | Quantity | Band | First order | MUSCL | HEC-RAS |
|---|---|---|---|---|---|
| G2 | arrival (0.2 m rise) | 5-10 s ± 5 | 7 s | 8 s | |
| G2 | peak level | 2.80-3.25 m ± 0.05 | 2.785 (-0.03) | 2.770 (-0.07) | 2.83 |
| G2 | level at 600 s | 1.25-1.35 m ± 0.05 | 1.278 | 1.276 | |
| G2 | peak speed | 4.5-5.4 m/s ± 0.1 | 4.87 (0.41) | 4.69 (0.21) | 4.1 |
| G4 | arrival | 10-15 s ± 5 | 12 s | 13 s | |
| G4 | peak level | 2.05-2.50 m ± 0.05 | 2.014 (-0.08) | 2.043 (-0.02) | 2.21 |
| G4 | level at 600 s | 1.25-1.35 m ± 0.05 | 1.275 | 1.273 | |
| G4 | peak speed | 3.9-4.9 m/s ± 0.1 | 4.48 (0.58) | 4.53 (0.63) | 4.35 |
| G5 | arrival | 15-20 s ± 5 | 20 s | 21 s | 19 s |
| G5 | peak level | 1.85-2.45 m ± 0.05 | 1.917 (0.11) | 1.840 (-0.02) | 1.94 |
| G5 | level at 600 s | 1.25-1.35 m ± 0.05 | 1.274 | 1.272 | |
| G6 | level at 20 s | 6.95-7.10 m ± 0.1 | 7.163 | 7.140 | 7.05 |
| G6 | level at 60 s | 5.40-5.55 m ± 0.1 | 5.642 | **5.676 above** | 5.40 |
| G6 | level at 90 s | 4.30-4.45 m ± 0.1 | **4.567 above** | 4.504 | |
| G6 | level at 150 s | 3.20-3.45 m ± 0.1 | 3.420 | 3.399 | |
| G6 | level at 200 s | 2.50-2.70 m ± 0.1 | 2.745 | 2.712 | |
| G6 | level at 300 s | 1.75-1.90 m ± 0.1 | 1.967 | 1.943 | |
| G6 | level at 600 s | 1.28-1.38 m ± 0.1 | 1.295 | 1.284 | 1.30 |
| XS1 | peak speed along the line | 8.20-9.05 m/s ± 0.15 | 8.67 | **9.22 above** | 8.55 |
| XS2 | peak depth along the line | 2.70-3.10 m ± 0.05 | 2.694 | 2.862 | 2.85 |
| XS2 | peak speed along the line | 4.0-6.2 m/s ± 0.1 | 4.52 | 5.25 | 4.98 |

The survey's "G5 first peak 1.69 m against about 1.8-2.45 m" is the harness's own G5 peak
over the first wave (`g5_peak_level_m`: 1.691 first order, 1.812 MUSCL). The packages'
band is the largest level on the plotted 600 s, which the solver reaches later (1.917 m
first order): over the whole plot G5 is inside at both orders. On the first wave alone the
first order is below the packages' low edge, MUSCL at it.

The reservoir (G6) empties more slowly than the packages: its level is above the high
edge at 20, 60, 90, 200 and 300 s (first order by 0.06, 0.09, 0.12, 0.05 and 0.07 m;
inside only by the 0.1 m reading uncertainty except at 90 s), at the high edge at 150 s,
and back in the band at 600 s.
Downstream the final levels (1.27-1.30 m) sit at the low edge. Peak levels at G2 and G4
are at the low edge, speeds in the middle. MUSCL raises the peak speed along XS1 by
0.55 m/s, past the packages' high edge.

First order against MUSCL on the 21 bands: first order closer on 2, MUSCL on 1, both
inside on the rest (`comparison` in `summary.json`; `report_only.comparison` before
effort 72).

## First order against MUSCL on Tests 2, 3 and 4

`floodplain_depressions.py`, `momentum_obstruction.py` and `flood_propagation.py` take
`--reconstructions` (`first_order`, the default, and `muscl`), as Tests 1, 5 and 6 do. A
MUSCL run is a case of its own (`eggbox-muscl`, `obstruction-muscl`,
`propagation-muscl`); its envelope rows carry the run `gpu_resident_batch-muscl`, and
`comparison` (before effort 72: `report_only.comparison`) places the two orders side by
side on every band. The bands are
the ones above, unchanged.

Without the switch a run is the run it was: first order is the workflow's default, and
the first-order rows below match the ones above to the last printed digit (Test 3: 4 130
steps, P2 depth 0.04735 m; Test 2: 112 549 steps, as in
[48-source-dt-bound](../48-source-dt-bound/results.md); Test 4: 76 221 steps and arrival
error 5.88e-2, as in [24-solver-accuracy-fixes](../24-solver-accuracy-fixes/results.md)).

Runs on 2026-12-22, `gpu_resident_batch`, MoltenVK. Test 3 with the harness defaults (one
warm-up, two repeats; repeat runs within the determinism gate at both orders). Tests 2
and 4 with `--warmup 0 --repeats 1` to keep the GPU load short (the GPU was shared), so
their determinism checks were not run. Every hard gate passed at both orders.

### Test 3

| Point | Quantity | Band | First order | MUSCL | HEC-RAS |
|---|---|---|---|---|---|
| P1 | arrival | 60-90 s ± 5 | 69 s (0.30) | 69 s (0.30) | 65 s |
| P1 | peak level | 9.980-10.020 m ± 0.005 | 9.991 (0.28) | 9.989 (0.23) | |
| P1 | level at 600 s | 9.975-9.995 m ± 0.005 | 9.991 (0.78) | 9.987 (0.61) | 9.980 |
| P1 | peak speed (to 300 s) | 1.6-2.6 m/s ± 0.05 | 2.01 (0.41) | 2.24 (0.64) | 2.05 |
| P2 | arrival | 140-185 s ± 5 | 183 s (0.96) | 159 s (0.42) | 130 s |
| P2 | peak level | 9.805-9.836 m ± 0.003 | **9.797 below** (-0.24) | 9.808 (0.09) | |
| P2 | level at 600 s | 9.800-9.830 m ± 0.003 | 9.797 (-0.08) | 9.808 (0.26) | 9.829 |

MUSCL closes the P2 gap: 9.808 m, inside the packages' band, the same value as the
survey's separate MUSCL run (9.808 m). More water crosses the crest (P2 depth 0.058 m
against 0.047 m), it arrives at P2 24 s earlier, in the middle of the band, and the P1 peak
speed is 0.23 m/s higher. P1 levels drop by 2 to 4 mm, inside the band at both orders.
P2 is still 2 cm under HEC-RAS (9.829 m). Volume drift 2.4e-8 (MUSCL) and 2.6e-8 (first
order); the still-water control leaves P2 dry at both orders. Comparison: first order
closer on 0 bands, MUSCL on 1 (P2 peak level), both inside on 6.

### Test 2

32 of 32 inside at both orders. Positions (0 low edge, 1 high edge) where the orders
differ most:

| Point | Quantity | Band | First order | MUSCL | HEC-RAS |
|---|---|---|---|---|---|
| P2 | arrival | 3240-4680 s ± 1800 | 5160 s (1.33) | 6060 s (1.96) | |
| P2 | level at 48 h | 8.870-8.885 m | 8.870 (0.02) | 8.877 (0.47) | 8.877 |
| P3 | level at 24 h | 9.205-9.220 m | 9.206 (0.05) | 9.215 (0.66) | |
| P3 | peak level | 9.325-9.345 m | 9.336 (0.54) | 9.344 (0.93) | 9.345 |
| P4 | peak level | 9.725-9.755 m | 9.737 (0.41) | 9.754 (0.96) | 9.74 |
| P5 | level at 48 h | 8.130-8.250 m ± 0.01 | 8.246 (0.97) | 8.226 (0.80) | 8.185 |
| P6 | arrival | 6480-9360 s ± 1800 | 6960 s (0.17) | 9360 s (1.00) | |
| P6 | level at 48 h | 8.620-8.630 m | 8.620 (0.03) | 8.627 (0.71) | 8.628 |
| P7 | level at 24 h | 8.955-8.970 m | 8.956 (0.05) | 8.965 (0.69) | |
| P8 | arrival | 1800-2880 s ± 900 | 2640 s (0.78) | 3120 s (1.22) | |
| P10 | level at 48 h | 8.050-8.100 m | 8.097 (0.95) | 8.083 (0.67) | 8.095 |
| P12 | level at 24 h | 8.855-8.895 m | 8.894 (0.98) | 8.887 (0.81) | |

Bands are ± 0.005 m on levels unless shown. MUSCL moves the final levels off the band edges
toward the middle: the upper depressions (P2, P3, P6, P7, P8) from 0.02-0.11 to 0.43-0.71,
the lowest ones (P5, P10, P12) from 0.95-0.98 to 0.67-0.81. Less water passes down the
chain than at first order, which is closer to the packages' middle and, at P2 and P6,
within 1 mm of HEC-RAS. Peak levels in the upper depressions rise (P3, P4 to
0.93-0.96). Arrivals are later at every wetted point, by 17 to 48 % (P1 9960 to 12660 s,
P11 8160 to 11460 s, P10 11760 to 17460 s); P2 and P8 now sit past the high edge and are
inside only by the reading uncertainty, P6 at the edge. Points 9 and 13-16 stay dry. With
the 0.01 m rise, arrivals depend on how thin the first film is, and MUSCL wets later.
Volume drift 2.6e-9 (MUSCL) and 4.4e-9 (first order); ponded storage 0.997 and 0.999.
Comparison: both inside on all 32 bands. MUSCL took 113 583 steps and 53 s against 112 549
steps and 39 s.

### Test 4

Test 4 has no envelope rows; its gates compare with the axisymmetric reference at 2 h.

| Quantity | Gate | First order | MUSCL |
|---|---|---|---|
| max arrival error | 0.10 | 0.059 | 0.062 |
| depth L1 at 2 h | 0.05 | 0.025 | 0.004 |
| speed L1 at 2 h | 0.05 | 0.014 | 0.008 |
| isotropy excess | 0.02 m | -0.001 m | 0.001 m |
| volume drift | 1e-3 | 2.3e-8 | 2.1e-8 |
| clamp mass, probe run to 2 h | (report-only) | 0 m³ | 0 m³ |
| steps, wall | | 76 221, 44 s | 78 609, 56 s |

MUSCL brings the depth and speed profiles onto the reference (depth L1 six times smaller)
but not the front: first order runs ahead of the reference by up to 6 % (61 against 64.4
min at 424 m), MUSCL behind it by up to 6 % (17 against 16 min at 100 m, 62 against
60.5 min at 400 m). Both are inside the 10 % gate.

The comment on `GATE_VOLUME_DRIFT_REL` in `flood_propagation.py` said the positivity clamp
adds mass and is one of two opposite terms in the drift. That contradicted
[19-grid-convergence](../19-grid-convergence/results.md) (the clamp contributes 0) and
predated the compensated update of
[24-solver-accuracy-fixes](../24-solver-accuracy-fixes/results.md), which took the drift
from 2.6e-4 to about 2e-8. The comment now says that. The harness's untimed probe run
counts the clamp (`probe_clamp_mass_m3` in `summary.json`, report-only): 0 m³ at both
orders on the spec grid at 2 h, the configuration the old comment quoted as -38.98 m³.
Counting it leaves the state unchanged: on a 50 × 100 grid to 2 h, `h` and `hu` were
bit-identical with and without the count at both orders, clamp 0 m³.

## Open

- Test 3 P2 sits below the packages at first order; MUSCL brings it inside (below). The
  first order stays the harness default; whether the gated suite should run MUSCL is not
  decided here.
- 6B: the reservoir drains slower than the packages; whether that is the breach width,
  the inflow schedule or the roughness was not looked at (report-only, no gate moved).
- Test 2 and Test 3 arrivals rely on the report's own threshold-free plots; the 0.01 m
  rise is our choice, fixed beforehand.
