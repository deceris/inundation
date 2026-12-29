# Liège Flow Split — Plan

**Status: done, see [results.md](results.md).**

## Why

`inundation/bench/liege.py` gets the Liège inlet depths right but the outflow split wrong:
district outlet 2 is about 4 points low in 40 of 40 tests, and bifurcation branch 1 is off
by −26 to +16 points, worse as depth over width grows. Published 2D results on the same
data are within 2.5 points, 4 at worst
([junctions-and-events.md](../55-benchmark-survey/junctions-and-events.md) Part A). Li et
al. (2021, WRR, doi:10.1029/2021WR029666) find that ±1 mm at an outlet moves the
bifurcation split by up to 46 points at F = 0.2, and they ran 40 cells across a street;
the harness runs 20. This effort finds which of these explains our error.

## Scope

Investigation. No solver, shader or gate change. The harness gets diagnostic options that
leave a default run unchanged (same jobs, names, gate values and state hash):

- `--tests layout:i,j;layout:k` runs only those test indices;
- `--reconstruction muscl`;
- `--outlet-shift-mm D` adds, per test, one run per outlet with its prescribed depth moved
  by −D and by +D, one outlet at a time (first grid only);
- `--save-state` keeps each final state as `<job>-state.npz`;
- every row now carries `outlet_profile`: per outlet, the depth of the first ten cell rows
  inside the open end averaged over the steady window (270–300 s), minus the target, the
  extrapolation of rows 0 and 1 to the end, the spread across the street and over the
  window, and the outward Froude number of the row-0 cells (a cell at Froude ≥ 1 is
  released past the stage by `ghost_state`).

Added after E1, when E1 showed the separation bubble feeding through the stage outlet
(see results §4): `--outlet-rating-iterations N`, which reruns each test with outflow-only
rated outlets whose coefficients are searched until the outlets hold the measured depths.

## Subset, fixed before any run

One test per process, as the harness does. Chosen to span series, depth over width and
the outlet-depth ratio `r = h1/h3`; indices are into `benchmark_assets/liege/runs.json`.

| Layout | Index | Series, test | h/w | r | Measured split |
|---|---|---|---|---|---|
| bifurcation | 2 | M1_A EV 15 | 0.18 | 1.00 | QR1 10.2 |
| bifurcation | 22 | M1_F EV 4 | 0.63 | 0.99 | QR1 5.7 |
| bifurcation | 44 | M2_D EV 10 | 0.24 | 0.80 | QR1 69.9 |
| bifurcation | 51 | M2_D EV 4 | 0.58 | 0.80 | QR1 78.2 |
| bifurcation | 57 | M3_E EV 25 | 0.10 | 0.70 | QR1 62.2 |
| bifurcation | 60 | M3_E EV 4 | 0.56 | 0.70 | QR1 80.9 |
| district | 2 | Fr0_2 EV 12.5 | 0.21 | — | QR2 22.4 |
| district | 17 | Fr0_2 EV 5 | 0.53 | — | QR2 22.5 |
| district | 25 | Fr0_6 EV 17.9 | 0.22 | — | QR2 24.0 |
| district | 34 | Fr0_6 EV 5 | 0.73 | — | QR2 23.0 |

h/w is the measured inlet depth over the 0.2 m street.

## Experiments, in order

1. **Outlet boundary.** What the facility controls and where, from Li et al. 2022 (Sci
   Data) and 2021 (WRR), against what the harness imposes (`Stage` on the end line of each
   outlet street). E1: the subset at 1 cm (20 cells across), first order, with
   `outlet_profile`: is the outlet depth held to 0.1 mm over the steady window, does any
   outlet cell go supercritical, and does the run reproduce the reported errors. E2:
   `--outlet-shift-mm 1` on the subset at 1 cm, the split's sensitivity to ±1 mm at each
   outlet, against the error. Partial reflection of the stage boundary only matters if E1
   shows the outlet depth moving over the window; checked there.
2. **Mesh.** E3: 2, 1 and 0.5 cm (10, 20, 40 cells across), first order and MUSCL, on
   bifurcation 44, 51, 60 and district 17; first order at 2 cm on the whole subset.
3. **Pattern.** Errors of E1 against Froude number and h/w, beside the published ±1 mm
   sensitivity, which falls as depth grows (Li 2021 WRR §4.1).
4. Whatever E1–E3 leave open: the final velocity fields of E1 (`--save-state`) show where
   the flow separates in each branch and how far the recirculation reaches.

Pass criteria for a cause: it moves the split by at least the size of the error, in the
right direction, on the tests where the error is large, and not on those where it is small.

## Fix

A fix confined to the harness and clearly right is applied as its own commit, with the
subset before and after. Anything in the solver is shown on a minimal case and stopped.
