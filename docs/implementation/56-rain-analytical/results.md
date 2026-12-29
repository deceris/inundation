# Rain Against Analytical References — Results

**Status: done** (2026-12-22). Plan: [plan.md](plan.md).

**Second order changed on 2026-12-23** with commit `64d9f40`: every MUSCL number on this
page above the section [Second order after commit 64d9f40](#second-order-after-commit-64d9f40)
is from before it and no longer holds. The first-order numbers stand.

Measured on an Apple M1 Max through MoltenVK, `gpu_resident_batch`, one run each, on branch
`vb/rain` after merging `validation-benchmarks` (the numbers are bit-identical before and
after the merge). The GPU was shared with other jobs, so wall times are loose. Commands:
`python -m inundation.bench.swashes --cases macdonald_rain_subcritical,macdonald_rain_supercritical`
and `python -m inundation.bench.rain_runoff` (`just benchmark-rain`), plus the diagnostics
named below.

## Summary

- Rain enters exactly: every run's mass balance closes to 1e-8 of the rain volume, and the
  equilibrium outflow of every plane is i L to 1e-8 to 8e-4.
- SWASHES MacDonald with rain, subcritical, passes its gates with the same margin as the
  dry MacDonald case. The supercritical case misses its depth gate because `Inflow` cannot
  impose a depth; the same channel without rain misses it the same way.
- The kinematic plane at the planned 1 m cells is limited by the bed: a cell-centred bed
  drops S0·dx per cell, and where that drop nears the film depth the hydrostatic
  reconstruction turns each face into an overfall. One of the eight gated runs passes at
  dx = 1 m; at dx = 0.25 m all six S0 = 0.01 runs pass. The dry tolerance plays no part.
- The tilted V-catchment at first order follows the kinematic reference to 3.8 % (dx 20 m)
  and 4.1 % (dx 10 m) of the rain volume. MUSCL builds surges up to 6.5 m³/s, above the
  4.86 m³/s the rain can supply; the hills run at Froude 2, where roll waves grow.
- Against the seven models of Maxwell et al. (2014, Figure 6), first order at dx 10 m is
  inside their spread at 35 of 36 times; MUSCL's peak is 28 to 34 % above the highest
  published peak, and its rising limb is below every model.

## Decision: gates at dx = 0.25 m (2026-12-22)

The plane's gated resolution moved from dx = 1 m to dx = 0.25 m. The 1 m result is a known
resolution limit: the bed drop per cell over the film depth, S0·dx/H0, not an error in the
rain. Gated now: `plane_s1_i50`, `plane_s1_i100` and `plane_s1_i200` at 0.25 m, the six runs
measured inside every band in the refinement table below. `plane_s5_i100` (S0 = 0.05)
still misses at 0.25 m at first order (MUSCL is inside there) and is report-only at both
cell sizes. The four 1 m runs stay in the
harness as report-only warning rows (`*_dx1`), printed and stored in `summary.json`, never
failing it. No band changed. Logged in
[decisions.md](../../planning/decisions.md#the-rain-plane-is-gated-at-025-m-cells-1-m-stays-as-a-report-only-warning);
the confirming run is under [Harness after the decision](#harness-after-the-decision).

## SWASHES MacDonald with rain

Rain 1e-3 m/s, 200 × 2 cells, 6000 s, dry start. Gates fixed before the first run, copied
from `macdonald_long_subcritical`.

| Case | SWASHES | Depth L1 | Discharge L1 | Mass | Gates | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| Subcritical | 1 2 4 2 | 3.33e-3 | 6.15e-3 | 1.8e-8 | 1.5e-2, 1.5e-2, 5e-4 | pass |
| Supercritical | 1 2 4 4 | 6.73e-2 | 1.00e-3 | 1.0e-8 | 1.5e-2, 1.5e-2, 5e-4 | depth above, report-only |
| Supercritical, no rain (control) | 1 2 1 4 | 4.73e-2 | 2.3e-4 | 1.5e-9 | same | depth above |

The dry subcritical MacDonald case measures 5.5 to 6.1e-3 depth and 4.8e-3 discharge
(effort 31), so rain costs nothing in accuracy there.

Supercritical: SWASHES imposes q = 2.5 m²/s and h = 0.7415 m at the inlet. `Inflow`
imposes the discharge and takes the depth from the interior characteristic, so the inlet
cell stands at 0.958 m (+0.216 m). A supercritical profile carries that offset downstream:
+0.026 m at x = 50 m, +0.075 m at the bump-shaped minimum near x = 500 m, +0.047 m at the
outlet. The discharge is right to 1e-3. The control without rain misses by the same
mechanism (inlet +0.213 m). The miss belongs to the boundary, not to the rain, so after the
first run the case was made report-only (`Case.report_only`). Its gates were not changed;
its rows sit in the shared report-only layout with verdict above, inside, inside.

## Kinematic plane

L = 100 m, n = 0.03, rain for 3 t_c, recession for 3 t_c, normal-depth outlet unless
named, 100 × 2 cells (dx = 1 m). Hydrograph L1 is ∫ |q − q_ref| dt over the rain volume;
t50 errors are over t_c (rising) and over the reference's time from the end of rain
(recession). Bands, fixed before the first run: 0.05, 0.01 (equilibrium), 0.05, 0.10,
5e-4 (mass). Bold is outside its band.

| Case | S0·dx/H0 | Order | L1 | Equilibrium | Rising t50 | Recession t50 | Peak / iL | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `plane_s1_i50` | 1.07 | first | **0.095** | 1.3e-8 | **0.171** | **0.204** | 1.001 | fail |
| | | MUSCL | **0.074** | 2.0e-4 | **0.093** | 0.022 | 1.059 | fail |
| `plane_s1_i100` | 0.70 | first | **0.077** | 2.3e-8 | **0.156** | 0.060 | 1.000 | fail |
| | | MUSCL | 0.041 | 5.7e-6 | **0.060** | 0.0004 | 1.033 | fail |
| `plane_s1_i200` | 0.46 | first | 0.048 | 6.2e-4 | **0.056** | 0.090 | 1.001 | fail |
| | | MUSCL | 0.019 | 3.9e-4 | 0.042 | 0.006 | 1.021 | pass |
| `plane_s5_i100` | 5.70 | first | **0.095** | 3.5e-4 | **0.148** | **0.294** | 1.001 | fail |
| | | MUSCL | **0.074** | 7.7e-4 | **0.166** | 0.0008 | 1.132 | fail |
| `plane_s1_i100_free` | 0.70 | first | **0.076** | 3.3e-8 | **0.153** | 0.048 | 1.000 | report-only |
| | | MUSCL | 0.048 | 3.4e-7 | **0.073** | 0.052 | 1.022 | report-only |
| `plane_s02_i200` | 0.06 | first | 0.033 | 1.5e-4 | 0.024 | 0.077 | 1.000 | report-only, inside |
| | | MUSCL | 0.025 | 2.1e-4 | 0.018 | 0.058 | 1.000 | report-only, inside |

Mass balance is 6e-9 to 1.5e-8 in every run. 4400 to 10 000 steps, 35 to 65 s each.

### What limits the match: the bed step per cell

The error follows S0·dx/H0, the drop of the cell-centred bed across one cell over the
equilibrium outlet depth, not k. `plane_s02_i200` sits near the kinematic limit
(k F0² = 5.7) yet matches best, because its bed drops 2 mm per cell under 35 mm of water;
`plane_s5_i100` (k = 489) drops 50 mm per cell under 9 mm and matches worst.

At dx = 1 m the plane drains too fast: the rising limb reaches half of i L 10 to 17 % of
t_c early, and the first-order recession runs ahead of the closed form. In the recession
the outflow holds still for about 70 s and then drops in one step
(`plane_s1_i50` at dx 0.5 m, 0.64 to 0.68 h): depths in the last 20 m stay at 5.35, 5.92
and 7.54 mm to the printed digit while the plane above drains, then fall to 2.5 to 5.2 mm.
That happens when the outlet depth comes down to about 1.2 times the bed step. With the
downstream water surface below the upstream bed, the hydrostatic reconstruction gives the
face an empty downstream state, the face passes the flux of a free overfall, and Manning
friction no longer sets the discharge. Delestre et al. (2012, C. R. Math. 350:677–681,
doi:10.1016/j.crma.2012.08.004) describe this limitation of the hydrostatic reconstruction
for thin flows on slopes.

Refinement of the four gated cases (`--refine 2` and `--refine 4`, same bands; the
equilibrium column of the refined runs predates the scoring fix below and is left out):

| Case | dx [m] | S0·dx/H0 | L1 first / MUSCL | Rising t50 first / MUSCL | Recession t50 first / MUSCL |
| --- | --- | --- | --- | --- | --- |
| `plane_s1_i50` | 1 | 1.07 | 0.095 / 0.074 | 0.171 / 0.093 | 0.204 / 0.022 |
| | 0.5 | 0.53 | 0.073 / 0.047 | 0.149 / 0.053 | 0.006 / 0.006 |
| | 0.25 | 0.27 | 0.039 / 0.022 | 0.041 / 0.026 | 0.055 / 0.003 |
| `plane_s1_i100` | 1 | 0.70 | 0.077 / 0.041 | 0.156 / 0.060 | 0.060 / 0.0004 |
| | 0.5 | 0.35 | 0.044 / 0.026 | 0.044 / 0.033 | 0.072 / 0.0004 |
| | 0.25 | 0.18 | 0.023 / 0.009 | 0.017 / 0.017 | 0.036 / 0.002 |
| `plane_s1_i200` | 1 | 0.46 | 0.048 / 0.019 | 0.056 / 0.042 | 0.090 / 0.006 |
| | 0.5 | 0.23 | 0.027 / 0.011 | 0.015 / 0.022 | 0.050 / 0.007 |
| | 0.25 | 0.12 | 0.014 / 0.006 | 0.005 / 0.012 | 0.028 / 0.008 |
| `plane_s5_i100` | 1 | 5.70 | 0.095 / 0.074 | 0.148 / 0.166 | 0.294 / 0.0008 |
| | 0.5 | 2.85 | 0.077 / 0.038 | 0.121 / 0.085 | 0.229 / 0.007 |
| | 0.25 | 1.43 | 0.056 / 0.022 | 0.090 / 0.043 | 0.156 / 0.026 |

At dx = 0.25 m every S0 = 0.01 run is inside all five bands at both orders; `plane_s5_i100`
misses rising t50, L1 and recession at first order; MUSCL is inside every band (rising t50
0.043; an earlier version of this sentence said both orders missed). The non-monotone
first-order recession (`plane_s1_i50`: 0.204, 0.006, 0.055) is the overfall plateau moving
across the half-recession time as dx changes. Read in S0·dx/H0, first order is inside every
band up to 0.35 and out at 0.46; MUSCL is inside at 0.46 and out at 0.53. On real terrain the same ratio applies to the
DEM's drop per cell under a rain film: a 1 m cell on a 1 % slope under 10 mm of sheet flow
is already at 1.

### Dry tolerance

`--dry-tol 1e-5` (default 1e-4) on `plane_s1_i50` gives L1 0.0947 against 0.0948, rising
t50 0.171 against 0.171, recession 0.204 against 0.204. The film handling below
4 × dry_tol does not limit the plane: its outlet depths are 9 to 35 mm.

### Outlet condition

The free outflow gives the same result as the normal depth to within 1 % of L1 at first
order (0.076 against 0.077) and is a little worse with MUSCL (0.048 against 0.041). At
F0 = 0.52 the zero-gradient edge does not reflect enough to matter next to the bed step.

## Tilted V-catchment

3e-6 m/s for 5400 s, then 5400 s of recession, `NormalDepth(0.02)` at the channel's end.
Reference: closed-form planes into a kinematic channel (1000 cells; 2000 cells move it by
1e-4 m³/s). It reaches 4.86 m³/s, the full equilibrium, before the rain stops. Bands
(report-only, fixed before the first run): hydrograph L1 0.10, outflow at the end of rain
5 %, mass 5e-4.

| Mesh | Order | Hydrograph L1 | Q end of rain [m³/s] | Error | Peak [m³/s] | Mass | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dx 20 m, 4050 cells | first | 0.038 | 4.860 | 1.0e-4 | 4.861 | 3.5e-8 | inside |
| | MUSCL | **0.324** | 5.120 | **0.054** | 6.521 | 3.5e-8 | above |
| dx 10 m, 16 200 cells | first | 0.041 | 4.860 | 6.9e-5 | 4.861 | 3.7e-8 | inside |
| | MUSCL | **0.162** | 5.029 | 0.035 | 6.250 | 3.6e-8 | L1 above |

First order: the rising limb is ahead of the reference until about 0.7 h and behind it from
0.8 to 1.0 h, reaching equilibrium about 0.1 h later; the recession lies on the reference.
The 2D model drains the hills down their fall line (0.05, 0.02) where the reference sends
them straight to the channel. The bed drop per cell on the hills is 1.0 m (dx 20 m) under
5.3 mm of film, S0·dx/H0 = 190, far past where the plane fails, yet the outlet hydrograph
holds to 4 %. Why it does (the channel's slower response dominating the outlet, or errors
on the two hills cancelling) was not measured.

MUSCL: the rising limb is delayed (half of equilibrium at about 0.85 h against 0.62 h),
then outflow arrives in surges every 15 to 25 min, peaking at 6.5 m³/s at dx 20 m and
6.25 m³/s at dx 10 m; they continue through the recession (2.2 m³/s at 2.5 h against
0.75). Mass still closes to 4e-8, so the surges are stored water released in pulses. The
hillslope flow runs at F0 = 1.99; under Manning friction a uniform flow is unstable to roll
waves above F = 1.5, so the physics allows the pulses. First-order diffusion damps them
and MUSCL does not. Whether they are the solver's roll waves or an artefact of MUSCL on
the stepped hills was not separated: that needs a hill on a sloping-face bed, which the
cell-centred mesh does not have. `--dry-tol 1e-5` at dx 20 m, first order, gives L1
0.0379 against 0.0379.

### Against the published results

Maxwell et al. (2014, doi:10.1002/2013WR013725) was read on 2026-12-22. Its Table 3 matches
our setup in geometry, slopes, roughness, rain and timing (plan.md), so nothing was changed;
it states no outlet condition. Equilibrium, 291.6 m³/min, is Table 4's peak for four of the
seven models. Di Giammarco et al. (1996) was not read; Kumar et al. (2009) has no V-catchment.

The published spread (seven models: CATHY, HGS, PAWS, ParFlow, tRIBS+VEGGIE, OGS, PIHM) was
read from Figure 6 (p. 1542) every 5 min, 5 to 175 min, each model separated by its line
colour; the plateau reads within 0.9 m³/min of Table 4. Reading uncertainty 1 m³/min plus
the spread's slope times 0.2 min, 0.3 to 4 m³/min. The peak band is Table 4 (p. 1541),
4.800 to 4.866 m³/s. File: `inundation/bench/data/v_catchment_maxwell2014.csv`. Run:
`python -m inundation.bench.rain_runoff --cases v_catchment_dx20,v_catchment_dx10`, exit 0,
the other numbers of this section repeated to the printed digit.

| Mesh | Order | Inside (of 36) | Outside | Peak [m³/s] |
| --- | --- | --- | --- | --- |
| dx 20 m | first | 24 | above from 120 to 175 min (e.g. 0.773 against at most 0.705 at 150 min) | 4.861, inside |
| | MUSCL | 8 | below from 20 to 60 min, then outside at 18 of the 23 later times | **6.521, above** |
| dx 10 m | first | 35 | 150 min, 0.736 against at most 0.705 + 0.021 | 4.861, inside |
| | MUSCL | 16 | below from 20 to 50 min, outside from 55 to 90 min (above but at 85 min) and above at 150 to 165 min | **6.250, above** |

First order at dx 10 m runs inside the seven models' spread nearly everywhere; at dx 20 m its
recession is slower than every one of them, by about 10 % at 150 min. MUSCL leaves the spread
on both sides: its rising limb is below every model (1.86 m³/s at 50 min at dx 20 m, where
the slowest model has 4.0), and its peak, 6.52 m³/s at dx 20 m and 6.25 at dx 10 m, is 34 %
and 28 % above the highest peak any of the seven models reports (4.866 m³/s, OGS and
ParFlow). None of them rises more than 0.1 % above the equilibrium the rain can supply. That places the
surges as stored water released in pulses, as the mass balance already showed, in a case
where seven independent codes agree on a smooth plateau. It does not by itself say the
surges are a numerical artefact: all seven models solve the kinematic or diffusive wave,
which has no inertia and so cannot form roll waves, while the hills here run at F0 = 1.99,
above the Manning roll-wave threshold of 1.5. What the comparison settles is that MUSCL's
outlet hydrograph on this case is outside every published one and the first-order
hydrograph is not.

## Harness after the decision

`python -m inundation.bench.rain_runoff --output-dir .tmp/rain-bench`, 2026-12-22, branch
`vb/rain-gates`, the GPU shared: exit 0. The gated runs at dx = 0.25 m (bands as above):

| Case | Order | L1 | Equilibrium | Rising t50 | Recession t50 | Mass | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `plane_s1_i50` | first | 0.039 | 1.3e-8 | 0.041 | 0.055 | 3.3e-9 | pass |
| | MUSCL | 0.022 | 1.4e-7 | 0.026 | 0.003 | 1.1e-8 | pass |
| `plane_s1_i100` | first | 0.023 | 7.9e-9 | 0.017 | 0.036 | 5.4e-9 | pass |
| | MUSCL | 0.009 | 1.2e-7 | 0.017 | 0.002 | 2.3e-8 | pass |
| `plane_s1_i200` | first | 0.014 | 6.1e-5 | 0.005 | 0.028 | 3.9e-9 | pass |
| | MUSCL | 0.006 | 9.7e-5 | 0.012 | 0.008 | 2.5e-11 | pass |

`plane_s5_i100` at 0.25 m: first order 0.056, 5.1e-4, **0.090**, **0.156** (L1 also
outside); MUSCL 0.022, 6.1e-4, 0.043, 0.026, inside. The 1 m runs reproduce the table
above to the printed digit. Eight warning rows are printed as `warning (report-only):`
and listed under `warnings` in `summary.json`: `plane_s5_i100` first order at 0.25 m, and
every `*_dx1` run but `plane_s1_i200_dx1` MUSCL. The report-only band rows count 27 inside
and 14 above at first order, 32 and 9 with MUSCL (planes and V-catchment together). The
V-catchment rows are unchanged.

## Scoring fix during the effort

The first full run put `plane_s1_i100` at 1.7 % from equilibrium. The rain phase ends on
the solver's tick grid, so the snapshot there can sit a fraction of a tick after `rain_s`,
and the last interval of rain was then taken as the first of the recession.
`last_rain_interval` now takes the last interval whose midpoint is before the end of rain;
all equilibrium errors fell to 1e-8 to 8e-4. No band was changed. The refined runs above
were made before this fix; only their equilibrium column was affected, so it is left out.

## Not done

- Partial-equilibrium rain (rain stopping before t_c) and the Darcy-Weisbach SWASHES
  variants.
- A sloping-face or MUSCL-on-bed treatment that would let a thin film run down a stepped
  bed under friction: a solver change, out of scope.
- An `Inflow` that imposes a depth for a supercritical inlet.

## Files

- `inundation/bench/swashes.py`: `macdonald_rain_subcritical`,
  `macdonald_rain_supercritical` (report-only), `rain_m_per_s` and `report_only` per case,
  a free-outflow boundary kind, the mass balance with rain.
- `inundation/bench/rain_runoff.py`: plane and V-catchment harness, closed forms, channel
  reference, hydrograph plots; `--refine` and `--dry-tol` diagnostics.
- `inundation/bench/common.py`: `error_band`, a report-only band from 0 to a limit;
  `discharge_m3s`, a discharge read at one time, in `SERIES_QUANTITIES`.
- `inundation/bench/data/v_catchment_maxwell2014.csv`: the published V-catchment spread.
- `tests/unit/test_bench_rain_runoff.py`, `tests/unit/test_bench_swashes.py`,
  `tests/unit/test_bench_bands.py`: CPU tests of the references and the scoring.

## Second order after commit 64d9f40

Measured on 2026-12-28 on the same machine, on `validation-benchmarks` after the merge of
`main`. First order did not move by one bit; every second-order number of this page did.

**Cause.** Commit `64d9f40` ("the MUSCL gradient skips faces whose water levels are not
connected", 2026-12-23) leaves a neighbour out of a cell's gradient when the lower water
surface is less than ten dry tolerances (1 mm) above the higher bed. It was written for a
pond under a bank carrying a rain film, where the old gradient tilted the pond and drove
jets. The same test is true for a continuous film on a slope that is thinner than the bed
drop per cell plus 1 mm, so there the second-order scheme now falls back to first order.
That is the bed step of [the section above](#what-limits-the-match-the-bed-step-per-cell),
which the old gradient hid at second order. The attribution is measured, not inferred:
the three planes at dx = 0.25 m give the old numbers bit for bit with only that line
removed from the merged code, and the new ones with only that line added to the code
before the merge. The results repeat bit for bit.

**The checked planes, dx = 0.25 m, MUSCL** (limits unchanged; all still pass):

| Case | L1 before | L1 after | Rising t50 | Recession t50 |
| --- | --- | --- | --- | --- |
| `plane_s1_i50` | 0.022 | 0.042 | 0.026 | 0.003 |
| `plane_s1_i100` | 0.009 | 0.025 | 0.017 | 0.002 |
| `plane_s1_i200` | 0.006 | 0.014 | 0.012 | 0.008 |

The added error is in the late recession. The outflow stops falling when the depth at
the outlet reaches the bed drop per cell plus 1 mm (3.5 mm here), holds there, then drops
onto the first-order curve. `plane_s1_i50` uses 0.84 of its L1 limit of 0.05, 0.45 before.

**The other planes, MUSCL**, first order / MUSCL before / MUSCL after:

| Case | S0·dx / H0 | L1 | Rising t50 | Recession t50 |
| --- | --- | --- | --- | --- |
| `plane_s5_i100` | 1.43 | 0.056 / 0.022 / 0.056 | 0.090 / 0.043 / 0.090 | 0.156 / 0.026 / 0.156 |
| `plane_s1_i50_dx1` | 1.07 | 0.095 / 0.074 / 0.095 | 0.171 / 0.093 / 0.171 | 0.204 / 0.022 / 0.204 |
| `plane_s1_i100_dx1` | 0.70 | 0.077 / 0.041 / 0.083 | 0.156 / 0.060 / 0.156 | 0.060 / 0.000 / 0.475 |
| `plane_s1_i200_dx1` | 0.46 | 0.048 / 0.019 / 0.052 | 0.056 / 0.042 / 0.025 | 0.090 / 0.006 / 0.006 |
| `plane_s5_i100_dx1` | 5.70 | 0.095 / 0.074 / 0.095 | 0.148 / 0.166 / 0.148 | 0.294 / 0.001 / 0.294 |
| `plane_s1_i100_free` | 0.70 | 0.076 / 0.048 / 0.080 | 0.152 / 0.073 / 0.130 | 0.048 / 0.052 / 0.485 |
| `plane_s02_i200` | 0.06 | 0.033 / 0.025 / 0.026 | 0.024 / 0.018 / 0.018 | 0.077 / 0.058 / 0.058 |

- Where the bed drop per cell is larger than the film (ratio above 1), MUSCL now gives
  the first-order numbers to the printed digit. Where the ratio is 0.06 nothing moves.
- In between, MUSCL is about as good as first order on L1. On `plane_s1_i100_dx1` and
  `plane_s1_i100_free` its recession t50 is far worse (0.475 and 0.485): the hold of the
  outflow described above lies across the half-outflow level.
- So "MUSCL is inside every band" for `plane_s5_i100` at 0.25 m and "inside at 0.46" no
  longer hold: MUSCL is outside wherever first order is, and on `plane_s1_i200_dx1` too.
  The 0.5 m runs of the refinement table were not repeated.

**Tilted V-catchment, MUSCL.** The surges are gone:

| Mesh | L1 before | L1 after | Peak before | Peak after | Inside the published spread, of 36 |
| --- | --- | --- | --- | --- | --- |
| dx 20 m | 0.324 | 0.038 | 6.52 m³/s | 4.861 m³/s | 8 before, 24 after |
| dx 10 m | 0.162 | 0.094 | 6.25 m³/s | 4.863 m³/s | 16 before, 24 after |

At 20 m the MUSCL hydrograph equals the first-order one in the printed digits; at 10 m it
is smooth and inside the 10 % limit, but further from the reference than first order
(0.041). The account of roll waves above describes the code before the commit.

**In the harness** every run is now a check
([effort 72](../72-checks-and-explanations/plan.md)). The MUSCL failures on the steep
plane and the 1 m planes carry the bed-step explanation with this section as its
document. Not established: why the outflow holds a constant value while the scheme
switches, and whether the smaller MUSCL error before the commit was right for the right
reason (the old gradient mixed the levels of two cells whose water does not meet at the
face). A question for the author of the commit is recorded in
[`decisions-for-review.md`](../55-benchmark-survey/decisions-for-review.md).
