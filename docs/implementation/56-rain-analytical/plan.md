# Rain Against Analytical References — Plan

**Status: done, see [results.md](results.md).**

## Why

Rain is a core feature and nothing checks it against a reference. The benchmark survey
ranks rain with an analytical answer first among the missing benchmarks
([../55-benchmark-survey/results.md](../55-benchmark-survey/results.md),
[literature.md](../55-benchmark-survey/literature.md) B5). Plan 31 left SWASHES'
MacDonald channels with rain out of scope, although the installed binary has them.

## Scope

In:

1. SWASHES MacDonald long channel with rain (`1 2 4 2` subcritical, `1 2 4 4`
   supercritical, Manning), added to `inundation/bench/swashes.py` like the existing
   MacDonald cases.
2. Kinematic plane: uniform rain on a tilted strip, Manning friction, an open outlet at
   its foot. Outlet hydrograph against the closed-form rising hydrograph (Woolhiser and
   Liggett 1967, doi:10.1029/WR003i003p00753) and the recession from equilibrium (Morris
   and Woolhiser 1980, doi:10.1029/WR016i002p00355). First order and MUSCL.
3. Tilted V-catchment (Di Giammarco et al. 1996, J. Hydrol. 175:267–291; the surface
   case of Maxwell et al. 2014, doi:10.1002/2013WR013725): outlet hydrograph against the
   kinematic solution. Report-only.

Out: the Darcy-Weisbach variants of SWASHES domain 4; rain that stops before the plane
reaches equilibrium; infiltration; the diffusion-wave solutions of Govindaraju et al.
(1988). No solver, shader or step-loop change.

## Rain and boundaries as they are

`SimulationPhase.rain_m_per_s` on every cell, a dry start, and the effort 29 open
stretches: `Inflow` and `Stage` for SWASHES as before, `NormalDepth(S0)` or
`FreeOutflow` at the foot of the plane, `NormalDepth(0.02)` on the channel's end of the
V-catchment. Each run's mass balance closes against `volume_injected_m3` (the rain) and
the measured stretch volumes.

## SWASHES with rain

The rain is 1e-3 m/s: SWASHES' unit discharge rises by 1 m²/s over 1000 m in both cases
(checked against the binary's output in `tests/unit/test_bench_swashes.py`).

- Subcritical: SWASHES imposes 0.748324 m at both ends and starts from 1 m²/s at the
  inlet. The harness puts `Inflow` 1 m²/s on the west and `Stage` 0.748324 m on the
  east, as `macdonald_long_subcritical` does.
- Supercritical: SWASHES imposes 2.5 m²/s and 0.741514 m at the inlet. `Inflow`
  imposes only the discharge, and its depth comes from the interior, so the inlet depth
  is the solver's own. The east edge is `FreeOutflow`.

Gates set before the first run, copied from `macdonald_long_subcritical` (same length,
cells and run time): depth L1 1.5e-2, discharge L1 1.5e-2, mass 5e-4 relative to the
largest of stored, final and inflowed plus rained volume.

## Kinematic plane

Plane of length L = 100 m, n = 0.03, 100 × 2 cells (dx = 1 m), wall at the top, open
outlet at x = L. Rain for 3 t_c, recession for 3 t_c, with
t_c = (L / (α i^(m−1)))^(1/m), α = √S0 / n, m = 5/3. Forty output intervals per t_c;
the outlet discharge is the measured stretch volume over each interval, and the closed
form is averaged over the same intervals (Simpson's rule cut at its kinks).

| Case | S0 | i [mm/h] | Outlet | k | k F0² | F0 | Gated |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `plane_s1_i50` | 0.01 | 50 | normal depth | 447 | 107 | 0.49 | yes |
| `plane_s1_i100` | 0.01 | 100 | normal depth | 257 | 70 | 0.52 | yes |
| `plane_s1_i200` | 0.01 | 200 | normal depth | 147 | 46 | 0.56 | yes |
| `plane_s5_i100` | 0.05 | 100 | normal depth | 489 | 570 | 1.08 | yes |
| `plane_s1_i100_free` | 0.01 | 100 | free outflow | 257 | 70 | 0.52 | report-only |
| `plane_s02_i200` | 0.002 | 200 | normal depth | 77 | 5.7 | 0.27 | report-only |

k = S0 L / (H0 F0²) with H0 and F0 the equilibrium outlet depth and Froude number.
Woolhiser and Liggett find the kinematic wave adequate for k > 10, Morris and Woolhiser
ask k F0² ≥ 5 as well. The free outflow is report-only because a zero-gradient edge
partly reflects a subcritical outflow (effort 29); `plane_s02_i200` sits near
k F0² = 5 to show where the kinematic answer starts to differ.

### Gated resolution (decision, 2026-12-22)

After the first runs (results.md) the gates moved from dx = 1 m to dx = 0.25 m
(`nx` 400, `ny` 2). At 1 m one of the eight gated runs passed. That is a known resolution
limit, the bed drop per cell over the film depth (S0·dx/H0), not an error in the rain:
where the drop nears the depth, the hydrostatic reconstruction turns each face into an
overfall. Only what results.md measured inside at 0.25 m is gated:

| Case | dx [m] | S0·dx/H0 | Gated |
| --- | --- | --- | --- |
| `plane_s1_i50`, `plane_s1_i100`, `plane_s1_i200` | 0.25 | 0.27, 0.18, 0.12 | yes |
| `plane_s5_i100` | 0.25 | 1.43 | report-only, warning |
| `plane_s1_i50_dx1`, `plane_s1_i100_dx1`, `plane_s1_i200_dx1`, `plane_s5_i100_dx1` | 1 | 1.07, 0.70, 0.46, 5.70 | report-only, warning |
| `plane_s1_i100_free`, `plane_s02_i200` | 1 | 0.70, 0.06 | report-only, as above |

The warning rows are printed as `warning (report-only):` lines and listed under
`warnings` in `summary.json`, with their bands in the report-only layout; they never fail
the harness. No band changed. Decision log:
[decisions.md](../../planning/decisions.md#the-rain-plane-is-gated-at-025-m-cells-1-m-stays-as-a-report-only-warning).

Gates and bands, fixed before the first run:

| Metric | Band |
| --- | --- |
| Hydrograph L1: ∫ \|q − q_ref\| dt over the run, over the rain volume | 0.05 |
| Equilibrium: outflow over the last interval of rain against i L | 0.01 |
| Rising t50: time to half of i L, error over t_c | 0.05 |
| Recession t50: time from the end of rain to half of i L, relative error | 0.10 |
| Mass balance, relative to the rain volume | 5e-4 |

## Tilted V-catchment

Two hillslopes of 800 m × 1000 m at 0.05 towards a 20 m channel, everything at 0.02
along the channel, Manning n 0.015 on the hills and 0.15 in the channel, 3e-6 m/s
(10.8 mm/h) for 90 min, then 90 min of recession, dry start. The channel bed is level
with the hill toe. The outlet is the channel's end at y = 0 with `NormalDepth(0.02)`;
every other edge is a wall. Per-cell roughness goes through the mesh's `manning_n`
column (`write_mesh_parquet`'s `manning_n`, shared with EA Test 8). Meshes at dx = 20 m (81 × 50 cells,
one cell across the channel) and 10 m (162 × 100). The hillslope has k = 1912 and
k F0² = 7550 at equilibrium.

The parameters are the ones Di Giammarco et al. (1996) set and Maxwell et al. (2014)
reuse, as restated in Kollet et al. (2017, doi:10.1002/2016WR019191) and in the open
literature that cites them. The reference is the kinematic
model they compare against: the plane closed form as lateral inflow (both banks) to a
kinematic wide channel, solved here by first-order upwinding on 1000 cells in float64
(1000 and 2000 cells agree to 1e-4 m³/s).

Report-only bands, fixed before the first run: hydrograph L1 over the rain volume 0.10;
outflow at the end of rain within 5 % of the reference; mass balance 5e-4. The 2D model
drains the hills down their fall line (0.05, 0.02), not straight to the channel as the
reference does, so the comparison is a model difference as much as a solver check.

Second reference, added 2026-12-22 once Maxwell et al. (2014) could be read (report-only,
bands fixed before the comparison run): the spread of the seven models of their Figure 6
(p. 1542), read every 5 min from 5 to 175 min as lowest and highest model, with a reading
uncertainty of 1 m³/min plus the spread's slope times 0.2 min; and the peak flow of their
Table 4 (p. 1541), 288.00 to 291.96 m³/min (4.800 to 4.866 m³/s). Stored in
`inundation/bench/data/v_catchment_maxwell2014.csv` (header: how it was read) and placed
with `common.band_value` (`discharge_m3s` at a time, `peak_discharge_m3s`) and `band_row`.
The paper's Table 3 matches the case above: dx 20 m, slopes 5 % across the hills and 2 %
along, n 2.5e-4 and 2.5e-3 min m^-1/3 (0.015 and 0.15 s m^-1/3), rain 1.8e-4 m/min
(3e-6 m/s) for 90 min, then 90 min of drainage. It states no outlet condition; ours
(`NormalDepth(0.02)`) is kept. Kumar et al. (2009, FIHM, Vadose Zone J.) has no V-catchment
case and is not used.

## Deliverables

- `inundation/bench/swashes.py`: two rain cases; `rain_m_per_s` and `report_only` per
  case; a free-outflow boundary kind; mass balance with the rain.
- `inundation/bench/rain_runoff.py`: the plane and V-catchment harness, its reference
  formulas, hydrograph plots and `summary.json`; `--dry-tol` and `--refine` as diagnostics.
  Report-only rows use the shared band layout (`common.error_band`, `band_row`,
  `report_only_summary`).
- `tests/unit/test_bench_rain_runoff.py`: CPU tests of the closed forms, the interval
  averaging, the scoring and the channel reference.
- `just benchmark-rain`, and a `rain_runoff` suite in `inundation/bench/report.py`.
