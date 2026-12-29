# Ritter Front Error — Results

**Status: applied. The proposal of section 7 is in the harness (section 8); the solver did
not change.**

Measured on an Apple M1 Max through MoltenVK at `e7b19aa`, 2026-12-22. Throwaway scripts in
`/tmp/ritter54/` (`gpu_run.py`, `cpu_run.py`, `textbook.py`, `table.py`), logs in
`.tmp/logs/r54-*.log` of the worktree. Default case: 1000 m channel, dam at 500 m,
`h_up` 10 m, `t` 20 s, so `2c0 t` = 396.2 m; `nx` 500 (dx 2 m), `ny` 5.

## Answer

The 13.9 % is the generic smearing of the vacuum tip by a first-order (or first-order-at-
the-tip) finite-volume scheme, read through a fixed 1 mm threshold. It is not a defect of
this solver and not float32. At the default grid it breaks down as:

| Part | Points | Evidence |
| --- | ---: | --- |
| Textbook first-order HLL, no tolerances, float64 | 11.9 | independent code: 0.1191 |
| `dry_tol` 1e-4 m | +1.0 | mirror, film off: 0.1191 → 0.1292 |
| Thin-film damping (`FILM_DEPTHS` 4) | +1.0 | mirror: 0.1292 → 0.1393 |
| Friction floor, CFL, `dt_max`, dry-bed speed estimate, clamp, float32, `ny` | 0.0 | all identical to 4 decimals |
| Total (GPU, the harness) | 13.9 | 0.1393 |

The metric itself contributes a fixed offset: the analytical 1 mm contour is 5.9 m
(1.5 % of travel) behind the analytical tip, and the harness compares with the tip.

The error does not converge in the reachable range because the 1 mm contour sits where
the numerical depth error exceeds the depth itself. For this self-similar problem the error
depends on `dx / (c0 t)` only, rises from coarse grids, peaks at about 14.1 % near dx 3 m,
and then falls at order 0.1 to 0.2. The published second-order code in SWASHES lands at
11 to 14 % at the same dimensionless resolution.

So the 15 % gate measures the metric and the scheme class, with about 2 points from this
solver's dry treatment. It is not a correctness gate, and it has 1.1 points of margin
against changes that improve depth accuracy elsewhere (the film damping in effort 24
moved it from 12.9 to 13.9 %).

## 1. How the harness defines the front

`_evaluate_case` in `inundation/bench/dambreak.py`: column-mean depth (5 cells across),
front = centre of the last column with depth > `FRONT_WET_THRESHOLD_M` = 1e-3 m, nearest
cell, no interpolation; error = |front − (x0 + 2c0 t)| / 2c0 t. The comment beside the
threshold says the analytical fan reaches 1e-3 m "~3 cells behind the true tip"; it is 5.9
m, also about 3 cells at dx 2 m.

Threshold sweep, GPU, default grid, `t` 20 s. "vs tip" is the harness definition with
other thresholds; "vs same depth" compares the interpolated contour with the analytical
position of that depth, `x0 + (2c0 − 3√(g h*)) t`.

| `h*` [m] | Numerical, nearest [m] | Numerical, interpolated [m] | Exact at `h*` [m] | vs tip | vs same depth |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1e-1 | 811.0 | 812.8 | 836.8 | 0.2150 | 0.0604 |
| 1e-2 | 833.0 | 833.3 | 877.4 | 0.1595 | 0.1113 |
| 1e-3 | 841.0 | 841.5 | 890.2 | **0.1393** | 0.1231 |
| 1e-4 | 843.0 | 844.4 | 894.3 | 0.1342 | 0.1259 |
| 1e-7 | 845.0 | 846.9 | 896.1 | 0.1292 | 0.1242 |
| 0 | 845.0 | 847.0 | 896.2 | 0.1292 | 0.1241 |

- Nearest cell against interpolation: 0.5 m, 0.1 point. Not the issue.
- Matching the threshold removes the 1.5-point offset (0.139 → 0.123) but leaves a 12 %
  lag: the shortfall is in the solution, at every small depth.
- The numerical profile is short of water over the whole last 100 m: at x = 819 m the
  depth is 0.060 m against 0.169 m exact, the velocity 15.2 m/s against 17.3 m/s. Volume
  beyond x = 800 m is 2.9 m² per metre width against 8.4 m² exact.

## 2. Front over time

GPU, default grid. The front moves at a constant 16.8 m/s from 5 s on, against 2c0 =
19.81 m/s.

| t [s] | 2.5 | 5 | 7.5 | 10 | 12.5 | 15 | 17.5 | 20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Harness metric | 0.011 | 0.081 | 0.118 | 0.127 | 0.132 | 0.135 | 0.138 | 0.139 |

The problem has no length scale, so the numerical solution depends on `dx / (c0 t)` only
(exactly so here, because `dt_max` and `dry_tol` do not bind in the tip):

| Run | Harness | `m(0.1)` | Tip volume |
| --- | ---: | ---: | ---: |
| dx 2 m, t 10 s | 0.1267 | 0.0770 | −0.0905 |
| dx 4 m, t 20 s | 0.1267 | 0.0769 | −0.0899 |
| dx 1 m, t 10 s | 0.1393 | 0.0604 | −0.0497 |
| dx 2 m, t 20 s | 0.1393 | 0.0604 | −0.0490 |

So running longer is refining, and the time series above is the same curve as the
refinement sweep: the metric rises while the diffusive precursor of a coarse run thins
below 1 mm, peaks, then falls slowly.

## 3. Sensitivities

CPU mirror (float64), default grid, one change at a time. Speed is the `h > 0` front speed
over the last 10 s as a fraction of 2c0.

| Run | Harness | `h>0` | `m(0.1)` | Speed |
| --- | ---: | ---: | ---: | ---: |
| Default (`dry_tol` 1e-4, film 4, n 1e-4) | 0.1393 | 0.1292 | 0.0604 | 0.848 |
| Manning n 0 | 0.1393 | 0.1292 | 0.0604 | 0.848 |
| Film damping off | 0.1292 | 0.1140 | 0.0604 | 0.858 |
| `dry_tol` 1e-6 | 0.1241 | 0.0838 | 0.0604 | 0.868 |
| `dry_tol` 1e-8, film off, n 0 | 0.1191 | 0.0080 | 0.0604 | 0.919 |
| `dry_tol` 1e-2 | 0.2554 | 0.2554 | 0.1138 | 0.737 |
| Film 16 `dry_tol` | 0.1645 | 0.1544 | 0.0613 | 0.828 |
| `dt_max` 0.005 s | 0.1443 | 0.1292 | — | 0.848 |
| `dt_max` 1 s (CFL 0.8 binds) | 0.1393 | 0.1292 | — | 0.848 |
| `dt_max` 1 s, CFL 0.3 | 0.1393 | 0.1292 | — | 0.848 |
| Roe speeds only, no dry-bed estimate | 0.1393 | 0.1292 | — | 0.848 |
| Manning n 0.01 | 0.3109 | 0.3059 | — | 0.646 |

GPU, default grid: `ny` 1, CFL 0.45, `dt_max` 1 s give 0.1393, `dry_tol` 1e-6 0.1241,
`dry_tol` 1e-3 0.1797, n 0.01 0.3109, all equal to the mirror. Positivity clamp mass:
0.0 m³ in first order and MUSCL (`track_clamp_mass`).

- **Friction**: the solver's Manning floor 1e-4 does nothing (n 0 identical). A real
  roughness slows the tip, as it should (Dressler's problem, not Ritter's).
- **Dry-bed wave speed**: no effect. The tip is supercritical (u ≈ 15 m/s, c ≤ 0.31 m/s below 1 cm),
  so `SL > 0` at every front face and HLLC returns the upwind flux `F(UL)` whatever `SR`
  is.
- **CFL and `dt_max`**: no effect at fixed `dt_max` (dt is capped at 0.02 s, Courant
  number 0.2); a smaller step makes it marginally worse.
- **`dry_tol` and film damping**: the only solver knobs that move it. Each costs about 1
  point at the default values. They move the thinnest metrics (`h>0`, 1 mm) and leave
  `m(0.1)` and the tip volume unchanged.
- **Float32 against float64**: the GPU and the mirror agree to 4 decimals in every metric
  at every `nx` from 125 to 2000.

## 4. Grid convergence

GPU, `t` 20 s; `nx` 4000 runs with `ny` 1 (identical to `ny` 5 at `nx` 500). Textbook:
the independent float64 code, RK2, CFL 0.45, Toro dry-bed speeds, depth floor 1e-12.

| dx [m] | 8 | 4 | 2 | 1 | 0.5 | 0.25 | fitted p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First order, harness | 0.1115 | 0.1267 | 0.1393 | 0.1380 | 0.1273 | 0.1150 | −0.01 |
| First order, `m(0.1)` | 0.0921 | 0.0769 | 0.0604 | 0.0391 | 0.0183 | 0.0042 | 0.83 |
| First order, tip volume | −0.236 | −0.090 | −0.049 | −0.026 | −0.014 | −0.0075 | 0.96 |
| MUSCL, harness | 0.1317 | 0.1469 | 0.1342 | 0.1128 | 0.0970 | 0.0872 | 0.14 |
| MUSCL, `m(0.1)` | 0.1107 | 0.0712 | 0.0266 | 0.0083 | 0.0045 | 0.0023 | 1.19 |
| MUSCL, tip volume | −0.162 | −0.042 | −0.022 | −0.012 | −0.0063 | −0.0032 | 1.07 |
| Textbook first order, harness | 0.0711 | 0.1065 | 0.1191 | 0.1178 | 0.1058 | 0.0916 | −0.05 |
| Textbook first order, `m(0.1)` | 0.0874 | 0.0750 | 0.0599 | 0.0393 | 0.0197 | 0.0075 | 0.69 |
| Textbook MUSCL, harness | 0.1721 | 0.1368 | 0.1090 | 0.0850 | 0.0617 | 0.0449 | 0.39 |
| Textbook MUSCL, `m(0.1)` | 0.1016 | 0.0475 | 0.0141 | 0.0074 | 0.0037 | 0.0019 | 1.16 |

At dx 3 m (`nx` 335): first order 0.1411, MUSCL 0.1486, textbook first order 0.1185,
textbook MUSCL 0.1335. The peak of the harness metric is near here.

- The textbook first-order code has the same hump and the same flat fit (−0.05 against
  −0.01). The shape is the scheme class, not this solver.
- A well-conditioned metric converges: the tip volume at order 0.9 to 1.0 in both
  reconstructions, monotone from the coarsest grid; `m(0.1)` at 0.8 to 1.2 but
  pre-asymptotic below dx 2 m in first order.
- The repo's MUSCL sits 2.5 points above the textbook MUSCL on the harness metric at dx 2
  m, because it falls back to first order at the wet/dry front by design
  ([34-muscl](../34-muscl/results.md)). Not investigated further.

## 5. Why a small threshold cannot converge quickly

Near the tip, `h ≈ s² / 9g t²` with `s` the distance behind the tip. A first-order scheme
adds a numerical viscosity of order `u dx / 2`; on the curvature of that parabola it
produces a depth error `δh` of order `u dx / (9 g t)`, about 0.02 m at dx 2 m. Wherever
`h* ≲ δh` the contour is placed by the error, not the solution, and it shifts by the
distance over which the exact depth reaches `δh`: `3 √(g δh) t`, which scales as `√dx`. So
any threshold below a few `δh` converges at best at half order, and only after the coarse
grid's precursor has thinned below the threshold. A threshold well above `δh`, or an
integral over the tip, sees a well-conditioned error that converges at first order. The
measurements in section 4 follow this: 1 mm and `h>0` flat, 0.1 m pre-asymptotic, tip
volume first order.

## 6. Published results

DOIs checked against the Crossref API on 2026-12-22.

- Delestre, O., Lucas, C., Ksinant, P.-A., Darboux, F., et al. (2013). SWASHES: a
  compilation of shallow water analytic solutions for hydraulic and environmental studies.
  *Int. J. Numer. Methods Fluids* 72(3), 269–300. doi:10.1002/fld.3741 (Crossref: issued
  2012 online). Read in the arXiv version 1110.0288, section 6.2.3 and figure 7: FullSWOF
  1D, second order (MUSCL, HLL flux, hydrostatic reconstruction), Ritter with `h_l` 0.005
  m, 500 cells over 10 m, `t` 6 s. "The surface is wet up to x = 7.6 m according to the
  analytic solution, while FullSWOF 1D predicts a dry surface for x > 7.3 m", with the
  depth −100 % wrong between 6.9 and 7.6 m, which the authors attribute to "the degeneracy
  of the system for vanishing water height". Exact tip 7.66 m, travel 2.66 m: a lag of
  0.30 to 0.36 m, **11 to 13.5 % of travel**, at `dx / (c0 t)` = 0.0151. This harness at
  the same `dx / (c0 t)` (`nx` 335): 14.1 % first order, 14.9 % MUSCL; the textbook
  MUSCL 13.4 %. FullSWOF's dry threshold is not stated.
- Audusse, E., Bouchut, F., Bristeau, M.-O., Klein, R., Perthame, B. (2004). A fast and
  stable well-balanced scheme with hydrostatic reconstruction for shallow water flows.
  *SIAM J. Sci. Comput.* 25(6), 2050–2065. doi:10.1137/S1064827503431090. The
  reconstruction FullSWOF uses; not read for front numbers.
- Bollermann, A., Chen, G., Kurganov, A., Noelle, S. (2013). A well-balanced
  reconstruction of wet/dry fronts for the shallow water equations. *J. Sci. Comput.*
  56(2), 267–290. doi:10.1007/s10915-012-9677-5. Read in arXiv 1412.3580, section 5.4:
  dam break on a flat and inclined plane, 200 cells, second order; front position shown
  only in a figure, "reasonably well", no number. They define the front as the first cell
  from the right with depth above **1e-9**, after Xing et al. (2010): published front
  comparisons use the `h > 0` front, not a millimetre threshold.
- Bollermann, A., Noelle, S., Lukáčová-Medviďová, M. (2011). Finite volume evolution
  Galerkin methods for the shallow water equations with dry beds. *Commun. Comput. Phys.*
  10(2), 371–404. doi:10.4208/cicp.220210.020710a. Read in arXiv 1501.03628: circular dry
  dam break at dx 1 m, "front position and velocities are well represented"; no number.
- Xing, Y., Zhang, X., Shu, C.-W. (2010). Positivity-preserving high order well-balanced
  discontinuous Galerkin methods for the shallow water equations. *Adv. Water Resour.*
  33(12), 1476–1493. doi:10.1016/j.advwatres.2010.08.005. Origin of the 1e-9 front
  definition per Bollermann et al.; DG, not read.
- Gallardo, J. M., Parés, C., Castro, M. (2007). On a well-balanced high-order finite
  volume scheme for shallow water equations with topography and dry areas. *J. Comput.
  Phys.* 227(1), 574–601. doi:10.1016/j.jcp.2007.08.007. Source of the inclined-plane
  front test; not accessible here, not read.
- Kurganov, A., Petrova, G. (2007). A second-order well-balanced positivity preserving
  central-upwind scheme for the Saint-Venant system. *Commun. Math. Sci.* 5(1), 133–160.
  doi:10.4310/CMS.2007.v5.n1.a6. The velocity desingularisation the solver uses below
  `FILM_DEPTHS · dry_tol`.

The harness comment calls 15 % "the standard wetting/drying acceptance band (e.g. Liang &
Marche 2009; Brufau et al. 2002)". Both DOIs resolve (doi:10.1016/j.advwatres.2009.02.010,
*Adv. Water Resour.* 32(6), 873–884; doi:10.1002/fld.285, *Int. J. Numer. Methods Fluids*
39(3), 247–275), but neither text was reachable (HAL refused the download, Wiley is
paywalled), so the claim is **unverified**. No paper read here states a front-position
band, and none tabulates a Ritter front error; SWASHES's text is the only number found.

## 7. Proposed metric and gate (applied, section 8)

1. **Tip volume, gated.** Water downstream of the analytical contour `h = 0.1 h_up`
   (1 m, at x = 708.3 m for the default case), numerical against exact, relative.
   Measured −4.9 % first order and −2.2 % MUSCL at the default grid; converges at order
   0.96 and 1.07; identical for `dry_tol` 1e-8 to 1e-4, film on or off, any CFL. Proposed
   gate `|tip volume| ≤ 0.08` at `nx` 500, and observed order ≥ 0.7 in
   `grid_convergence.py`. It measures what the front gate was meant to: how much water the
   scheme puts in the tip, and whether that improves with resolution.
2. **Matched-contour front, report-only.** Interpolated position of `h = 0.01 h_up`
   (0.1 m) against its analytical position: 6.0 % first order, 2.7 % MUSCL; the
   independent textbook code gives 5.99 % at the same grid.
3. **The 1 mm front, report-only, as a regression check of the dry-front treatment.** It
   is the only metric that sees `dry_tol` and the film damping (±1 point each). Record it
   against its own measured value (0.1393 first order, 0.1342 MUSCL) with a small band,
   not against the analytical tip. Its 15 % analytical gate should go: at this resolution
   the textbook scheme without any tolerance scores 11.9 %, so the margin measures the dry
   treatment and nothing else.

Bands 1 and 2 were chosen after these measurements; if adopted they should be written into
the harness before its first gated run and not adjusted afterwards.

## 8. Applied

Applied 2026-12-22 on branch `vb/ritter-gate`. Fixed in the code before the first run of the
changed harness, not adjusted afterwards:

- Gate: `|tip_volume_rel| ≤ 0.08` (`GATE_TIP_VOLUME_REL` in `inundation/bench/dambreak.py`),
  at any grid the harness runs. Order gate: `tip_volume_err` fitted order ≥ 0.7 in
  `inundation/bench/grid_convergence.py` (`ORDER_GATES`); the sweep now exits 1 when it
  falls short.
- Metrics in `inundation/bench/common.py`: `ritter_tip_volume_rel` (cells whose centre lies
  beyond the exact `0.1 h_up` contour, numerical column means against the exact depth at the
  same centres, signed), `ritter_contour_lag_rel` with `wet_front_x` (interpolated contour,
  as in section 1) and `ritter_contour_x`. CPU tests in
  `tests/unit/test_bench_dambreak_analytical.py` against the analytical profile.
- Report only (`summary.json` → `report_only`, never failing): the 0.1 m matched contour and
  the 1 mm front, each in a band of ±0.005 around its value measured here (first order
  0.0604 and 0.1393, MUSCL 0.0266 and 0.1342), with the textbook code's value as the
  reference. The band is picked by the run's reconstruction and applies only at `nx` 500,
  1000 m, `t_end` 20 s. ±0.005 is half of what `dry_tol` or the film damping each move the
  1 mm front (section 3). Helper: `regression_band` in `common.py`, rows by `band_row`.
- The 15 % front gate is gone. The harness comment citing Liang & Marche (2009) and Brufau
  et al. (2002) for a "standard 15 % acceptance band" is removed; it now cites this effort
  and SWASHES's 11 to 13.5 % (section 6).

Harness runs, Apple M1 Max, MoltenVK, `gpu_resident_batch`, `--repeats 2 --warmup 1`,
default grid. MUSCL through a throwaway copy of the package in `/tmp/rg-muscl` with
`WorkflowConfig.reconstruction` defaulting to `"muscl"` (as in
[local-run.md](../55-benchmark-survey/local-run.md)). Logs `.tmp/logs/db-before.log`,
`db-after.log`, `db-muscl.log` in the worktree (not kept in git).

| Ritter | Before (`537c8b2`) | After, first order | After, MUSCL |
| --- | ---: | ---: | ---: |
| L1 rel (gated ≤ 0.05) | 0.0086 | 0.0086 | 0.0020 |
| Tip volume rel (gated \|·\| ≤ 0.08) | — | −0.0490 | −0.0218 |
| 0.1 m contour lag (report only) | — | 0.0604, inside | 0.0267, inside |
| 1 mm front (gated ≤ 0.15 before, report only after) | 0.1393 | 0.1393, inside | 0.1342, inside |
| Volume drift | 1.53e-11 | 1.53e-11 | 7.5e-12 |
| Result | PASS | PASS | PASS |

Stoker is unchanged (L1 0.0077 first order, 0.0015 MUSCL; its gates did not change). The
margin on the gated Ritter metric is now 3.1 points first order (−4.9 % against 8 %) and
5.8 points MUSCL, on a metric that falls with resolution, instead of 1.1 points on one
that does not.

`grid_convergence.py --cases dambreak`, first order, `nx` 125 to 2000 (log
`.tmp/logs/gc-after.log`):

| dx [m] | 8 | 4 | 2 | 1 | 0.5 | fitted p | pairwise |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `tip_volume_err` | 0.2357 | 0.0899 | 0.0490 | 0.0263 | 0.0142 | **0.99** (gate ≥ 0.7) | 1.39, 0.88, 0.89, 0.89 |
| `contour_lag_rel` | 0.0921 | 0.0769 | 0.0604 | 0.0391 | 0.0183 | 0.56 | 0.26, 0.35, 0.63, 1.10 |
| `front_rel_err` (1 mm) | 0.1115 | 0.1267 | 0.1393 | 0.1380 | 0.1273 | −0.05 | not monotone |

The order gate passes. The 0.1 m contour is pre-asymptotic at these levels (section 4), so it
is reported, not gated on order. The MUSCL sweep was not run.

## Open

- The repo's MUSCL keeps the tip first order and scores 2.5 points worse than a textbook
  MUSCL-minmod on the 1 mm front at dx 2 m; whether a limited second-order tip is worth
  having is a separate question.
- Liang & Marche (2009) and Brufau et al. (2002) were not read; the harness no longer cites
  them (section 8).
