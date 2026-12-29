# Exact Solutions the Suites Lack — Results

**Status: done.** GPU runs on 2026-12-23 on the Apple M1 Max through MoltenVK,
`gpu_resident_batch`, CFL 0.8, at `20088a6` (harness and gates committed before the first
GPU run). Logs: `.tmp/logs/exact-1d.log`, `.tmp/logs/exact-thacker.log`. Solver unchanged.

## Summary

- 13 of 14 runs pass every gate. The one failure is gated and stays failing:
  `toro5` at first order fits order 0.497 against 0.5 (section 3).
- Every hard gate passes for both orders: no negative or non-finite depth, volume drift
  at most 2.2e-9, no clamp mass, and the finest grid repeats bit-identically in all
  14 runs.
- First-order L1 is within 6 % of the float64 textbook HLL scheme's on every case and
  grid: the solver behaves as a first-order scheme of that family should.
- MUSCL lowers the finest-grid L1 by 2 to 8 times; on smooth Thacker it reaches order
  1.23 (1.17 since commit `64d9f40`, see the note under the table of section 2). Its Dressler order of 0.31 is the first-order expansion's own error floor.
- Sampson is not run: the solver has Manning friction only (plan, "Sampson").

## 1. First order (gated)

L1 is Σ|h − h_exact| / Σ h_exact (plan.md). Limit = 1.5 × textbook L1 at the finest grid.

| Case | L1 per grid (coarse → fine) | Finest / limit | Order (pairwise) | Order gate | Verdict |
| --- | --- | ---: | --- | ---: | --- |
| `toro1` | 0.01916, 0.01114, 0.00553, 0.00299 | 0.00299 / 0.00453 | 0.905 (0.78, 1.01, 0.89) | 0.8 | pass |
| `toro2` | 0.08884, 0.06175, 0.03992, 0.02484 | 0.02484 / 0.03734 | 0.614 (0.52, 0.63, 0.68) | 0.5 | pass |
| `toro3` | 0.03301, 0.02147, 0.01376, 0.00861 | 0.00861 / 0.01247 | 0.646 (0.62, 0.64, 0.68) | 0.5 | pass |
| `toro4` | same as `toro3` to the printed digits | 0.00861 / 0.01247 | 0.646 | 0.5 | pass |
| `toro5` | 0.11753, 0.08482, 0.06132, 0.04154 | 0.04154 / 0.05950 | **0.497** (0.47, 0.47, 0.56) | 0.5 | **fail** |
| `dressler` | 0.01543, 0.00990, 0.00651, 0.00428 | 0.00428 / 0.00643 | 0.615 (0.64, 0.60, 0.61) | 0.5 | pass |
| `thacker_radial` | 0.11817, 0.09571, 0.06351, 0.03543 | 0.03543 / 0.05593 | 0.581 (0.30, 0.59, 0.84) | 0.5 | pass |

Against the textbook scheme at the finest grid: `toro1` 0.99 times, `toro2` 1.00,
`toro3`/`toro4` 1.04, `toro5` 1.05, `dressler` 1.00, `thacker_radial` 0.95.

`toro4` is the mirror of `toro3` and gives the same numbers to five digits: the scheme
has no left-right bias on a single-row mesh.

## 2. MUSCL (report-only)

| Case | L1 per grid (coarse → fine) | Order (pairwise) | Finest vs first order |
| --- | --- | --- | ---: |
| `toro1` | 0.00878, 0.00502, 0.00234, 0.00124 | 0.957 (0.81, 1.10, 0.91) | 0.41 × |
| `toro2` | 0.02589, 0.01323, 0.00665, 0.00330 | 0.990 (0.97, 0.99, 1.01) | 0.13 × |
| `toro3`, `toro4` | 0.01286, 0.00695, 0.00365, 0.00213 | 0.871 (0.89, 0.93, 0.78) | 0.25 × |
| `toro5` | 0.04095, 0.02547, 0.01389, 0.00855 | 0.765 (0.69, 0.87, 0.70) | 0.21 × |
| `dressler` | 0.00216, 0.00154, 0.00122, 0.00114 | **0.310** (0.48, 0.34, 0.10) | 0.27 × |
| `thacker_radial` | 0.08699, 0.04358, 0.01619, 0.00704 | 1.231 (1.00, 1.43, 1.20) | 0.20 × |

Since commit `64d9f40` (2026-12-23; measured 2026-12-28) `thacker_radial` reads 0.08718,
0.04553, 0.01882, 0.00792 and order 1.165 (0.94, 1.27, 1.25), 0.22 × first order. The
commit makes the second-order gradient skip a face where the lower water surface is
less than 1 mm above the higher bed, so the thin water at Thacker's moving shoreline is
computed at first order
([effort 56](../56-rain-analytical/results.md#second-order-after-commit-64d9f40)). The
Toro cases and `dressler` did not move by one bit.

All within the first-order L1 limits; all above the first-order order thresholds
except `dressler`. That one is the reference, not the scheme: the expansion holds the
friction effect only to about 5 % at n 0.02 (plan.md), which is about 0.001 in this L1
(5 % of a 2 % friction effect). MUSCL reaches 0.0012 at 2000 cells and stops there.

## 3. The failing gate: `toro5` at first order

Order 0.497 against 0.5, fixed in the plan before the run. Kept failing.

- The float64 textbook HLL scheme, with no tolerances, fits 0.519 on the same grids.
  Its pairwise orders rise (0.54, 0.47, 0.57), like the solver's: the grids are not yet
  in the asymptotic range for this case.
- With the solver's `dry_tol` of 1e-4 the textbook scheme fits 0.511. The remaining
  0.014 is the rest of the solver's treatment (HLLC with Roe speeds, CFL 0.8, film drag).
- About 90 % of the L1 error lies in the two rarefaction fans of 0.1 m water moving
  apart at 3 m/s, not in the dry middle (textbook: 3 to 10 % of the error within 8 m of
  x0).
- L1 stays within 5 % of the textbook's on every grid (0.04154 against 0.03967 at 800
  cells, limit 0.0595).

So the threshold of 0.5 sits at the edge of what a first-order HLL scheme reaches on
this test at 100 to 800 cells; the solver is 0.02 below the textbook code on it. This
is not a defect to fix in the solver: no change to `dry_tol` or the film damping is
proposed, as both are set for the production cases (effort 59).

## 4. Dressler's friction effect (report-only)

Friction run minus frictionless run, against Dressler minus Ritter, over the corrected
region at 4000 cells: 0.0535 first order, 0.0566 MUSCL, band 0 to 0.10. The textbook
code gives 0.0533 at 4000 cells and 0.055 at 16 000, so the 5 % is the expansion's own
error at n 0.02; the solver applies the friction the textbook code applies.

## 5. Hard gates

| Case | Volume drift max, first order / MUSCL | Min depth | Repeat |
| --- | --- | --- | --- |
| `toro1` | 8.1e-11 / 8.1e-11 | 0.1 | identical |
| `toro2` | 3.0e-10 / 2.8e-10 | 1.7e-3 / 5.0e-3 | identical |
| `toro3` | 3.5e-11 / 1.4e-10 | 0 | identical |
| `toro4` | 7.0e-11 / 1.1e-10 | 0 | identical |
| `toro5` | 3.6e-10 / 5.0e-10 | 2.8e-4 | identical |
| `dressler` | 3.2e-11 / 2.2e-11 | 0 | identical |
| `thacker_radial` | 2.2e-9 / 1.2e-9 | 0 | identical |

No run recorded clamp mass.

## 6. Cost

Toro runs take under a second per grid; the 1D suite (both orders, repeats) ran in
30 s, Thacker radial in 19 s (first order 1.0 to 1.4 s per grid, MUSCL 1.4 to 2.0 s).

## 7. Not done

- Toro's test states are not checked against the book (plan.md).
- Sampson: not representable with Manning friction. A linear friction law would be a
  solver change; it is not proposed, since no production case needs it.
- Front positions are not scored for any case; effort 59 covers the Ritter front.
