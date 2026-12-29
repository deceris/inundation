# Exact Solutions the Suites Lack — Plan

## Why

The survey lists four analytical families no suite runs
([`55-benchmark-survey/results.md`](../55-benchmark-survey/results.md) item 10,
[`literature.md`](../55-benchmark-survey/literature.md) "Analytic fill-ins"): Toro's
shallow-water Riemann tests, Dressler's dam break with friction, Thacker's radially
symmetric paraboloid (the bowl suite has only the planar mode) and Sampson's damped
oscillation. Effort 31 left Dressler, Sampson and Thacker radial out of the SWASHES suite.

## Cases

| Case | Setup | Reference | Grids |
| --- | --- | --- | --- |
| `toro1` | h 1, u 2.5 / h 0.1, u 0 at x0 10 m, t 7 s | exact Riemann solver: left critical rarefaction, right shock | 100, 200, 400, 800 cells over 50 m |
| `toro2` | h 1, u −5 / h 1, u 5 at 25 m, t 2.5 s | two rarefactions, middle depth 0.041 m | same |
| `toro3` | h 1 / dry at 20 m, t 4 s | dry bed on the right (Ritter) | same |
| `toro4` | dry / h 1 at 30 m, t 4 s | dry bed on the left (mirror of `toro3`) | same |
| `toro5` | h 0.1, u −3 / h 0.1, u 3 at 25 m, t 5 s | two rarefactions, dry middle | same |
| `dressler` | 6 m behind a dam at 1000 m, 2000 m channel, dry downstream, Manning n 0.02, t 40 s | Dressler's first-order correction, Manning form, corrected region only | 500, 1000, 2000, 4000 cells |
| `thacker_radial` | SWASHES 2D: a 1 m, r0 0.8 m, h0 0.1 m, 4 m square, frictionless, 3 periods | Thacker (1981), as printed in SWASHES §4.2.2 | 50², 100², 200², 400² |

Toro's states are the ones the later literature quotes for Toro (2001) chapter 10; the
book is not available here, so they are not checked against it. Toro uses transmissive
ends; the solver's mesh edges are walls. Each Toro run therefore extends the initial
states beyond both ends of the 50 m window by twice the distance the fastest initial
characteristic covers by the end time (26 to 79 m); a CPU test shows that doubling that
pad changes nothing in the window.

Every case runs at first order and with MUSCL on `gpu_resident_batch`, CFL 0.8,
`dry_tol` 1e-4, single-row channel meshes for the 1D cases and the bowl mesh of
`parabolic_bowl.py` (same bed) for Thacker.

## References implemented

In `inundation/bench/exact_reference.py`, CPU only:

- The exact Riemann solver (Toro 2001 ch. 5 and 6): Newton on the depth function, wet
  and dry sides, dry middle. Tested for mass and momentum conservation, Rankine-Hugoniot
  at the `toro1` shock, reduction to `common.ritter_solution`, and mirror symmetry.
- Dressler's correction for a power-law friction slope. Writing u = u_R + t U(ξ),
  c = c_R + t C(ξ) on Ritter's fan ξ = (x − x0)/t, the invariant u + 2c obeys a linear
  ODE along the fast characteristics, solved in closed form; u − 2c follows
  algebraically. For Chézy this is Dressler's α1, α2 exactly (test to 1e-9) and agrees
  with the SWASHES program to 0.3 % in depth. For Manning the friction term is
  n² g^(7/3) u² / c^(8/3) in place of g² u² / (C² c²).
- Thacker's radial paraboloid as SWASHES prints it; tested against the shallow-water
  equations by finite differences, volume conservation, and the SWASHES program (1e-6).
- A float64 textbook scheme: first-order HLL, Audusse hydrostatic reconstruction,
  walls, Heun with semi-implicit Manning in each stage, CFL 0.9 (1D) and 0.45 summed
  over both axes (2D). It shares no code with the solver.

## Range of validity of Dressler's solution

- Space: between the rarefaction head x0 − c0 t and x_T, the point where the corrected
  velocity peaks (Dressler's start of the tip region). Beyond x_T the correction is not
  a solution; it is not scored. At n 0.02 and 40 s, x_T is 139 m past the dam against
  Ritter's tip at 614 m.
- Friction strength: first order in n² t. The textbook scheme at 16 000 cells
  reproduces the friction effect (run with friction minus run without, against Dressler
  minus Ritter) to within 1.6 % at n 0.01, 5.5 % at 0.02, 8.6 % at 0.03 and 12 % at 0.05
  (40 s). SWASHES' Chézy 40 is about n 0.034 at 6 m, where the expansion is already 9 to
  12 % off; n 0.02 is used.

## Sampson

Not run. Sampson's solution needs a friction force linear in the velocity,
S_f = τ u / g. The solver has one friction law, Manning's semi-implicit
g n² |u| u / h^(4/3) with a static n per cell (`vulkan/shaders/update.py`); matching τ
would need n² = τ h^(4/3) / (g |u|), which changes with the state. No harness setting
represents it, and the solver is not to be changed.

## Gates, fixed before the first GPU run

From the expected order of a first-order scheme:

- **Order** (least-squares fit of log L1 against log dx over the four grids):
  ≥ 0.8 where the solution has no dry or near-dry state (`toro1`; expected 1 for shocks
  and rarefactions); ≥ 0.5 for every other case. Near a dry front first-order schemes
  lose order: the textbook scheme gives 0.52 to 0.64 on the Toro dry cases, 0.61 on
  Dressler and 0.55 on Thacker; effort 19 measured 0.65 for Ritter on this solver.
- **L1 at the finest grid** ≤ 1.5 × the textbook scheme's L1 on the same grid (table
  below).

| Case | Textbook L1 (coarse → fine) | Textbook order | Gate |
| --- | --- | ---: | ---: |
| `toro1` | 0.01955, 0.01139, 0.005614, 0.003021 | 0.91 | 0.00453 |
| `toro2` | 0.08905, 0.06197, 0.04002, 0.02489 | 0.62 | 0.0373 |
| `toro3` | 0.03133, 0.02094, 0.01346, 0.00831 | 0.64 | 0.0125 |
| `toro4` | same as `toro3` | 0.64 | 0.0125 |
| `toro5` | 0.1180, 0.08128, 0.05873, 0.03967 | 0.52 | 0.0595 |
| `dressler` | 0.01533, 0.009886, 0.006515, 0.004287 | 0.61 | 0.00643 |
| `thacker_radial` | 0.1173, 0.09448, 0.0644, 0.03729 (mean over 24 snapshots) | 0.55 | 0.0559 |

L1 is Σ|h − h_exact| / Σ h_exact over the 50 m window (Toro), over x0 − c0 t ≤ x ≤ x_T
(Dressler), and area-weighted over the whole bowl, averaged over 8 snapshots per period
(Thacker).

- **Hard gates, both orders:** finite and non-negative depth; volume drift
  ≤ 1e-6 from the compensated depth; bit-identical h, hu, hv when the finest grid is
  run again.
- **MUSCL:** its L1 and order are printed against the first-order limits and stored
  as report-only rows; they never fail the run. MUSCL keeps first order at
  discontinuities and dry fronts, so it is not held to a second-order threshold.
- **Report-only:** Dressler's friction-effect error at the finest grid, band 0 to
  0.10 (the textbook scores 0.053).

A gate that fails stays failing and is explained in `results.md`.

## Deliverables

- `inundation/bench/exact_reference.py`, `inundation/bench/exact_solutions.py` and its
  `.md`, `tests/unit/test_bench_exact_solutions.py`, `just benchmark-exact`, the
  `exact_solutions` suite in `report.py`.
- `results.md` with the GPU numbers.

## Constraints

- No change to kernels or numerics; what would need one goes to "Deferred" in
  [`decisions-for-review.md`](../55-benchmark-survey/decisions-for-review.md).
- One GPU job at a time on the machine (`/tmp/vb-gpu.lock`), short runs, no drainage
  network kernels.
