# Ritter Front Error — Plan

**Status: done and applied to the harness, see [results.md](results.md).**

## Why

The dry-bed dam break (Ritter) front error is 13.9 % against a 15 % gate and does not fall
under refinement: 0.112, 0.127, 0.139, 0.138, 0.127 from dx 8 m to 0.5 m. MUSCL leaves it
at 13.4 % ([local-run.md](../55-benchmark-survey/local-run.md) sections 3.1 and 3.5). A
gate with 1.1 points of margin that does not converge is either measuring a solver defect
or measuring the metric. This effort finds out which.

## Scope

Investigation only. No solver, shader or harness change. Throwaway scripts live outside
git in `/tmp/ritter54/` and drive `inundation/bench/dambreak.py`'s own case builder, mesh,
initial state and column averaging, so every number below is computed on the harness's
geometry.

Questions, each answered with a measurement:

1. How the harness defines the front, and how the error depends on the depth threshold
   compared with the analytical position of the same depth. The Ritter tip is
   `h = (2c0 − ξ)² / 9g`, so any threshold cuts it: the analytical depth `h*` sits at
   `x0 + (2c0 − 3√(g h*)) t`.
2. Dependence on `dry_tol`, the thin-film damping (`FILM_DEPTHS`), the positivity clamp,
   the HLLC dry-bed wave-speed estimate, CFL and `dt_max`, Manning n, and time.
3. Whether the float64 CPU mirror (`tests/unit/_cpu_step.py`) shows the same floor.
4. Whether an independent textbook scheme (1D first-order HLL with Toro dry-bed speeds,
   no dry tolerance, no film damping, float64; and its MUSCL-minmod variant) shows it too.
5. What published first- and second-order finite-volume results say about the Ritter front,
   with DOIs checked against Crossref.

## Method

- GPU runs: `gpu_resident_batch`, `nx` 125 to 4000, first order and MUSCL, plus single
  changes of `dry_tol`, CFL, `dt_max`, Manning n, `ny`, `t_end` at `nx` 500. Depth and
  momentum snapshots every 2.5 or 5 s; `track_clamp_mass` on for the clamp check.
- CPU mirror runs: the same case with `heun_step` and `cfl_dt`, `ny` 1. `FILM_DEPTHS` is
  patched in the mirror only (the shader constant cannot be changed without a shader edit),
  and `hllc_speeds` can be swapped for a Roe-only estimate.
- Textbook scheme: an independent 150-line 1D code, `nx` 125 to 4000.
- Metrics, all relative to the analytical travel `2c0 t`:
    - harness metric: centre of the last column with mean depth > 1e-3 m;
    - `h>0`: last column with any water;
    - `m(h*)`: linearly interpolated position of the `h*` contour against the analytical
      position of the same contour, for `h*` = 1e-3, 1e-2, 0.1, 1 m;
    - tip volume: water downstream of the analytical 1 m contour, numerical against exact.
- Literature: open texts read where available; Crossref API for every DOI.

## Out of scope

Changing the gate or the solver. The result proposes a metric and a gate; applying them is
a separate decision.
