# 1D analytical dam-break benchmark

Tier 1 correctness benchmark (`validation-plan.md` §1, Go/No-Go #1).
Harness: [dambreak.py](dambreak.py). Effort:
[docs/implementation/13-analytical-dambreak/](../../../docs/implementation/13-analytical-dambreak/).

## What it validates

Two closed-form 1D cases on a synthetic rectangular channel mesh (no external
data files):

- **`stoker`** — wet-bed dam-break, exact Stoker (1957) solution. Checks the
  shock (bore) speed, the rarefaction fan, and the constant middle state.
- **`ritter`** — dry-bed dam-break, exact Ritter (1892) solution. The moving
  wet front makes this the wet-dry-boundary test: the water in the tip, no
  negative depths, and depth error across the fan; the front positions are
  shown as context, without a verdict.

The numerical depth profile is compared against the analytical `(h, u)` at
`t_end`; tolerances are printed in the report rather than left implicit.

## Setup

| Parameter            | Default                                               | Meaning                 |
| -------------------- | ----------------------------------------------------- | ----------------------- |
| Channel              | 1000 m × 10 m                                         | length × width          |
| Dam position         | 500 m                                                 | initial discontinuity   |
| Depths               | `h_up` = 10 m, `h_down` = 1 m (stoker) / 0 m (ritter) | up/downstream           |
| Grid                 | 500 × 5                                               | `--nx` / `--ny`         |
| `t_end`              | 20 s (float32-exact)                                  | `--t-end`               |
| Manning `n`          | 1e-4                                                  | frictionless floor      |
| `dt_max` / `dt_init` | 0.02 s / 1e-3 s                                       | timestep bounds         |
| `cfl_interval`       | 5                                                     | steps per CFL recompute |

## Checks

Every comparison is a check that passes or fails, or context with a written
reason ([effort 72](../../../docs/implementation/72-checks-and-explanations/plan.md)).
`case_checks` builds the list from a run's numbers; `summary.json` carries it
under `checks`, and the exit code is 0 only when every check passed.

| Check                         | Limit       | Basis                                                               |
| ----------------------------- | ----------- | ------------------------------------------------------------------- |
| `<run>/l1_rel`                | ≤ 0.05      | first-order schemes land at 1 to 3 % at dx/L = 1/500 (Toro, ch. 10) |
| `ritter-…/tip_volume_rel`     | −0.08…0.08  | effort 59, fixed before the first run with this check               |
| `<run>/health/finite`         | yes         | a result that is not finite is no result                            |
| `<run>/health/min_depth_m`    | ≥ 0         | water depth is not negative                                         |
| `<run>/health/volume_balance` | ≤ 1e-5      | closed channel, no source                                           |
| `<run>/health/repeats`        | ≤ 1e-5      | largest difference between repeats over the peak depth              |

A run is `<case>-<scheme>` (`ritter-fv1_heun`), with the backend appended when
it is not the default. With one run the repeats row says "not checked".

Ritter tip volume (`tip_volume_rel`, signed; `tip_volume_err`, absolute): the
water in the cells whose centre lies beyond the analytical `h = 0.1 h_up`
contour (1 m, x = 708.3 m by default), numerical column means against the
analytical depth at the same centres. `grid_convergence.py` also gates its
observed order at ≥ 0.7. Both thresholds come from
[effort 59](../../../docs/implementation/59-ritter-front/results.md), which
measured −4.9 % (first order) and −2.2 % (MUSCL) at `nx` 500, converging at
order 0.96 and 1.07, and unchanged by `dry_tol`, the film damping and the CFL.

Context, without a verdict (`band_context`, with the reason written in the
harness as `L2_REASON`, `FRONT_1MM_REASON` and `CONTOUR_REASON`): the L2 norm of
both profiles, and the two Ritter front positions:

| Metric            | Definition                                                                  | Documented (first order / MUSCL) | Band   |
| ----------------- | --------------------------------------------------------------------------- | -------------------------------- | ------ |
| `contour_lag_rel` | interpolated `h = 0.01 h_up` (0.1 m) contour behind the analytical one      | 0.0604 / 0.0266                  | ±0.005 |
| `front_rel_err`   | last column deeper than 1 mm, nearest centre, behind the analytical tip     | 0.1393 / 0.1342                  | ±0.005 |

Both are divided by the travel `2 c0 t` (396.2 m). The ranges sit on the
solver's own documented values, so they are regression limits and not
comparisons with a reference; a value outside one is shown and does not fail.
They apply only at `nx` 500, 1000 m and `t_end` 20 s, and carry
the independent textbook HLL code's value at the same grid as the reference
(first order 0.0599 / 0.1191, MUSCL 0.0141 / 0.1090). The 1 mm front shows a
change of the dry-front treatment: `dry_tol` and the film damping each move it
by about one point. The exact solution gives the 0.1 m contour's position, but
no document gives a limit for its lag, which is pre-asymptotic at this grid. It used to be gated at 15 % of travel; that
gate measured the metric and the scheme class rather than this solver (it does
not converge under refinement), and no published acceptance band for a front
position was found. SWASHES (Delestre et al. 2013, sec. 6.2.3) reports a lag
of 11 to 13.5 % of travel for a second-order code at the same `dx / (c0 t)`.

Determinism: since effort 23 the default `gpu_resident_batch` sums fluxes and
CFL terms per cell in the fixed order of the mesh CSR, so repeated runs are
bit-identical on one device and driver
([decisions.md](../../../docs/planning/decisions.md), "Deterministic
accumulation by default"). The check stays a tolerance because the fallback
paths (`deterministic = False`, and `fixed_dt_batch_barrier`) still scatter
with float `atomicAdd`, whose summation order is not fixed across dispatches.

## Backends

Default backend is `gpu_resident_batch` on MoltenVK (macOS host). The
host-CFL-readback `fixed_dt_batch_barrier` does not develop the wave under
MoltenVK, so it is opt-in via `--backends` where supported. Available:
`fixed_dt_batch_barrier`, `gpu_resident_batch`.

## Running

```sh
# In the dev container:
just benchmark-dambreak --repeats 3 --warmup 1 --gif

# On the macOS host (unsandboxed, patched kp in .venv):
.venv/bin/python -m inundation.bench.dambreak --repeats 3 --warmup 1 --gif

# Explicit backend matrix:
just benchmark-dambreak --backends gpu_resident_batch,fixed_dt_batch_barrier
```

`--repeats >= 2` enables the repeats check; `--warmup` runs are excluded
from timing. `--gif` renders an _untimed_ extra run into a depth-profile
animation (numerical vs analytical), so perf numbers stay clean.

### Key flags

- `--cases stoker,ritter` — which cases to run.
- `--backends` — CSV of solver impls (see above).
- `--nx` / `--ny` / `--t-end` / `--dt-max` / `--cfl-interval` — case overrides.
- `--output-interval-s` — snapshot cadence for timed runs (default: one final
  snapshot).
- `--gif` / `--gif-backend` / `--gif-frames` — animation controls.

## Measured result (MoltenVK, `gpu_resident_batch`)

PASS — Stoker L1 = 0.0077, Ritter L1 = 0.0086, Ritter tip volume −0.0490
(first order) and −0.0218 (MUSCL); as context the 0.1 m contour 0.0604 / 0.0267,
1 mm front 0.1393 / 0.1342. See
[13-analytical-dambreak](../../../docs/implementation/13-analytical-dambreak/results.md)
and [59-ritter-front](../../../docs/implementation/59-ritter-front/results.md).
