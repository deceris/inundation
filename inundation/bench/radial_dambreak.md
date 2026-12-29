# Radial (circular) dam-break benchmark

Tier 1 correctness benchmark (`validation-plan.md` §1, Go/No-Go #1).
Harness: [radial_dambreak.py](radial_dambreak.py). Effort:
[docs/implementation/14-radial-dambreak/](../../../docs/implementation/14-radial-dambreak/).

## What it validates

A cylindrical column of water (radius `r_dam`, depth `h_in`) collapses over a
flat frictionless bed into a shallower still layer (`h_out`). The outward bore
and inward rarefaction spread _radially_, so this case exercises 2D flux
directionality and grid-orientation isotropy — a circular front on a Cartesian
mesh reveals mesh-imprint/anisotropy bugs a channel-aligned shock cannot.

No closed form exists. The reference is a fine-grid 1D axisymmetric
finite-volume solve (`bench/common.solve_radial_dambreak`, HLL + SSP-RK2,
r-weighted so the `r = 0` face flux vanishes). The coarse 2D solver's depth is
radially binned onto the same radii and compared with it.

## Setup

| Parameter            | Default                         | Meaning                    |
| -------------------- | ------------------------------- | -------------------------- |
| Domain               | 40 m × 40 m                     | square, center at (20, 20) |
| Dam radius           | 2.5 m                           | initial water column       |
| Depths               | `h_in` = 2.5 m, `h_out` = 0.5 m | inside/outside             |
| Grid                 | 200 × 200                       | `--nx` / `--ny`            |
| `t_end`              | 1.5 s (float32-exact)           | `--t-end`                  |
| Manning `n`          | 1e-4                            | frictionless floor         |
| `dt_max` / `dt_init` | 0.05 s / 1e-3 s                 | timestep bounds            |
| `cfl_interval`       | 5                               | steps per CFL recompute    |
| Reference            | 2000 cells                      | axisymmetric FV resolution |
| Sectors              | 12                              | angular bins for isotropy  |

## Checks

Every comparison is a check that passes or fails, or context with a written
reason ([effort 72](../../../docs/implementation/72-checks-and-explanations/plan.md)).
`case_checks` builds the list from a run's numbers; `summary.json` carries it
under `checks`, and the exit code is 0 only when every check passed.

| Check                         | Limit  | Basis                                                        |
| ----------------------------- | ------ | ------------------------------------------------------------ |
| `<run>/l1_rel`                | ≤ 0.10 | effort 14's plan; first order lands at 3 to 8 % (Toro)       |
| `<run>/front_rel_err`         | ≤ 0.05 | effort 14's plan: 5 % of the reference front radius          |
| `<run>/isotropy_spread`       | ≤ 0.08 | effort 14's plan; the exact spread is 0                      |
| `<run>/health/finite`         | yes    | a result that is not finite is no result                     |
| `<run>/health/min_depth_m`    | ≥ 0    | water depth is not negative                                  |
| `<run>/health/volume_balance` | ≤ 1e-5 | closed domain, no source                                     |
| `<run>/health/repeats`        | ≤ 1e-5 | largest difference between repeats over the peak depth       |

A run is `circular-<scheme>`, with the backend appended when it is not the
default. With one run the repeats row says "not checked". The L2 norm is
context: a second norm of the profile the L1 check judges, without a limit of
its own. The reference is this repository's own 1D radial solver, not an
independent code.

The isotropy check is the core 2D directional-correctness check: on a Cartesian
grid the circular front is slightly faster along the axes than the diagonals
(4-fold grid imprint). Each sector's front is where its radial depth profile
(bins one cell wide) falls through `1.2 h_out`, interpolated between bin
centres (`sector_front_radii`). Until effort 72 it was the centre of the last
wet bin of two cells (0.4 m on a front at 8.6 m), so the spread moved in steps
of 4.7 %, read exactly 0 and could not see one sector a whole bin off. The 8 %
limit was fixed for that reading and no reference gives a tighter one. The
default `gpu_resident_batch` repeats bit-identically; the repeats check is a
tolerance so that the atomic fallback can also be scored (see the determinism
note in [dambreak.md](dambreak.md)).

## Backends

Same policy as the 1D case: default is `gpu_resident_batch` on MoltenVK.
The host-CFL-readback `fixed_dt_batch_barrier` does not develop the wave under
MoltenVK, so it is opt-in via `--backends` where supported. Available:
`fixed_dt_batch_barrier`, `gpu_resident_batch`.

## Running

```sh
# In the dev container:
just benchmark-radial-dambreak --repeats 3 --warmup 1 --gif --gif-2d

# On the macOS host (unsandboxed, patched kp in .venv):
.venv/bin/python -m inundation.bench.radial_dambreak --repeats 3 --warmup 1 --gif --gif-2d

# Explicit backend matrix:
just benchmark-radial-dambreak --backends gpu_resident_batch,fixed_dt_batch_barrier
```

`--repeats >= 2` enables the repeats check; `--warmup` runs are excluded
from timing. Both animations come from a single _untimed_ extra run, so perf
numbers stay clean.

### Key flags

- `--backends` — CSV of solver impls (see above).
- `--nx` / `--ny` / `--t-end` / `--dt-max` / `--cfl-interval` — case overrides.
- `--output-interval-s` — snapshot cadence for timed runs (default: one final
  snapshot).
- `--gif` — radial depth-profile animation (numerical vs reference).
- `--gif-2d` — top-down 2D depth-heatmap animation.
- `--gif-backend` / `--gif-frames` — animation controls.

## Artifacts

Written under `.tmp/radial-dambreak-bench/`:

- `circular-<backend>.gif` — radial profile vs reference.
- `circular-<backend>-2d.gif` — top-down depth heatmap.

## Measured result (MoltenVK, `gpu_resident_batch`)

PASS — L1 = 0.051, L2 = 0.089, front_rel = 0.017, vol_drift = 3.8e-8. The
isotropy of 0.000 recorded there is the binned reading's; the interpolated
reading has not been run yet. See
[results.md](../../../docs/implementation/14-radial-dambreak/results.md).
