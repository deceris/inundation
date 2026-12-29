# MUSCL and the Open-Boundary Gates — Results

**Status: investigated. Harness corrections applied (section 6); the two solver fixes
are proposals (section 7). The solver did not change.**

Measured on an Apple M1 Max through MoltenVK, 2026-12-22 and 23, branch `vb/open-bc-muscl`
from `61d52ea`. Throwaway scripts in `.tmp/obm63/` of the worktree (`mirror.py`, the
float64 mirror; `textbook.py`, the independent textbook code; `uniform*.py`,
`stoker.py`, `candidates.py`, `where.py`, `bowl_probe.py`), logs in `.tmp/logs/obm-*`.

## Answer

| Gate | MUSCL | What it is | Generic or this code | Fix, where |
| --- | ---: | --- | --- | --- |
| Uniform order ≥ 0.9 | 0.775 | A **time-step** error of the friction, not a spatial one. The interior MUSCL scheme holds uniform flow exactly; the depth error is the steady state of friction taken with the post-flux velocity, and it shrinks with dt, which only falls 1.71× when dx halves | This code (the friction split) | Friction coefficient from the stage's input velocity, or the exact implicit root: update kernel. Error falls to 9e-6 |
| Stoker free reflection < 5 % | 5.88 % | The bore leaving through a zero-gradient ghost. A second-order scheme reflects 4 to 6 % at **every** grid | Generic: textbook MUSCL-HLL with Toro's transmissive ghosts gives 4.0 % (minmod), 5.2 % (van Leer), 5.6 % (Barth-Jespersen) | Keep the 4 cells beside a free or normal-depth edge first order: gradient kernel. 3.3 % |

Neither failure comes from the ghost-cell reconstruction at the boundary or the
limiter (sections 2.4 and 3.2). The float64 mirror reproduces the GPU to the quoted digits in
every case, so float32 plays no part.

The two thin first-order margins:

| Gate | First order | Where the gate came from | What sets the error |
| --- | ---: | --- | --- |
| Bowl depth L1 < 18 % | 17.27 % | Set in `0a0ec77` (effort 24) 4 % above the value measured then; no derivation | First-order numerical damping of the sloshing mode: the tilt loses 7.6 % of its amplitude per period at nx 200, half that at nx 400. Mostly the interior, not the shoreline |
| M2 backwater < 1.5 % | 1.323 % | Set in effort 29 13 % above the 600-cell value of a measured first-order sweep (2.68, 1.32, 0.63 %) | The stage outlet's cell, in the steepest part of the drawdown; MUSCL keeps it first order (1.13 %). The friction's dt error offsets part of it |

## 1. Reproduction

| Case | GPU, survey | GPU, this effort | float64 mirror |
| --- | ---: | ---: | ---: |
| Uniform 200 / 400, first order | 0.847 / 0.375 %, order 1.174 | 0.847 / 0.375 %, order 1.174 | 0.847 / 0.375 %, order 1.174 |
| Uniform 200 / 400, MUSCL | 0.540 / 0.315 %, order 0.775 | 0.540 / 0.315 %, order 0.7754, `order_dt` 0.996 | 0.540 / 0.315 %, order 0.776 |
| Stoker free reflection, first order / MUSCL | 1.15 / 5.876 % | 1.147 / 5.876 % | 1.147 / 5.883 % |
| Ritter through the cut, MUSCL | 8.7e-4 m | 8.69e-4 m | 8.69e-4 m |
| M1 / M2, first order | 0.430 / 1.323 % | 0.430 / 1.323 % | 0.430 / 1.323 % |
| M1 / M2, MUSCL | 0.261 / 1.129 % | 0.261 / 1.129 % | 0.261 / 1.129 % |

The mirror is a 1D float64 copy of the resident kernels (`flux.py`, `resident.py`):
HLLC on Audusse hydrostatic reconstruction; with MUSCL, Green-Gauss gradients of
level and velocity in which a boundary edge counts as no difference, the bed
gradient likewise, Barth-Jespersen over every face of the cell including the open
one, faces moved to the edge only on interior edges (`cR >= 0`), and the
Audusse-Bristeau bed term; the open-edge ghosts of `OPEN_GHOST_GLSL` and the
outflow-only rule; the update's film drag and semi-implicit Manning; Heun; and the
CFL bound with the side walls of the two-cell-wide channel.

## 2. Uniform flow: the order is a time-step order

The case: 2000 m at slope 1e-3, Manning 0.03, 10 m³/s over 40 m, `Inflow` up and
`NormalDepth` down, 4 h; error = the mean depth over 800 to 1200 m against the
normal depth 0.4217 m.

### 2.1 What the interior scheme should give

For uniform flow on a linear bed the MUSCL interior is exact: the level gradient
equals the bed gradient, the face depth equals the cell depth, the two faces of an
edge agree, so there is no hydrostatic step, and the Audusse-Bristeau terms add up to
`g h S dx`. Friction balances it at the Manning depth. The mirror confirms the
limiter does not act: the limited level gradient is the raw one to four decimals in
every interior cell. So a MUSCL error of 0.54 % in mid-channel, 800 m from either end,
had to come from somewhere other than the space discretisation.

### 2.2 The friction split

The update applies friction after the flux, with the coefficient from the **post-flux**
velocity (`resident.py`, the update kernel):

```text
hu' = hu - dt/A * (flux + bed)       (gravity speeds the water up by dt g S)
hu_new = hu' / (1 + dt g n² |hu'/h| / h^(4/3))
```

At a steady state `hu_new = hu`, which gives `u (u + dt g S) = S h^(4/3) / n²`: the
friction sees a velocity `dt g S` too high, so the water runs slower and deeper than
Manning's. The deviation is set by dt, not dx. The mirror's plateau against that
formula:

| Run | Mirror depth error | Formula |
| --- | ---: | ---: |
| MUSCL, 200 cells, fixed dt 2.0 s | +0.9918 % | +0.9913 % |
| MUSCL, 200 cells, fixed dt 1.0 s | +0.4968 % | +0.4960 % |
| MUSCL, 200 cells, fixed dt 0.5 s | +0.2490 % | +0.2481 % |
| MUSCL, 200 cells, CFL dt 1.087 s | +0.5397 % | +0.5390 % |
| MUSCL, 400 cells, CFL dt 0.635 s | +0.3153 % | +0.3149 % |

The CFL step does not halve when dx halves: the channel is two cells across, 20 m
wide each, and the side-wall edges add `2 c dx` to every cell's wave-speed sum. From
200 to 400 cells dt falls 1.71× (13 190 to 22 627 steps in 4 h), and
`log2(1.71) = 0.776`. That is the whole "order".

### 2.3 With the friction fixed

The mirror with the friction coefficient taken from the stage's **input** velocity
(`pre`), or with the exact root of the implicit equation
`hu + dt g n² |hu| hu / h^(7/3) = hu'` (`implicit`); both leave the steady state
independent of dt:

| Variant | 200 cells | 400 cells | Order |
| --- | ---: | ---: | ---: |
| MUSCL, solver friction | +0.540 % | +0.315 % | 0.776 |
| MUSCL, `pre` | 9.2e-6 | 4.8e-6 | (0.93) |
| MUSCL, `implicit` | 9.2e-6 | 4.8e-6 | (0.93) |
| First order, solver friction | −0.847 % | −0.375 % | 1.174 |
| First order, `pre` | −1.369 % | −0.685 % | 0.998 |

With the friction fixed, MUSCL holds uniform flow to 1e-5 (the boundary cells' tail
and rounding) and has no order to measure. First order is then pure hydrostatic
reconstruction, exactly first order. Today its +0.5 % friction error offsets part of
its −1.4 % reconstruction error, which is why the first-order run passes the 1 % gate
at 200 cells and shows an order above 1.

### 2.4 Not the boundary, not the limiter

| Mirror variant, MUSCL | 200 cells | 400 cells | Order |
| --- | ---: | ---: | ---: |
| As the solver: open faces first order, boundary edge no difference | 0.540 % | 0.315 % | 0.776 |
| The ghost as a gradient neighbour, the bed gradient one-sided at the end, the open face reconstructed with its in-cell bed term | 0.544 % | 0.316 % | 0.782 |
| First order in the 4 cells beside the outflow edge | 0.540 % | 0.315 % | 0.776 |

In the solver's form Barth-Jespersen zeroes the end cells' gradient (the ghost's
missing difference counts as zero, and the open face's extrapolation then leaves the
range), so the end cells are first order. That makes an O(dx) defect in the outlet
and inlet cells, but on this slope a depth disturbance decays upstream over
`h (1 − Fr²) / (10/3 S)` ≈ 115 m, so 800 m away it is down by e^-7.

## 3. Stoker: the bore leaving through a zero-gradient ghost

The case: flat, frictionless, 1 m against 0.3 m at x = 500 m, `FreeOutflow` at 600 m,
60 s, dx 1 m; reflection = the largest depth difference from a 2000 m channel over
the shared part, as a share of the jump (0.291 m).

### 3.1 What the difference is

After the bore leaves (at about 36 s) the cut channel's star region stands lower than
the long one's, uniformly: a drawdown made while the bore crossed the last cell runs
upstream. Over the last 25 cells at 60 s it is a flat −3.3 mm at first order and
−17.1 mm with MUSCL.

### 3.2 It is generic and does not converge

Independent textbook code (Toro 2001, MUSCL-HLL, which in 1D is HLLC; two ghost
cells; Heun at CFL 0.8), same case and measure:

| Scheme | Transmissive ghosts, dx 1 m | dx 0.5 m |
| --- | ---: | ---: |
| First order | 1.14 % | 1.14 % |
| Minmod | 4.05 % | 4.02 % |
| van Leer | 5.18 % | 5.17 % |
| Barth-Jespersen (1D form) | 5.61 % | 5.67 % |
| Linear extrapolation into the ghosts | unstable (≥ 46×) | unstable |

The mirror of this solver over dx: first order 1.16, 1.15, 1.15, 1.15 %; MUSCL 5.92,
5.88, 5.86, 5.84 % at dx 2, 1, 0.5, 0.25 m. The reflection is a fixed share of the
jump, set by how sharp the bore is when it reaches the edge; refining does not reduce
it. This solver gives 0.2 to 0.3 points more than the textbook Barth-Jespersen, from
its 2D limiter loop and Green-Gauss stencil.

Reconstructing the open face (section 2.4's variant) leaves it at 5.884 %: for free
outflow the ghost is a copy of the cell, so the end cell's limited gradient is zero
either way.

### 3.3 What reduces it

Keeping a band of cells beside the outflow edge first order, so the bore is smeared
before it leaves:

| First-order band | Textbook, minmod | Textbook, Barth-Jespersen | Mirror of the solver | Mirror, Ritter through the cut |
| ---: | ---: | ---: | ---: | ---: |
| 0 (the solver: the end cell already is) | 4.05 % | 5.61 % | 5.88 % | 8.69e-4 m |
| 2 cells | 3.51 % | 4.50 % | 4.75 % | 8.73e-4 m |
| 4 cells | 2.70 % | 3.19 % | 3.32 % | 8.79e-4 m |
| 8 cells | 1.99 % | 2.19 % | 2.25 % | 8.93e-4 m |
| 16 cells | 1.49 % | 1.82 % | — | — |

Four cells bring it under the gate with margin and cost the Ritter-cut gate (1e-3 m)
0.1e-4 m. The band does not touch the uniform case (section 2.4).

### 3.4 The gate

5 % was written in effort 29 for a first-order scheme that measured 1.1 %; it was
never checked against a second-order one. A characteristic (non-reflecting) outflow
would need a far-field state that `FreeOutflow` does not have.

## 4. M2 backwater

The case: 3000 m, 600 cells, `Inflow` up and a `Stage` 0.25 m over the end bed down,
6 h; error = the largest relative depth difference from the integrated GVF profile,
end cells excluded.

| Mirror | First order | MUSCL |
| --- | ---: | ---: |
| Solver friction, M1 | 0.430 % at x 28 m | 0.261 % |
| Solver friction, M2 | 1.323 % at x 2972 m | 1.129 % at x 2988 m |
| Solver friction, M2, largest over the first 2500 m | 0.40 % | 0.44 % |
| Friction `implicit`, M1 | 0.686 % | 0.051 % |
| Friction `implicit`, M2 | 1.691 % | 1.466 % |

- The M2 error sits in the last cells before the stage outlet, where the drawdown is
  steepest (depth 0.25 m, Fr² 0.41). It converges at first order (effort 29: 2.68,
  1.32, 0.63 % on 300, 600, 1200 cells).
- MUSCL hardly helps there because the outlet cell stays first order (section 2.4).
- The friction's dt error offsets part of it. With the friction fixed, first-order
  M2 would be 1.69 % and fail the 1.5 % gate; MUSCL 1.47 %.
- The gate is principled only as a regression bound on a measured first-order sweep.
  A gate on the convergence order over 300, 600, 1200 cells, or on the profile
  outside the last few cells, would measure the scheme rather than the margin.

## 5. Thacker bowl

GPU, first order and MUSCL, nx 100, 200 and 400, three periods, the harness's own
setup (`bowl_probe.py`; mean L1 at nx 200 is the harness's 0.1727 and 0.0309).
"Shoreline" is the error in cells whose wet state is wrong or whose exact depth is
under three cells' rise of the bed; "tilt" is the least-squares slope of the free
surface over the rest of the wet region, as a share of the exact slope.

| nx | First order, mean L1 | at 3 T | of it, shoreline | Tilt at 3 T | MUSCL, mean L1 | MUSCL tilt at 3 T |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 32.4 % | 55.9 % | 27.5 % | 0.614 | 6.3 % | 0.891 |
| 200 | **17.3 %** | 30.9 % | 8.8 % | 0.789 | 3.1 % | 0.955 |
| 400 | 8.6 % | 15.5 % | 2.3 % | 0.886 | 2.6 % | 0.974 |

- The first-order error is the sloshing mode losing amplitude: the tilt falls by 7.6 %
  a period at nx 200 and 4.0 % at nx 400, and the L1 error grows steadily over the
  three periods (2 % after an eighth of a period, 31 % at the end). The mean over 24
  snapshots therefore depends on the run's length as much as on the scheme.
- It is first order: mean L1 32.4, 17.3, 8.6 % (order 0.91, 1.00). The shoreline's
  share falls from half at nx 100 to a seventh at nx 400; the interior dominates at
  the gated grid.
- A rough estimate of the generic damping: a first-order upwind scheme diffuses with
  `nu ≈ c dx / 2`, here about 1 m/s × 0.02 m / 2 = 0.01 m²/s; on a mode of wavenumber
  about `omega / c` = 1.4 per metre that damps `nu k²` ≈ 0.02 per second, 8 % a
  period of 4.5 s, against the 7.6 % measured. So this is the scheme class, not a
  defect of this solver [I: an order-of-magnitude estimate, not a computed reference].
- MUSCL removes most of the damping (tilt 0.955 at nx 200) but converges slowly from
  nx 200 to 400 (3.1 → 2.6 %): it stays first order at the shoreline and in films
  below 10 `dry_tol`.

The gate: 18 % at nx 200 is a regression bound 4 % above the value measured when it
was set, on a quantity that grows with the run's length. A principled gate would be
the damping per period, or the order of the mean L1 over nx 100, 200, 400 (0.91 and
1.00 now). Not changed here: it is a first-order gate that passes, and changing it is
the owner's call.

## 6. Applied

### 6.1 Harness

- `open_boundary.py --reconstructions first_order,muscl`: a MUSCL run names its rows
  `<case>-muscl` and records `reconstruction`, as the EA harnesses do. The default is
  first order, so its output is as before.
- Uniform case, report-only: `depth_error_signed`, `mean_dt_s` per grid, and
  `order_dt`, the same error ratio against the mean time step.
- The uniform order gate applies only while the coarse grid's error is at least
  `UNIFORM_ORDER_FLOOR` = 1e-3 (a tenth of the depth gate). A scheme that holds uniform
  flow exactly leaves 1e-5 of rounding and boundary tail, which has no order. No
  current verdict changes: MUSCL's 5.4e-3 is above the floor and still fails.
- Gate comments: the uniform order (dt as much as dx), Stoker (set at first order;
  generic 4 to 6 % at second order), M2 (the outlet cell; the friction offset).
- CPU tests in `tests/unit/test_open_boundaries.py`: the MUSCL numbers give order 0.78,
  `order_dt` 1.0 and fail; below the floor nothing fails.

### 6.2 GPU run

```sh
../py -m inundation.bench.open_boundary --case uniform --case ritter --case stoker \
    --case lake --case backwater --reconstructions first_order,muscl --repeats 2 --warmup 0
```

Completed at the first attempt, every case bit-identical over its two repeats.
Result FAIL, from exactly the two known MUSCL gates: `uniform-400-muscl` (order
0.7754, `order_dt` 0.996) and `stoker-free-muscl` (0.05876). Every number in section 1
is from this run. First order: `order_dt` 1.50, as expected for a mix of a spatial
and a time-step error.

**Not run: the `basins` case.** Four attempts stopped with "the device no longer runs
submitted work" at t = 386, 1492, 1704 and 308 s of `basins-lower`, the longest run
(8 phases), the last one with the harness of `61d52ea` unchanged. macOS was
restarting the GPU every 1 to 3 minutes at the time (lead's note, kernel
`GPURestartBegin`). Basins has no part in this effort, and the report run at
`4cf0435` passed it with the same solver. To rerun:

```sh
../py -m inundation.bench.open_boundary --case basins \
    --reconstructions first_order,muscl --repeats 2 --warmup 0
```

The bowl probe (section 5) also completed at the first attempt. No number in this
document comes from a retried run.

## 7. Proposed (solver, not applied)

1. **Friction from the stage's input velocity, or solved implicitly.** In the update
   kernel (`_update_resident` in `inundation/vulkan/shaders/resident.py`), take the
   Manning coefficient from the velocity the stage started from, or solve
   `hu + dt g n² |hu| hu / h^(7/3) = hu'` exactly (one square root). Either makes
   every steady state independent of dt. Evidence: section 2.3. Side effects to
   expect, all in the mirror: MUSCL uniform 9e-6 (passes); first-order uniform 200
   cells −1.37 % (**fails** the 1 % gate) and M2 1.69 % (**fails** 1.5 %), because
   both pass today only through the friction error offsetting the reconstruction
   error. The first-order gates would have to be re-derived in the same change.
2. **A first-order band beside outflow edges.** In the gradient kernel
   (`GRADIENT_RESIDENT_GLSL`), give no gradient to cells within 4 cells of a
   `FreeOutflow` or `NormalDepth` edge (a static per-cell flag built with the open
   stretches). Stoker MUSCL 5.88 → 3.32 %; Ritter through the cut 8.69e-4 →
   8.79e-4 m (gate 1e-3); uniform unchanged. Evidence: section 3.3.
