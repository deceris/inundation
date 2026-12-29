# Exact-solution cases (`exact_solutions.py`)

Effort 67: [`docs/implementation/67-exact-solutions/`](../../docs/implementation/67-exact-solutions/plan.md).

```sh
just benchmark-exact                                   # all cases, first order and MUSCL
just benchmark-exact --cases toro1,dressler --schemes fv1_heun
just benchmark-exact --textbook                        # CPU: the float64 anchors of the L1 limits
```

## Cases

- `toro1` to `toro5`: Toro's (2001) Riemann tests on a 50 m window, 100 to 800 cells.
  Walls stand beyond a pad of extended initial state (`toro_pad_m`), so nothing they
  reflect reaches the window.
- `dressler`: dry-bed dam break, h 6 m, Manning n 0.02, 40 s, 500 to 4000 cells over
  2000 m; scored only between the rarefaction head and the peak of the corrected
  velocity. A second run without friction gives the friction effect, compared with
  Dressler minus Ritter.
- `thacker_radial`: SWASHES' radially symmetric paraboloid on the bowl suite's mesh,
  50² to 400², three periods, 8 snapshots per period.
- Sampson is skipped: it needs linear friction, and the solver has Manning only.

## Dressler with Manning friction

Dressler (1952) expands Ritter's solution to first order in the friction. On the fan
ξ = (x − x0)/t write u = u_R + t U(ξ) and c = c_R + t C(ξ). With F(ξ) = g S_f on
Ritter's solution, the fast invariant r₊ = U + 2C obeys

r₊ + (2/3)(2c₀ − ξ) r₊′ = −F, r₊(−c₀) = 0,

and the slow one r₋ = U − 2C = −(F + r₊/3)/2. With s = 2c₀ − ξ this integrates in closed
form for F = K u²/c^(2m): Chézy has K = g²/C², m = 1 and gives Dressler's α1 and α2
exactly; Manning has K = n² g^(7/3), m = 4/3. `exact_reference.dressler_rates` holds
both.

## Checks

Every comparison is a check that passes or fails
([effort 72](../../docs/implementation/72-checks-and-explanations/plan.md)); `case_checks`
builds the list from a case's numbers, and the exit code is 0 only when every check
passed. A run is `<case>-<scheme>`, for example `toro5-fv1_heun`. The limits are the
plan's, fixed before the first GPU run, and are the first-order ones for both orders: a
second-order scheme must do no worse.

| Check | Limit | Basis |
| --- | --- | --- |
| `<run>/l1_finest` | ≤ 1.5 × the textbook scheme's L1 at the finest grid | float64 textbook first-order HLL, `--textbook` |
| `<run>/order` | ≥ 0.8 (`toro1`) or 0.5 (dry or near-dry) | textbook HLL: 1 without a dry state, 0.5 to 0.7 with one |
| `dressler-…/friction_effect_error` | ≤ 0.10 | the expansion's own error at n 0.02 is about 5 % |
| `<run>/health/finite`, `min_depth_m` | finite, ≥ 0 | on every grid |
| `<run>/health/volume_balance` | ≤ 1e-6 | closed domain, no source |
| `<run>/health/repeats` | bit-identical | the finest grid run twice; "not checked" with `--repeats 1` |

Two checks fail for a recorded reason and carry their explanation (`EXPLAINED_ORDER` in
the harness). They still fail, and so does the suite:

- `toro5-fv1_heun/order`, 0.497 against 0.5: the limit sits at the edge of what a
  first-order HLL scheme reaches on this test at 100 to 800 cells.
- `dressler-muscl_heun/order`, 0.31 against 0.5: Dressler's expansion is itself accurate
  to about 0.001 in this error, and the second-order scheme reaches that floor.

Both are written up in
[results.md](../../docs/implementation/67-exact-solutions/results.md).
