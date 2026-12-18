# Single-Stage Step — Plan

**Status: see [results.md](results.md).** Opt-in. Robert accepted on 2026-12-18 that
a scheme change may give results that differ within a stated tolerance, if all gates
pass and the mass balance closes to rounding.

## Why

A Heun step runs the flux, the long-cell gather and the update twice. On the 0.81 M
rain run they are 74 % of a step. First-order reconstruction is first order in space,
so one forward-Euler stage keeps the order of the scheme and halves those passes.
Local time stepping ([`52-local-time-stepping/`](../52-local-time-stepping/plan.md))
also needs one stage per sub-step.

## Change

`WorkflowConfig.time_integration = "euler"` (default `"heun"`) passes `euler=True` to
`SWESolverGpuResidentBatch`. Only first-order reconstruction with deterministic
accumulation is supported. Any other combination raises.

One step is:

1. The predictor's flux (stage 0).
2. The open-boundary tally with weight 1, not 0.5 (`TALLY_RESIDENT_EULER_GLSL`).
3. The long-cell gather (`LONG_GATHER_EULER_GLSL`), which also writes the CFL term.
4. The update (`UPDATE_RESIDENT_GATHER[_COMP]_EULER_GLSL`). It writes the new state
   to `h1`, `hu1`, `hv1` (and `h1_lo`), sums the CFL bound and reduces it into the
   next dt. The clamp diagnostic takes weight 1.
5. A new commit pass (`COMMIT_RESIDENT_GLSL`) copies the stage state into `h`, `hu`,
   `hv` (and `h_lo`) and sets each active block's wet mark.

Sources, infiltration, links, dilation and step control are unchanged.

The update cannot write `h` in place: its dry-cell test reads the neighbour's `h`.
It cannot set the block mark either: the predictor clears it from one invocation and
the corrector sets it from others, with a pass between them. The commit pass does both.

The Euler kernels are built from the same templates as the Heun kernels, with
`const bool EULER` folded at compile time. The Heun kernels must stay bit-identical.

## Acceptance

- Heun on the new code: hashes identical to the code before the change.
- Euler on the 0.81 M rain run against Heun: mass balance to rounding, depth
  differences per snapshot and peak depth per cell, flooded area at 5, 10 and 30 cm.
- The gate suite with `time_integration="euler"` against Heun.
- Wall time and per-pass timing on the same card.
