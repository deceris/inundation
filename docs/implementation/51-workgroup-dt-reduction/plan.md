# Workgroup dt Reduction — Plan

**Status: see [results.md](results.md).** Part of the speed work Robert asked for on
2026-12-18 ("change the code entirely, just make sure the results are the same").

## Why

The next step's dt is the minimum of every cell's CFL bound. The corrector update
(`_update_resident`) and the source pass (`SOURCE_RESIDENT_GLSL`) each did one
`atomicMin` per cell on the one word `dt_buf_u[1]`. Under rain every cell is wet and
every ground cell is a source cell, so a step made about 1.6 M atomics on one address.
On the 0.81 M-cell Szczecin mesh (RTX 2060) the corrector update took 0.66 ms against
0.54 ms for the predictor, which does the same work without the atomic.

## Change

- Each pass's old `main` is now `cell_main`. It sets the per-invocation
  `cell_dt_bound` instead of calling `atomicMin`.
- A new `main` (`_DT_REDUCE_MAIN`) takes the workgroup's minimum in shared memory
  (`wg_dt_bound`), then one invocation per workgroup does the `atomicMin` on
  `dt_buf_u[1]`. The early returns of `cell_main` still reach both barriers.
- The predictor update does no reduction and skips the barriers. The condition is a
  push constant, so it is the same for the whole dispatch.
- The Vulkan 1.0 target stays. Subgroup operations would need 1.1.

A minimum does not depend on the order of its inputs, so dt and every state word must
stay bit-identical.

## Acceptance

- h, hu and hv hashes at every snapshot, step counts and all volumes identical to
  main `7f19df0` on the 0.81 M rain run (30 min of 90 mm/h, `--no-inflow`).
- Wall time before and after on the same card, three alternating rounds.
