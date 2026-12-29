# Source Bound Skip — Plan

**Status: see [results.md](results.md).** Part of the speed work of 2026-12-18; the
results must stay bit-identical.

## Why

Under rain every ground cell is a source cell, and the source pass walked every
cell's row to bound the next dt from the depth above each face (effort 48). On the
0.81 M-cell rain run that pass took 0.46 ms of 2.6 ms per step. Only the cells in
small pits ever set dt.

## Change

1. The source pass is two passes. `SOURCE_RESIDENT_GLSL` adds the water and marks the
   block. `SOURCE_BOUND_GLSL`, after a barrier, bounds dt. Every depth the bound reads
   is now after all sources. Before, the pass read a neighbour's depth while that
   neighbour's source could still be running.
2. Before it walks a row, the bound pass tests whether the cell can lower dt at all.
   Every term of the row's sum is at most `(|u| + 2 c_max) * len`, with `c_max` from
   the depth above the cell's lowest face. So `cfl * A / ((|u| + 2 c_max) * P)`, with
   `P` the row's total length, is a lower bound of the cell's bound. If it is at or
   above the minimum the corrector has already put in dt slot 1, the row's bound is
   not the minimum, and the row is skipped.
   - The test uses the limit 0.1 % larger, which covers float rounding in a sum of a
     few hundred terms (about 2e-5).
   - Slot 1 only falls during the pass, so a stale read only skips less.
   - `source_cap` in `mesh/blocks.py` builds `(P, how far the lowest own step lies
     below the bed)` per cell, both rounded up from float64, at binding 27.

dt is the same minimum, so every result must stay bit-identical.

## Acceptance

- h, hu, hv hashes at every snapshot, step counts and volumes identical to main
  (effort 50) on the 0.81 M rain run, two repeats.
- Two-pass without the skip: identical too, so the split alone changes nothing.
- Unit tests and the gate suite on the cluster.
