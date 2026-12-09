# Update Pass Fixes — Plan

**Status: see [results.md](results.md).** The changes that
[effort 43](../43-update-pass-profile/results.md) measured as faster with the same
results, built into `gpu_resident_batch`. Chosen by Robert on 2026-12-09 from that
effort's proposal: changes 1 to 4, and a timed prototype for the long cells.

## Changes

1. **The flux writes every record whole.** `_FLUX_CFL_GATHER` stored the CFL term of an
   edge (the sixth word of its record) only in the corrector. It now stores it in both
   stages. The update reads that word only in the corrector, after the corrector flux
   has written it, so the predictor's value is never used.
2. **The update's dry-cell test reads the neighbour per row entry.** A new buffer,
   `t_cell_nbr`, holds for each entry of the per-cell CSR the cell across the edge, with
   the flux kernel's codes (−1 a wall, −2 − k open edge k). `_UPDATE_SUM_GATHER` read it
   from `ecL` or `ecR` through the edge index. Binding 30 of the gather update kernels.
3. **The source's dt bound reads neighbour and edge length per row entry.**
   `SOURCE_RESIDENT_GLSL` binds `t_cell_nbr` where it bound the CSR's edge indices
   (binding 26) and a second new buffer, `t_cell_len`, the edge length per entry
   (binding 27).
4. **No "touched" marks**, if a mostly dry run does not lose by it. The flux marks each
   cell that has a live edge, and an unmarked cell skips its row. Effort 43 measured the
   marks as a cost where every cell is wet; where most cells of the active blocks are
   dry they are what keeps a dry cell from testing every neighbour. Decided by the
   measurement in [results.md](results.md).

`cell_row_neighbours` in `inundation/mesh/blocks.py` builds the neighbour buffer on the
host. Memory: 4 bytes per row entry for each of the two buffers, about 40 bytes per cell
together at 5 edges per cell.

## What may change

Nothing in the results. Each change reads the same values from another place or writes
a word nobody reads; the order of every sum is kept. `h`, `hu`, `hv` must be
bit-identical on a mesh with open boundaries, links and infiltration, at free dt, since
changes 1 and 3 sit on the path that sets the next step's dt.

Not covered: the atomic (non-deterministic) kernels, which keep their own accumulation
and are untouched; the link bound kernel, which has the same kind of loop as the source
and costs 0.01 ms.

## Acceptance

1. Before (`7ffee0b`) against after, 30 min of 90 mm/h on both Szczecin meshes, flag
   off: `h`, `hu`, `hv` at every snapshot, link volumes, infiltrated and stored volume,
   stretch volumes and step count identical.
2. Full `pytest` on the after tree on a cluster GPU.
3. The gate suite gives the same pass/fail and metrics before and after.
4. Per-pass timings of the after tree against the before tree.

## Long cells

A prototype only, kept out of the tree: cells with more than L edges do not walk their
row in the update. A pass before each update, one thread per row entry of those cells,
writes what the update's loop would have added for that entry (zero for a skipped one)
into a contiguous buffer, and the update adds the cell's entries from it in the same
order. A skipped entry adds +0.0, which leaves a sum that is never −0.0 unchanged, so
the result is meant to be bit-identical; the state hash checks it. Timed for L = 8, 16
and 32.
