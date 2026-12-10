# Long-Cell Gather — Plan

**Status: see [results.md](results.md).** Cells with many edges no longer walk their
row in the update kernel. Chosen by Robert on 2026-12-09 from the prototype in
[effort 44](../44-update-pass-fixes/results.md#long-cells-the-pre-gather-prototype).

## Why

A building is one cell with as many edges as its footprint has sides: up to 260 on the
Szczecin 0.23 M mesh, 267 on the 0.81 M mesh. The update sums a cell's edge fluxes in
one thread, entry after entry, and each entry costs that thread several reads that wait
for one another (the edge index, the neighbour, the neighbour's depth, the edge
record). One thread on a roof holds the pass open:
[effort 43](../43-update-pass-profile/results.md) measured 34 % to 43 % of the update
pass for 0.16 % of the cells of the 0.23 M mesh.

## Change

- `LONG_CELL_EDGES = 8` in `tuning.py`: a cell with more edges is long.
- `long_cell_rows` (`mesh/blocks.py`) lays the row entries of the long cells end to
  end, cell after cell and each cell's entries in row order.
- `LONG_GATHER_GLSL`, a pass before each update with one thread per such entry, writes
  what the update's loop would add for it: mass and the side's momentum words with the
  side's sign, and the CFL term in the corrector. It applies the update's own tests
  (the cell's "touched" mark, the cell's depth, the neighbour's depth), so it reads no
  edge record the update would not have read. A skipped entry is written as zero.
- The update kernels add a long cell's entries from that buffer, in row order, and skip
  the walk. The threshold reaches them in the push constant the resident kernels did
  not use (`dt_unused`, now `long_edges`).
- `SWESolverGpuResidentBatch(long_cell_edges=...)`; zero turns the pass off. On a mesh
  with no long cell, or with it off, the pass is not recorded and the kernels get a
  threshold no edge count exceeds.
- Buffers: two words per long row entry (row position, cell), four words per long row
  entry (the values), one word per cell (a long cell's first entry). The values hold at
  least one cell's worth of entries, so that a read by the long branch for a cell that
  does not take it stays inside the buffer. Bindings 31 to 33
  of the update kernels' set.

Only the gather (deterministic) path. The atomic kernels keep their own accumulation.

## Why the result does not change

The update added, for each entry it did not skip, `ef` words with a sign chosen by the
side. The pass stores the same words with that sign applied, and negation is exact. For
a skipped entry it stores +0.0, and the update now adds it. The sums start at +0.0 and
are only ever added to or subtracted from, so they are never −0.0, the one value that
adding +0.0 would change. The order of the additions is the row order, as before.

## Acceptance

1. A mesh with a 24-sided cell, long cells on against off: `h`, `hu`, `hv` bit-identical
   at every snapshot and the same step count, with a dry roof, a wet one, rain, and
   MUSCL (`tests/unit/test_gpu_long_cells.py`).
2. Before (`551bd57`) against after, 30 min of 90 mm/h on both Szczecin meshes:
   `h`, `hu`, `hv` at every snapshot, link, infiltrated, stored and stretch volumes and
   step count identical. The same over 6 min with MUSCL and over one hour of inflow with
   no rain.
3. Full `pytest` on a cluster GPU, before and after.
4. Per-pass timings, including the mostly dry run and MUSCL.
