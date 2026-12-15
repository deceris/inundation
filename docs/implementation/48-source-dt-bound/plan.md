# Source dt Bound on the Face Depth — Plan

**Status: see [results.md](results.md).** Approved by Robert on 2026-12-15 after the
host diagnostic recorded in the results.

## Why

Every step's dt is planned in the step before it, from the state the corrector saw.
The source kernel then adds its water. A point source into a thin cell can raise that
cell's wave speed many-fold in one step, so the source kernel (`SOURCE_RESIDENT_GLSL`)
puts its own bound on the next dt from the cell's state after the source, and the link
kernel (`_LINK_BOUND_MAIN`) does the same for a cell a culvert filled.

That bound took the wave speed `c = sqrt(g h)` from the cell's whole depth on every
edge. The flux, and so the flux's CFL bound, sees only the depth above the face,
`max(0, h - dz)` with `dz` the face elevation minus the cell's bed (Audusse). A small
pit cell holding one or two metres of still water below its rim has almost no depth
above its faces: its flux bound is long, its source bound short. Under rain every
ground cell is a source cell, so such pits set the step of the whole run. On the two
Szczecin meshes the source bound, not the flux bound, set dt at every sampled time
(see the diagnostic in the results).

## Change

Per row entry of a source cell, the bound now uses the depths the flux uses on that
edge:

```text
hf   = max(0, h_new - dz_own)                 the cell's depth above the face
dry  = neighbour is a cell and h[nb] - dz_nb < dry_tol
lam += (|u| + (dry ? 2 : 1) * sqrt(g * hf)) * len
dt  <= cfl * area / lam
```

- `dz_own` and `dz_nb` are the edge's two bed steps (`edge_dzL`, `edge_dzR`), laid out
  per row entry by `cell_row_steps` in `mesh/blocks.py`. The source kernel reads one
  record of four words per row entry at binding 26: the neighbour, the edge length and
  the two steps. It replaces the per-entry neighbour and length buffers that effort 44
  gave this kernel (the update kernels keep their neighbour buffer). The source pass
  runs over every ground cell under rain, and effort 43 showed that going through the
  edge (index, then the edge's record) makes the reads of a row wait for one another.
- Two other layouts were measured and dropped (see the results): the steps in a buffer
  of their own beside the neighbour and length buffers, and skipping the neighbour's
  depth on a face the cell's water does not reach, where the term is `|u| * len`
  whatever the neighbour holds. Both give the same numbers and a slower pass.
- The link kernel runs over a handful of cells: it reads the steps of binding 3
  through the edge index it already has. No new buffer.
- `|u|` stays the cell's full speed on every edge, as before.

### The dry-neighbour test moves to the face too

The old test for the dry-bed speed `2c` was `h[nb] < dry_tol`. The flux takes `2c`
where the neighbour has no water above the face (`hRs < dry_tol` in `hllc_speeds`),
which also covers a wet neighbour lying lower than the face: water running down a
step. With `c` now from the face depth, keeping the old test would leave the bound up
to two times looser than the flux bound on such an edge, and the bound would no longer
cover what the next step's flux does. So the test uses the neighbour's depth above the
face. It is the stricter of the two (`dz >= 0`). This is one step beyond the approved
wording ("keeping the 2c towards a dry neighbour") and is the only such step.

### What the bound still does

- A source that lifts a cell over its rim in one step: the bound is computed from the
  depth after the source, so the next step is bounded by the new depth above each
  face. Tested with a point source into a dry pit
  (`tests/unit/test_gpu_source_bound.py`), and by the existing point-source test.
- A cell whose faces all lie above its water: `sqrt(g * 0) = 0` on every edge, so
  `lam = |u| * perimeter`. Still water gives `lam = 0` and no bound, which is right:
  no flux can take water out of that cell, whatever dt is. Water coming in from a
  neighbour is bounded by the neighbour's own speed, as before.
- Runs with no source and no link never dispatch either kernel: bit-identical.

### Limits, not changed here

- Under air pressure the flux shifts the two steps by the difference in pressure head
  across the edge (effort 46). The bound uses the bed steps alone. The difference is
  the head change over one cell, far below the dry tolerance for a storm field.
- With MUSCL the flux reconstructs the face depth from gradients. The bound is first
  order, as it was.
- `|u|` on an edge with no water above the face is more than the flux assumes there.
  Kept: it is the safe side and costs nothing in the measured runs.

## Rejected

- Reading the steps through `cidx` and binding 3 in the source kernel: no new buffer,
  but two dependent reads per entry in a pass that takes 14 % of a step.
- Dropping the source bound under rain (keeping it for point sources only): needs a
  rule for what a point source is, and rain into a dry cell is the same case.
- Computing the next dt after the sources: a second CFL pass per step.

## Verification

1. Unit tests: still water in a pit under light rain no longer holds the step down
   (fails before the change); a point source that fills a dry pit over its rim creates
   no clamp mass; the existing suite. On the cluster.
2. Before and after on the Szczecin 0.23 M and 0.81 M meshes with the effort 42 setup
   (30 min of 90 mm/h, snapshots every 5 min, GTX 1660 SUPER): steps, wall time, ms
   per step, depth difference per snapshot, volumes, mass balance. A mostly dry run
   (one hour of the Bukowa inflow) and a strong `PolygonSource` on dry ground.
3. Gate suite before and after.
4. `just check`.
