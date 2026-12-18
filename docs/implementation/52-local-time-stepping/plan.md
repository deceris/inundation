# Local Time Stepping — Plan

**Status: see [results.md](results.md).** Opt-in. Same acceptance rule as
[`51-single-stage-step/`](../51-single-stage-step/plan.md).

## Why

The global dt is the smallest CFL bound of any cell. On the 0.81 M Szczecin rain run
(30 min of 90 mm/h) the global dt fell from 0.17 s to 0.055 s while the median cell
could take the full 1 s `dt_max`. The cells that set it are small triangles (about
3 m²) under 1 to 2 m of still water, where `sqrt(g h)` is about 4 m/s. They are
not a handful of bad cells: without the 100 slowest cells the step would only be 1.5
to 2 times longer.

An estimate from the saved fields (every minute of the run) gives the work that local
time stepping saves, in cell updates:

| Level unit | Cell updates, global over local |
| --- | --- |
| Cell | 9.0x |
| 256-cell block (the active-set unit) | 2.4x |

The slow cells lie in 200 to 300 of the 3 164 blocks, so a level per block loses
most of the gain. Levels must be per cell.

## Design

Power-of-two levels on top of the single-stage step
([`51-single-stage-step/`](../51-single-stage-step/plan.md)), conservative by edge
accumulation (Sanders 2008, Dazzi et al. 2018). `WorkflowConfig.time_integration =
"lts"`. One recorded step of the batch graph is one sub-step of the finest level.

### Data

| Buffer | Size | Meaning |
| --- | --- | --- |
| `dt_buf` words 3, 4 | 2 | sub-step `j` in the cycle, cycle levels `K` |
| `lvl` | N | cell level `k`: the cell steps `dt0 * 2^k` |
| `wlvl` | N | work level: the lowest level of the cell and its neighbours |
| `elv` | E | edge level: the lower level of its two cells |
| `acc` | 3N | the cell's budget this step: mass and momentum, already times dt |
| `bsrc` | N | the cell's dt bound from its source and links, for the next cycle |

- An edge is due at sub-step `j` when `j mod 2^elv == 0`.
- A cell has work at `j` when `j mod 2^wlvl == 0`. It ends its step at `j` when
  `(j + 1) mod 2^lvl == 0`.
- At `j = 0` every edge is due, so every cell has its complete CFL sum.

### Passes of one sub-step

1. Flux: due edges only. Unchanged otherwise.
2. Plan, at `j = 0` only (the other sub-steps return at once):
   - per cell: the CFL bound from the edge records, the minimum with `bsrc`, then the
     workgroup minimum into `dt_buf[1]`;
   - step control: `dt0` from the minimum, `K` the largest with `dt0 * 2^K` not above
     `dt_max`, the window's end and `2^6`;
   - per cell: `lvl = clamp(floor(log2(bound / dt0)), 0, K)`, 0 for a culvert end;
   - per cell `wlvl`, per edge `elv`.
3. Open-boundary tally: due open edges, weight `dt0 * 2^elv`.
4. Long-cell gather: due entries, times `dt0 * 2^elv`.
5. Update: each cell with work adds its due edges times their dt to `acc`. A cell that
   ends its step applies `acc`, then film drag and friction with its own dt, and
   writes the stage state.
6. Commit: the cells that end take the stage state. Block wet marks as in effort 51.
7. Source and infiltration: the cells that end, with their own dt. The source's bound
   goes to `bsrc`.
8. Links: every sub-step with `dt0`. Their end cells are at level 0.
9. Dilation, then step control: the clock moves `dt0`, then `j = (j + 1) mod 2^K`.

A cycle never crosses an output window, so the host loop does not change.

### Not supported

MUSCL, wind and air pressure, the atomics path. These raise.

### Determinism

Every buffer has one writer per word, and the minimums do not depend on order, so a
repeat run is bit-identical.
