# Update Pass Profile — Results

**Status: measured, nothing implemented.** What the update pass of `gpu_resident_batch`
spends its time on, per the method in [plan.md](plan.md), on the cluster's GTX 1660
SUPER and RTX 2060, 2026-12-09. No file under `inundation/` changes in this effort; the
[proposal](#proposal) is for a decision.

## Answer

- The update pass is its per-cell edge loop (the gather): 78 % to 84 % of the pass.
  Friction, film drag and the compensated depth together are 3 % to 7 %. `atomicMin`
  costs nothing measurable.
- The gather has two costs. Reading the per-edge flux records is about half of the pass.
  Cells with many edges are the other large part: the building cells, one cell per
  footprint with up to 267 edges, cost 34 % to 43 % of the pass on the 0.23 M mesh and
  18 % to 22 % on the 0.81 M mesh, because one thread walks a whole roof serially.
- The update costs twice the flux because of that loop: without it the two update
  passes cost 0.10 ms on the 0.23 M mesh against the flux's 0.29 to 0.30 ms.
- The rain source is the same case: its edge loop for the dt bound is 77 % to 83 % of
  the pass.
- Three changes that keep results bit-identical take 10 % off the step together (GTX
  1660 SUPER, free dt: 1.141 → 1.020 ms on 0.23 M, 3.232 → 2.909 ms on 0.81 M, same
  state, steps and stretch volumes). The largest single one is a one-line change in the
  flux kernel.
- Rearranging memory did not pay: padded records, per-cell slots, packed edge geometry
  and cells sorted by edge count are all slower. The cards run at 54 % to 68 % memory
  controller load, not at their limit.

## Setup

Both meshes with 90 mm/h on every cell, the model edge open, culvert links and
infiltration, as in [effort 42](../42-parallel-open-tally/results.md#on-the-cluster-gpus).
GPU time per pass from `INUNDATION_GPU_TIMESTAMPS=1`, averaged over the full step
graphs after 5 warm-up graphs.

| Mesh | Cells | Edges | Edges per cell, mean | Cells over 8 edges | Over 32 | Largest |
| --- | --- | --- | --- | --- | --- | --- |
| Derdowskiego 2 m | 227 742 | 574 161 | 5.02 | 356 | 135 | 260 |
| Catchment | 809 887 | 1 876 278 | 4.62 | 6 488 | 490 | 267 |

On the 0.23 M mesh the 356 cells over 8 edges are exactly the 356 cells with a
`building_id`; the 0.81 M mesh has 7 928 building cells.

**Fixed dt.** Every variant and its control ran 80 s of rain at `dt_max = 0.01 s`
(8 001 steps, 55 timed graphs of 133 steps), so a variant that changes the CFL bound
does not change the steps or the water on the ground. The control at fixed dt gives the
same per-pass times as a run at free dt (6 min of rain, the effort 42 setup):

| ms per step | 0.23 M GTX 1660 S | 0.23 M RTX 2060 | 0.81 M GTX 1660 S | 0.81 M RTX 2060 |
| --- | --- | --- | --- | --- |
| Update, stage 0 / 1, free dt | 0.276 / 0.331 | 0.278 / 0.326 | 0.723 / 0.876 | 0.684 / 0.832 |
| Update, stage 0 / 1, fixed dt | 0.277 / 0.332 | 0.282 / 0.330 | 0.726 / 0.881 | 0.682 / 0.829 |
| Flux, stage 0 / 1, fixed dt | 0.172 / 0.129 | 0.166 / 0.122 | 0.555 / 0.408 | 0.538 / 0.386 |
| Source, fixed dt | 0.175 | 0.142 | 0.503 | 0.417 |
| Step, fixed dt | 1.141 | 1.106 | 3.227 | 3.015 |

**Spread.** Each job ran its control first and last; over all jobs (12 to 16 controls
per column) the step time spans 0.8 % and 0.5 % on the GTX 1660 SUPER (0.23 M, 0.81 M)
and 3.5 % and 2.0 % on the RTX 2060, which drifts upwards within a job. Every figure
below is against the mean of the two controls of its own job.

**State check.** Each run prints a SHA-1 of the final `h` and of the `hu`, `hv`
snapshots. "Same state" below means the hash equals the control's on that card and
mesh. The two cards give the same hash as each other in every run.

## The suspects

Update pass, ms per step, stage 0 / stage 1. "Without" rows are the shipped kernel with
one thing removed: the change against the control. Variants marked wrong compute wrong
results and are for timing only.

| | 0.23 M GTX 1660 S | 0.23 M RTX 2060 | 0.81 M GTX 1660 S | 0.81 M RTX 2060 |
| --- | --- | --- | --- | --- |
| Shipped kernel | 0.277 / 0.332 | 0.282 / 0.330 | 0.726 / 0.881 | 0.682 / 0.829 |
| Empty kernel (returns at once; wrong) | 0.003 / 0.002 | 0.003 / 0.002 | 0.006 / 0.005 | 0.006 / 0.006 |
| **(a) Without the gather loop** (wrong) | −0.232 / −0.277 | −0.235 / −0.276 | −0.581 / −0.696 | −0.535 / −0.645 |
| (a) Without the edge record reads, loop kept (wrong) | −0.144 / −0.048 | −0.135 / −0.043 | −0.388 / −0.185 | −0.351 / −0.154 |
| (a) Loop cut off at 8 edges (wrong for longer cells) | −0.100 / −0.114 | −0.122 / −0.137 | −0.141 / −0.159 | −0.151 / −0.169 |
| (a) Loop cut off at 32 edges (wrong for longer cells) | −0.074 / −0.084 | −0.094 / −0.106 | −0.040 / −0.046 | −0.055 / −0.062 |
| (a) Without the CFL word read and the reduction | −0.005 / −0.034 | −0.005 / −0.030 | −0.009 / −0.096 | −0.007 / −0.080 |
| (b) Without friction (wrong) | −0.003 / −0.004 | −0.002 / −0.002 | −0.015 / −0.017 | −0.011 / −0.013 |
| (b) `pow(h, 4/3)` replaced by `h` (wrong) | −0.000 / −0.001 | +0.002 / +0.002 | +0.001 / +0.001 | +0.004 / +0.005 |
| (b) Without film drag (wrong) | +0.000 / −0.000 | +0.001 / +0.001 | +0.002 / +0.002 | +0.003 / +0.004 |
| (c) `atomicMin` replaced by a plain write per cell | +0.001 / +0.004 | +0.003 / +0.006 | +0.002 / +0.012 | +0.005 / +0.016 |
| (c) Test before `atomicMin` (same state) | +0.001 / −0.001 | +0.004 / +0.003 | +0.002 / −0.006 | +0.000 / −0.006 |
| (d) Plain depth instead of compensated (rounding differs) | −0.006 / −0.010 | −0.006 / −0.009 | −0.036 / −0.044 | −0.026 / −0.033 |

The same from the other side, each row adding one thing to the row above:

| Built up from nothing | 0.23 M GTX 1660 S | 0.23 M RTX 2060 | 0.81 M GTX 1660 S | 0.81 M RTX 2060 |
| --- | --- | --- | --- | --- |
| State load and store only | 0.034 / 0.042 | 0.037 / 0.042 | 0.110 / 0.139 | 0.112 / 0.138 |
| + gather | 0.267 / 0.289 | 0.274 / 0.296 | 0.670 / 0.729 | 0.650 / 0.718 |
| + compensated depth | 0.273 / 0.297 | 0.279 / 0.303 | 0.706 / 0.774 | 0.683 / 0.758 |
| + friction and film drag | 0.276 / 0.300 | 0.284 / 0.308 | 0.724 / 0.791 | 0.700 / 0.775 |
| + CFL reduction: the shipped kernel | 0.277 / 0.332 | 0.282 / 0.330 | 0.726 / 0.881 | 0.682 / 0.829 |

- **(a) The gather is the pass.** Both tables agree: 0.23 to 0.28 ms of 0.28 to 0.33 ms
  on the 0.23 M mesh, 0.54 to 0.70 of 0.68 to 0.88 ms on the 0.81 M mesh.
- **(a) Long cells.** Cutting the loop at 8 edges touches 0.16 % of the cells of the
  0.23 M mesh and removes 34 % to 43 % of the pass. The state hash is unchanged there:
  the long cells are roofs, which stay dry in this run (rain on a roof is routed to the
  ground). A dry cell does the most work per edge, since for each one it reads the
  index, the neighbour's number, the neighbour's block flag and the neighbour's depth
  before the flux record, each read waiting for the one before, and 260 of those in a
  row hold the pass open. On the 0.81 M mesh the cut removes 18 % to 22 % and changes
  the state: some of its 6 488 cells over 8 edges are wet ground.
- **(a) The loop does not unroll.** Reading 4 or 8 edges before adding them, in the
  same order, gives the same state and no gain (−2.3 % to +4.4 % of the step).
- **(b) Friction, (d) compensation.** 1 % to 2 % and 2 % to 5 % of the pass. `pow` and
  the film drag do not show at all.
- **(c) `atomicMin` is free.** A plain write to a per-cell word in its place is no
  faster, and testing before the atomic changes nothing. What stage 1 pays over stage 0
  is the read of each edge's CFL word and the division, 0.03 ms (0.23 M) and 0.08 to
  0.10 ms (0.81 M), plus the second state read of the Heun average.

### Why the update costs twice the flux

The flux does a fixed amount of work per edge: seven words of geometry, two cell
states one index away, six words written. The update without its loop costs 0.044 /
0.055 ms (0.23 M GTX), a third of a flux stage. With the loop each cell reads its row
of indices and through them 4.6 to 5.0 edge records, every record read twice per stage
(once from each side), in a loop whose length differs between neighbouring cells: a
group of 32 consecutive cells runs to its longest member, 1.7 (0.23 M) and 1.9 (0.81 M)
times more iterations than there are edges. The long cells come on top.

Flux stage 0 is slower than stage 1 although it does less. The cause is in
[the memory round](#memory): it leaves one word of each record unwritten.

## Source pass

| ms per step | 0.23 M GTX 1660 S | 0.23 M RTX 2060 | 0.81 M GTX 1660 S | 0.81 M RTX 2060 |
| --- | --- | --- | --- | --- |
| Shipped | 0.175 | 0.142 | 0.503 | 0.417 |
| Without the dt bound's edge loop (wrong dt bound) | 0.030 | 0.030 | 0.098 | 0.097 |
| `atomicMin` replaced by a plain write per cell | 0.176 | 0.143 | 0.498 | 0.415 |
| Test before `atomicMin` (same state) | 0.168 | 0.137 | 0.478 | 0.396 |
| Loop cut off at 8 edges | 0.165 | 0.134 | 0.478 | 0.394 |
| Neighbour and edge length from per-slot buffers (same state) | 0.138 | 0.114 | 0.407 | 0.326 |

The loop is 77 % to 83 % of the pass. Long cells matter little here, since roofs get no
rain. Each edge costs four chained reads (index, neighbour's number, neighbour's depth,
edge length); with the neighbour and the length stored per row entry it is two, and the
pass is 19 % to 22 % faster with the same state.

## Memory

Asked for during the effort: can the buffers be laid out better? Read locality first,
from the solver's cell and edge order (`locality.py`, host only):

- Flux: 77 % to 78 % of the edges have their two cells within 16 cells of each other,
  94 % within 256.
- Gather: 93 % of the jumps between consecutive entries of a cell's row are within 256
  edge records. A row touches 3.4 to 3.7 cache lines of the record buffer where
  contiguous 16-byte slots would need 1.5 to 1.7.
- Memory controller load (`nvidia-smi`, `utilization.memory`) during the shipped step:
  54 % to 56 % on the 0.23 M mesh, 66 % to 68 % on the 0.81 M mesh, with the GPU at
  99 % to 100 %.

Variants, as the change of the whole step against the control:

| Variant | Flux 0 / 1 (0.23 M GTX), ms | Update 0 / 1 (0.23 M GTX), ms | Step 0.23 M GTX | Step 0.23 M RTX | Step 0.81 M GTX | Step 0.81 M RTX | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Shipped | 0.172 / 0.129 | 0.277 / 0.332 | 1.141 ms | 1.106 ms | 3.227 ms | 3.015 ms | |
| Flux writes the CFL word in both stages | 0.127 / 0.128 | 0.276 / 0.332 | −4.4 % | −4.3 % | −4.9 % | −5.2 % | same |
| No "touched" marks | 0.168 / 0.124 | 0.272 / 0.326 | −1.8 % | −1.8 % | −2.1 % | −2.2 % | same |
| Both of the above | 0.123 / 0.123 | 0.270 / 0.326 | −6.0 % | −5.7 % | −7.1 % | not run | same |
| Records padded to 8 words | 0.211 / 0.211 | 0.308 / 0.370 | +16.9 % | +13.9 % | +17.5 % | +15.8 % | same |
| Padded, all 8 words written | 0.161 / 0.157 | 0.307 / 0.370 | +7.4 % | +6.2 % | +6.1 % | not run | same |
| Per-cell slots | 0.232 / 0.271 | 0.223 / 0.277 | +8.0 % | +7.2 % | +10.8 % | +11.2 % | same |
| Per-cell slots, neighbour per slot | 0.232 / 0.271 | 0.189 / 0.245 | +2.1 % | +1.2 % | +6.5 % | +6.7 % | same |
| Per-cell slots, neighbour per slot, all words written | 0.272 / 0.271 | 0.187 / 0.246 | +5.5 % | +2.6 % | +10.7 % | not run | same |
| Packed edge geometry (one 8-word record) | 0.183 / 0.142 | 0.276 / 0.331 | +1.6 % | +2.4 % | +2.4 % | +2.4 % | same |
| Flux reads only `h` of each cell (wrong) | 0.167 / 0.123 | 0.278 / 0.332 | −1.2 % | −1.3 % | −0.9 % | −1.4 % | differs |
| Cells of a block ordered by edge count | 0.173 / 0.132 | 0.298 / 0.359 | +5.2 % | +4.4 % | +0.7 % | +1.5 % | differs |
| Flux fused into the update, no record buffer | none | 0.499 / 0.530 | +10.3 % | −1.3 % | +0.0 % | −4.7 % | differs |

"Not run": the RTX 2060 was taken by another session's job for the last 0.81 M job of
that batch.

- **A record written in part is expensive.** The predictor flux writes five of a
  record's six words (the sixth, the CFL term, is only used by the corrector). Writing
  it in both stages makes flux stage 0 26 % to 29 % faster (0.172 → 0.127 ms, 0.555 →
  0.398 ms), as fast as stage 1, with the same state: the update reads that word only
  in the corrector. This is the one-line change.
- **What the flux writes is its cost, not what it reads.** Reading one state word
  instead of three saves 1 %; packing the seven geometry words into one record costs
  2 %. Padding the record to 32 bytes costs 6 % to 17 %, and writing each edge into its
  two cells' slots costs the flux 35 % to 110 % more.
- **Per-cell slots help the update, and lose overall.** With the flux written straight
  into each cell's row (no index, no side select) the update is 15 % to 20 % faster,
  and 24 % to 32 % with the neighbour's number stored per slot, both with the same
  state. The flux loses more than that in every case.
- **"Touched" marks.** Without them the flux saves two scattered writes per edge and
  the update a read and a write per cell: 2 % of the step, same state. In this run every
  cell is wet. In a model that is mostly dry inside its active blocks the marks are what
  lets a dry cell skip its loop, and that case was not measured.
- **Ordering cells by edge count is slower** and changes the state. Uneven loop
  lengths cost less than the locality lost inside a block.
- **Fusing the flux into the update** (each cell computes the flux of its own edges, so
  every interior flux twice, and no record is written or read) trades memory for
  arithmetic: memory controller load falls to 37 % to 57 %, the step is 10 % slower to
  5 % faster depending on card and mesh, and the state differs as built. Not worth its
  size on these cards.

## Proposal

Ranked by measured gain on the step. "Bit-identical" means the same state hash as the
shipped kernel on both cards and both meshes at fixed dt; for the first three together
it is also shown at free dt below.

| # | Change | Step, measured | Bit-identical | Cost |
| --- | --- | --- | --- | --- |
| 1 | Flux writes the CFL word of every record in both stages | −4.3 % to −5.2 % | yes | one line in `_flux_resident` |
| 2 | Update's dry-cell test reads the neighbour from a per-slot buffer | −3.3 % (0.23 M GTX), −2.0 % (0.81 M, both cards) | yes | one buffer of 4 bytes per row entry (about 20 bytes per cell), one binding |
| 3 | Source's dt bound reads neighbour and edge length from per-slot buffers | −2.1 % to −3.3 % | yes | the buffer of 2 and one more of the same size, two bindings |
| 4 | Drop the "touched" marks | −1.8 % to −2.2 % | yes here | removes a buffer; may cost in mostly dry models, measure one first ([effort 44](../44-update-pass-fixes/results.md) did: it loses there) |
| 5 | Bound the edge count of a cell, in pavé or in the solver | up to −19 % to −22 % (0.23 M), −9 % to −10 % (0.81 M) | no (mesh change) or yes (solver), see below | open |

**1 to 3 together**, measured on the GTX 1660 SUPER (batch 8). The RTX 2060 was held by
another session's job for the 0.23 M mesh; on the 0.81 M mesh it gives 3.013 → 2.707 ms
at free dt (−10.2 %) and −9.7 % at fixed dt, same state and 4 935 steps both:

| 0.23 M | Update 0 / 1 | Flux 0 / 1 | Source | Step | State |
| --- | --- | --- | --- | --- | --- |
| Shipped, fixed dt | 0.277 / 0.331 | 0.172 / 0.129 | 0.174 | 1.139 ms | |
| 1 + 2 + 3, fixed dt | 0.257 / 0.312 | 0.127 / 0.128 | 0.138 | 1.016 ms (−10.8 %) | same |
| 1 + 2 + 3 + 4, fixed dt | 0.253 / 0.309 | 0.123 / 0.123 | 0.138 | 1.000 ms (−12.2 %) | same |
| Shipped, free dt, 6 min | 0.278 / 0.332 | 0.172 / 0.129 | 0.175 | 1.141 ms | |
| 1 + 2 + 3, free dt, 6 min | 0.258 / 0.313 | 0.127 / 0.128 | 0.138 | 1.020 ms (−10.6 %) | same, 7 231 steps both, stretch volumes equal |

| 0.81 M | Update 0 / 1 | Flux 0 / 1 | Source | Step | State |
| --- | --- | --- | --- | --- | --- |
| Shipped, fixed dt | 0.726 / 0.880 | 0.555 / 0.408 | 0.502 | 3.225 ms | |
| 1 + 2 + 3, fixed dt | 0.690 / 0.852 | 0.398 / 0.406 | 0.407 | 2.906 ms (−9.9 %) | same |
| 1 + 2 + 3 + 4, fixed dt | 0.672 / 0.830 | 0.383 / 0.391 | 0.407 | 2.837 ms (−12.0 %) | same |
| Shipped, free dt, 6 min | 0.728 / 0.882 | 0.556 / 0.408 | 0.504 | 3.232 ms | |
| 1 + 2 + 3, free dt, 6 min | 0.691 / 0.853 | 0.398 / 0.406 | 0.407 | 2.909 ms (−10.0 %) | same, 4 935 steps both, stretch volume equal |

The free-dt rows matter for changes 1 and 3: both sit on the path that sets the next
step's dt, and the step counts and states still match.

**5, the long cells.** The cut-off runs give the most there is to gain: the whole of
the long cells' cost. Three ways to get part of it:

- pavé bounds a cell's edge count (splits a footprint, or simplifies its outline). All
  solver kernels gain at once. The mesh changes, so results change and need a
  validation run. The findings were sent to the pavé session on 2026-12-09; nothing is
  decided there.
- The solver shortens the chain per edge without changing the sum's order. Change 2 is
  the cheap part of this (one read fewer per edge of a dry cell): −0.018 / −0.020 ms of
  the −0.100 / −0.114 ms the cut-off shows on the 0.23 M mesh. A further step, not
  built: a pass that writes each long cell's contributions into a contiguous buffer,
  one thread per row entry, which the update then adds in order. Bit-identical in
  principle; unmeasured.
- The solver sums a long cell's row in several threads. Not bit-identical for those
  cells; unmeasured.

**Not proposed:** padded records, per-cell slots, packed edge geometry, ordering cells
by edge count, unrolling the gather, testing before `atomicMin`, a per-cell bound
instead of `atomicMin`, and fusing the flux into the update. All measured above; none
gains on both cards.

**Not measured:** MoltenVK (no runs on the Mac in this effort), MUSCL, a mostly dry
model, and a card with more memory bandwidth than these two (both have 192-bit GDDR6).

## Reproducing

Measured on commit `36de441` (the tip of `perf/parallel-open-tally` that morning; the
branch has since moved to `7ffee0b`, which changes the pass timing code and not the
kernels timed here). Everything is under
`~/.cache/deceris/solver-snapshots/update-profile/`:

- `run.log`: every run of the eight batches, 2026-12-09 09:49 to 11:22; the command of
  each job is in `run.sh` (batches 1 to 3), `run_mem.sh` (4, 5, 7, 8) and `run_f.sh`
  (6, with the `nvidia-smi` sampling). `out/<batch>-<card>-<mesh>/gpurun.log` is each
  job's own log.
- `m023/`, `m081/`: stage folders for batches 1 to 3 (copies of effort 42's
  `cluster-timing/` stages with this commit's `inundation/` plus `apply_profile.py`
  and `apply_profile2.py`); `m023m/`, `m081m/` add `apply_profile3.py` (batch 4);
  `m023n/`, `m081n/` add `apply_profile4.py` (batch 5); `m023f/`, `m081f/` add
  `apply_profile5.py` to `apply_profile8.py` (batches 6 to 8).
  [`profile-kernels.patch`](profile-kernels.patch) is the last stage's `inundation/`
  against this commit's.
- `physics_run.py` in each stage: effort 42's driver with `--dt-max` and the state
  hash.
- `table.py`, `gen_tables.py`: the tables above from `run.log`. `locality.py`: the
  ordering figures.

Variant names in the log, by the rows above: `u_empty`, `u_nogather`, `u_noef`,
`u_cap8`, `u_cap32`, `u_nolam`, `u_nofric`, `u_nopow`, `u_nofilm`, `u_aminscratch`,
`u_testamin`, `u_nocomp`, `u_unroll4`, `u_unroll8`; `s_nobound`, `s_aminscratch`,
`s_testamin`, `s_cap8`, `s_nbr`; `f_cfl0`, `f_notouch`, `m_ef8`, `f_full8`, `m_slots`,
`m_nbr`, `m_egeo`, `f_honly`, `m_degsort`, `x_fused`; `u_nbr` is change 2. The build-up
rows are combinations of `u_nogather`, `u_nocomp`, `u_nofilm`, `u_nofric` and
`u_noamin`.

One job's pod stayed up after its command had finished (batch 2, GTX 1660 SUPER,
0.23 M); it was deleted by hand, with a second job started by a mistyped delete. Its
output was complete.
