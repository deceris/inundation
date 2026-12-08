# Parallel Open-Boundary Tally — Plan

**Status: implemented, see [results.md](results.md).** The volume through each open
stretch is kept per open edge in parallel and summed per stretch on the host, instead
of by one serial GPU thread per stretch. A debug mode times every pass of a step.

## Why

On the Szczecin runs of 2026-12-08 a step took the same ~8 ms on an M1 Max, a GTX 1660
SUPER and an RTX 2060 (0.23 M cells), with the GPU 100 % busy at 12 % of its memory
bandwidth. Timing every pass (below) showed `tally_resident` taking 83 % of the step:
one invocation per stretch (`local_size_x = 1`) looped over all of the stretch's edges,
each a dependent compensated read-modify-write in global memory. That is a latency
chain, so it scales with the boundary edges (5 764 edges: 3.4 ms per stage; 11 621:
7.3 ms) and not with the GPU.

## Pass timing (debug)

`INUNDATION_GPU_TIMESTAMPS=1` makes `gpu_resident_batch` record its step graph with a
Kompute timestamp pool: a GPU timestamp after every operation, each operation labelled
(`flux 0`, `barrier flux 0`, ...; barriers indented under their pass). Each `run()` prints, per label, the GPU time per
step averaged over full graphs after `TIMING_WARMUP_GRAPHS` (5) warm-up graphs. Ticks
are converted with a ns-per-tick figure calibrated from the graphs' wall time and
printed with it. MoltenVK returns a zero span above 4 096 timestamps per pool, so a
timed graph holds at most `TIMING_MAX_STAMPS` (4 000) operations, i.e. fewer steps than
`steps_per_graph`. Unset, no pool is created and the same operations are recorded in
the same order.

## Change

- `TALLY_RESIDENT_GLSL`: one invocation per open edge (64 per workgroup), bounded by a
  `num_open` push constant. Each keeps that edge's out and in volume as a compensated
  float32 pair (hi, lo), with the same `two_sum` arithmetic and the same active-block
  skip as before.
- `t_tally` holds four words per open edge instead of per stretch; `t_open_ptr` is gone
  from the device.
- `download_open_volumes` adds each edge's pair in float64 and sums a stretch's edges in
  float64, in edge order.

## What may change

- Depth and momentum: nothing. No physics kernel binds `t_tally`; the tally only writes
  it. Single-mesh runs must be bit-identical in `h`, `hu`, `hv`.
- Stretch volumes: rounding only. The old kernel added every edge into one float32
  pair per stretch; the new one keeps a pair per edge and sums in float64.
- Nothing on `main` reads the stretch volumes back into the state. The two-way basin
  coupling of effort 33 (`coupling.py`, on `feat/solver-accuracy-fixes`, not on `main`)
  does: there coupled runs may differ at the rounding level of the exchanged volumes.

## Acceptance

1. Flag-off runs before and after: `h`, `hu`, `hv` at every snapshot bit-identical on a
   mesh with open boundaries, links and infiltration; stretch volumes within rounding.
2. The gate suite (`inundation.bench.report --skip-unit-tests`, first-order and the
   MUSCL cases it runs) gives the same pass/fail before and after, metrics side by side.
3. New per-pass timings on the 0.23 M and 0.81 M meshes.
