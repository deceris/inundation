# Update Pass Profile — Plan

**Status: measured, see [results.md](results.md).** Measurement only: what the update
pass of `gpu_resident_batch` spends its time on, and what to optimise. No kernel of the
shipped solver changes in this effort.

## Why

After [effort 42](../42-parallel-open-tally/results.md) a step on the cluster GPUs is
led by the two update passes: 50 % to 55 % of the step, about twice the flux, with the
rain source at 13 % to 14 %. The RTX 2060 and the GTX 1660 SUPER stay within 6 % of each
other.

## Questions

1. What is the update pass's time made of? Suspects, from
   `_update_resident` in `inundation/vulkan/shaders/resident.py` (the gather and
   compensated variant is the one that runs):
   - (a) the per-cell gather of the 6-word edge records through `cptr` and `cidx`;
   - (b) friction: `pow(h, 4/3)`, `sqrt`, the divisions, `film_drag`;
   - (c) `atomicMin` on the one word `dt_buf_u[1]` from every wet cell in the corrector;
   - (d) the compensated depth arithmetic and the buffers read and written.
2. Why does the update cost about twice the flux?
3. Secondary: the same for `SOURCE_RESIDENT_GLSL`, which for rain on every cell loops
   over the cell's edges for a dt bound and does the same `atomicMin`.

## Method

Kernel variants with one suspect removed or stubbed, timed per pass with
`INUNDATION_GPU_TIMESTAMPS=1` (effort 42). The variants live in a scratch copy of the
tree only, behind an `INUNDATION_PROFILE` environment variable read by the scratch
`resident.py`; [`profile-kernels.patch`](profile-kernels.patch) is that copy's
difference from this commit's `resident.py`. Most variants compute wrong results: they
are for timing only.

- Two ways to each figure: leave one out (the shipped kernel minus one suspect) and
  build up (an empty kernel, then state load and store, then each suspect added).
  Where the two disagree the costs are not additive, and both are reported.
- Fixed dt. A variant that changes the CFL bound would change the step count and the
  water on the ground. Every variant and its control therefore run at `dt_max = 0.01 s`,
  below the CFL bound, for 80 s of rain: 8 000 steps, the same dt in every run. A
  control at fixed dt is compared with a run at free dt (the effort 42 setup, 6 min of
  rain) to show the per-pass times carry over.
- Each run prints a hash of the final `h` and the `hu`, `hv` snapshots, so a variant
  meant to be bit-identical is checked against its control in the same job.
- Meshes and setup as in effort 42's cluster timing: Derdowskiego 2 m (227 742 cells)
  and the catchment (809 887 cells), 90 mm/h on every cell, open model edge, culvert
  links, infiltration. Every block is active once the rain has wetted the cells (4 s).
- Cards: RTX 2060 and GTX 1660 SUPER on the cluster, through `gpurun`, one job per node
  at a time, all variants of a batch one after the other in one job, with a control at
  the start and the end of the batch for the run-to-run spread.

## Memory round

Added on 2026-12-09 at Robert's request: can the solver use the GPU's memory better?
Variants that change a buffer's layout or the order of cells, each a candidate fix and
not a stub, so each is checked for the same state as the control:

- edge records padded from 6 to 8 words; every word of a record written in both stages;
- the flux written into each cell's own row of 4-word slots, so the gather reads
  contiguous memory with no index;
- the neighbour's number, and the edge length, stored per row entry;
- the edge geometry of the flux packed into one record;
- no "touched" marks;
- cells of a 256-cell block ordered by edge count;
- the flux computed inside the update, with no per-edge record at all.

With them: how local the reads are under the solver's ordering (host only), and the
memory controller load from `nvidia-smi` during a run.

## Deliverables

- A table of ms per suspect on both meshes and both cards.
- A ranked proposal: expected gain per fix, and whether results stay bit-identical.
- No change to `inundation/`.
