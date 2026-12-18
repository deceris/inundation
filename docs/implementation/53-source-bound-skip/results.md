# Source Bound Skip — Results

**Status: implemented.** Per [plan.md](plan.md), on the cluster's RTX 2060,
2026-12-18. Before is effort 50 (`main` at `7f19df0` with the workgroup dt
reduction).

The 0.81 M-cell rain run takes 40.2 to 40.6 s against 45.4 to 45.8 s (1.13x). h, hu
and hv are bit-identical at every snapshot.

## Bit-identity

Szczecin Derdowskiego 0.81 M cells, 30 min of 90 mm/h, `--no-inflow`, snapshots every
300 s.

| Tree | Steps | Wall [s] | Hashes against before |
| --- | --- | --- | --- |
| Before (effort 50), two runs | 17 467 | 45.39, 45.54 | — |
| Two passes, no skip, two runs | 17 467 | 45.80, 46.30 | identical |
| Two passes with the skip, two runs | 17 467 | 40.17, 40.59 | identical |

Every volume (injected, stored, infiltrated, outflow, links) is identical too.

## Pass timing

`INUNDATION_GPU_TIMESTAMPS=1`, 6 min of rain:

| Pass | Before [ms/step] | After [ms/step] |
| --- | --- | --- |
| source | 0.459 | 0.065 |
| source bound | — | 0.099 |

## A fault found on the way

The first build never copied the per-cell table to the GPU: it was all zeros, every
row was skipped, and the source bound never reached dt. The run took 17 210 steps,
not 17 467, with the mass balance still closed. The hash check against the before
tree caught it; a pod-side read of the GPU tensors (`diag.py` beside the run scripts)
showed the zeros. A table that is too small changes dt without any other sign, so
the hash check is the test of this change. `test_mesh_blocks.py` checks the table on
the host, and `test_gpu_source_bound.py` checks that a point source still bounds dt.
