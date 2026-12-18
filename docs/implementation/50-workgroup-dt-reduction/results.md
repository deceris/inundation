# Workgroup dt Reduction — Results

**Status: implemented.** Per [plan.md](plan.md), on the cluster's RTX 2060,
2026-12-18. Before is `main` at `7f19df0`, after is that tree with this change.

The 0.81 M-cell rain run takes 8.2 % less wall time (1.09x). h, hu and hv are
bit-identical at every snapshot.

## Run

Szczecin Derdowskiego 0.81 M cells, 30 min of 90 mm/h on every cell, roofs drained to
the ground, free outflow on the model edge (`--no-inflow`), culvert links,
infiltration from the mesh. Snapshots every 300 s. Three rounds, before and after
alternating, one job at a time on one card.

| Round | Before [s] | After [s] | Steps (both) |
| --- | --- | --- | --- |
| 1 | 49.71 | 45.69 | 17 467 |
| 2 | 49.85 | 45.65 | 17 467 |
| 3 | 49.71 | 45.70 | 17 467 |

- SHA-1 of h, hu and hv at all 7 snapshots: identical before and after in every round,
  and identical across rounds.
- Injected, stored, infiltrated, outflow and link volumes: identical to the last digit.
- Mass balance: 1.76e-10 of the stored volume, as before.

## Pass timing

`INUNDATION_GPU_TIMESTAMPS=1`, 6 min of rain, round 3:

| Pass | Before [ms/step] | After [ms/step] |
| --- | --- | --- |
| update 0 (predictor) | 0.550 | 0.483 |
| update 1 (corrector) | 0.677 | 0.586 |
| source | 0.534 | 0.461 |
| flux 1 | 0.397 | 0.397 |

The predictor update has no reduction and still gets 0.07 ms faster. Its `main` is
now `cell_main` called from a wrapper; the cause of the gain in that pass is not
known. The results are bit-identical either way.
