# Single-Stage Step — Results

**Status: rejected, not merged.** Per [plan.md](plan.md), on the cluster's RTX 2060,
2026-12-18. The tree is `main` at `7f19df0` with effort 50 and this change.

On the 0.81 M-cell rain run `time_integration="euler"` takes 30.3 s against 45.7 s
for Heun (1.51x; 1.64x against `7f19df0`). Peak depth per cell is within 0.15 mm of
Heun at the 99th percentile. Every gate keeps its pass or fail state. Heun on the
new code is bit-identical to the code before.

It is not merged. In the radial dam break the Euler front turns from a circle into a
rounded square along the grid (isotropy spread 0 → 0.047, gate 0.08). Robert had seen
water flow oddly under a forward-Euler step before and asked to look elsewhere. The
code is kept as a patch beside the run scripts
(`~/.cache/deceris/solver-snapshots/speed/euler-lts-wip.patch`), with
[`52-local-time-stepping/`](../52-local-time-stepping/results.md).

## Heun unchanged

Heun on this tree against the effort 50 tree, same run: SHA-1 of h, hu and hv
identical at all 7 snapshots, 17 467 steps both. Gate suite on this tree with Heun:
the same pass and fail set as effort 48.

## 0.81 M rain run against Heun

Szczecin Derdowskiego 0.81 M cells, 30 min of 90 mm/h, `--no-inflow`, snapshots
every 300 s (as in effort 50).

| | Heun | Euler |
| --- | --- | --- |
| Steps | 17 467 | 17 469 |
| Wall [s] | 45.74 | 30.32 |
| ms/step, pass timers on | 2.76 | 1.85 |
| Mass balance, of stored | 1.76e-10 | -8.88e-10 |
| Stored [m³] | 974 860.24 | 974 858.68 |
| Infiltrated [m³] | 93 061.48 | 93 061.48 |
| Outflow [m³] | 52 929.17 | 52 930.72 |

Depth, Euler minus Heun:

| t [s] | max abs [m] | mean abs, wet [m] | p99 abs, wet [m] |
| --- | --- | --- | --- |
| 300 | 0.0016 | 1.1e-5 | 6.8e-5 |
| 900 | 0.0047 | 4.6e-6 | 3.5e-5 |
| 1800 | 0.0195 | 8.0e-6 | 7.5e-5 |

Peak depth over the snapshots, over 164 173 cells deeper than 5 cm: mean difference
15 µm, p99 0.15 mm, p99.9 1.4 mm, max 1.9 cm. Flooded area deeper than 5, 10 and 30
cm: 4.252, 2.666 and 0.702 km² for both; the cells that disagree cover 232, 33 and
36 m².

## Gate suite

Every suite run twice on the same tree, Heun, then Euler wherever it applies (first
order on `gpu_resident_batch`; MUSCL cases stay on Heun, and their numbers are
identical). The Euler run used a copy of the tree with `euler=True` as the default;
that copy is not part of the change.

| Suite | Heun | Euler | Numbers, Heun → Euler |
| --- | --- | --- | --- |
| dambreak | PASS | PASS | Stoker L1 0.77 → 0.72 %; Ritter L1 0.86 → 0.83 %, front 13.9 → 14.9 % |
| radial_dambreak | PASS | PASS | L1 5.1 → 4.5 %, front 1.7 → 0.6 %, isotropy spread 0 → 0.047 |
| disconnected_water_body | PASS | PASS | final level above sill 1.587 → 1.586 mm |
| floodplain_depressions | PASS | PASS | unchanged to 4 digits |
| momentum_obstruction | PASS | PASS | point 2 depth 47.4 → 48.2 mm |
| flood_propagation | PASS | PASS | unchanged to 4 digits |
| valley_flooding | PASS | PASS | arrivals identical, peak speeds up to 0.6 % higher |
| dambreak_building | FAIL | FAIL | 6A first order fails on g5 peak level, 0.0714 → 0.0715 m (known since effort 40) |
| parabolic_bowl | PASS | PASS | depth L1 final 30.9 → 30.1 %, volume drift 1.4e-9 → 5.3e-9 |
| open_boundary | ERROR | ERROR | aborts on NVIDIA, on any tree |
| swashes | ERROR | ERROR | not installed in the cluster image |

Suite wall times fall 4 to 17 % (flood propagation 21.3 → 18.3 s); their totals are
mostly setup.
