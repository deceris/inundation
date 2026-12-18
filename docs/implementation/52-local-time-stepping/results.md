# Local Time Stepping — Results

**Status: rejected, not merged.** Per [plan.md](plan.md), on the cluster's RTX 2060,
2026-12-18, on top of the single-stage step of
[`51-single-stage-step/`](../51-single-stage-step/results.md).

Local time stepping ran the 0.81 M-cell rain run in 14.8 s against 45.7 s for Heun
(3.1x; 3.4x against `main` at `7f19df0`). Mass closes to 4e-10 of the stored volume
and repeat runs are bit-identical. It is not merged: the results differ from Heun
by about 12 times the baseline's own dt sensitivity, with a bias (less outflow), and
it carries the single stage's grid imprint. The code is kept as a patch
(`~/.cache/deceris/solver-snapshots/speed/euler-lts-wip.patch`).

## Speed

| Run | Steps | Wall [s] |
| --- | --- | --- |
| Heun, CFL 0.8 | 17 467 | 45.3 |
| Euler, CFL 0.8 | 17 469 | 30.3 |
| LTS, at most 2 levels (K = 1) | 17 463 | 27.4 |
| LTS, K = 2 | 17 455 | 18.1 |
| LTS, K = 3 | 17 447 | 14.8 |
| LTS, K = 6 | 17 506 | 14.8 |

A sub-step costs 1.04 ms with pass timers on, against 1.85 ms for an Euler step. The
plan passes cost about 2 ms per cycle, mostly long cells walking their rows; they are
why K = 6 gains nothing over K = 3.

## Results against Heun

Same run, peak depth over the snapshots per cell, cells deeper than 5 cm:

| Run | p99 [mm] | p99.9 [mm] | max [mm] | area >5 cm that disagrees [m²] | outflow change [m³] |
| --- | --- | --- | --- | --- | --- |
| Heun, CFL 0.4 | 0.39 | 1.1 | 6.7 | 1 057 | +20 |
| Euler, CFL 0.8 | 0.15 | 1.4 | 19 | 232 | +2 |
| Euler, CFL 0.4 | 0.38 | 1.2 | 13 | 1 141 | +20 |
| LTS, K = 1 | 0.76 | 2.4 | 10 | 2 318 | -38 |
| LTS, K = 2 | 2.2 | 5.2 | 31 | 7 421 | -110 |
| LTS, K = 3 | 4.6 | 8.9 | 68 | 15 819 | -214 |
| LTS, K = 6 | 4.6 | 8.9 | 68 | 15 814 | -214 |
| LTS, K = 6, CFL 0.4 | 3.0 | 5.7 | 52 | 11 372 | -142 |

- The difference grows smoothly with the number of levels and falls with the CFL
  number: truncation error of the coarse cells, not a bookkeeping fault. A fault
  would show at K = 1.
- It is biased: the coarse cells lag, and less water leaves the model (-0.4 %).
- The baseline's own sensitivity to dt (Heun at CFL 0.4 against 0.8) is about 12
  times smaller at p99.

## What would be needed

A multirate scheme that keeps Heun's two stages per level (no grid imprint), and a
cheaper plan: the long cells' rows through the long-cell layout, as effort 45 does for
the update.
