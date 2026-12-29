# 73 — Eddy viscosity — Plan

**Status: done, see [results.md](results.md).**

## Why

[Effort 60](../60-liege-flow-split/results.md) put the remaining error of the Liège outflow
split down to missing turbulent mixing: the error grew with every step that removed
numerical diffusion. No closure had been tried, so the cause was an inference.

## What

- A depth-averaged eddy viscosity `ν_t = α u* h` (Elder's formula), `u*` from Manning's
  law, as an option of the solver, off by default.
- Before it, the schemes and face fluxes the solver already has, on the same tests.

## Fixed before the runs

- α = 1 is judged: the default of the same formula in Dewals et al. (2023, J Hydrol
  619:129231, section 2.3.1). α = 0.15 and 6 only show the sensitivity. α is not tuned
  to the measurements.
- Tests 2, 17, 25 and 34 of the district at 1 cm; 17 and 34 also at 2 and 0.5 cm.
- It works if outlet 2 is within its limit in all four tests and the split error stops
  growing from 2 to 0.5 cm.
- With α = 0 nothing changes: the compiled shaders are the same bytes.
