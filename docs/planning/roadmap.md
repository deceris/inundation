# Roadmap

## Current scope

Maintain the Vulkan/Kompute solver, its application workflow, mesh processing,
and reproducible analytical benchmarks.

## Current evidence

On the MoltenVK reference every retained analytical and EA gate passes with
the default first-order scheme except one: EA Test 6A misses its G5 first-peak
gate (0.071 m against 0.08 to 0.125 m;
[effort 40](../implementation/40-dambreak-building/results.md)). With MUSCL
6A passes, but `open_boundary` misses two gates, uniform-flow order 0.78
against 0.9 and Stoker free-outflow reflection 5.9 % against 5 %
([effort 34](../implementation/34-muscl/results.md)). Both were re-measured on
2026-12-22
([55-benchmark-survey](../implementation/55-benchmark-survey/results.md)). Grid
convergence shows expected profile order and confirms Test 4 front bias shrinks
with resolution. The float32 mass drift is understood and removed on the
resident backend: increments below half an ulp of the depth were rounded
away, and the compensated depth pair keeps them
([effort 24](../implementation/24-solver-accuracy-fixes/results.md)).

## Priorities

1. Run the unit and gate suites on the NVIDIA production path, where `precise`
   stays on and the fast-math setting does not apply.
2. Decide whether MUSCL becomes the default, with a new baseline, and second order at
   boundaries. [Effort 34](../implementation/34-muscl/results.md) added it as an option.
3. Optimize only after a measured Vulkan bottleneck identifies a useful target.

## After open boundaries

Two-way basin coupling follows
[effort 29](../implementation/29-open-boundaries/results.md): basins in lockstep that pass
stage back upstream, so backwater can cross a cut. Effort 29 built the one-way exchange.

## Invariants

- Repeated runs remain deterministic within each benchmark's stated tolerance.
- Kernel restructuring preserves per-cell CSR gather order.
- New execution strategies match existing physical invariants before benchmark
  results are accepted.
- Numerical-scheme changes require a new baseline rather than relaxed checks.
