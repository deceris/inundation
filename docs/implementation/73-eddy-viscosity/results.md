# 73 — Eddy viscosity — Results

**Status: implemented, off by default (`WorkflowConfig.eddy_alpha = 0`).**

Measured 2026-12-29 on the cluster's GTX 1660 SUPER and RTX 2060, `gpu_resident_batch`,
first order, HLLC, unless a table says otherwise. Errors are computed minus measured, in
percentage points of the total outflow.

## Answer

- **The missing mixing is a cause of the Liège split error.** With α = 1 the split stops
  getting worse under refinement, and the district's outlet 2, the known failure, goes
  from −3.7 to −0.5 points on average.
- **It does not fix every test.** The district's high-Froude series passes completely;
  its low-Froude series fails more checks than before (27 against 20), now mostly on
  outlet 1. The bifurcation improves but keeps errors up to 16 points.
- **Elsewhere it changes little.** Over 20 other suites one more check fails.
- **Off, it costs nothing.** On, it costs about 15 % on a mesh of a million 2 m cells.

## The term

Between two wet cells the momentum flux gets `−ν_t h Δu / d`, with

```text
ν_t = α u* h,   u* = sqrt(g) n |u| / h^(1/6)
```

- `ν_t` is the mean of the two cells' values, `h` the smaller face depth, and `d` the mean
  cell area over the edge length: exact on rectangles, an estimate on other meshes.
- Walls stay free-slip. An edge with a side at film depth has no term.
- The CFL bound carries `2 ν_t / d` beside the wave speed, also for the first step.
- `with_eddy` inserts the term into the shader source. With α = 0 the source is not
  touched: all 111 compiled shaders (37 for each of the 3 fluxes) are the same bytes.
- `gpu_resident_batch`, `fv1_heun` and deterministic accumulation only; any other
  configuration is refused.

`tests/unit/test_gpu_eddy.py` compares a shear layer in a closed channel with a float64
solution of `∂u/∂t = ∂/∂y(ν_t ∂u/∂y) − g n² u|u| / h^(4/3)` (contrast within 2 %), and
checks stability at α = 60 from a moving start, and repeat runs.

## Schemes and fluxes first

District tests 2, 17, 25 and 34 at 1 cm, without viscosity:

| Scheme, flux | Outlet 2 error | Mean error | Failed checks of 36 |
| --- | --- | --- | --- |
| `fv1_heun`, HLLC (default) | −3.1 / −4.0 / −4.0 / −4.9 | 2.9 | 6 |
| `fv1_heun`, HLL | −0.9 / −1.6 / +1.9 / +2.2 | 2.5 | 4 |
| `fv1_heun`, Rusanov | −1.0 / −1.6 / +1.6 / +1.9 | 2.3 | 4 |
| `muscl_heun`, HLLC | −7.5 / +8.6 / −6.3 / −5.2 | 7.9 | 11 |
| `muscl_hancock`, HLLC | −3.7 / −13.5 / −6.5 / −35.4 | 10.7 | 13 |

HLL and Rusanov smear a shear layer more than HLLC, and that alone moves outlet 2 by 2 to
7 points. Five of the eight MUSCL runs did not reach steady flow.

## District

Mean error of the three outlets under refinement:

| Test | α | 2 cm | 1 cm | 0.5 cm |
| --- | --- | --- | --- | --- |
| 17 | 0 | 1.9 | 2.6 | 3.7 |
| 17 | 0.15 | 1.9 | 2.0 | 2.8 |
| 17 | 1 | 2.2 | 1.9 | 1.7 |
| 17 | 6 | 2.9 | 2.6 | 2.4 |
| 34 | 0 | 1.7 | 3.3 | 3.9 |
| 34 | 0.15 | 0.6 | 1.4 | 2.7 |
| 34 | 1 | 1.5 | 1.4 | 1.4 |

Both criteria of the plan are met. All 42 tests at 1 cm (α = 0 from the saved full run on
the M1 Max, whose failing shares the cluster repeats to 0.01 points):

| | α = 0 | α = 1 |
| --- | --- | --- |
| Tests without a failed check | 13 | 26 |
| Failed checks | 43 | 27 |
| of them in series `Fr0_2` (23 tests) | 20 | 27 |
| of them in series `Fr0_6` (19 tests) | 23 | 0 |
| Mean error of outlets 1 / 2 / 3 | +0.9 / −3.7 / +2.8 | +1.5 / −0.5 / −0.9 |
| Mean split error, absolute | 2.6 | 2.0 |
| Mean inlet depth error, absolute | 4.9 mm | 3.1 mm |

The two runs that were not steady (33 and 35) are steady with α = 1.

## Bifurcation and junction

First measurements, 1 cm, stage outlets:

| | α = 0 | α = 1 |
| --- | --- | --- |
| Bifurcation: tests without a failed check, of 51 | 17 | 28 |
| Bifurcation: failed checks | 61 | 43 |
| Bifurcation: mean / largest split error | 8.8 / 26.3 | 5.0 / 16.2 |
| Bifurcation: runs not steady | 4 | 0 |
| Bifurcation: mean inlet depth error | 0.9 mm | 1.5 mm |
| Junction: failed checks, 19 tests | 0 | 0 |
| Junction: mean inlet depth error | 2.8 mm | 1.7 mm |

Two inlet-depth checks of the bifurcation fail with α = 1 that passed without (tests 44
and 55, by 0.2 mm). The stage outlet that lets water back in
([effort 60](../60-liege-flow-split/results.md)) was used in both columns, so what remains
is not all mixing.

## The other benchmarks

Every other suite that solves the 2D flow, standard depth, both settings on the same card.
α applies to the first-order runs only.

| Suite | Failed checks, α = 0 | α = 1 |
| --- | --- | --- |
| `dambreak`, `radial_dambreak`, `parabolic_bowl`, `open_boundary`, `rain_runoff` | 0 | 0 |
| `disconnected_water_body`, `floodplain_depressions`, `flood_propagation`, `valley_flooding` | 0 | 0 |
| `exact_solutions` | 2 | 2 |
| `swashes`, `momentum_obstruction` | 1 each | 1 each |
| `urban_rain_source`, `urban_surcharge` | 2 each | 2 each |
| `merewether` | 6 | 6 |
| `malpasset` | 7 | 7 |
| `coruna` | 10 | 10 |
| `coruna_network` | 15 | 15 |
| `dambreak_building` | 21 | 22 |
| `river_floodplain` | 29 | 29 |

The new failure is the level above the dam in EA Test 6B at 60 s: 5.668 m against at most
5.65 m, from 5.642 m, a check already listed as passing by little
([effort 72](../72-checks-and-explanations/results.md#checks-that-pass-by-little)).
`network_stress` has no 2D flow and was not run.

## Cost

A dam break on 1 000 000 cells of 2 m, 120 s, three pairs per card:

| Card | α = 0 | α = 1 | Steps |
| --- | --- | --- | --- |
| GTX 1660 SUPER | 1.88 to 1.91 s | 2.14 to 2.18 s | 1 901 → 1 998 |
| RTX 2060 | 1.85 to 1.87 s | 2.13 s | 1 901 → 1 998 |

About 15 % more time: 5 % more steps, the rest work per edge. The viscous bound falls with
the square of the cell size, so a fine grid pays more: the 51 bifurcation tests at 1 cm
took 1.5 times as long, the 19 junction tests 1.8 times.

## Fixed on the way

`exact_solutions` crashed on the NVIDIA cards (exit −11), with and without viscosity: it
opened dozens of Vulkan instances in one process, which the driver does not survive. Each
case now runs in its own process. All 72 values are unchanged on the M1 Max, and the suite
finishes on the cluster.

## Open

- Why the low-Froude district tests end with outlet 1 too high. Effort 60 measured up to
  6 points per mm of outlet depth there, so the outlet condition comes first.
- α = 1 with an outflow-only stage outlet: the two known causes were not removed together.
- `n` at Liège includes the side walls' friction, which raises `u*`.
- No second-order version: the MUSCL runs above have no closure and are mostly not steady.
- Not timed or judged on an unstructured city mesh, where `d` is an estimate.
