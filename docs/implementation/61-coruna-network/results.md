# A Coruña Street with the Drainage Network — Results

**Status: done.** Run on 2026-12-22, Apple M1 Max through MoltenVK, branch
`vb/coruna-network`. Harness `inundation/bench/coruna_network.py`; model and bands in
[plan.md](plan.md), committed (`2b9bfbf`) before the first run and not changed since.

Every hard gate passes. The generic weir inlet gets the total inlet flow and the outfall
right to a few percent. It shares the flow out among the inlets no better than a hole
does; inlet 4 is worse. The outfall runs about 20 s ahead of the measurement.

## What was run

- `network`: T01, T02 and T03 (30, 50 and 80 mm/h), each twice.
- `balance`: the same without the cover sinks and their inflow, once each.
- `coruna.py --variants free --manning 0.016` on the same machine, for the side-by-side.
  It reproduces that harness's recorded RTX 2060 findings to the digit: T01 inlets 3 and 4
  rise 24 s and 17 s early, inlet 4's share is 10.7 points low.

Commands, with their logs in `.tmp/logs/` of the worktree:

```sh
../py -m inundation.bench.coruna_network --tests T01 --output-dir .tmp/cn-T01   # T02, T03 alike
../py -m inundation.bench.coruna --tests T01,T02,T03 --variants free --manning 0.016 \
    --repeats 1 --output-dir .tmp/coruna-free
```

The three tests and the `free` run shared the GPU, so the wall times (470 s for a
`network` run, 350 s for `balance`) are not a cost measurement.

## Hard gates

| Test | Repeats identical | Tally gap, worst snapshot | Balance residual (`balance`) | Tolerance | Residual (`network`) |
| --- | --- | --- | --- | --- | --- |
| T01 | yes | 7e-16 m³ | 2.4e-10 m³ | 9.7e-6 m³ | +6.6 L |
| T02 | yes | 3e-15 m³ | −8.3e-10 m³ | 1.7e-5 m³ | +12.9 L |
| T03 | yes | 2e-15 m³ | −4.9e-11 m³ | 2.8e-5 m³ | +17.3 L |

The network's own tally closes to float64 rounding at every snapshot, in every run.
Street and network together close within 1e-9 m³, about 5e-9 of the rain, once every
volume in and out is known (`balance`). The positive
residual of the `network` runs is the cover sinks' shortfall. The source kernel cannot take
a sink's rate from a cell that has run dry, and it does not count what it left. The
residual equals the sink shortfall of the `free` run to the litre in all three tests. The
covers took 26 to 29 % less than their measured flow (6.6 of 23.7 L, 12.9 of 44.8 L, 17.3
of 65.9 L). The network was given their measured flow as lateral inflow, so its outfall
carries that water twice: once from the street through the inlets and grate, once from the
covers.

## Inlets

Share of the total steady inlet flow (300 to 350 s), model minus measured, in points.
Band: closure error plus 5 points (8.6, 8.3 and 6.4).

| Test | Variant | Inlet 1 | Inlet 2 | Inlet 3 | Inlet 4 | Total, model / measured |
| --- | --- | --- | --- | --- | --- | --- |
| T01 | free | +2.3 | +3.5 | +4.8 | **−10.7** | 1.058 |
| T01 | network | +1.8 | +6.2 | +5.5 | **−13.5** | 1.020 |
| T02 | free | −0.8 | +5.6 | +3.5 | −8.3 | 1.077 |
| T02 | network | −1.2 | +7.3 | +4.9 | **−11.1** | 1.041 |
| T03 | free | −0.2 | +4.1 | +1.7 | −5.6 | 1.087 |
| T03 | network | −0.4 | +5.4 | +2.7 | **−7.7** | 1.045 |

Bold is outside its band. The total band is 1 ± (closure + 0.05); every network total is
inside it. Part of the `free` excess is the covers' shortfall, which stays on the street.

Time to half rise and half fall, model minus measured, in s. Band ±15 s.

| Test | Variant | Rise 1, 2, 3, 4 | Fall 1, 2, 3, 4 |
| --- | --- | --- | --- |
| T01 | free | −14, −11, **−24**, **−17** | +15, +11, +8, +3 |
| T01 | network | −11, −9, **−19**, −15 | +15, +12, +11, +5 |
| T02 | free | −8, +1, −10, −7 | +10, +9, +6, +3 |
| T02 | network | −6, +1, −6, −5 | +11, +11, +9, +5 |
| T03 | free | −2, +4, −4, −2 | +7, +8, +5, 0 |
| T03 | network | −1, +4, −2, 0 | +8, +10, +9, +2 |

The weir delays the rise by 1 to 5 s against a hole, because an inlet in water a few
tenths of a millimetre deep takes little. That is not enough for T01's inlet 3. The rest
of the early rise is the missing initial losses, and the gully pot's storage ahead of the
measuring weir, which is not modelled. The falls come 1 to 3 s later than the hole's.

The grate takes more than measured with the network: steady 0.063, 0.110 and 0.178 L/s
against 0.053, 0.095 and 0.153 (+16 to +19 %). The hole gives 0.050, 0.087 and 0.138. The
water inlet 4's weir lets past goes on to the grate.

## Outfall

The model's outfall is the network's plus the modelled grate's. The measured one includes
the roofs, which the model takes in as lateral inflow from the measured roof series.

| Test | Steady, measured / model L/s | Ratio | Volume ratio (corrected) | Rise, measured / model s | Fall, measured / model s |
| --- | --- | --- | --- | --- | --- |
| T01 | 0.731 / 0.739 | 1.012 | 1.079 (1.036) | 229 / 202 (**−27**) | 433 / 411 (**−22**) |
| T02 | 1.305 / 1.310 | 1.004 | 1.025 (0.982) | 206 / 187 (**−19**) | 423 / 401 (**−22**) |
| T03 | 2.027 / 2.069 | 1.021 | 1.025 (0.988) | 192 / 177 (−15) | 418 / 396 (**−22**) |

The steady flow and the volume are inside their bands (± 8.6, 8.3 and 6.4 %). "Corrected"
removes the covers' shortfall counted twice (above); it is not a band value. The model's
outfall rises 15 to 27 s and falls 22 s ahead of the measured one, the same at every
intensity. The model's inlets fall 2 to 15 s *after* the measured ones, so the missing
delay lies downstream of the inlets' measuring weirs. The candidates, none of them
modelled:

- the gully pots and lead pipes from inlets to manholes;
- the roofs' gutters and gully pots between the measured roof outlet and the manhole;
- the outlet channel and its triangular weir box, where the outfall is measured.

The dataset gives no geometry for any of them and no pipe depths, so they cannot be told
apart.

The pipes run almost empty: peak fill 3 to 10 % of the diameter, manhole depth 6 to 26 mm,
nothing returned to the street, no surcharge. This case tests the inlet exchange at
millimetre depths and part-full routing, not surcharge or flooding.

## What the generic inlet rating gets wrong

Every inlet runs in its weir regime: water 0.6 to 3.2 mm deep on the inlet cell, far
below the 0.17 m where the orifice would govern. The model passes `C_w` 0.406 to 0.411,
the generic 0.4 within the cell caps. The coefficient that would pass the measured flow
at the model's own steady depth on the inlet cell, `Q / (P H sqrt(2 g H))`, with P 0.9 m:

| Test | Inlet 1 | Inlet 2 | Inlet 3 | Inlet 4 | Depth on the cells, mm |
| --- | --- | --- | --- | --- | --- |
| T01 | 0.31 | 0.33 | 0.35 | 0.68 | 0.58, 1.44, 1.62, 1.01 |
| T02 | 0.44 | 0.31 | 0.34 | 0.63 | 0.93, 2.17, 2.39, 1.43 |
| T03 | 0.40 | 0.33 | 0.37 | 0.56 | 1.23, 2.91, 3.24, 1.96 |

- **Inlets 2 and 3 take too much at their depth.** They would need 0.31 to 0.37, 8 to
  23 % below the generic 0.4. Their measured flow follows the model's depth to the power
  1.5 (fitted over the three tests: 1.50 and 1.58), as a weir does, so a single lower
  coefficient describes them.
- **Inlet 4 takes too little, and by more than a coefficient can fix.** It would need 0.56
  to 0.68, 1.4 to 1.7 times the generic, falling with depth (power 1.20, not 1.5).
- **Why.** A rating on the depth of the inlet's own cell has no capture efficiency. Water
  that crosses an inlet cell fast still drains at the weir rate of the cell's mean depth,
  and nothing depends on the approach flow or its speed. Inlets 2 and 3 are the inlets
  with the most water reaching them. They keep water the real inlets pass on; the gutter
  downstream gets less, and inlet 4 sits in water 1 to 2 mm deep where the real one sees
  more. Water inlet 4's weir lets past ends at the grate, 16 to 19 % over its measurement.
  The same pattern is in the `free` run, so it comes from the missing efficiency, not
  the weir.
- **What a measured rating would have to be.** For inlets 2 and 3 alone, a weir with
  `C_w` about 0.33 on the 0.9 m perimeter (or 0.4 on about 0.74 m). For inlet 4, a
  coefficient fitted here would only stand in for water the upstream inlets should have
  passed on. The table above is first order: a different coefficient changes the depth
  too, and inlet 4's figure would fall once inlets 2 and 3 pass more water. What the data
  asks for is a rating of capture against approach flow: captured share against gutter
  flow and spread, as for grate inlets in HEC-22 (frontal and side flow efficiency), or
  inlet-specific curves measured on a gully street. Zenodo 3754092 (the A Coruña
  WASHTREET street, gully capture at shallow depth) measures exactly that and is the next
  step ([drainage-literature.md](../55-benchmark-survey/drainage-literature.md) row 3.9).
  Nothing was tuned here.

## What the dataset lacks for the network

Found before anything was built (see [plan.md](plan.md)) and handled as stated there:

- no manhole shaft size (the 0.2643 m² cover area was used);
- no gully pot or lead pipe geometry (each inlet sits on its manhole node);
- no pipe depths in the database, although the procedure mentions them;
- the roof outlet series stop at about 235 s while the roofs drain until 360 s. The
  plateau was held, with the fall of the roof-only test of the same rain. The steady
  outfall closure confirms the roofs keep draining (within 1 % in all three tests).

## Files

- `inundation/bench/coruna_network.py` and `.md`: the harness.
- `benchmark_assets/coruna/coruna_network.npz` (0.6 MB, CC BY 4.0, built by
  `--build-assets` from `02_Geometries.zip` and `06_Hydraulic_tests_database.zip`, both
  checked against their SHA-256): the sewer from the SWMM shapefiles, the outfall and roof
  series of T01 to T03, and the roof series of R01 to R03.
- `inundation/bench/coruna.py`: additive hooks only. `run_case` takes `RunHooks` (mesh
  file, extra workflow options, phases, calls after prepare and after the run). `evaluate`
  scores the inlets whenever the run carries their flows. The `free` and `prescribed`
  variants run as before.
- `inundation/bench/common.py`: `write_mesh_parquet` also takes one vertex index array per
  cell, for cells of different degrees.
- `tests/unit/test_bench_coruna_network.py`: 5 CPU tests (merged inlet cells, the sewer
  rows, the roof reconstruction, the lateral inflow, the snapshot readouts).
- `just benchmark-coruna-network`, and the `coruna_network` suite in `bench/report.py`.
