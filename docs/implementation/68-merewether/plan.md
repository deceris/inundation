# 68 — Merewether urban flood (ARR Project 15, Newcastle) — Plan

**Status: done, see [results.md](results.md).** Adds the Merewether urban overland
flow case: a steady 19.7 m³/s through a street block of Merewether, Newcastle (NSW), with
59 buildings, as built by UNSW's Water Research Laboratory (WRL) for Australian Rainfall and
Runoff (ARR) Project 15. The UK Environment Agency's SC120002 report recommends it as the next
urban test (§5.2.3, p. 120; [literature.md](../55-benchmark-survey/literature.md) B7).

## Sources

- **Report.** Smith, G. and Wasko, C. (2012), *ARR Project 15: Two Dimensional Modelling in
  Urban and Rural Floodplains. Representation of Buildings in 2D Numerical Flood Models*,
  Stage 2 report P15/S2/023, WRL. © Commonwealth of Australia (Geoscience Australia) 2012,
  **CC BY 4.0** (copyright notice, PDF page 3; checked). Local copy in the survey's
  `.tmp/bench-survey/dl/arr/`. Printed page numbers below; PDF page = printed + 11.
- **Paper.** Smith, G. P., Rahman, P. F. and Wasko, C. (2016), Int. J. River Basin Manag.
  14(3):345–356, doi:10.1080/15715124.2016.1193510. Not opened: Taylor & Francis refuses
  scripted requests.
- **Geometry.** ANUGA's validation case `validation_tests/case_studies/merewether`
  (anuga_core, commit `0b204810`), set up by WRL and refined by the ANUGA developers:
  - `topography1.asc`: WRL's topography, 321 × 416 cells of 0.99994 m, UTM zone 56 S;
  - 59 building outlines (`houses/`);
  - the road polygon;
  - `ObservationPoints.csv`: coordinates of five of the six flood marks.

  `topography1.lic` names WRL as the owner and the data as publishable, but states no
  licence; ANUGA's code is Apache-2.0. The files stay out of git: a manifest entry
  `merewether` pins every file by commit, size and SHA-256, and
  `just benchmark-data merewether` fetches them.

### Routes checked and not used

- **Zenodo 5069224** (GPL-2.0, checked). A DEM of the floodway rebuilt from the 2016 paper's
  bathymetry at 0.175 m and 0.01 m, with blocks for the piers of the buildings on stumps
  (Ayog et al. 2021, arXiv:2104.11308). This is the physical model's piered configuration,
  not the ARR numerical case: it has no road map and no point coordinates, and GPL-2.0 is not
  a permissive licence. The ANUGA files carry the ARR case itself.
- **WRL data warehouse** (`datawarehouse.wrl.unsw.edu.au/newcastlefloodmodel/`). This held
  the physical model's DEM, levels and velocities ("freely available for non-commercial use",
  registration required; Wayback capture of 2026-01-25). It did not answer from this machine
  on 2026-12-23, so the raw physical-model data could not be obtained.

## Case as the reference models set it up

ARR §6.2, pp. 40–41: TUFLOW and MIKE FLOOD on WRL's topography, a 1 m grid with "building
footprints excluded from the model calculation", Manning's n 0.020 on roads and 0.040
elsewhere (Table 7). The ANUGA case (`runMerewether.py`) is the same, with an inlet of
19.7 m³/s over a 10 m circle and transmissive north and east edges.

| Item | Here | Source |
| --- | --- | --- |
| Grid | the topography's own cells, 0.99994 m; 73 no-data cells left out | ARR 1 m base case (p. 40) |
| Buildings | a cell whose centre is inside a building outline is not modelled (5 996 cells) | ARR Table 8 and §6.6.1; ANUGA's list (57 outlines: `house030` lies inside another; `house032_033` joins 032 and 033) |
| Roughness | n 0.02 where the cell centre is in the road polygon (10 312 cells), 0.04 elsewhere | ARR Table 7, p. 40 |
| Inflow | 19.7 m³/s held constant, a point source over the cells within 10 m of (382265, 6354280) (311 cells) | ARR §5.1 p. 26 (peak flow, steady physical model); ANUGA's inlet |
| Boundaries | north and east edges free outflow (zero gradient); south and west walls | ANUGA. ARR used a 17.8 m AHD tailwater at a boundary whose position it does not give |
| Start, end | dry; 1 000 s, output every 10 s | ANUGA's `finaltime` and `yieldstep` |
| Orders | first order and MUSCL, two runs each | as the other suites |

The ARR packages ran the WBNM hydrograph (peak 19.7 m³/s) and report peak levels. The report
shows the floodplain fills in about 10 min and is refilled 21 times during the event (§5.1),
so the steady peak is the comparable quantity. Steadiness is measured (below), not assumed.

### Observation points

`ObservationPoints.csv` maps ANUGA's ids to the flood marks by their levels: 2 = MWR_0042,
3 = MWR_0043, 4 = MWR_0044, 0 = MWR_0031, 1 = MWR_0032. MWR_0033 (80A Wilton St) has no
coordinate there, and Table 4 does not list it; it is not compared.

The marks are on walls, doors and steps, and the bed under MWR_0042's own cell (23.58 m) is
above its mark (23.36 m). Each point therefore reads the nearest modelled cell that holds at
least 1 cm of water at the end of the run, the rule of ANUGA's `plot_results.py`. The cell and
its distance from the mark are reported. The level at the cell that holds the mark is
reported beside it.

## Hard gates

| Gate | Threshold |
| --- | --- |
| Balance | injected − out through the edges − final volume within 1e-6 of the injected volume |
| Injected volume | within 1e-6 of 19.7 m³/s × run time |
| Positivity and finite state | min h ≥ 0 |
| Repeat runs | bit-identical |

## Report-only comparison (bands fixed here, before the first run)

Files: `benchmark_assets/merewether/level_bands.csv` and `published_levels.csv`. Both are
tracked: they hold numbers typed from the CC BY report's tables. Nothing is read from a
figure. Quantity: the level at the last output.

| Point | Measured band: physical model to flood mark (Table 4, p. 29) | Packages band: MIKE FLOOD and TUFLOW, 1 m (Table 8, p. 41) |
| --- | --- | --- |
| MWR_0042 | 23.27–23.36 m | 23.56–23.57 m |
| MWR_0043 | 23.05–23.14 m | 23.10–23.11 m |
| MWR_0044 | 22.92–23.01 m | 22.77–22.79 m |
| MWR_0031 | 19.89–19.98 m | 20.08–20.09 m |
| MWR_0032 | 18.29–18.38 m | 18.34–18.36 m |

- Both bands are widened by ±0.10 m. The report calls a match within 90 mm "within an
  acceptable range for a flood study" (p. 30), and it states no measurement error for the
  physical model's levels.
- References: the physical model for the measured band, TUFLOW for the packages band.
- The harness also prints the run minus every value in `published_levels.csv`: the field
  marks, the physical model, MIKE FLOOD and TUFLOW at 1 m, the 0.5 m and 2 m grids
  (Table 9), and the high-roughness and porous building methods (Table 10).

Steadiness, report-only, with `common.error_band`:

| Quantity | Band |
| --- | --- |
| outflow through the edges over the last 100 s, relative to 19.7 m³/s | 0 to 0.01 |
| level change at each point over the last 100 s | 0 to 0.01 m |

There is no published ANUGA table. ANUGA's `results.tex` computes its numbers when the case
is run, and no run of it is published. The 2016 paper may tabulate more, but it could not be
opened.

## Not compared, and why

- **Velocities.** The physical model's point velocities, with MIKE FLOOD's and TUFLOW's,
  are tabulated in Appendix B (pp. B10–B13, 61 points on 5 transects). The point positions
  exist only in Figure 19 and the Appendix A figures, and the depths at those points only
  in the Appendix A figures. Reading them is a separate step and is left open.
- **Transect discharges** (Table 6, p. 35). The transect lines are only in Figure 19.

## Deliverables

- `inundation/bench/merewether.py` with `merewether.md`.
- CPU tests in `tests/unit/test_bench_merewether.py`.
- `just benchmark-merewether`; the `merewether` suite in `report.py`.
- The manifest entry `merewether`.
- [results.md](results.md).
