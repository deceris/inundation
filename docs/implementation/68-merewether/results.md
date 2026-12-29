# 68 — Merewether urban flood — Results

**Status: done; all hard gates pass; report-only levels within 0.08 m of MIKE FLOOD and TUFLOW
at four of five marks.** Plan, sources and bands: [plan.md](plan.md). Harness:
`inundation/bench/merewether.py` ([merewether.md](../../../inundation/bench/merewether.md)).

## 1. What was fixed before the first run

Plan, band file and published values were committed in `f69006b`, before any run:
`benchmark_assets/merewether/level_bands.csv` and `published_levels.csv`. No band changed
afterwards.

## 2. Run

Run on 2026-12-23 on the M1 Max (MoltenVK), `gpu_resident_batch`:

```sh
python -m inundation.bench.merewether --gif --output-dir .tmp/mw-run
```

Defaults: first order and MUSCL, two runs each, 1 000 s, output every 10 s.

| | First order | MUSCL |
| --- | --- | --- |
| Cells | 127 467 | 127 467 |
| Steps | 22 689 | 23 841 |
| Wall time, one run | 14.8 s | 18.6 s |
| Injected (19.7 m³/s × 1 000 s) | 19 700.0 m³ | 19 700.0 m³ |
| Out through north and east edges | 10 441.5 m³ | 10 729.6 m³ |
| Held at the end | 9 258.5 m³ | 8 970.4 m³ |
| Balance, relative (gate 1e-6) | 2.5e-9 | 3.4e-8 |
| Clamp mass, min h | 0, 0 | 0, 0 |
| Repeat runs | bit-identical | bit-identical |

The held volume (about 9 000 m³) is close to the report's own estimate for the floodplain,
12 500 m³ (§5.1, p. 26).

### Steadiness (report-only)

- Outflow over the last 100 s is within 0.025 % (first order) and 0.017 % (MUSCL) of
  19.7 m³/s.
- The level at every mark moved less than 0.1 mm over the last 100 s; the largest move is
  MWR_0032 at first order, 0.06 mm.
- Every mark is flat from about 600 s (`merewether-levels.png`). This agrees with Ayog et
  al. (2021), who report a steady state by 800 s on the piered model.

## 3. Levels at the flood marks

Each mark reads the nearest cell holding at least 1 cm of water at the end, as ANUGA does.
Distance from the mark to that cell:

- MWR_0042: 2.1 m (first order) and 3.8 m (MUSCL). Under the mark's own cell the bed is
  23.58 m, above the 23.36 m mark, and that cell is dry.
- The other four marks: 0.25 to 0.73 m.

Final level [m AHD], and the run minus each published value [m]. Published values are from
ARR P15/S2/023: field mark and physical model from Table 4 (p. 29), MIKE FLOOD and TUFLOW at
1 m from Table 8 (p. 41).

| Mark | Run, 1st order | Run, MUSCL | Field | Physical model | MIKE FLOOD | TUFLOW | 1st − phys. | 1st − TUFLOW | MUSCL − phys. | MUSCL − TUFLOW |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MWR_0042 | 23.536 | 23.513 | 23.36 | 23.27 | 23.57 | 23.56 | +0.266 | −0.024 | +0.243 | −0.047 |
| MWR_0043 | 23.094 | 23.055 | 23.14 | 23.05 | 23.10 | 23.11 | +0.044 | −0.016 | +0.005 | −0.055 |
| MWR_0044 | 22.824 | 22.808 | 23.01 | 22.92 | 22.79 | 22.77 | −0.096 | +0.054 | −0.112 | +0.038 |
| MWR_0031 | 20.192 | 20.188 | 19.98 | 19.89 | 20.09 | 20.08 | +0.302 | +0.112 | +0.298 | +0.108 |
| MWR_0032 | 18.433 | 18.418 | 18.38 | 18.29 | 18.34 | 18.36 | +0.143 | +0.073 | +0.128 | +0.058 |

Band verdicts, with each band widened by ±0.10 m:

| Band | First order | MUSCL |
| --- | --- | --- |
| Measured, physical model to mark (Table 4) | inside at 0043, 0044, 0032; above at 0042 (+0.08 m beyond the widened band) and 0031 (+0.11 m) | inside at 0043, 0032; above at 0042 and 0031; below at 0044 (0.01 m beyond) |
| Packages, MIKE FLOOD and TUFLOW 1 m (Table 8) | inside at 4 of 5; above at 0031 (0.002 m beyond) | inside at 5 of 5 |

What the numbers say:

- **The run reproduces the packages more closely than the packages reproduce the
  measurements.** At four of five marks it is within 0.08 m of both TUFLOW and MIKE FLOOD
  (MUSCL within 0.06 m of TUFLOW at those four).
- **The packages' misfits to the marks match the run's.** Both are high at MWR_0042, high at
  MWR_0031 and low at MWR_0044: TUFLOW is +0.20, +0.10 and −0.24 m from the field marks;
  the run is +0.18, +0.21 and −0.19 m (first order). The report gives this pattern to the
  2D shallow-water approximation and to the physical model's supercritical jets (§6.4,
  pp. 43–46). The run shares it.
- **MWR_0031 is the one mark where the run differs from the packages, by 0.11 m.** Possible
  causes:
  - the ARR packages ran a hydrograph to a 17.8 m AHD tailwater, not a steady inflow with
    free outflow;
  - the ARR grid resolution sensitivity at this mark (Table 9) is 0.24 m between 0.5 m and
    1 m.

  The cause was not isolated.
- **First order and MUSCL differ by at most 0.04 m** (MWR_0043). Each has 13 of 16 report-only
  rows inside. Against the bands, MUSCL is nearer at MWR_0042 and MWR_0031 (both bands at
  0031) and first order at MWR_0044; the rest are inside for both.

Against the other tabulated runs (`summary.json`, `published_levels`): the run is within
0.07 m of the 2 m grid at three marks, and +0.10 m at MWR_0031 and +0.22 to +0.23 m at
MWR_0032. It is 0.08 to 0.34 m above the 0.5 m grid (Table 9). Those columns are probably
MIKE FLOOD: Table 9's 1 m column equals MIKE FLOOD's Table 8 values, but the table does not
say so.

Depths at the reading cells (level − our bed), first order:

| Mark | Depth |
| --- | --- |
| MWR_0042 | 0.016 m |
| MWR_0043 | 0.018 m |
| MWR_0044 | 0.26 m |
| MWR_0031 | 0.70 m |
| MWR_0032 | 0.74 m |

The report publishes levels at the marks, not depths. A depth difference here is the level
difference above, since run and reference share the bed only through the mark's level.

## 4. What could not be obtained, and what was read from figures

- **Nothing was read from a figure.** Every compared number is typed from the report's
  tables (text layer, CC BY 4.0).
- **No published ANUGA levels.** ANUGA's case computes its table when run, and no run of it
  is published.
- **The 2016 paper** (doi:10.1080/15715124.2016.1193510) could not be opened: Taylor &
  Francis refuses scripted requests.
- **The WRL data warehouse**, which held the physical model's DEM, levels and velocities
  under registration, did not answer.
- **MWR_0033** (80A Wilton St; MIKE 18.67, TUFLOW 18.59 m) has no coordinates in any file
  found. Its position appears only on Figures 6 and 11, so it was not compared.
- **Velocities and transect flows.** The physical model's velocities and MIKE FLOOD's and
  TUFLOW's are tabulated in Appendix B (pp. B10–B13, 61 points), and the transect flows in
  Table 6. The point and transect positions are only in Figure 19 and the Appendix A
  figures, and the depths at those points only in Appendix A. Comparing them needs those
  figures read, with their reading error. This is left open.

## 5. Not changed

No solver code, shader or step-loop change.
