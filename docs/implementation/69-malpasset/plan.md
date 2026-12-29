# 69 — Malpasset dam break (1959) — Plan

**Status: done, see [results.md](results.md).** This effort runs the Malpasset dam break
on the real terrain. The runs are compared with the measurements: the transformer
shutdown times, the police high-water marks, and the gauges of the EDF/LNH 1:400
physical model. They are also compared with published models (Hervouet and Petitjean
1999; Goutal 1999; Valiani, Caleffi and Zanni 2002; George 2011). Survey entry:
[literature.md](../55-benchmark-survey/literature.md), table B4 and the data-route
addition of 2026-12-22. Harness:
[`inundation/bench/malpasset.md`](../../../inundation/bench/malpasset.md).

## Data routes, checked 2026-12-23

| What | Route | Licence | In git |
| --- | --- | --- | --- |
| Terrain | openTELEMAC `examples/telemac2d/malpasset/geo_malpasset-small.slf` at commit `c4ddcbeb3d389fee6dbf8ed09e1d89a1c066b8a0`: 13 541 nodes (the LNH digitisation of the 1931 IGN 1:20 000 map, the same 13 541 points George 2011 p. 1010 describes), 26 000 triangles, Selafin | GPL-3.0 (`LICENSE.txt`) | no: manifest entry `malpasset`, `just benchmark-data malpasset` |
| Dam line, initial condition, transformer and gauge coordinates, arrival rule | the example's `user_condin_h.f90`, `user_utimp_telemac2d.f90`, `doc/malpasset.tex` (read, not used as data) | GPL-3.0 | no |
| Police marks P1–P17: coordinates, bank, measured level | Biscarini, Di Francesco, Ridolfi and Manciola (2016), Water 8:545, doi:10.3390/w8110545, **Table 3, p. 7**. Same measured values in Li and Duffy (2011), Table 5, p. 16 | CC BY 4.0 | yes, `published.csv` |
| Gauges S6–S14: coordinates, measured arrival and peak level | Qiao (2022), Water 14:2671, doi:10.3390/w14172671, **Table 1, p. 3** (from Hervouet's thesis). The peaks match the depths in the TELEMAC documentation plus its bed | CC BY 4.0 | yes |
| Transformer times A 100, B 1240, C 1420 s | Li and Duffy (2011), WRR 47:W03508, doi:10.1029/2010WR009751, **Table 3, p. 16**; Biscarini et al. Table 2, p. 7. The TELEMAC documentation gives A→B 1140 s and A→C 1320 s | numbers quoted with citation | yes |
| Published models | Li and Duffy (2011) Tables 3–5, p. 16: Hervouet and Petitjean (1999), Valiani et al. (2002), Yoon and Kang (2004), PIHM_Hydro. Qiao (2022) Table 2, p. 16: TELEMAC-2D (from the thesis), 10 m DEM n 0.033, the same calibrated. Vanzo et al. (2021, BASEMENT v3, arXiv:2102.12862) Table 5, p. 26. Biscarini et al. (2016, 3D) Tables 2–3, p. 7 | as above | yes |

The openTELEMAC example has no police marks, as the survey found. They were found in the
papers listed above. George (2011) plots them (Fig. 11) but gives no table. Hervouet and
Petitjean (1999) and Valiani et al. (2002) could not be opened: the publishers refuse
scripted requests. Their values are taken as Li and Duffy (2011) reproduce them.

## Setup

- The TIN is interpolated linearly to regular grids of **20 m** and **10 m**: 4 x 4
  points per cell, averaged. A cell is in the model when its centre is inside the TIN;
  all other edges are walls, as in TELEMAC.
- Instantaneous total breach along the TELEMAC dam line. The reservoir is at 100 m, sea
  cells (bed below 0 m) are at 0 m, and the valley is dry.
- Manning n = 1/K, K 30 (default) and K 40: the published range is 30 to 40.
- First order (the default reconstruction). Closed domain, no source, 4000 s.
- Runs: dx20-K30 twice (the repeat check), dx10-K30, dx20-K40.

## Fixed before the first run

- **Hard gates:** volume `|V_end − V_0 − clamp| / V_0 ≤ 1e-5`; depth finite and not
  negative; repeat runs bit-identical.
- **Report-only bands** (`benchmark_assets/malpasset/bands.csv`, written 2026-12-23
  before any full run):
  - each band is the envelope of the published depth-averaged models with one
    uncalibrated roughness, and the reference is the measurement;
  - the gauge arrival band is Qiao's two runs, the only published arrivals at the gauges;
  - RMSE limits: 3.97 m (gauges) and 3.48 m (marks), the worst envelope model's.
    Recomputed from the transcribed tables, they reproduce Li and Duffy's printed RMSEs
    to 0.005 m, which checks the transcription.
- **Rules:**
  - peak level = bed + the largest depth sampled every 1 s, where the water reached
    1 cm; at a mark that stayed dry, the highest wet neighbour (flagged);
  - arrival = first sample deeper than 1 cm. TELEMAC uses 1e-4 m.

## Deliverables

- `inundation/bench/malpasset.py` with its `.md`, `tests/unit/test_bench_malpasset.py`
  (CPU), `just benchmark-malpasset`, and the `malpasset` suite in `report.py`;
- manifest entry `malpasset`, `benchmark_assets/malpasset/{published,bands}.csv`;
- [results.md](results.md).
