# 69 — Malpasset dam break (1959) — Results

**Status: done.** Three runs on 2026-12-23: GPU-resident batch solver, first order, M1
Max with MoltenVK, each run alone under the shared GPU lock. Setup and the rules fixed
before the first run: [plan.md](plan.md). Harness:
[`inundation/bench/malpasset.md`](../../../inundation/bench/malpasset.md).

## 1. Terrain could be obtained

Every input needed was found under a licence that allows use:

- the terrain: openTELEMAC, GPL-3.0, out of git and fetched by manifest;
- the police marks: Biscarini et al. 2016, CC BY;
- the gauges: Qiao 2022, CC BY;
- the transformer times and four published models: Li and Duffy 2011, Tables 3 to 5.

The routes and pages are in [plan.md](plan.md#data-routes-checked-2026-12-23).

| Grid | Size | Active cells | Reservoir volume | Deepest water | Sea volume |
| --- | --- | --- | --- | --- | --- |
| 20 m | 863 x 460 | 129 640 | 48.93 Mm³ | 54.9 m | 47.6 Mm³ |
| 10 m | 1724 x 919 | 518 546 | 48.96 Mm³ | 55.0 m | 47.6 Mm³ |

The literature gives 48 million m³ released and an initial depth of 55 m (TELEMAC doc).
Qiao's 10 m DEM is 1723 x 918.

## 2. Hard gates: all pass

| Run | Steps | Wall | Volume balance | Clamp | Min depth | Repeat |
| --- | --- | --- | --- | --- | --- | --- |
| dx20-K30 | 21 515 | 173 s | 2.2e-9 | 0 | 0 | 2 runs bit-identical |
| dx20-K40 | 21 557 | 174 s | 1.3e-9 | 0 | 0 | – |
| dx10-K30 | 42 946 | 196 s | 4.3e-9 | 0 | 0 | – |

The gate is 1e-5. Each run simulates 4000 s. No device stall occurred.

## 3. Transformers (field)

Arrival = first 1 s sample deeper than 1 cm. Envelope: H&P 1999, Valiani 2002, Yoon and
Kang 2004, PIHM_Hydro, BASEMENT.

| | Measured | Envelope | dx20-K30 | dx10-K30 | dx20-K40 |
| --- | --- | --- | --- | --- | --- |
| A [s] | 100 | 98–111 | **99** | **109** | **100** |
| B [s] | 1240 | 1226–1305 | **1278** | 1308 | 1110 |
| C [s] | 1420 | 1401–1436 | **1413** | 1367 | 1245 |
| B−A [s] | 1140 | 1128–1207 | **1179** (+3.4 %) | **1199** (+5.2 %) | 1010 (−11 %) |
| C−A [s] | 1320 | 1303–1332 | **1314** (−0.5 %) | 1258 (−4.7 %) | 1145 (−13 %) |

Bold: inside the envelope.

- At K 30 the 20 m run lies inside the envelope on all five, and so does H&P's TELEMAC
  run (B−A +3.2 %).
- K 40 is about 130 to 170 s early at B and C.
- At 10 m the wave reaches C 59 s after B (measured 180 s). C (13000, 2700) sits on the
  plain's edge, and the first water to reach it at 10 m comes along a different path
  than at 20 m. The maps (`maps-dx10-K30.png`) show it.

## 4. Police high-water marks (field)

RMSE against the 17 marks (dry marks left out):

| | dx20-K30 | dx10-K30 | dx20-K40 | Valiani | Yoon and Kang | PIHM_Hydro | worst (band) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RMSE [m] | **3.18** (15 marks) | **3.34** (14) | 3.54 (14) | 3.10 | 3.48 | 3.44 | 3.48 |

| Mark | Measured | Envelope | dx20-K30 | dx10-K30 |
| --- | --- | --- | --- | --- |
| P1 | 79.15 | 75.13–81.01 | 83.88 | 86.43 |
| P2 | 87.2 | 87.38–90.04 | 85.63 | 85.52 |
| P4 | 64.7 | 56.83–59.64 | 58.51 | 59.56 |
| P5 | 51.1 | 45.56–47.11 | 45.70 | 46.26 |
| P8 | 38.6 | 31.84–34.61 | 32.96 | 35.12 |
| P13 | 17.25 | 21.82–24.41 | dry | dry |
| P14 | 20.7 | 20.58–23.19 | dry | dry |
| P17 | 14.0 | 14.23–16.0 | 13.36 (neighbour) | dry |

All marks are in `summary.json` and `points.png`. Bands: 22 of 42 rows inside at
dx20-K30, 10 of 42 at dx10-K30.

**Four marks lie below the ground of the 1931 terrain.** The TIN itself, read at the
mark's coordinates, gives 21.81 m at P13 (mark 17.25), 21.19 m at P14 (20.7), 19.92 m
at P16 (17.25) and 15.58 m at P17 (14.0). A depth-averaged model on this terrain cannot
put water at those levels there. PIHM_Hydro's 21.82 m at P13 is that ground. The harness
reports the marks with no value (P13, P14) or takes the highest wet neighbour (P16 at
both grids, and P17 at 20 m), as fixed beforehand. Either the marks' coordinates (from
Biscarini et al.) or the 1931 map is off by a few metres of level there; this was not
resolved.

The marks the run misses most (P4, P5, P8: 5 to 6 m low) are missed by every published
depth-averaged model too. P1 is 5 m high at 20 m and 7 m high at 10 m, in the gorge 120 m
below the dam, where the published models range from 75.1 to 81.0 m.

## 5. Physical-model gauges S6–S14 (1:400 model)

| | dx20-K30 | dx10-K30 | dx20-K40 | H&P 1999 | Valiani | Yoon and Kang | PIHM | Qiao n 0.033 | worst (band) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Peak-level RMSE [m] | **3.88** | 4.33 | **3.81** | 3.54 | 3.66 | 3.97 | 3.55 | 3.61 | 3.97 |

| Gauge | Measured level | Envelope | dx20-K30 | dx10-K30 | Measured arrival | Qiao (two runs) | dx20-K30 | dx10-K30 | dx20-K40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S6 | 84.2 | 80.85–88.35 | 86.24 | 87.84 | 9 | 8.5 | 10 | 10 | 10 |
| S7 | 49.1 | 53.0–55.8 | 56.30 | 56.88 | 100 | 90–94 | 100 | 95 | 97 |
| S8 | 54.0 | 53.26–53.8 | 53.55 | 54.02 | 180 | 186–192 | 225 | 217 | 210 |
| S9 | 40.2 | 47.93–48.87 | 48.21 | 49.02 | 270 | 269–276 | 313 | 303 | 293 |
| S10 | 34.9 | 36.41–37.0 | 37.08 | 37.45 | 400 | 400–438 | 496 | 480 | 454 |
| S11 | 27.4 | 24.53–25.7 | 25.63 | 25.72 | 600 | 598–612 | 703 | 677 | 634 |
| S12 | 21.5 | 18.45–19.23 | 19.21 | 19.47 | 850 | 843–851 | 973 | 937 | 867 |
| S13 | 16.1 | 15.4–17.66 | 17.58 | 18.03 | 970 | 948–993 | 1130 | 1082 | 999 |
| S14 | 12.9 | 12.47–12.86 | 13.01 | 13.15 | 1130 | 1140–1273 | 1438 | 1395 | 1259 |

- **Peak levels.** The runs follow the published models, not the measurement. All the
  models put S7 5 to 7 m and S9 8 m above the physical model, and S12 2 to 3 m below it.
  At 20 m, 6 of the 9 peaks are inside the envelope; at 10 m, 1 is (S6), and the
  other 8 are above it by 0.02 to 1.1 m.
- **Arrivals.** At K 30 the runs are late at the gauges, by 25 % at S8 and 27 % at S14.
  Yet they reach the field transformers on time: S13/S14 and B/C lie in the same reach,
  and the physical model reaches S14 290 s before the field reaches C.
  - The physical model's wave is faster than the field's. K 40 brings the gauges closer
    (S14 1259 s, inside Qiao's band) and the transformers 11–13 % early.
  - One roughness cannot fit both data sets on this terrain. Dewals et al. (WOLF 2D)
    found K 35 best on the two together.
  - Qiao's single-n run (n 0.033, 10 m DEM) arrives earlier than ours at the same
    grid. The paper gives no arrival threshold.

## 6. Resolution

Going from 20 m to 10 m raises the gauge peaks by 0.1 to 1.6 m (S6 +1.6 m) and P1
by 2.6 m. That moves the gauge rows from inside the envelope to just
above it, and the gauge RMSE from 3.88 to 4.33 m. Arrivals at the gauges come 5 to 48 s
earlier. The two grids differ less from each other than both differ from the
measurements. On this case the 20 m grid is not the limiting error; the terrain and the
roughness are.

## 7. What was not done

- No MUSCL run. The harness takes `--reconstructions first_order,muscl`, which adds
  dx20-K30-muscl.
- K 35 was not run. The published range is 30–40, and the two ends were run.
- Peaks are sampled every 1 s, so a peak between samples is missed. Arrivals are late
  by up to 1 s.
- The 3D results of Biscarini et al. and Qiao's calibrated levels are in
  `published.csv` as context only, outside the bands.

## 8. Reproduce

```sh
just benchmark-data malpasset
just benchmark-malpasset --dx 20 --strickler 30 --repeats 2   # 6 min on the M1 Max
just benchmark-malpasset --dx 20 --strickler 40 --repeats 1
just benchmark-malpasset --dx 10 --strickler 30 --repeats 1
just benchmark-malpasset --dx 20 --strickler 30 --repeats 1 --gif   # animation, max-depth map
```

## 9. Animation

`--gif` (added after the runs above; the report suite passes it) makes the first timed
run of the first case keep a copy of the depth every 10 s up to 2400 s, and writes
`malpasset-dx20-K30-depth.gif` (160 frames: depth over a hillshade with 25 m contours,
time in the title, the dam, transformers A to C and gauges S6 to S14 marked) and
`malpasset-dx20-K30-max-depth.png` (maximum depth with the dam, transformers, gauges
and police marks P1 to P17). The frames are copies of samples the run already takes.

Check, 2026-12-23, `--dx 20 --strickler 30 --repeats 2` once without and once with
`--gif`, each alone under the GPU lock: the two `summary.json` files are identical
except `wall_s`. That covers the gates, every report-only row and every point value.
Both runs took 21 515 steps and both repeat pairs were bit-identical. Wall time
was 174.0 s without and 173.4 s with `--gif`. A third run with `--gif --repeats 1`,
after the colours were changed, gave the same values again (167.9 s). Writing the
animation takes about 40 s after the run; the file is 13.5 MB, 1200 x 600 px.
