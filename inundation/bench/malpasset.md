# Malpasset dam-break benchmark (1959)

The Malpasset arch dam above Fréjus failed suddenly at its first filling, on 2 December
1959. This harness reruns that failure against the field and physical-model data and
against published models. Harness: [malpasset.py](malpasset.py). Effort:
[docs/implementation/69-malpasset/](../../../docs/implementation/69-malpasset/plan.md).

## What it validates

A real dam-break wave: 48 million m³ leave a 55 m deep reservoir, cross 12 km of steep,
winding, dry valley and a coastal plain, and reach the sea about 21 minutes later. It
exercises wet/dry fronts over rugged terrain, deep supercritical flow in a narrow gorge,
spreading on the plain, and volume conservation in a closed domain with two water bodies.

## Data

| What | Where | Licence |
| --- | --- | --- |
| Terrain: `geo_malpasset-small.slf`, 13 541 nodes and 26 000 triangles; the LNH digitisation of the 1931 IGN 1:20 000 map | openTELEMAC `examples/telemac2d/malpasset`, commit `c4ddcbeb`, fetched by `just benchmark-data malpasset` into `benchmark_assets/_external/malpasset/` | GPL-3.0, kept out of git |
| Measured values and published model results, one row per point, quantity and source, each with its table and page | `benchmark_assets/malpasset/published.csv` | numbers transcribed from the cited tables |
| Bands | `benchmark_assets/malpasset/bands.csv`, written from `published.csv` by `--write-bands` before the first run | – |

Measurements:

- the shutdown times of electric transformers A, B and C (A at 100 s by convention; B
  1240 s, C 1420 s);
- 17 high-water marks surveyed by the Fréjus police, P1 to P17. They are not in the
  openTELEMAC example. Values and coordinates come from Biscarini et al. (2016), Table 3,
  p. 7, and the same values appear in Li and Duffy (2011), Table 5, p. 16;
- the peak levels and arrival times at gauges S6 to S14 of the 1:400 EDF/LNH physical
  model (1964), from Qiao (2022), Table 1, p. 3. The values come from Hervouet's thesis,
  and the openTELEMAC documentation lists the same peaks as depths.

Published models: Hervouet and Petitjean (1999, TELEMAC-2D), Valiani et al. (2002), Yoon
and Kang (2004) and PIHM_Hydro, all from Li and Duffy (2011), Tables 3 to 5, p. 16. Also
Qiao (2022) on a 10 m DEM, Table 2, p. 16; BASEMENT v3 (Vanzo et al. 2021), Table 5,
p. 26; and the 3D model of Biscarini et al. (2016), Tables 2 and 3, p. 7.

## Setup

| Parameter | Value |
| --- | --- |
| Grid | 20 m (863 x 460, 129 640 active cells) and 10 m (1724 x 919, 518 546 active cells), aligned to whole metres in the TELEMAC coordinates |
| Bed | linear interpolation of the TIN at 4 x 4 points per cell, averaged |
| Domain | cells whose centre is inside the TIN; all other edges are walls (TELEMAC's closed boundary) |
| Breach | instantaneous and total along the dam line (4701.18, 4143.41) to (4655.55, 4392.10) |
| Initial water | level 100 m upstream of the line, except the 200 m circle around (4500, 5350); level 0 m wherever the bed is below 0 m (the sea); the rest dry |
| Friction | Manning n = 1/K, K = 30 (default) and 40 |
| Run | 4000 s; depth sampled at every cell every 1 s |

The runs vary one factor at a time around the first of each list: `--dx 20,10
--strickler 30,40 --schemes fv1_heun` gives dx20-K30 (run twice), dx10-K30
and dx20-K40.

## What is compared

- Peak level at each gauge and mark. This is the cell's bed plus the largest sampled
  depth, if the water there reached 1 cm. Otherwise it is the highest such value among
  the eight neighbours (flagged `peak_from_neighbour`), or no value.
- Arrival time at each gauge and transformer: the first sample deeper than 1 cm.
- The transformer intervals B−A and C−A, as the TELEMAC documentation reports them.
- The RMSE of the peak levels against the measurements, for gauges and marks.

## Checks

Every check passes or fails, and a failed check fails the benchmark
([the rule](../../docs/implementation/72-checks-and-explanations/plan.md)). They are
declared in `run_checks`, each with the basis of its limit; the explanation of a known
failure stands beside its check there. `summary.json` holds them under `checks`.

Every run:

- the volume in the closed domain, `|V_end − V_0 − clamp| / V_0 ≤ 1e-5`;
- every depth finite and not negative;
- repeat runs bit-identical, when more than one run was made.

The 20 m run at Strickler 30, the setup of TELEMAC and the papers:

- arrival at transformers A, B and C, and the travel times B−A and C−A, inside the
  envelope (lowest to highest) of the published depth-averaged models that use one
  uncalibrated roughness;
- the RMSE of the peak levels no larger than the worst envelope model's (3.97 m at the
  gauges, 3.48 m at the marks);
- arrival at each gauge S6 to S14 no further from the measured arrival than the worse
  of Qiao's two runs, the only published arrivals at the gauges, plus the 1 s between
  samples. S8 to S14 fail, with the explanation of effort 69: one roughness cannot fit
  the field and the physical model.

Shown as context, with the reason:

- the peak level at each single mark and gauge: four marks lie below the ground of the
  1931 map and every published model misses others by 5 to 8 m, so only the RMSE is
  judged;
- every comparison of the 10 m run and of the Strickler 40 run: they are sensitivity
  runs.

## Run

```sh
just benchmark-data malpasset
just benchmark-malpasset                       # 20 m and 10 m, K 30 and 40
just benchmark-malpasset --dx 20 --strickler 30 --repeats 1
```

Outputs in `.tmp/malpasset-bench/`: `summary.json`, `points.png` (every point against the
measurements and the published models) and `maps-<run>.png` (peak depth and arrival
time).

With `--gif` (the report suite passes it), the first timed run of the first case
(dx20-K30 by default) also writes:

- `malpasset-<run>-depth.gif`: the depth over a hillshade of the bed with 25 m
  contours, from the breach to 2400 s, 160 frames resampled
  (`common.resample_snapshots_uniform`) from copies of the depth taken every 10 s,
  drawn by `common.save_raster_depth_gif`. The time is in the title; the dam line,
  transformers A to C and gauges S6 to S14 are marked. Depth colours saturate at 20 m.
- `malpasset-<run>-max-depth.png`: the maximum sampled depth over the hillshade, with
  the dam, the transformers, the gauges and the police marks P1 to P17.

The frames are copies of the samples the run already takes; the solver, its output
interval and phases are the same with or without `--gif`, so the gated values and the
step count do not change (checked: [results](../../../docs/implementation/69-malpasset/results.md#9-animation)).
