# Merewether urban flood benchmark (ARR Project 15)

Australian Rainfall and Runoff Project 15, Stage 2 report P15/S2/023 (Smith and Wasko 2012,
CC BY 4.0): a steady 19.7 m³/s, the June 2007 peak, runs down Morgan Street in Merewether,
Newcastle (NSW), and through a block of 59 houses. The case is set up as the report's
numerical models and ANUGA's validation case set it up. Harness:
[merewether.py](merewether.py). Effort:
[docs/implementation/68-merewether/](../../../docs/implementation/68-merewether/).

## What it validates

- Steep urban flow, mostly supercritical, with jumps in front of buildings and jets between
  them (report §6.3).
- Buildings cut out of a 1 m grid; two roughness classes.
- A free outflow over a long, partly wet boundary.
- The steady level at five surveyed flood marks.

## Dataset

Not in git: WRL provided the data to ANUGA as publishable but states no licence.
`just benchmark-data merewether` downloads the files of ANUGA's
`validation_tests/case_studies/merewether` at commit `0b204810` and checks their SHA-256
against `benchmark_assets/_external/manifest.json`. They land unpacked in
`benchmark_assets/_external/merewether/` (`--dataset-dir` to override). Without them the
harness exits with code 2 and a one-line hint, and its data test skips.

| File | Use |
| --- | --- |
| `topography1.asc` (in `topography1.zip`) | WRL's topography: 321 × 416 cells of 0.99994 m, UTM 56 S, 73 no-data cells |
| `house000.csv` … `house058.csv` | building outlines; the 57 in ANUGA's list (`house030` lies inside another, `house032_033` joins 032 and 033) |
| `RoadPolygon.csv` | roads, n 0.02 |
| `ObservationPoints.csv` | coordinates of five flood marks (ANUGA ids 0 to 4) |

## Setup

| Parameter | Value | Source |
| --- | --- | --- |
| Grid | the raster's cells; 127 467 modelled | ARR 1 m base case, p. 40 |
| Buildings | cells whose centre is in an outline are left out (5 996) | ARR Table 8, §6.6.1 |
| Manning `n` | 0.02 on 10 312 road cells, 0.04 elsewhere | ARR Table 7, p. 40 |
| Inflow | 19.7 m³/s held, over the cells within 10 m of (382265, 6354280) | ARR §5.1; ANUGA's inlet |
| Boundaries | north and east free outflow, south and west walls | ANUGA |
| Start, end, output | dry, 1 000 s, every 10 s | ANUGA |

The marks are on walls, doors and steps. Each mark reads the nearest cell holding at least
1 cm of water at the end of the run, as ANUGA's `plot_results.py` does. `summary.json` gives
that cell and its distance from the mark. The cell that holds the mark is in the per-point
rows (`own_cell_level_m`, `own_cell_bed_m`).

## Checks

Every comparison is a check that passes or fails, and a failed check fails the harness
(the rule: [effort 72](../../../docs/implementation/72-checks-and-explanations/plan.md)).
A known failure carries its written explanation at the check, in `merewether.py`, and
still fails. Each scheme's run has 20 checks, 21 with `--repeats` of 2 or more.

Health:

| Check | Limit | Basis |
| --- | --- | --- |
| finite, no negative depth | min h ≥ 0 | – |
| volume balance | injected + in through the edges − out − held within 1e-6 of the injected volume | plan of effort 68 |
| injected volume | within 1e-6 of 19.7 m³/s × run time | plan of effort 68 |
| repeat runs | bit-identical; "not checked" after a single run | – |
| outflow over the last 100 s | within 1 % of 19.7 m³/s | plan of effort 68: the references are steady levels |
| level change at each mark over the last 100 s | within 1 cm | plan of effort 68 |

Against the references, on the final level at each of the five marks.
`benchmark_assets/merewether/level_bands.csv` (tracked: numbers typed from the report's
tables) holds the two ranges per mark, fixed in the plan of effort 68 before the first
run. Both are widened by ±0.10 m: the report calls a match within 90 mm acceptable
(p. 30).

- `MWR_00xx models`: MIKE FLOOD to TUFLOW at 1 m with buildings excluded (Table 8,
  p. 41), with TUFLOW as the reference.
- `MWR_00xx`: the physical model's steady level to the June 2007 mark (Table 4, p. 29),
  with the physical model as the reference.

Failures that carry an explanation (values of 2026-12-28):

| Check | First order | Second order | Explanation |
| --- | --- | --- | --- |
| MWR_0042, measured range | 23.536 m, above 23.46 | 23.513 m, above | the two packages miss the mark the same way; the report gives the pattern to the 2D shallow-water approximation and the physical model's jets |
| MWR_0044, measured range | passes by 0.004 m | 22.808 m, below 22.82 | the same |
| MWR_0031, measured range | 20.192 m, above 20.08 | 20.188 m, above | 0.11 m above the packages; cause not isolated, two candidates recorded |
| MWR_0031, packages | 20.192 m, above 20.19 | passes by 0.002 m | the same |

Details: [results.md of effort 68](../../../docs/implementation/68-merewether/results.md),
section 3.

## Context, without a verdict

`published_levels.csv` holds every tabulated level at the five marks (Tables 4, 8, 9 and
10), and `summary.json` gives the run minus each under `published_levels`. The levels of
Table 9 (0.5 m and 2 m grids) and Table 10 (buildings as high roughness and as porous
cells) are shown as context: they are other setups than the 1 m grid with buildings cut
out that this run reproduces. MWR_0033 has no coordinates and is not compared.

## Running

```sh
just benchmark-data merewether
just benchmark-merewether --gif
```

Outputs in `--output-dir` (default `.tmp/merewether-bench`):

- `summary.json`;
- `merewether-levels.png`: the level at the five marks against time, with the bands;
- a final-depth map per scheme;
- with `--gif`, the depth animations.
