# 72 — Checks and explanations — Results

**Status: done.** All 22 benchmarks build a list of checks and take their verdict from it.
The first run of all of them was made on 2026-12-28; three stopped on the device stall
and have no result from that run. Plan and guide: [plan.md](plan.md).

## What was built

- `inundation/bench/common.py`: `Check`, `Context`, `NotChecked` and `Explanation`, the
  constructors (`check_range`, `check_limit`, `check_near`, `check_true`, `band_check`,
  `band_context`, `context`, `health_checks`) and `checks_summary`, which writes the
  `checks` block of `summary.json`. The functions that wrote a band row without a
  verdict are removed.
- `inundation/bench/report.py`: the counts in the headline, the overview, each suite's
  section, `--list`, the final lines and `run.json`; failed checks with their
  explanations, stale explanations, and context with its reason. A result folder from
  before the checks still renders and says it has no check list.
- `inundation/bench/report_view.py` and `inundation/bench/report_figures.py`: the page
  itself. The checks block alone gives a chart of every check and the failed ones in
  words; see [the plan](plan.md#what-the-report-shows).
- Every harness builds its checks in a function that takes numbers only, writes the
  block and exits with a failure when a check fails.

A check list cannot be read from a harness without a run's values, because the checks
are built from them. Each harness therefore builds its checks in a unit test without a
GPU, from recorded values, and `tests/unit/test_bench_checks.py` requires that test of
every benchmark. Building the checks is also what validates each `Explanation`.

## The verdict KNOWN FAILURES (2026-12-29)

The report gives a benchmark whose failures are all explained, unchanged and of a known
cause the verdict `KNOWN FAILURES`; the table below was made before that and says `FAIL`
for them. Rule: [plan](plan.md#the-rule).

## The run of 2026-12-28

Apple M1 Max through MoltenVK, standard depth, one run per case:
`python -m inundation.bench.report --output-dir .tmp/validate` on commit `194df1f`. It
took 3 509 s; the sewer stress cases, which need no GPU, ran beside the others.

| Benchmark | Verdict | Wall s | Checks | Passed | Failed, explained and unchanged | Failed, moved | Failed, no explanation | Context | Not checked |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `dambreak` | PASS | 2 | 9 | 9 | 0 | 0 | 0 | 4 | 2 |
| `radial_dambreak` | PASS | 2 | 6 | 6 | 0 | 0 | 0 | 1 | 1 |
| `parabolic_bowl` | PASS | 2 | 6 | 6 | 0 | 0 | 0 | 3 | 1 |
| `exact_solutions` | FAIL | 30 | 72 | 70 | 2 | 0 | 0 | 0 | 14 |
| `open_boundary` | PASS | 148 | 60 | 60 | 0 | 0 | 0 | 5 | 10 |
| `swashes` | FAIL | 104 | 56 | 55 | 1 | 0 | 0 | 12 | 10 |
| `rain_runoff` | PASS | 112 | 42 | 42 | 0 | 0 | 0 | 0 | 6 |
| `disconnected_water_body` | PASS | 122 | 22 | 22 | 0 | 0 | 0 | 0 | 2 |
| `floodplain_depressions` | PASS | 52 | 42 | 42 | 0 | 0 | 0 | 0 | 2 |
| `momentum_obstruction` | FAIL | 19 | 20 | 19 | 1 | 0 | 0 | 0 | 3 |
| `flood_propagation` | PASS | 46 | 10 | 10 | 0 | 0 | 0 | 0 | 1 |
| `valley_flooding` | PASS | 147 | 42 | 42 | 0 | 0 | 0 | 42 | 2 |
| `urban_rain_source` | FAIL | 169 | 44 | 42 | 0 | 0 | 2 | 0 | 2 |
| `urban_surcharge` | FAIL | 314 | 27 | 25 | 2 | 0 | 0 | 11 | 2 |
| `network_stress` | FAIL | 836 | 80 | 55 | 25 | 0 | 0 | 113 | 23 |
| `river_floodplain` | ERROR | – | – | – | – | – | – | – | – |
| `dambreak_building` | FAIL | 224 | 84 | 63 | 16 | 0 | 5 | 6 | 4 |
| `coruna` | FAIL | 336 | 96 | 86 | 7 | 0 | 3 | 21 | 6 |
| `coruna_network` | ERROR | – | – | – | – | – | – | – | – |
| `liege` | FAIL | 1 148 | 170 | 147 | 22 | 0 | 1 | 51 | 21 |
| `merewether` | FAIL | 44 | 40 | 34 | 6 | 0 | 0 | 40 | 2 |
| `malpasset` | ERROR | – | – | – | – | – | – | – | – |
| All that finished | | | 928 | 835 | 82 | 0 | 11 | 309 | 114 |

Nine benchmarks pass. Ten fail; in six of those every failure carries an
explanation. No explanation is stale and none has moved: every value an explanation
records was reproduced.

`coruna_network`, `malpasset` and `river_floodplain` stopped with "the device no longer
runs submitted work", the stall of [effort 66](../66-gpu-device-stall/results.md). Each
was run once more alone and stopped the same way. `malpasset` had run to the end earlier
the same day on the same harness: 18 of 25 checks pass, 7 fail and are explained
(arrival at gauges S8 to S14 of the physical model), 110 context. The other two have
never run with checks; on their recorded values `coruna_network` fails 15 of 66, all
explained, and `river_floodplain` fails 29 of 45, 19 explained.

## Failures without an explanation

| Benchmark | What is compared | Value | Limit | What is known |
| --- | --- | --- | --- | --- |
| `dambreak_building` | 6A, first order, speed at gauge G3: 2 s windows outside the measured spread | 5 of 13 | 0 | effort 65 records a cause at G3 for second order only |
| `dambreak_building` | 6A, first order, velocity along the flume at G3: windows outside | 5 of 13 | 0 | the same |
| `dambreak_building` | 6B, first order, level above the dam at 90 s against the packages | 4.567 m | 4.20 to 4.55 m | effort 57: cause not looked at |
| `dambreak_building` | 6B, second order, level above the dam at 60 s against the packages | 5.676 m | 5.30 to 5.65 m | nothing recorded |
| `dambreak_building` | 6B, second order, peak speed along cross-section 1 against the packages | 9.22 m/s | 8.05 to 9.20 m/s | nothing recorded |
| `coruna` | T03, flow through the end grate, model over measured | 0.902 | 0.927 to 1.073 | nothing recorded for the free inlets |
| `coruna` | T07, inlet 1, time to half of the steady rise against the laboratory | 146 s | 112 to 142 s | the second set of tests was not judged before |
| `coruna` | T08, inlet 3, time to half of the steady rise against the laboratory | 141 s | 152 to 182 s | the same |
| `liege` | district test 33: change of the outflow between the last two 30 s windows | 1.10e-3 | 1e-3 | failed before too, hidden among the share failures |
| `urban_rain_source` | first order, peak level at point 2 against the packages | 28.8223 m | 28.71 to 28.82 m | 2 mm over; the range has no reading uncertainty |
| `urban_rain_source` | second order, the same | 28.8223 m | 28.71 to 28.82 m | the same |

## Explained failures, by cause

| Cause | Checks | Benchmark | Document |
| --- | --- | --- | --- |
| The constant 1 % slot: nodes at the pipe crown flip between free surface and slot, no pressurisation bore forms | 25 | `network_stress` | [effort 64](../64-network-stress/results.md) |
| No turbulent mixing: outlet 2 of the district takes 3 to 6 points too little | 22 | `liege` | [effort 60](../60-liege-flow-split/results.md) |
| The flow behind the returning hydraulic jump stays too fast | 11 | `dambreak_building` | [effort 65](../65-ea6a-lab-velocity/results.md) |
| The wake eddies behind the building are not reproduced | 4 | `dambreak_building` | [effort 65](../65-ea6a-lab-velocity/results.md) |
| First order smears the front behind the building | 1 | `dambreak_building` | [effort 40](../40-dambreak-building/results.md) |
| A prescribed sink on a dry cell drops water that no ledger counts | 3 | `coruna` | [effort 61](../61-coruna-network/results.md) |
| No initial losses at 30 mm/h: two inlets rise early | 2 | `coruna` | [effort 61](../61-coruna-network/results.md) |
| The generic inlet rating has no capture efficiency | 2 | `coruna` | [effort 61](../61-coruna-network/results.md) |
| Flood marks the published packages miss the same way | 3 | `merewether` | [effort 68](../68-merewether/results.md) |
| Level at mark MWR_0031: cause not isolated, two candidates recorded | 3 | `merewether` | [effort 68](../68-merewether/results.md) |
| The model's manhole exchanges water both ways, the test specifies one way | 2 | `urban_surcharge` | [effort 58](../58-ea-test8/results.md) |
| `toro5` at first order: the limit sits at the edge of what the scheme family reaches | 1 | `exact_solutions` | [effort 67](../67-exact-solutions/results.md) |
| Dressler at second order: the reference's own error floor | 1 | `exact_solutions` | [effort 67](../67-exact-solutions/results.md) |
| The inflow cannot impose a depth at a supercritical inlet | 1 | `swashes` | [effort 56](../56-rain-analytical/results.md) |
| Less water crosses the crest at first order; why is not investigated | 1 | `momentum_obstruction` | [effort 57](../57-ea-envelopes/results.md) |

## Checks that pass by little

Less than about 5 % of their allowance; a small change or another machine may flip them.

| Benchmark | Check | Value | Limit |
| --- | --- | --- | --- |
| `coruna` | T01 inlet 1, time to half of the fall | 382 s | 352 to 382 s |
| `coruna` | T07 inlet 2, time to half of the rise | 169 s | 169 to 199 s |
| `coruna` | T07 inlet 2, share | 0.1168 | 0.1166 to 0.2166 |
| `momentum_obstruction` | level at Point 2 at 600 s | 9.7975 m | 9.797 to 9.833 m |
| `merewether` | second order, MWR_0031 against the packages | 20.188 m | 19.98 to 20.19 m |
| `merewether` | first order, MWR_0044 against the measured range | 22.824 m | 22.82 to 23.11 m |
| `parabolic_bowl` | mean depth error | 0.1727 | at most 0.18 |
| `dambreak_building` | 6B first order, level above the dam at 60 s | 5.642 m | 5.30 to 5.65 m |
| `dambreak_building` | 6B first order, peak level at G4 | 2.014 m | 2.00 to 2.55 m |
| `urban_surcharge` | second order, manhole volume | 4 974.5 m³ | 4 954 to 5 840 m³ |

`liege` district test 38, outlet 3, fails by 0.005 points (47.945 against at most 47.940)
and is explained; if it passes elsewhere its explanation will read as stale.

## Values the conversions could not know without a run

- `radial_dambreak`: the spread of the front between directions, read per direction, is
  0.020 against a limit of 0.08. Read from coarse bins it was exactly 0 and could not
  fail.
- `open_boundary`: the lake at rest closes its volume to 5e-15.
- `swashes`: the discharge left in the two sloshing cases where the exact one is zero is
  0.034 and 0.057 m²/s. Context: no limit exists for it.
- `flood_propagation`: the volume closes to 2.3e-8 against the new limit of 1e-6.

## Not verified

- `coruna_network` and `river_floodplain` have not run to the end with checks, and
  `malpasset` not in the run of all benchmarks.
- Nothing at full depth: the other roughness values and the prescribed grate of
  `coruna`, the 42 tests and the other layouts of `liege`, the steep and 1 m rain planes
  and the V-catchment, the second-order runs of `open_boundary`, `river_floodplain`,
  `flood_propagation`, `dambreak` and `malpasset`, and repeat runs of any benchmark.
  Explanations for those runs hold recorded values, some from before commit `64d9f40`,
  and may read "moved" at the first full run.
- `network_stress` against SWMM: 15 explanations hold values printed in effort 64.
