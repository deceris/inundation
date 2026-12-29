# 71 — Test and validation levels — Results

**Status: implemented; all 22 suites have run through it at standard depth.** Plan:
[plan.md](plan.md). Decisions:
[standard depth](../../planning/decisions.md#the-validation-report-runs-each-case-once-without-animations-unless-full-depth-is-asked-for),
[Liège second measurements](../../planning/decisions.md#liège-runs-its-second-measurements-at-full-depth-only),
[suites without a GPU](../../planning/decisions.md#a-suite-that-needs-no-gpu-runs-beside-the-gpu-suites-and-network_stress-stays-whole),
[animations at both depths](../../planning/decisions.md#the-report-is-as-full-as-possible-at-every-depth-animations-are-drawn-at-standard-depth-too).

## What was built

| Piece | Where |
| --- | --- |
| Markers `gpu` and `slow`; `gpu` set on every `requires_vulkan` test at collection | `pyproject.toml`, `tests/unit/conftest.py`, `mark_gpu_tests` in `tests/unit/_fixtures.py` |
| `slow` set at the tests: `@pytest.mark.slow`, or `pytest.param(..., marks=pytest.mark.slow)` for a single case | the test files; `slow_cases` in `tests/unit/_fixtures.py` for shared parameter lists |
| `just test-smoke`, `just test-quick`, `just validate` (`just benchmark-report` is the same recipe) | `justfile` |
| Tier per suite, `standard_args`, `full_args` | `SuiteSpec` and `SUITES` in `inundation/bench/report.py` |
| `--tiers`, `--suites`, `--depth`, `--list`, `--render-only`, `--gif/--no-gif` | `inundation/bench/report.py` |
| `run.json` and `run.log` per run; the folder emptied before the run | `RunRecord`, `run_suite`, `run_pytest` |
| `needs_gpu` per suite; GPU suites one at a time, the others beside them; `--cpu-jobs` | `SuiteSpec`, `Lanes`, `run_lanes` in `inundation/bench/report.py`; `inundation/bench/no_gpu/kp.py` |
| `invocations.json`: elapsed time of each invocation beside the sum of its runs | `Invocation`, `write_invocation` |
| `--first-measurements-only` | `inundation/bench/liege.py` |
| Report rendered from the output directory, with every registered suite | `load_results`, `render_html` in `inundation/bench/report.py`; the page in `inundation/bench/report_view.py`, its figures in `inundation/bench/report_figures.py` |
| `--html`: where the report is written (default `report.html` in the output directory) | `inundation/bench/report.py` |
| A missing dataset stops the invocation; `--allow-missing-data` | `missing_datasets` in `inundation/bench/report.py`, `is_present` in `inundation/bench/external_data.py` |
| Animations at both depths (`gif_args` passed unless `--no-gif`) | `suite_command` |
| Animations drawn once, each frame a lookup of the pixel's cell | `write_depth_gif`, `rasterise_cells`, `save_depth_gif`, `save_raster_depth_gif` in `inundation/bench/common.py` |
| `--until HH:MM`: the plan, runs not started for time, the stop at the time | `Schedule`, `expected_durations`, `plan_runs`, `run_lanes` |
| Device stall: marker from the solver, status `STALLED`, `--stall-retries`, `--stall-pause`, every attempt in `run.json` | `note_device_stall` in `inundation/tuning.py`, raised in `inundation/vulkan/gpu_resident_batch.py`; `_run`, `run_lanes` |
| Tests, all without a GPU | `tests/unit/test_bench_report.py`, `tests/unit/test_bench_report_view.py`, `tests/unit/test_bench_animation.py` |

## How to use it

```sh
just test-smoke                        # pytest -m "not gpu"
just test-quick                        # pytest -m "not slow", needs a GPU
just validate --list                   # what exists, what it would run, what it cost last
just validate                          # smoke and the four tiers, standard depth
just validate --tiers smoke,analytical # chosen tiers
just validate --suites liege           # one suite; the other sections stay as they were
just validate --depth full --tiers lab # repeats, warmup, all cases
just validate --no-gif                 # leave the animations out
just validate --list --until 07:00     # the plan and its estimated end; runs nothing
just validate --depth full --until 07:00   # start nothing that would pass 07:00, stop at 07:00
just validate --stall-retries 2 --stall-pause 60   # the defaults, written out
just validate --render-only            # rebuild report.html from the directory
just validate --cpu-jobs 0             # one run after another, also the suite without a GPU
```

- With neither `--tiers` nor `--suites`, the selection is `smoke,analytical,synthetic,lab,field`.
  `unit` is not in it: it needs a GPU for about 14 minutes, and `smoke` stands in.
- `--tiers all` is the four tiers and `unit`. `unit` covers `smoke`, so with both only
  `unit` runs.
- `--suites` alone runs only those suites, without pytest.
- `--skip-unit-tests` still works: it drops `smoke` and `unit` from the selection.
- The exit code covers the runs of the invocation: 0 when each passed, has known failures
  only ([effort 72](../72-checks-and-explanations/plan.md#the-rule)) or was skipped for
  absent data (`--allow-missing-data`). With `--render-only` it covers everything recorded in the directory.

## pytest levels and the `slow` marker

Measured on the merged code, 2026-12-28, M1 Max, one run of every test with a GPU and
`--durations=0`: 1 291 passed, 6 skipped, 820.6 s. The times below are sums of that run's
per-test durations (call plus setup); durations under 0.005 s are not in the log.

`slow` goes on every test, or single parameter id, with **2 s or more of call time** in
that run: 83 tests, 77 of them GPU tests. The marker is written at the test, with the
measured time in a comment:

- `@pytest.mark.slow` on a test that is slow as a whole, parametrized or not (65 ids);
- `pytest.param(..., marks=pytest.mark.slow)` in a parameter list that belongs to one
  test, or whose every user is slow in the same case (`BACKENDS` of
  `test_gpu_stage_ramp.py`; 4 ids);
- `slow_cases(values, *slow)` of `tests/unit/_fixtures.py` where a list is shared and only
  some of its cases are slow in the test at hand (`FLUXES`, the atmosphere variants, the
  link cases; 10 ids). It returns the list with the marker on the named cases and
  refuses a name that is not in the list;
- two tests are slow in single combinations of two parameters
  (`test_a_lake_stays_at_rest_over_a_bumpy_bed`,
  `test_fused_kernel_changes_no_bit_beside_a_long_cell`; 4 ids). pytest cannot mark one
  combination of two stacked `parametrize` decorators, so each has one decorator over
  `itertools.product` of the two lists, given to `slow_cases`.

The marker first came from a list of test ids, `tests/unit/slow_tests.txt`, read at
collection; moving it to the tests left `-m slow` and `-m "not slow"` selecting the same
ids (83 and 1 335 of 1 418). A test fails when a file would be left without a test in
the quick level.

| Level | Command | Tests | Summed durations |
| --- | --- | --- | --- |
| smoke | `just test-smoke`, `pytest -m "not gpu"` | 1 022 | 63 s (58 s and 87 s measured as whole runs on this branch) |
| quick | `just test-quick`, `pytest -m "not slow"` | 1 306 | 242 s, of which 218 s in 290 GPU tests |
| unit | `just test`, `pytest` | 1 389 | 811 s (820.6 s as a whole run) |

Test counts are today's collection; the 92 tests added to `test_bench_report.py` after the
measured run are counted but have no duration in it (they take about 9 s together).

- The 83 slow tests are 568 s, 70 % of the run. Fourteen take 10 s or more and are 286 s.
- Every test file keeps at least one test in the quick level, and each of the 23 files
  with GPU tests keeps a GPU test.
- `test_gpu_level_rise.py` is slow throughout (11 tests, 3.4 to 33 s). Ten are marked; the
  cheapest, `test_a_solver_failure_leaves_its_state_behind` (3.4 s), is left unmarked so
  the file is represented. It is the only test of 2 s or more that is not marked.
- A threshold of 1.5 s would mark about 120 tests and leave about 180 s; 3 s would mark
  53 and leave about 315 s.

Time per file, files of 3 s or more:

| File | Tests | `gpu` | `slow` | Time [s] | Slow part [s] | Left [s] |
| --- | --- | --- | --- | --- | --- | --- |
| `test_gpu_level_rise.py` | 11 | 11 | 10 | 167.5 | 164.2 | 3.3 |
| `test_gpu_atmosphere.py` | 18 | 18 | 8 | 126.1 | 114.8 | 11.4 |
| `test_gpu_open_boundaries.py` | 30 | 30 | 9 | 81.6 | 57.1 | 24.5 |
| `test_gpu_network.py` | 28 | 28 | 12 | 51.3 | 35.7 | 15.6 |
| `test_gpu_links.py` | 16 | 16 | 8 | 47.1 | 33.4 | 13.7 |
| `test_gpu_stage_ramp.py` | 9 | 9 | 6 | 38.9 | 34.3 | 4.6 |
| `test_network.py` | 53 | 0 | 4 | 36.8 | 28.2 | 8.6 |
| `test_gpu_fused.py` | 28 | 28 | 3 | 34.1 | 9.8 | 24.3 |
| `test_gpu_muscl.py` | 20 | 20 | 6 | 30.8 | 21.1 | 9.7 |
| `test_gpu_flux.py` | 13 | 13 | 6 | 27.9 | 17.4 | 10.5 |
| `test_gpu_infiltration.py` | 19 | 19 | 4 | 27.4 | 11.8 | 15.7 |
| `test_gpu_network_inflow.py` | 7 | 7 | 3 | 22.8 | 21.3 | 1.5 |
| `test_gpu_compensated.py` | 20 | 20 | 1 | 21.3 | 5.0 | 16.3 |
| `test_gpu_step_parity.py` | 30 | 30 | 0 | 11.5 | 0.0 | 11.5 |
| `test_gpu_momentum_snapshots.py` | 12 | 12 | 1 | 11.5 | 3.9 | 7.6 |
| `test_gpu_active_set.py` | 24 | 24 | 0 | 11.4 | 0.0 | 11.4 |
| `test_mesh_build_equivalence.py` | 22 | 0 | 1 | 10.8 | 7.1 | 3.6 |
| `test_gpu_parabolic_bowl.py` | 6 | 6 | 0 | 9.0 | 0.0 | 9.0 |
| `test_gpu_deterministic.py` | 13 | 13 | 0 | 8.3 | 0.0 | 8.3 |
| `test_gpu_long_cells.py` | 11 | 11 | 0 | 7.7 | 0.0 | 7.7 |
| `test_gpu_resident_clock.py` | 24 | 24 | 0 | 3.4 | 0.0 | 3.4 |
| `test_bench_urban_surcharge.py` | 11 | 0 | 1 | 3.4 | 3.2 | 0.2 |
| 62 other files, each under 3 s | 964 | 28 | 0 | 19.8 | 0.0 | 19.8 |
| **All 84 files** | 1389 | 367 | 83 | 810.5 | 568.1 | 242.4 |

"Left" is what the quick level runs. Twenty-two ids in the log no longer exist (7 s, the
old argument test of `test_bench_report.py`) and are not in the table.

## Tiers and what they cost

### Measured at standard depth

One run of `just validate` without `liege` and without pytest, commit `8853aab` (the
merged code), M1 Max, 2026-12-28: **21 suites in 3 938 s (66 min)**. Whole-process wall
time from each suite's `run.json`. The last column is the same suite in the last full
report, which was **before the merge** and at the old full depth (`--repeats 2 --warmup
1`, animations, all cases), so the two columns differ in code and in depth.

| Tier | Suite | Status | Standard depth [s] | Old full depth, before the merge [s] |
| --- | --- | --- | --- | --- |
| `analytical` | `dambreak` | PASS | 2.5 | 35.2 |
| | `radial_dambreak` | PASS | 2.1 | 56.0 |
| | `parabolic_bowl` | PASS | 2.2 | 6.4 |
| | `exact_solutions` | FAIL | 32.7 | not in that run |
| | `open_boundary` | PASS | 149.1 | 367.3 |
| | `swashes` | PASS | 103.2 | 274.9 |
| | `rain_runoff` (gated cases) | PASS | 109.2 | 899.8 |
| | **tier** | | **401.1** | 1 639.6 without `exact_solutions` |
| `synthetic` | `disconnected_water_body` (EA 1) | PASS | 134.1 | 556.0 |
| | `floodplain_depressions` (EA 2) | PASS | 57.5 | 178.3 |
| | `momentum_obstruction` (EA 3) | PASS | 19.2 | 61.0 |
| | `flood_propagation` (EA 4) | PASS | 45.7 | 195.6 |
| | `valley_flooding` (EA 5) | PASS | 168.4 | 669.0 |
| | `network_stress` (CPU only) | PASS | 815.6 | not in that run |
| | `urban_rain_source` (EA 8A) | PASS | 171.0 | 704.8 |
| | `urban_surcharge` (EA 8B) | PASS | 314.6 | 923.3 |
| | `river_floodplain` (EA 7, 20 m) | PASS | 388.7 | not in that run |
| | **tier** | | **2 114.9** | 3 288.0 without the three not run |
| `lab` | `dambreak_building` (EA 6A, 6B) | FAIL | 301.8 | 1 141.0 (an earlier complete run) |
| | `coruna` (gated cases) | FAIL | 139.4 | 3 382.2, one test cut short |
| | `coruna_network` | PASS | 423.7 | 549.3, cut short |
| | `liege` (first measurements) | FAIL | 954.1, beside `network_stress`, a later run | 2 596.2 |
| | **tier** | | **864.9 without `liege`**, 1 819.0 with it | about 8 200 |
| `field` | `merewether` | PASS | 44.6 | not in that run |
| | `malpasset` | PASS | 512.3 | not in that run |
| | **tier** | | **556.9** | n/a |
| | **all, without `liege`** | | **3 937.8** | |

The four failures are known and are gates that were kept: `exact_solutions` (Toro test 5
at first order, fitted order 0.497 against 0.5), `dambreak_building` (EA 6A at first
order, G5 peak 0.071 m), `coruna` (T01 inlet timing and share) and `liege` (the district's
outflow split, effort 60).

### Liège and the lane without a GPU, measured

One invocation, `--suites liege,network_stress`, commit `d079172`, M1 Max, 2026-12-28,
into the directory of the run above; the other 20 suites' files were compared before and
after by checksum and did not change.

| Run | Status | Wall time [s] | Alone [s] |
| --- | --- | --- | --- |
| `liege`, 22 first measurements | FAIL | 954.1, beside `network_stress` | not measured |
| `network_stress` | PASS | 828.4, beside `liege` | 815.6 (the run above) |
| the invocation | | **954.6 elapsed**, 1 782.4 as the sum of the two | |

- `network_stress` took 12.8 s (1.6 %) longer beside a GPU suite than alone.
- `liege` fails as before the merge, on the outflow split: 16 of its 21 gated tests fail,
  the same 16 with the same reasons as in the full run of 2026-12-22/23 (29 of 40 gated
  tests failed there). All 22 final depth fields are bit-identical to that run's
  (`h_hash`), and so is the step count (4 081 401), so the merge did not change this
  suite's results. The repeat of the first test is bit-identical.
- The solver time of the 22 tests is 883 s, against 1 262 s for the same 22 before the
  merge (1.43 times faster, measured here under the load of `network_stress`). The whole
  suite went from 2 596 s (42 tests, before the merge) to 954 s.
- Its statistics are now over the tests that ran: median inlet-depth error 3.09 mm
  (2.95 mm over all 40 gated tests before), median split error 2.53 points (2.59).

The four tiers at standard depth are now **4 905 s (82 min) as a sum of run times**:
analytical 401.1, synthetic 2 127.6, lab 1 819.0, field 556.9. With `network_stress`
beside the GPU suites the elapsed time of one invocation would be about **4 076 s
(68 min)**, the sum without `network_stress`; that is a sum of the times above and has not
been measured as one invocation. The estimate before these two changes was 109 minutes.

The pytest levels are in the section above: 820.6 s for every test on the merged code
(1 291 passed, 6 skipped).

### Before the merge, old full depth

The suite times below were **measured before the merge of `origin/main`** (full run of
2026-12-22/23 on an M1 Max, `--repeats 2 --warmup 1`, animations on). "Solver" is the
time of one run per case from the suites' `summary.json`, without mesh build, shader
compile or plots. They are kept as the only figures for full depth; nothing has run at
full depth on the merged code.

| Tier | Suites | Whole process, old full depth | One run per case, solver only |
| --- | --- | --- | --- |
| `smoke` | pytest `-m "not gpu"` | 58 s (915 passed, 15 skipped; measured on this branch, 2026-12-28) | n/a |
| `unit` | pytest, every test | 1 317 s and 1 566 s in two runs (1 088 passed); 821 s on the merged code (1 291 passed, 2026-12-28) | n/a |
| `analytical` | `dambreak` 35 s, `radial_dambreak` 56 s, `parabolic_bowl` 6 s, `open_boundary` 367 s, `swashes` 275 s, `rain_runoff` 900 s, `exact_solutions` unknown | 1 640 s without `exact_solutions` | `rain_runoff` 381 s for all cases, 98 s for the gated ones; `exact_solutions` about 24 s |
| `synthetic` | EA 1 556 s, EA 2 178 s, EA 3 61 s, EA 4 196 s, EA 5 669 s, EA 8A 705 s, EA 8B 923 s; `river_floodplain` and `network_stress` unknown | 3 288 s without the last two | EA 1 162 s, EA 5 204 s, 8A 158 s, 8B 204 s; `river_floodplain` 368 s at 20 m (10 m 763 s, 20 m second order 426 s); `network_stress` 50 to 115 s per QA network |
| `lab` | `coruna` 3 382 s (one test cut short; about 3 610 s whole), `liege` 2 596 s, `dambreak_building` 1 141 s, `coruna_network` 549 s (cut short; about 878 s of solver time) | about 8 200 s | `coruna` gated cases 129 s; `liege` 2 427 s |
| `field` | `merewether`, `malpasset`: never in a full run | unknown | `merewether` 34 s; `malpasset` 540 s |

Source: the inventory of 2026-12-28, which reads the full run's verdict file and the
suites' summaries.

### Tier assignments

| Tier | Suites |
| --- | --- |
| `analytical` | `dambreak`, `radial_dambreak`, `parabolic_bowl`, `exact_solutions`, `open_boundary`, `swashes`, `rain_runoff` |
| `synthetic` | `disconnected_water_body`, `floodplain_depressions`, `momentum_obstruction`, `flood_propagation`, `valley_flooding`, `urban_rain_source`, `urban_surcharge`, `river_floodplain`, `network_stress` |
| `lab` | `dambreak_building`, `coruna`, `coruna_network`, `liege` |
| `field` | `merewether`, `malpasset` |

Three suites sit between tiers and are placed by their gated or main evidence:

- `radial_dambreak` has no closed form; its reference is a fine axisymmetric solution of
  the same equations. It stays in `analytical` with the other idealised cases.
- `network_stress` mixes SWMM comparisons, an exact bore solution and laboratory heads
  (Kerger, Trajkovic), all report-only. It is in `synthetic`. It is also the only suite
  that needs no GPU.
- `dambreak_building` is in `lab` for EA Test 6A (the laboratory flume); its 6B half is
  the same flume scaled up twenty times and has no measurement.

### What standard depth leaves out

| Suite | `standard_args` | Left to full depth |
| --- | --- | --- |
| `coruna` | `--tests T01,T02,T03 --variants free --manning 0.016` | T07 to T09, the prescribed variant, Manning 0.012 and 0.02: 33 of 36 cases, none gated on accuracy |
| `rain_runoff` | `--cases plane_s1_i50,plane_s1_i100,plane_s1_i200` | the steep plane, the 1 m planes, the free outlet, the 0.002 slope and the V-catchment: 18 of 24 rows, all report-only |
| `liege` | `--first-measurements-only` | the laboratory's second measurement of a condition, the tests named `(P2)`: 20 of the 42 district tests, 19 of them gated |

`liege` is the one suite where standard depth leaves out gated rows. The 20 tests repeat
conditions that still run (same inflows and outlet depths, set a second time), and the
gates are unchanged, but they are judged on 21 gated tests instead of 40. A failure at
standard depth is a failure at full depth; a pass at standard depth would not prove a
pass at full depth. The harness run by hand still runs all 42. The repeat for
determinism is the first test, which is a first measurement, so it is unchanged, and
`summary.json` records `first_measurements_only` and the number of tests run. The
report's "cases passed" stays a dash for `liege`, whose rows carry no `passed`.

In every suite, standard depth also drops the repeat run, so the bit-identical repeat
check is not made (each harness passes it trivially with one run; `liege` always makes
its own repeat). No other suite is restricted: in the rest, every case carries a hard
gate.

## Lanes: suites that need no GPU run beside the others

Two GPU jobs at once stall this machine, so the suites that use the solver run one at a
time in registry order, as before. A suite declared `needs_gpu=False` runs beside them on
a worker thread, `--cpu-jobs` at a time (default 1). `--cpu-jobs 0` runs everything one
after another in registry order.

- **Which suites.** Every harness was read: 21 of the 22 import `inundation.workflow` or
  a module of `inundation.vulkan`, at the top or inside a function. `exact_solutions`
  builds `SWESolverGpuResidentBatch` directly, and `swashes` runs `SWEWorkflow`; both
  need the GPU. Only `network_stress` imports neither: it drives the float64 network
  reference in `inundation/network.py`.
- **How the declaration is guarded.** A test requires `needs_gpu` to equal "the harness
  source imports the workflow or a Vulkan module", for all 22. That is a check of the
  source and cannot see a call through a shared helper, so the runner also enforces it: a
  run without the GPU gets `inundation/bench/no_gpu` first on `PYTHONPATH`, and the
  `kp.py` there refuses the import of the Vulkan binding. The three solver modules import
  `kp` before anything else, so a suite declared wrongly ends with an error that names
  the declaration instead of opening a second device. The variable is inherited by
  processes the harness starts.
- **pytest smoke stays in the GPU lane.** Collecting the tests opens a device once in a
  subprocess (`vulkan_available` in `tests/unit/_fixtures.py`) to decide the
  `requires_vulkan` skips, and four test files import the solver modules at the top, so
  the level cannot run with the binding blocked. Beside a GPU suite it would open a
  second device, which is what the lane rule excludes, and it would save about a minute
  of 68. It runs first and alone in its lane, as before.
- **Console.** Each run prints one line when it starts and one when it ends, both with
  its name in front and whole (a lock), and says `no GPU` and `beside <runs>`. A harness's
  own output goes to its `run.log` only, as before.
- **Wall times under load.** `run.json` gains `beside`, the runs that were live at some
  time during this one, `needs_gpu`, and `invocation`. The overview, the section and
  `--list` put `beside <runs>` next to such a wall time. `invocations.json` in the output
  directory keeps, per invocation, its elapsed time and the wall time of each of its
  runs; the report and `--list` show the invocations that still have a run in the
  directory, elapsed time next to the sum.
- **Ctrl-C.** The runner stops the live children of both lanes, starts nothing more, and
  leaves the records of the runs that were live as `RUNNING`, which the report shows as
  `INTERRUPTED`; a run that had finished keeps its result, and one not yet started keeps
  its earlier folder. The invocation is left without an elapsed time.
- **A crash in one lane.** A harness that crashes is `ERROR` and the other lane goes on.
  When the runner itself raises for one run, that run is named, its record stays
  unfinished, the remaining runs of both lanes still run, and the exit code is 1.

`full_args` exists for one suite: `river_floodplain` gets `--dx 20,10 --schemes
fv1_heun,muscl_heun`, the three runs the EA Test 7 figures use. A second-order `--scheme`
given to the report replaces that `--schemes`.

## Provenance

`run.json` holds `name`, `kind` (suite or pytest), `tier`, `depth`, `argv`,
`started_utc`, `git_sha`, `git_dirty` (tracked files only), `platform`, `python`,
`status`, `exit_code`, `wall_s`, `skip_reason`, `datasets`, `needs_gpu`, `beside` and
`invocation`. `run.log` is stdout and stderr in the order they were printed, written as
the run goes (`PYTHONUNBUFFERED=1`).

States in the report:

| State | Meaning |
| --- | --- |
| `PASS`, `FAIL` | exit 0 or 1 with a `summary.json` |
| `SKIP` | the harness stopped for absent external data; the hint is stored as `skip_reason` |
| `ERROR` | any other end, including a crash that left no summary |
| `INTERRUPTED` | `run.json` still says `RUNNING`: the run never wrote its end |
| `RECORDED` | results without a `run.json`, from before provenance; shown with their summary and images |
| `NOT RUN` | no results in this directory |
| any other text | a status a newer runner wrote; the page shows it as written and lists the run under "needs attention" |

The page is one file with a navigation (tiers, then benchmarks with their status) and a
main pane that shows the overview or one benchmark. Its text is generated from
`run.json`, `run.log` and `summary.json`; the only fixed text is each suite's
description of its setup. Tables scroll inside their own box, except the
overview, which is shown whole, and the long ones are closed behind a line that says what they hold. The harnesses' plots and animations are
stored as text at the end of the file and given to the browser when their benchmark is
opened; an animation plays after its button is pressed. What the page shows of the
checks is in
[effort 72](../72-checks-and-explanations/plan.md#what-the-report-shows).

The overview table gives tier, status, depth, wall time, gated cases passed, commit and
date per suite, with a wall-time subtotal per tier. A commit is marked `dirty` when the
tree had uncommitted changes, and `older commit` when it differs from the commit of the
latest run in the directory. The headline verdict fails on `FAIL`, `ERROR` or
`INTERRUPTED` and does not count `NOT RUN` or `RECORDED`; it is `KNOWN FAILURES` when
nothing failed beyond explained, unchanged failures of a known cause.

"Cases passed" now counts only correctness rows with a true-or-false `passed` that are
not marked `gated: false`. Before, it divided by all rows, so passing suites showed 4/22
and `liege` 0/42; `liege` rows carry no `passed` and now show a dash.

### External datasets

Six datasets stay out of git (`benchmark_assets/_external/manifest.json`);
`just benchmark-data --all` downloads them. `just validate` stops before any run, with exit
code 2 and the command to use, when a selected suite's dataset is missing; `--list` prints
the same notice. The rest of this section is about `--allow-missing-data`. A suite whose
main input is absent stops and is shown as `SKIP`. Three suites instead run thinner and
still pass, which a status alone does not show:

| Suite | Dataset | Without it |
| --- | --- | --- |
| `dambreak_building` | `ea-test6a-lab` | the laboratory velocity rows are left out |
| `network_stress` | `swmm-qa` | the QA part is marked passed without running (528 s instead of 816 s in one such run) |
| `river_floodplain` | `ea-test6a-lab` (beside its own `ea-test7`) | the extent comparison is left out |

`SuiteSpec.datasets` names the manifest entries each harness reads; a test checks it
against the keys the harness source names. `run.json` records for every manifest entry
whether all its files were there, at their size, when the run started. The report puts `without <dataset>`
beside the status of a run that lacked one of its suite's datasets, in the overview and in
the section, and `--list` appends the same to the last run. A record from before this
field says that presence was not recorded. The verdict does not change.

A git worktree has an empty `benchmark_assets/_external/`, so `just validate`
stops there until the datasets are linked from the main checkout (see AGENTS.md).

### Results reused from an output folder

Emptying the folder before a run removes two ways an older result could be reported:

- `liege` keeps each finished job in `meshes/<job>.json` and reuses it. The name holds the
  case and options but not the code version.
- `coruna` runs each test in a child process and reads `<test>/summary.json` afterwards.
  It takes a missing file as an aborted run, so a child that crashed over an older file
  would have been reported with that file's numbers.

No other registered harness reads solver results back from its output folder. Most write
the mesh they generate there (`*.parquet`, the `meshes/` of `open_boundary`, the `work/`
of `river_floodplain`), and some skip writing it when the file exists; a mesh is an input
and is rebuilt after the folder is emptied.

## Animations at both depths, and what they cost

The owner on 2026-12-28: "I want reports to be as full as possible regardless of level."
The depth now decides only which simulations run (repeats, warm-up, which cases, extra
resolutions). What is drawn from them is the same at both depths: `suite_command` passes
each suite's `gif_args` unless `--no-gif` is given. The harness flags were checked one by
one: `--gif` (and `--gif-2d` of the radial dam break) are the only flags that gate a
drawing; every PNG is written without a flag. `liege` accepts `--gif` and draws nothing
for it, and the eight suites without a `--gif` flag have no animation to make.

Standard depth could not afford this while an animation cost as much as a simulation.
`save_depth_gif` redrew every mesh cell as a polygon for every frame. It now draws the
figure once (axes, labels, colour bars), finds once which cell each pixel of the axes
belongs to (`rasterise_cells`), and writes each frame as a lookup of the cells' colours
through that array (`write_depth_gif`); the title is written with Pillow in the font and
place of the axes title, and all frames share one colour table. `save_raster_depth_gif`
(Malpasset, EA Test 7) uses the same writer: hillshade, contours and markers are drawn
once and the markers stay on top of the water. So does the animation of the dam break
past a building (`_save_gif` in its harness), which redrew one image per frame.

Measured on the CPU, M1 Max, 2026-12-28, one animation each, old code against new:

| Animation | Before | After | File before | File after |
| --- | --- | --- | --- | --- |
| EA Test 8A mesh (95 719 cells), synthetic depths, 150 frames given, 600 × 500 px | 103.2 s | 1.3 s | 3.51 MB, 150 frames | 2.14 MB, 120 frames |
| `save_raster_depth_gif`, synthetic grid of 900 × 450 cells with contours and markers, 160 frames given | 39.5 s, 1200 × 600 px | 1.9 s, 900 × 450 px | 4.20 MB, 160 frames | 2.58 MB, 120 frames |

Two caps keep the files small, since the report embeds them: at most 120 frames
(`GIF_MAX_FRAMES`, thinned evenly, first and last kept; 10 s at 12 frames per second) and
at most 900 px on the longer side (`GIF_MAX_SIDE_PX`; the mesh animations are 600 × 500
as before, the raster ones were 1200 px). An animation shaped like the old one of the dam
break past a building (one image per frame, 150 frames, 1200 × 360 px) took 16.4 s with
random data; that harness writes four, and was not timed before and after on its own
data. The animations of the 1D dam break, the radial profile and `save_profile_gif`
are unchanged: they redraw a few lines per frame, not a mesh. The shared colour table
has 256 entries, so a marker's colour can come out slightly darker than drawn.

One real run on the GPU, 2026-12-28, EA Test 8A (`urban_rain_source`) at standard depth
through the runner: 166.3 s with its two animations (120 frames, 600 × 500 px, 2.7 and
2.8 MB), against 169.1 s without any animation in the run of the same evening. The
checks came out as in that run (42 of 44).

## A run that ends in time: `--until`

`--until HH:MM` is the next time the local clock shows HH:MM (today, or tomorrow when
that time is already past).

- **Expected duration** of a run (`expected_durations`): its newest complete run (passed,
  failed or skipped) at the same depth, from its `run.json` or from `invocations.json`;
  without one, the newest at the other depth times 3 for full from standard (one warm-up
  and two repeats against one run) or times 0.5 for standard from full; without any,
  900 s. A stalled, crashed or interrupted run is not a time. `invocations.json` now
  keeps the depth and the status of each run for this.
- **Not started**: a run whose expected end would pass the time is not started; the
  runner goes on to the next one, which may fit. It is named on the console and in the
  final lines as `not started: would not finish before HH:MM`, and kept in
  `invocations.json` under `not_started` with that reason. Its folder is not touched, so
  the report still shows its earlier run.
- **At the time** the live runs of both lanes are stopped as a Ctrl-C stops them (their
  records stay `RUNNING`, shown as `INTERRUPTED`), nothing more starts (`not started: the
  run was stopped at HH:MM`), the report is rendered and the exit code is 1.
- `--list --until HH:MM` prints the plan after the listing: each selected run's expected
  time and its source, its window in its lane, and the estimated end. A real run prints
  the same plan before it starts. The plan assumes no stall.

## Device stall: `STALLED` and retries

The error "GPU-resident run made no time progress ...: the device no longer runs
submitted work" ([effort 66](../66-gpu-device-stall/results.md)) is now
`DeviceStalledError`, and where it is raised the solver writes a marker into the file
the environment variable `INUNDATION_DEVICE_STALL_FILE` names. The runner sets the
variable to `device-stall.json` in the run's folder, so the log is not parsed, and a
harness that starts child processes (`liege`) passes it on.

- A run that ends non-zero with the marker is `STALLED`, not `ERROR`. A `summary.json`
  it still wrote is moved to `summary.stalled.json`: a stalled run has no result.
- It is run again `--stall-retries` times (default 2), each time after `--stall-pause`
  seconds (default 60) and only once the rest of the GPU lane is through, in rounds.
  With `--until`, a retry that would pass the time is not made.
- `run.json` keeps every attempt under `attempts` (number, start, wall time, exit code,
  status), and the log of each earlier attempt as `run.attempt-<n>.log`.
- A run that still stalls is `STALLED` with no result; the folder was emptied for the
  attempt, so no older result can stand in. `STALLED` fails the invocation.

From effort 66 only one measure is documented as effective, and the runner already had
it: a new device recovers (20 of 20), and every benchmark and every retry is a new
process and so a new device. Not applied, because effort 66 measured them as no fix or
did not measure them: shorter submits (10 steps helped, 50 did not), and a pause between
benchmarks (a run six minutes after the last GPU job stalled after 20 s). The pause
before a retry is not claimed to prevent a stall; it only keeps the retry from following
the stall at once.

## Checked

- On a GPU: the standard-depth run above, 21 suites through the runner, with statuses and
  skip reasons as expected, and the run of `liege` beside `network_stress`. The rest of
  this list needed no GPU.
- A Ctrl-C at the terminal during `--suites network_stress`: the process ended, no child
  was left, `run.json` stayed `RUNNING` and the invocation without an elapsed time.
- `network_stress --parts kerger,trajkovic` and then the whole suite with the Vulkan
  binding blocked: both pass, so the suite never imports it.
- Lanes, in `tests/unit/test_bench_report.py` with stubbed tasks and stubbed harnesses:
  GPU tasks in order and never two at once, no more CPU tasks live than `--cpu-jobs`
  (1, 2, 3), `--cpu-jobs 0`, a harness crash and a runner failure in either lane, Ctrl-C
  with both lanes live (records, the queued run untouched, a real child process ended),
  the `beside` marks, `invocations.json`, and the declaration against the harness
  imports.
- `tests/unit/test_bench_liege.py`: the option against the data, in all three layouts.
- `pytest -m "not gpu"` after these changes: 1 045 passed, 6 skipped, 67 s.

- 150 tests in `tests/unit/test_bench_report.py`: selection, the command of every suite
  at both depths, every suite's parser accepting that command with `--scheme` or
  `--schemes`, `--flux` and `--cfl` (the suite is stopped at argument parsing),
  `run.json` round trip, rendering a directory with run, not-run, pre-provenance,
  interrupted and older-commit suites, a crash in a folder that held an old summary,
  `--render-only`, `--list`, and the `gpu` marker.
- `python -m inundation.bench.report --tiers smoke` into a scratch directory: 74.8 s,
  `run.json`, `run.log` and `report.html` written.
- The output directory of the last full run, which has no `run.json`, renders with 21
  suites `RECORDED` and `network_stress` `NOT RUN`; nothing in it was changed.

- 2026-12-28, the additions above: `tests/unit/test_bench_report.py` (the expected
  times, the plan, runs not started for time, the stop at the time with both lanes live,
  the order and records of stall retries, a run that stalls to the end) and
  `tests/unit/test_bench_animation.py` (frame count, size, the colour of a pixel of a
  known cell), all with stubs and without a device. `tests/unit/test_bench_dambreak_building.py` has
  the same for the building animation. One GPU run of `urban_rain_source` through the
  runner with `--until` (see above): the plan was printed, `run.json` holds one attempt,
  `invocations.json` the depth, the status and the time, and no stall marker was left.

## Not done

- No real device stall has been met by the new runner: the marker, `STALLED` and the
  retries are tested with stubs and with a child process that calls
  `note_device_stall`, not with a stalled device.
- `--until` has stopped stub runs only, not a live GPU suite.
- The report's HTML does not yet show `attempts` or `not_started`; they are in
  `run.json` and `invocations.json`. `STALLED` appears as a status.

- Nothing has run at full depth through the new runner; `liege` has run only with its
  first measurements, and only beside `network_stress`, so its time alone is not known.
- The whole default selection has not run as one invocation with the two lanes: the
  68 minutes are a sum, and only `liege` has been timed with `network_stress` beside it.
  How much the other GPU suites slow down under that load is not measured.
- `--cpu-jobs` above 1 has only been run with stubs; one suite needs no GPU today.
- A Ctrl-C was tried with the suite without a GPU alone, not with a GPU suite live.
- A report process that is killed outright (SIGKILL, or SIGTERM without a terminal)
  stops nothing: its children run on, as they did before the lanes.
- `just test-quick` has not been timed as a whole run.
- The record has no GPU or driver name, and for the external datasets only presence, not
  their checksums.
- "Older commit" compares commits only. Nothing records which code or data a result
  depends on, so an older result is not known to be invalid.
- The figures that need extra runs stay outside the runner: the rain plane at `--refine
  2` and `4`, the Liège split diagnostics, and the network `--parts spikes` sweep.
- Harnesses still cannot redraw their figures without the solver, and there is no shared
  `summary.json` writer.
- A thinner run is flagged in the report, not refused: the harnesses still pass without
  the optional datasets.
