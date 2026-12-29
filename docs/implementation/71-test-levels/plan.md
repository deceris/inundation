# 71 — Test and validation levels — Plan

**Status: done, see [results.md](results.md).** The last full run of
`python -m inundation.bench.report` took 218 minutes for the unit tests and 17 suites, and
22 suites are registered now. The report could only be run whole: a run of one suite
overwrote `report.html` with that suite alone, exit codes, wall times and logs lived only
in memory, and nothing recorded which commit a result came from.

## Goals

1. The validation report is a reproducible part of the test framework.
2. There are levels to choose from, so one runs as much as one needs.
3. The cost of a level is visible before it is paid.
4. One suite can be refreshed without re-running the rest.

## Design

### pytest levels

- Markers `gpu` and `slow` are registered in `pyproject.toml`.
- `tests/unit/conftest.py` puts `gpu` on every test that carries the `requires_vulkan`
  skip of `tests/unit/_fixtures.py`, by comparing the mark itself, so no test file marks
  itself and the file name does not matter.
- `just test-smoke` is `pytest -m "not gpu"`. `just test` is unchanged.
- `slow` is applied from per-test durations of a GPU run: a threshold chosen so that
  `pytest -m "not slow"` (`just test-quick`) takes 3 to 4 minutes and every test file keeps
  a test. The slow tests carry the marker in their own files: `@pytest.mark.slow` on a test,
  `pytest.param(..., marks=pytest.mark.slow)` on a single case.

### Two independent choices in `inundation/bench/report.py`

- **Tier**, a field of `SuiteSpec`: what kind of evidence a suite gives.
  `analytical` (an exact or converged reference solution), `synthetic` (a designed test
  without a measurement: the EA tests against other packages or a numerical reference),
  `lab` (laboratory measurements), `field` (a real flood). The unit tests are selected the
  same way through two pseudo-tiers, `smoke` (`-m "not gpu"`) and `unit` (every test).
- **Depth**, `--depth standard|full`:
    - `standard`: `--repeats 1 --warmup 0`, and per-suite `standard_args` that keep a
      suite to its gated cases where its report-only cases dominate the cost. No duration
      or resolution changes, because the gates are tied to the published setups.
    - `full`: `--repeats 2 --warmup 1`, all cases, plus per-suite `full_args` for runs
      the validation figures need beyond a harness's defaults.
    - `--repeats` and `--warmup` override the depth.
    - The depth decides only which simulations run. Every plot and animation a harness
      can draw from them is made at both depths; `--no-gif` leaves the animations out.
      (Until 2026-12-28 standard depth had no animations; see
      [the decision](../../planning/decisions.md#the-report-is-as-full-as-possible-at-every-depth-animations-are-drawn-at-standard-depth-too).)

Selection is `--tiers a,b` and `--suites x,y`, the union when both are given. `--list`
prints tiers, suites, each command at the chosen depth, and the wall time and date of the
last recorded run, and runs nothing.

### Run and render separated

- Each run, of a suite or of a pytest level, empties its own folder and writes `run.json`
  and `run.log` there. `run.json` is written with status `RUNNING` before the process
  starts and again when it ends.
- `report.html` is rendered from the output directory alone. Every registered suite
  appears; one without a `run.json` is `NOT RUN`, or `RECORDED` when the folder holds
  results from before `run.json` existed.
- `--render-only` rebuilds the page and runs nothing.

### Lanes

Added after the first measurements. The suites that use the solver hold the GPU one at a
time; a suite declared `needs_gpu=False` runs beside them, `--cpu-jobs` at a time. Each
record names the runs it overlapped, and each invocation keeps its elapsed time. See
[results.md](results.md#lanes-suites-that-need-no-gpu-run-beside-the-others).

## Out of scope

Bringing the hand-built validation report into the repository, a shared `summary.json`
writer, and any change to a harness's physics or gates.
