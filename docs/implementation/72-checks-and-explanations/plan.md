# 72 — Checks and explanations — Plan

**Status: done for all 22 benchmarks, see [results.md](results.md).** This is also the guide for moving a benchmark to checks.
Decision:
[every comparison is a check](../../planning/decisions.md#every-comparison-with-a-reference-is-a-check-and-a-known-failure-is-explained-not-hidden).

## Why

An audit of the 22 benchmarks (2026-12-28) found that of 185 runs, 54 could not fail at
all and 47 could fail only on internal health. Comparisons with other packages and with
measurements were computed and printed but never judged, by a rule of 2026-12-22 that has
no written reason. Four benchmarks failed permanently for known reasons, so a new failure
in them could not be seen.

The owner's decision, 2026-12-28: "I don't want to create false presentation. I'd rather
allow writing something like justification or explanation to a failing testcase and still
have it as failed. This way we can work it out with the team instead of looking for
things like disabled tests without any comment."

## The rule

1. **Every comparison with a reference is a check that passes or fails.** A reference is
   an exact solution, other packages' range, a laboratory or field measurement. If the
   solver is outside, the check fails and the benchmark does not pass. Nothing is made to pass by
   loosening, disabling, or counting a known failure as a pass.
2. **A failing check can carry a written explanation**: what is wrong, why (the cause if
   known, or plainly "cause not investigated"), where it is documented, the value when
   the explanation was written, the date. It is written in the harness, as an argument of
   the check it belongs to. The check still fails. The report shows the explanation
   beside the failure.
3. **The report keeps three kinds of failure apart**: explained and unchanged since the
   explanation was written; explained, but the value has moved since, in either
   direction, by more than a stated tolerance; without explanation. The last two need
   attention, and so does an explanation that does not establish the cause
   (`cause_known=False`). Any of these makes the benchmark FAIL and the report's exit
   code 1. A benchmark whose failures are all explained, unchanged and of a known cause
   is **KNOWN FAILURES**, with exit code 0; it is never shown as PASS and its failed
   checks still count as failed
   ([decision](../../planning/decisions.md#a-benchmark-whose-failures-are-all-explained-is-known-failures-not-fail)).
4. **An explanation on a check that passes is stale**, and shown as such, so
   explanations do not rot.
5. **A comparison may be left without a verdict only with a written reason** that the
   reference cannot judge the solver, for example that the measured rise is smaller than
   the survey's accuracy. It is then shown as context, with the reason. There is no third
   state: the shared code raises for a comparison without a verdict and without a reason.
6. **Health checks decide the verdict in every run of every benchmark**: finite values,
   no negative depth, volume balance, and identical repeats when more than one run was
   made. With one run the repeat row says "not checked", not passed.
7. **A limit is never chosen because today's value passes it.** It comes from the
   reference: its stated uncertainty, the spread of published models, an existing
   documented band. The basis of each limit is written beside it. If the honest limit
   fails today, it fails, with or without an explanation.

Do not invent an explanation. Write one only where a document or the code already
records the cause; otherwise leave the failure without one. That is the correct signal.

## The shared code

All of it is in `inundation/bench/common.py`, under "Checks, context comparisons and
explanations". A harness does not need to change `common.py` or `report.py`.

| To state | Use |
| --- | --- |
| a value inside a range | `check_range(id, quantity, value, low, high, basis=...)`; one of the two bounds may be `None` |
| an error no larger than a limit | `check_limit(id, quantity, value, limit, basis=...)` |
| a value within a tolerance of a measured or exact one | `check_near(id, quantity, value, reference, tolerance, basis=..., reference_name=...)` |
| a yes-or-no condition | `check_true(id, quantity, ok, basis=...)` |
| a value against a row of a band file | `band_check(band, value, run=...)`; the range is the band widened by its uncertainty |
| the health of one run | `health_checks(run, finite=..., min_depth_m=..., repeats=..., repeats_identical=..., volume_error=..., volume_limit=..., volume_basis=...)` |
| a comparison that cannot be judged | `context(id, quantity, value, reason=...)` or `band_context(band, value, reason=...)` |
| the explanation of a failure | `explained=Explanation(...)` on any of the checks above; for `health_checks`, `explained={"volume_balance": Explanation(...)}` |
| the verdict and the `summary.json` block | `checks_summary(benchmark, items)` |
| the same from several processes | `merge_check_blocks(benchmark, blocks)` |
| the lines to print | `format_checks(block)` |

Facts worth knowing:

- The constructors compute `passed`. A value that is not finite is stored as no value and
  fails. `basis` is mandatory and so is a limit; a `Check` made by hand with a `passed`
  that does not follow from its value raises.
- An **id** has no spaces, is unique in the benchmark and stable across runs. A check
  that belongs to one run of several starts with that run's label:
  `dx20-K30/A/arrival_s`. `band_check` builds `run/point/quantity` itself.
- `checks_summary` takes `Check`, `Context` and `NotChecked` and raises for anything
  else, for a repeated id, and for a benchmark without a single check.
- `Context` raises without a reason. The functions that wrote a band row without a
  verdict (`band_row`, `report_only_summary`) are gone; `band_placement` only says where
  a value sits in a band, for `band_check` and `band_context`.
- `health_checks` returns a `NotChecked` row for the repeats when one run was made. A
  harness that truly cannot compute a volume balance passes `volume_error=None` and
  says why in `volume_not_checked`.
- The harness's exit code is 0 only when the block's `passed` is true; the report derives
  KNOWN FAILURES from the block, and `run.json` keeps the harness's `FAIL`. Write the block under
  `"checks"` in `summary.json`, and set the top-level `"passed"` from it.
- Rows of `correctness` no longer carry `passed` or `gated`; they are numbers only.

### An explanation

```python
Explanation(
    what="...",                 # what is wrong, in a sentence a reader of the report understands
    why="...",                  # the recorded cause, or "cause not investigated"
    documented_in="docs/implementation/NN-name/results.md#heading",
    value_when_written=225.0,   # the check's value on that day; None for "no value"
    written_on="2026-12-28",
    tolerance=2.0,              # optional, in the value's unit
    cause_known=False,          # when `why` does not establish the cause; default True
)
```

- Every field is checked when the explanation is made: none may be empty, the date must
  be a date, and the path must exist in the repository. A wrong one stops the harness
  and the unit test that builds its checks.
- **Moved** means `|value − value_when_written| > tolerance`. Without a `tolerance` it
  is 1 % of `value_when_written` (`MOVED_RTOL`). A check without a value, or a yes-or-no
  check, has moved when it is no longer the same.
- **`cause_known=False`** goes on every explanation whose `why` says the cause was not
  investigated or names candidates that cannot be told apart. The benchmark then stays
  FAIL. An explanation in a result from before this field counts as a known cause.
- One cause that fails several checks is written once and given each check's own value
  with `.at(value)`.
- When a check that carries an explanation passes, the block flags it
  `stale_explanation` and the report lists it. Remove the explanation then.
- The explanation sits where the check is declared, so a reader of the harness sees the
  check, its limit, the basis of the limit and the explanation together, and a diff of
  the harness is the review. There is no separate file of explanations.

### Worked example: A Coruña, a laboratory

`inundation/bench/coruna.py`, `_inlet_checks`. Each inlet's time to half rise is checked
against the measured time; the limit and its basis were fixed before any run:

```python
check_near(
    f"{label}/inlet{inlet}/rise_time_s",
    f"{test.name} inlet {inlet}: time to half of the steady rise",
    float(model.t_rise_s[k]),
    float(measured.t_rise_s[k]),
    GATE_TIME_S,
    basis=timing_basis,          # "±15 s of the measured time: the rain start is known to ..."
    reference_name="laboratory",
    run=label,                   # "T01-free-n0.016"
    unit="s",
    explained=EXPLAINED_RISE.get((test.name, inlet)),
)
```

The checks are made in a loop over the inlets, so the two explanations of test T01 stand
directly above the function, keyed by test and inlet:

```python
EARLY_RISE = Explanation(
    what="At 30 mm/h the inlet reaches half of its steady flow more than 15 s before the "
    "measured inlet (inlet 3: 24 s early, inlet 4: 17 s early).",
    why="The model has no initial losses: ...",
    documented_in="docs/implementation/61-coruna-network/results.md#inlets",
    value_when_written=175.0,
    written_on="2026-12-28",
    tolerance=1.0,  # the times are whole seconds
)
EXPLAINED_RISE = {("T01", 3): EARLY_RISE, ("T01", 4): EARLY_RISE.at(176.0)}
```

The gauge depths cannot be judged, and say why:

```python
context(
    f"{label}/gauges/median_rise_ratio",
    f"{test.name} gauges: depth rise, model over measured, median of gauges 2 to 8",
    value,
    reason=GAUGE_REASON,  # "the measured depth rises are 1.4 to 5.2 mm, below the lidar DEM's ..."
    run=label,
    reference=1.0,
    reference_name="laboratory",
)
```

### Worked example: Malpasset, a field case with a band file

`inundation/bench/malpasset.py`, `run_checks`. The transformer rows of `bands.csv` become
checks as they are; the basis names what the band is:

```python
band_check(
    band,
    value,
    run=label,                   # "dx20-K30"
    basis=f"{band.figure} ({band.page}): published depth-averaged models "
    "with one uncalibrated roughness; fixed before the first run",
)
```

The peak level at a single mark stays context, and the runs that are not the judged
setup are context as a whole:

```python
band_context(band, value, reason=SINGLE_POINT_REASON, run=label)
band_context(band, value, reason=sensitivity, run=label)   # 10 m grid, Strickler 40
```

The health checks of each run, with the limit the plan of effort 69 fixed:

```python
health_checks(
    label,
    finite=bool(scored["finite"]),
    min_depth_m=float(scored["min_depth_m"]),
    repeats=repeats,
    repeats_identical=repeats_identical,   # None when one run was made
    volume_error=float(scored["volume_balance_rel"]),
    volume_limit=GATE_VOLUME_REL,
    volume_basis="1e-5 of the initial volume, fixed in the plan before the first run: "
    "the domain is closed and has no source",
)
```

At the end of `main`:

```python
checks = checks_summary(BENCHMARK, items)
summary["checks"] = checks
summary["passed"] = checks["passed"]
print("\n".join(format_checks(checks)))
return 0 if summary["passed"] else 1
```

## The rule for limits

- Take the limit from the reference, in this order of preference: an uncertainty the
  reference states; the spread of the published models or packages; a band a plan of
  this repository fixed before a run.
- Write the basis in the `basis` argument. Say where the number comes from and whether
  it was fixed before the run.
- Do not look at today's value to choose the limit. "Within 10 %, because it is 3 % now"
  is not a basis.
- If the reference gives nothing to take a limit from, the comparison is context, and
  the reason says exactly that.
- If the honest limit fails today, leave it failing. Add an explanation only when the
  cause is already written down somewhere.
- A regression limit ("not worse than today") is not a check against a reference. The
  moved test of an explanation does that job for a documented failure.

## Moving a benchmark: the steps

1. List every comparison the harness computes. Each becomes a check, or context with its
   reason.
2. Build the items in a function that takes a run's numbers and no solver object, so a
   unit test can call it.
3. Add `health_checks` for every run the harness makes.
4. Give every band row to `band_check` or `band_context`, and the items to
   `checks_summary`. `band_rows(items)` gives the rows `format_band_rows` and
   `run_band_comparison` take.
5. Write the explanations the documents support, at the checks.
6. Add a unit test without a GPU that builds the checks from recorded or made-up values
   and asserts which fail and in which state. A check list cannot be read from a harness
   without a run's values, so this test is also what validates the explanations.
7. Update the harness's `.md` and its row in the ledger.

## What the report shows

`inundation/bench/report.py` runs the suites; `inundation/bench/report_view.py` turns the
output directory into the page and `inundation/bench/report_figures.py` draws the
figures. Nothing in the page's text is per benchmark, and no sentence states a result
that is not computed from the files.

- Top: what ran (commit, dates, machine, depth, time), the checks counted by state
  (passed; failed explained and unchanged; failed explained but moved; failed without
  explanation; context; not checked), then what needs attention, one line per item in
  words built from the check's own fields: runs that did not finish or carry a status
  the page does not know, failures without explanation, moved failures, stale
  explanations, runs on another commit or without a dataset, results without a check
  list. Then one row per benchmark with a bar of its checks.
- Each benchmark, in this order: its description, the verdict and counts, figures from
  its own numbers, a chart of every check (a row per run and point, a column per
  quantity, each cell scaled to that check's own limit, the mark's shape and colour
  giving the state), the harness's plots and animations, the failed checks in words
  (grouped by explanation: without one first, then moved, then explained), and closed
  below that the passed checks, the context comparisons with their reasons, what was
  not checked, the harness's tables, the run details and the log.
- A check row that carries a `band` (from `band_check` or `band_context`) is also drawn
  per quantity in its own units: each point's allowed range and the runs' values,
  as differences from the reference.
- `--list` and the runner's final lines carry the same counts, and `run.json` stores
  them under `checks`.
- A result folder without the block still renders, says it has no check list, and its
  old band rows are drawn as not judged.

## Out of scope here

Any change to the solver.
