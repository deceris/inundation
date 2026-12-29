"""The rendering half of the validation report: an output directory to one HTML file.

``inundation.bench.report`` runs the suites and writes their folders; this module only
reads what those folders hold (``run.json``, ``run.log``, ``summary.json`` with its
``checks`` block, images) and never runs anything.

Every sentence of the page that states a result is built from those files. The only
fixed text is each suite's description of its setup (``SuiteSpec.description``), the
names of the tiers and the legends. A status this module does not know (a newer runner
may write one) is shown as it is written, and counts as something to look at.

The page is one file. A navigation on the left lists the tiers and their benchmarks; the
main pane shows the overview or one benchmark. Images are kept as text at the end of the
file and are given to the browser only when their benchmark is opened, so the file opens
quickly whatever it weighs; an animation plays only after its button is pressed.
"""

from __future__ import annotations

import base64
import html
import io
import math
import shlex
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast

from inundation.bench import report_figures
from inundation.bench.common import checks_line, format_limit, format_value
from inundation.bench.external_data import RECIPE
from inundation.bench.report import (
    KNOWN_FAILURES,
    NOT_RUN,
    RECORDED,
    TIERS,
    Invocation,
    PytestResult,
    RunRecord,
    SuiteResult,
    SuiteSpec,
    absent_datasets,
    current_invocations,
    needs_attention,
    newest_commit,
    total_counts,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

# Statuses that are not a problem of the run they describe. Anything else, including a
# status this module has never seen, is listed under "needs attention".
QUIET_STATUSES = ("PASS", KNOWN_FAILURES, "SKIP", NOT_RUN, RECORDED)
_STATUS_CLASS = {
    "PASS": "pass",
    KNOWN_FAILURES: "known",
    "FAIL": "fail",
    "ERROR": "error",
    "INTERRUPTED": "interrupted",
    "STALLED": "error",
    "SKIP": "skip",
    NOT_RUN: "not-run",
    RECORDED: "recorded",
}
# What kind of evidence a tier is: a description of the registry, not of a result.
TIER_WORDS = {
    "analytical": "Analytical: against exact solutions",
    "synthetic": "Synthetic: against other packages",
    "lab": "Laboratory: against measurements",
    "field": "Field: against surveyed events",
}
# The states a drawn comparison can be in, in the order they need a reader's eye.
STATE_ORDER = ("unexplained", "moved", "explained", "passed", "context")
STATE_LABEL = {
    "passed": "passed",
    "explained": "failed, explained, unchanged",
    "moved": "failed, explained, but moved since",
    "unexplained": "failed, no explanation",
    "context": "context, not judged",
}

_COLUMN_DESCRIPTIONS = {
    "suite": "Benchmark suite name.",
    "tier": "Kind of evidence: analytical, synthetic, lab or field; smoke and unit are pytest levels.",
    "status": "Verdict of the last recorded run; KNOWN FAILURES when checks failed and every one is explained, unchanged and of a known cause; NOT RUN without one, RECORDED for results from before run.json existed. 'without' names external datasets the suite reads that were absent, so the run covers less.",
    "depth": "standard: one run per case, no animations, a subset of the cases; full: repeats, warmup, animations, all cases.",
    "wall s": "Elapsed wall-clock time of the last recorded run, in seconds. 'beside' names the runs that were live at the same time: the time was measured under their load and is not the time of the run alone.",
    "invocation": "Start of one call of the report that ran something, UTC.",
    "runs": "Runs the invocation made, and how many of them are still the ones shown here.",
    "cpu jobs": "How many runs that need no GPU could be live beside the GPU suites (--cpu-jobs); 0 is one run after another.",
    "elapsed s": "Wall-clock time of the whole invocation, in seconds.",
    "sum of run times s": "Sum of the wall times of the invocation's runs; larger than the elapsed time when runs overlapped.",
    "checks": "Checks passed out of the checks made: every comparison with a reference, and the health checks of every run. Failed ones are split into explained (a written explanation, value unchanged since), moved (explained, but the value has changed since) and unexplained; moved and unexplained need attention. Stale: an explanation on a check that passes. A suite without a check list has not been moved to checks yet, or its results are older.",
    "check": "Id of the check, stable across runs; it starts with the run it belongs to.",
    "limit": "The range or bound the value must keep.",
    "basis": "Where the limit comes from: the reference's uncertainty, the spread of published models, a documented band.",
    "state": "passed, or for a failed check: explained and unchanged, explained but moved, or no explanation. Moved, unexplained and explained without a known cause make the benchmark FAIL; otherwise it is KNOWN FAILURES.",
    "explanation": "What a person wrote where the check is declared: what is wrong, why, where it is documented, and the value on the day it was written.",
    "reason": "Why the reference cannot judge the solver here, or why the check was not made.",
    "value": "The run's value.",
    "kind": "reference: a comparison with a reference; health: finite, no negative depth, volume balance, identical repeats.",
    "result": "Whether the check passed.",
    "commit": "Commit the run was made on; marked when the tree had uncommitted changes or a later run here used another commit.",
    "date": "Start of the run, UTC.",
    "gate": "Named acceptance gate evaluated by the benchmark.",
    "threshold": "Acceptance limit or target for the gate.",
    "passed": "Whether this reported check passed.",
    "case": "Benchmark scenario or sub-case.",
    "quantity": "What is compared between first-order and second-order runs.",
    "reference": "The value or range the quantity is compared with, and its source.",
    "first_order": "Result of the first-order run.",
    "second_order": "Result of the second-order run (muscl_heun or muscl_hancock).",
    "closer": "Which order lies nearer the reference, or inside its range.",
    "backend": "Solver backend used for the run.",
    "repeats": "Number of timed solver repeats used for the performance summary.",
    "median_wall_s": "Median elapsed wall-clock time across timed repeats, in seconds.",
    "steps_total": "Total solver time steps completed by the timed run.",
    "steps_per_s": "Solver time steps completed per second of wall-clock time.",
    "cell_steps_per_s": "Cell updates completed per second of wall-clock time.",
    "deterministic": "Whether repeated runs produced identical benchmark results.",
    "determinism_detail": "Explanation of the repeated-run determinism comparison.",
    "l1_rel": "Relative L1 error against the analytical or reference solution.",
    "l2_rel": "Relative L2 error against the analytical or reference solution.",
    "front_rel_err": "Relative error in detected wet/bore-front position against the analytical/reference front.",
    "scheme": "Space and time scheme the run used (WorkflowConfig.scheme).",
    "tip_volume_rel": "Ritter: water beyond the analytical 0.1 h_up contour, numerical against exact, signed relative difference.",
    "tip_volume_err": "Ritter: absolute value of tip_volume_rel; the gated tip metric.",
    "contour_lag_rel": "Ritter: lag of the numerical 0.01 h_up contour behind the analytical one, over the travel 2 c0 t.",
    "isotropy_spread": "Relative spread of radial-front radii across angular sectors.",
    "volume_drift_rel": "Relative change in conserved water volume over the run.",
    "min_depth_m": "Minimum simulated water depth, in metres.",
    "h_final_finite": "Whether all final water-depth values are finite.",
    "fail_reasons": "Reasons the benchmark gates failed, if any.",
    "ponded_count": "Number of depressions retaining ponded water above their sills.",
    "max_above_sill_m": "Maximum water depth above a depression sill, in metres.",
    "full_basin_count": "Number of depressions filled to their measured basin capacity.",
    "full_basin_capacity_rel": "Relative capacity error for depressions classified as full.",
    "ponded_storage_frac": "Fraction of injected volume retained in pond storage.",
    "far_column_max_depth_m": "Maximum water depth in the far column away from the inflow, in metres.",
    "point_depths_m": "Water depths at the configured depression probe points, in metres.",
    "sill_depths_m": "Water depths at the configured depression sill points, in metres.",
    "crest_z_m": "Obstruction crest elevation, in metres.",
    "point1_depth_m": "Water depth at the first obstruction probe point, in metres.",
    "point1_wse_m": "Water-surface elevation at the first obstruction probe point, in metres.",
    "crest_depth_m": "Water depth at the obstruction crest, in metres.",
    "point2_depth_m": "Second depression depth whose ponding is the momentum-over-crest signature, in metres.",
    "point2_wse_m": "Water-surface elevation at the second obstruction probe point, in metres.",
    "control_point2_depth_m": "Water depth at the dry control point corresponding to the second probe, in metres.",
    "left_ponded": "Whether the left obstruction-side depression is ponded.",
    "ponds_disconnected": "Whether the two obstruction-side ponds remain hydraulically disconnected.",
    "point2_risen": "Whether the second obstruction probe shows the expected risen water level.",
    "control_dry": "Whether the obstruction control point remains dry.",
    "volume_final_m3": "Final simulated water volume, in cubic metres.",
    "volume_injected_m3": "Water volume injected by the propagation source, in cubic metres.",
    "gauge_radii_m": "Radial distances of the propagation gauges from the source, in metres.",
    "arrival_s": "Simulated arrival times at the propagation gauges, in seconds.",
    "arrival_ref_s": "Reference radial arrival times at the propagation gauges, in seconds.",
    "max_arrival_err_rel": "Maximum relative gauge-arrival-time error against the axisymmetric radial reference.",
    "probe_depth_m": "Simulated water depths at propagation probes, in metres.",
    "probe_depth_ref_m": "Reference water depths at propagation probes, in metres.",
    "depth_l1_rel": "Relative L1 error of propagation-probe depths against the reference.",
    "probe_speed_ms": "Simulated propagation speeds at probes, in metres per second.",
    "probe_speed_ref_ms": "Reference propagation speeds at probes, in metres per second.",
    "speed_l1_rel": "Relative L1 error of propagation-probe speeds against the reference.",
    "isotropy_excess_m": "Excess radial-front spread beyond the reference isotropy, in metres.",
    "solver_impl": "Solver backend used for the run.",
    "steps": "Total solver time steps completed by the run.",
    "wall_s": "Elapsed wall-clock time of the solver run, in seconds.",
    "depth_max_abs_m": "Maximum absolute depth error against the reference, in metres.",
    "q_l1_rel": "Relative L1 discharge error against the reference (max abs m^2/s for lake at rest).",
    "mass_err_rel": "Volume change minus the net open-boundary volume, relative to the largest of stored, final, and inflowed volume.",
    "settle_m": "Largest depth change over the last output interval: how far from steady the run ended, in metres.",
}
_CSS = """
:root { color-scheme: light;
  --paper: #eef2f4; --panel: #ffffff; --ink: #13222e; --ink-2: #51616f; --line: #d3dbe1;
  --water: #1c6fb8; --band: #cfe0ee; --rail: #e9eef1;
  --good: #0aac23; --warning: #fbb315; --serious: #f18a59; --critical: #dc3c3d;
  --neutral: #7f8c97; --series-1: #257de0; --series-2: #f47230; --series-3: #00b894;
  --code: #1b2a36; --code-ink: #d6e0e7; }
@media (prefers-color-scheme: dark) { :root { color-scheme: dark;
  --paper: #10171d; --panel: #18222a; --ink: #e8eef2; --ink-2: #9aa8b4; --line: #2c3a45;
  --water: #5aa5e6; --band: #27455e; --rail: #212d36;
  --neutral: #8b98a3; --series-1: #338ced; --series-2: #e76624; --series-3: #00a888;
  --code: #0b1116; --code-ink: #c9d4dc; } }
* { box-sizing: border-box; }
html { font: 15px/1.5 "Avenir Next", "Segoe UI", system-ui, -apple-system, sans-serif;
  background: var(--paper); color: var(--ink); }
body { margin: 0; display: grid; grid-template-columns: 19rem minmax(0, 1fr);
  min-height: 100vh; }
a { color: var(--water); }
:focus-visible { outline: 2px solid var(--water); outline-offset: 2px; }
nav.side { position: sticky; top: 0; height: 100vh; overflow-y: auto; padding: 1rem 0.6rem 2rem;
  background: var(--panel); border-right: 1px solid var(--line); }
nav.side .brand { font-weight: 700; font-size: 1.05rem; padding: 0 0.5rem 0.2rem; }
nav.side .sub { color: var(--ink-2); font-size: 0.8rem; padding: 0 0.5rem 0.6rem; }
nav.side h2 { font-size: 0.78rem; font-weight: 600; color: var(--ink-2); margin: 1rem 0.5rem 0.2rem; }
nav.side a { display: grid; grid-template-columns: 0.9rem minmax(0, 1fr) auto; gap: 0.45rem;
  align-items: center; padding: 0.22rem 0.5rem; border-radius: 6px; text-decoration: none;
  color: var(--ink); font-size: 0.88rem; }
nav.side a:hover { background: var(--rail); }
nav.side a[aria-current="page"] { background: var(--rail); font-weight: 600;
  box-shadow: inset 3px 0 0 var(--water); }
nav.side a .n { color: var(--ink-2); font-size: 0.76rem; font-variant-numeric: tabular-nums;
  white-space: nowrap; max-width: 7rem; overflow: hidden; text-overflow: ellipsis; }
nav.side a .t { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
main { min-width: 0; padding: 1.4rem 2rem 4rem; }
section.page { min-width: 0; }
.js section.page[hidden] { display: none; }
section.page + section.page { margin-top: 3rem; }
.js section.page + section.page { margin-top: 0; }
h1 { font-size: 1.7rem; line-height: 1.2; margin: 0 0 0.3rem; letter-spacing: -0.01em; }
h2.title { font-size: 1.5rem; line-height: 1.2; margin: 0 0 0.4rem; letter-spacing: -0.01em; }
h3 { font-size: 1.05rem; margin: 1.8rem 0 0.5rem; }
h4 { font-size: 0.92rem; margin: 1rem 0 0.3rem; }
p { margin: 0.4rem 0; }
.meta, .note { color: var(--ink-2); font-size: 0.86rem; }
code { font: 0.85em ui-monospace, "SF Mono", Menlo, monospace; }
.dot { display: inline-block; width: 0.62rem; height: 0.62rem; border-radius: 50%;
  background: var(--neutral); flex: none; }
.dot.pass { background: var(--good); }
.dot.known { background: var(--warning); border-radius: 2px; transform: rotate(45deg); }
.dot.fail, .dot.error { background: var(--critical); border-radius: 2px; }
.dot.interrupted, .dot.other { background: var(--serious); border-radius: 2px; transform: rotate(45deg); }
.dot.skip, .dot.recorded { background: none; border: 2px solid var(--neutral); }
.dot.not-run { background: none; border: 1px dashed var(--neutral); }
.badge { display: inline-block; padding: 0.05rem 0.5rem; border-radius: 4px; font-size: 0.74rem;
  font-weight: 700; color: #fff; background: var(--neutral); vertical-align: middle;
  letter-spacing: 0.02em; }
.badge.pass { background: #0b7d24; }
.badge.known { background: #8a5d00; }
.badge.fail, .badge.error { background: #c22f30; }
.badge.interrupted, .badge.other { background: #a8541f; }
.badge.skip, .badge.recorded, .badge.not-run { background: #66737e; }
.flag { display: inline-block; font-size: 0.74rem; border: 1px solid var(--line); border-radius: 4px;
  padding: 0 0.35rem; color: var(--ink-2); white-space: nowrap; }
.facts { display: grid; grid-template-columns: max-content minmax(0, 1fr); gap: 0.15rem 1rem;
  margin: 0.6rem 0; font-size: 0.9rem; }
.facts dt { color: var(--ink-2); }
.facts dd { margin: 0; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(8rem, 1fr)); gap: 0.6rem;
  margin: 0.8rem 0 0.4rem; }
.tile { background: var(--panel); border: 1px solid var(--line); border-radius: 8px;
  padding: 0.55rem 0.75rem; display: flex; flex-direction: column; }
.tile b { display: block; font-size: 1.55rem; line-height: 1.15; font-variant-numeric: tabular-nums; }
.tile span { font-size: 0.8rem; color: var(--ink-2); display: flex; gap: 0.35rem; align-items: center;
  flex: 1; line-height: 1.3; }
.bar { display: flex; gap: 2px; height: 0.6rem; min-width: 5rem; border-radius: 3px; overflow: hidden;
  background: var(--rail); }
.bar.big { height: 0.9rem; }
.bar i { display: block; min-width: 3px; }
.bar .passed, .mk.passed, .key.passed { background: var(--good); }
.bar .explained, .mk.explained, .key.explained { background: var(--warning); }
.bar .moved, .mk.moved, .key.moved { background: var(--serious); }
.bar .unexplained, .mk.unexplained, .key.unexplained { background: var(--critical); }
.key { display: inline-block; width: 0.7rem; height: 0.7rem; flex: none; }
.key.passed { border-radius: 50%; }
.key.explained, .key.moved { transform: rotate(45deg) scale(0.85); }
.key.moved { box-shadow: 0 0 0 2px var(--panel), 0 0 0 3.5px var(--serious); }
.tile .key.moved { margin: 0 0.15rem; }
.key.context { border-radius: 50%; border: 2px solid var(--neutral); }
.key.band { background: var(--band); width: 1.6rem; }
.key.ref { width: 2px; background: var(--ink); }
.legend { display: flex; flex-wrap: wrap; gap: 0.3rem 1.1rem; font-size: 0.8rem; color: var(--ink-2);
  margin: 0.4rem 0; align-items: center; }
.legend span { display: inline-flex; gap: 0.4rem; align-items: center; }
ul.attention { list-style: none; padding: 0; margin: 0.4rem 0; }
ul.attention li { display: grid; grid-template-columns: 0.9rem minmax(0, 1fr); gap: 0.5rem;
  padding: 0.3rem 0; border-top: 1px solid var(--line); align-items: baseline; }
ul.attention li:first-child { border-top: 0; }
/* A long table scrolls in its box under its header; the overview is always shown whole,
   and its header sticks to the window. */
.scroll { overflow: auto; max-width: 100%; max-height: 72vh; border: 1px solid var(--line);
  border-radius: 8px; background: var(--panel); }
.scroll:has(> table.overview) { overflow: visible; max-height: none; }
table { border-collapse: collapse; font-size: 0.84rem; width: max-content; min-width: 100%; }
th, td { padding: 0.3rem 0.6rem; text-align: left; border-bottom: 1px solid var(--line);
  vertical-align: top; }
thead th { position: sticky; top: 0; background: var(--panel); z-index: 2;
  box-shadow: 0 1px 0 var(--line); font-weight: 600; white-space: nowrap; }
td.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
td.text { max-width: 34rem; min-width: 14rem; white-space: normal; }
tr.failed td { background: color-mix(in srgb, var(--critical) 9%, transparent); }
tr.group th { background: var(--rail); font-weight: 600; position: static; }
table.overview td, table.overview th { vertical-align: middle; white-space: normal; }
table.overview { width: 100%; }
table.overview td.checks { min-width: 13.5rem; }
table.overview .badge { white-space: nowrap; }
table.overview .bar { width: 9rem; display: inline-flex; vertical-align: middle; margin-right: 0.5rem; }
details { margin: 0.5rem 0; }
details > summary { cursor: pointer; padding: 0.35rem 0.6rem; border: 1px solid var(--line);
  border-radius: 6px; background: var(--panel); font-size: 0.9rem; }
details[open] > summary { margin-bottom: 0.5rem; }
pre { background: var(--code); color: var(--code-ink); padding: 0.8rem; border-radius: 6px;
  overflow: auto; max-height: 70vh; font: 0.76rem/1.45 ui-monospace, "SF Mono", Menlo, monospace;
  margin: 0; }
.description { font-size: 1rem; }
/* The chart of checks: one cell per check, scaled to that check's own limit. */
table.matrix th, table.matrix td { padding: 0.18rem 0.5rem; border-bottom: 1px solid var(--rail); }
table.matrix thead th { font-size: 0.76rem; font-weight: 600; white-space: normal; max-width: 7.5rem;
  vertical-align: bottom; line-height: 1.2; }
table.matrix tbody th { font-weight: 400; white-space: nowrap; position: sticky; left: 0;
  background: var(--panel); z-index: 1; }
table.matrix { min-width: 0; }
.trk { position: relative; display: block; width: 6.4rem; height: 1rem; background: var(--rail);
  border-radius: 2px; margin: 0.12rem 0; }
.trk .band { position: absolute; top: 0; bottom: 0; background: var(--band); }
.trk .ref { position: absolute; top: -2px; bottom: -2px; width: 2px; margin-left: -1px;
  background: var(--ink); opacity: 0.55; }
.trk .mk { position: absolute; top: 50%; width: 0.62rem; height: 0.62rem; margin: -0.31rem 0 0 -0.31rem;
  box-shadow: 0 0 0 2px var(--panel); }
.trk.inline { display: inline-block; vertical-align: middle; margin-right: 0.5rem; }
.mk.passed { border-radius: 50%; }
.mk.explained, .mk.moved { transform: rotate(45deg) scale(0.9); }
.mk.moved { box-shadow: 0 0 0 2px var(--panel), 0 0 0 3.5px var(--serious); }
.mk.unexplained { width: 0.72rem; height: 0.72rem; margin: -0.36rem 0 0 -0.36rem; }
.mk.context { border-radius: 50%; background: var(--panel); border: 2px solid var(--neutral); }
.mk.clip::after { content: ""; position: absolute; inset: -4px; border: 1px dashed var(--ink-2);
  border-radius: 50%; }
.trk.txt { background: none; width: auto; min-width: 6.4rem; font-size: 0.76rem; color: var(--ink-2);
  font-variant-numeric: tabular-nums; height: auto; }
.trk.yn { background: none; }
.trk:hover { outline: 1px solid var(--ink-2); }
/* Failed checks, in words. */
.failure { background: var(--panel); border: 1px solid var(--line); border-left: 5px solid var(--neutral);
  border-radius: 8px; padding: 0.7rem 1rem; margin: 0.7rem 0; }
.failure.unexplained { border-left-color: var(--critical); }
.failure.moved { border-left-color: var(--serious); }
.failure.explained { border-left-color: var(--warning); }
.failure h4 { margin: 0 0 0.3rem; display: flex; gap: 0.5rem; align-items: center; }
.failure ul { list-style: none; margin: 0.5rem 0 0; padding: 0; }
.failure li { padding: 0.4rem 0; border-top: 1px solid var(--line); }
.failure li .q { display: block; font-weight: 600; }
.failure li .v { display: block; }
.failure li .basis, .failure .basis { display: block; color: var(--ink-2); font-size: 0.84rem; }
/* Pictures. */
.figures { display: flex; flex-wrap: wrap; gap: 1rem; align-items: flex-start; }
figure { margin: 0; background: var(--panel); border: 1px solid var(--line); border-radius: 8px;
  padding: 0.6rem; max-width: 100%; }
figure.plot { width: min(100%, 34rem); cursor: zoom-in; }
figure.plot.big { width: 100%; cursor: zoom-out; }
figure.plot img, figure.anim img { display: block; width: 100%; height: auto; border-radius: 4px;
  background: #fff; min-height: 3rem; }
figure.anim { width: min(100%, 34rem); }
figure.anim button { font: inherit; font-size: 0.86rem; padding: 0.3rem 0.8rem; border-radius: 6px;
  border: 1px solid var(--line); background: var(--rail); color: var(--ink); cursor: pointer;
  margin-bottom: 0.4rem; }
figcaption { font-size: 0.8rem; color: var(--ink-2); margin-top: 0.35rem; }
figure.chart { overflow-x: auto; }
figure.chart figcaption { font-size: 0.86rem; color: var(--ink); font-weight: 600; margin: 0 0 0.3rem; }
figure.chart svg { display: block; max-width: 100%; height: auto; }
.panels { display: flex; flex-wrap: wrap; gap: 0.4rem 1rem; }
svg text { font: 11px "Avenir Next", "Segoe UI", system-ui, sans-serif; fill: var(--ink-2); }
svg text.lab { fill: var(--ink); }
svg .axis { stroke: var(--ink-2); stroke-width: 1; fill: none; }
svg .grid { stroke: var(--line); stroke-width: 1; }
svg .band { fill: var(--band); }
svg .s1 { stroke: var(--series-1); fill: var(--series-1); }
svg .s2 { stroke: var(--series-2); fill: var(--series-2); }
svg .s3 { stroke: var(--series-3); fill: var(--series-3); }
svg .sref { stroke: var(--ink); fill: var(--ink); }
svg .sgrey { stroke: var(--neutral); fill: var(--neutral); }
svg .line { fill: none; stroke-width: 2; stroke-linejoin: round; }
svg .pt { stroke: var(--panel); stroke-width: 1.5; }
svg .hollow { fill: var(--panel); stroke-width: 2; }
@media (max-width: 860px) { body { display: block; } nav.side { position: static; height: auto; }
  .scroll:has(> table.overview) { overflow-x: auto; }
  main { padding: 1rem; } }
@media print { body { display: block; } nav.side { display: none; }
  .js section.page[hidden] { display: block; } }
"""

_JS = """
(function () {
  var root = document.documentElement;
  root.classList.add('js');
  var pages = Array.prototype.slice.call(document.querySelectorAll('section.page'));
  var links = Array.prototype.slice.call(document.querySelectorAll('nav.side a'));
  function media(id) { var s = document.getElementById(id); return s ? s.textContent : ''; }
  function hydrate(page) {
    page.querySelectorAll('img[data-media]').forEach(function (img) {
      if (!img.getAttribute('src')) { img.src = media(img.dataset.media); }
    });
  }
  function show() {
    var id = decodeURIComponent(location.hash.slice(1)) || 'overview';
    var target = document.getElementById(id);
    var page = target && target.closest('section.page');
    if (!page) { page = pages[0]; target = null; }
    pages.forEach(function (p) { p.hidden = p !== page; });
    hydrate(page);
    links.forEach(function (a) {
      if (a.getAttribute('href') === '#' + page.id) { a.setAttribute('aria-current', 'page'); }
      else { a.removeAttribute('aria-current'); }
    });
    if (target && target !== page) { target.scrollIntoView(); } else { window.scrollTo(0, 0); }
  }
  window.addEventListener('hashchange', show);
  document.addEventListener('click', function (event) {
    var button = event.target.closest('button[data-play]');
    if (button) {
      var img = button.parentNode.querySelector('img');
      var playing = button.dataset.on === '1';
      var still = button.dataset.poster ? media(button.dataset.poster) : '';
      if (playing) { if (still) { img.src = still; } else { img.removeAttribute('src'); } }
      else { img.src = media(button.dataset.play); }
      button.dataset.on = playing ? '0' : '1';
      button.textContent = playing ? 'Play the animation' : 'Stop';
      return;
    }
    var plot = event.target.closest('figure.plot');
    if (plot) { plot.classList.toggle('big'); }
  });
  show();
})();
"""


# ── Small pieces ─────────────────────────────────────────────────────────────


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _status_class(status: str) -> str:
    """The CSS class of a status; a status never seen before gets ``other``."""
    return _STATUS_CLASS.get(status, "other")


def _badge(status: str) -> str:
    return f'<span class="badge {_status_class(status)}">{_esc(status)}</span>'


def _dot(status: str) -> str:
    return f'<span class="dot {_status_class(status)}" title="{_esc(status)}"></span>'


def _fmt_value(value: object) -> str:
    if value is None:
        return "&mdash;"
    if isinstance(value, bool):
        return "&#10003;" if value else "&#10007;"
    if isinstance(value, float):
        return html.escape(f"{value:.6g}")
    if isinstance(value, list):
        items = cast("list[object]", value)
        return html.escape(", ".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in items))
    return html.escape(str(value))


def _column_header(name: str) -> str:
    description = _COLUMN_DESCRIPTIONS.get(name, f"Undocumented benchmark field: {name}.")
    return f'<th title="{html.escape(description, quote=True)}">{html.escape(name)}</th>'


def _scroll(table: str) -> str:
    """A table in its own scrolling box, so it never makes the page wider."""
    return f"<div class='scroll'>{table}</div>"


def _collapsed(summary: str, body: str) -> str:
    return f"<details><summary>{_esc(summary)}</summary>{body}</details>"


def _rows_table(rows: list[dict[str, object]]) -> str:
    if not rows:
        return "<p class='meta'>no entries</p>"
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    head = "".join(_column_header(c) for c in columns)
    body_rows: list[str] = []
    for row in rows:
        failed = row.get("passed") is False
        cells = "".join(
            f"<td class='{'num' if isinstance(row.get(c), int | float) else ''}'>"
            f"{_fmt_value(row.get(c))}</td>"
            for c in columns
        )
        body_rows.append(f"<tr class='{'failed' if failed else ''}'>{cells}</tr>")
    return _scroll(
        f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"
    )


def _rows_details(what: str, rows: list[dict[str, object]]) -> str:
    """A table of the harness's own rows, closed, behind a line saying what is inside."""
    columns = {key for row in rows for key in row}
    return _collapsed(f"{what}: {len(rows)} row(s), {len(columns)} column(s)", _rows_table(rows))


def _mapping_table(mapping: dict[str, object]) -> str:
    body = "".join(
        f"<tr><td>{html.escape(k)}</td><td class='num'>{_fmt_value(v)}</td></tr>"
        for k, v in mapping.items()
    )
    head = f"{_column_header('gate')}{_column_header('threshold')}"
    return _scroll(f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>")


def _as_rows(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    entries = cast("list[object]", value)
    return [cast("dict[str, Any]", e) for e in entries if isinstance(e, dict)]


def _last_line(log_text: str) -> str:
    lines = [line.strip() for line in log_text.splitlines() if line.strip()]
    return lines[-1][:300] if lines else ""


def _log_details(title: str, log_text: str) -> str:
    lines = log_text.count("\n")
    return _collapsed(
        f"{title}: {lines} line(s)", f"<pre>{html.escape(log_text.strip() or '(no output)')}</pre>"
    )


def _short(sha: str | None) -> str:
    return sha[:7] if sha else "unknown"


def _date(record: RunRecord) -> str:
    return record.started_utc.replace("T", " ").removesuffix("Z")[:16]


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"
    if seconds < 90:
        return f"{seconds:.1f} s"
    if seconds < 5400:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.2f} h"


class Media:
    """Images of the page, kept as text at its end and handed to the browser on demand."""

    def __init__(self) -> None:
        self.blocks: list[str] = []
        self.bytes = 0

    def add(self, mime: str, data: bytes) -> str:
        key = f"media-{len(self.blocks)}"
        encoded = base64.b64encode(data).decode("ascii")
        self.blocks.append(
            f"<script type='text/plain' id='{key}'>data:{mime};base64,{encoded}</script>"
        )
        self.bytes += len(data)
        return key


def _png_figure(path: Path, media: Media) -> str:
    key = media.add("image/png", path.read_bytes())
    return (
        f"<figure class='plot'><img data-media='{key}' alt='{_esc(path.name)}'/>"
        f"<figcaption>{_esc(path.name)} ({path.stat().st_size / 1e3:.0f} kB), drawn by the "
        "harness</figcaption></figure>"
    )


def _gif_still(path: Path) -> bytes | None:
    """A frame from the middle of an animation as JPEG; None without Pillow or on any error."""
    try:
        from PIL import Image  # the viz extra is optional

        with Image.open(path) as image:
            image.seek(int(getattr(image, "n_frames", 1)) // 2)
            buffer = io.BytesIO()
            image.convert("RGB").save(buffer, format="JPEG", quality=80)
            return buffer.getvalue()
    except Exception:  # noqa: BLE001  # a still is a nicety: any failure means none
        return None


def _gif_figure(path: Path, media: Media) -> str:
    """An animation that plays only after its button is pressed."""
    key = media.add("image/gif", path.read_bytes())
    still = _gif_still(path)
    poster = "" if still is None else media.add("image/jpeg", still)
    image = f"<img data-media='{poster}' alt='{_esc(path.name)}'/>" if poster else "<img alt=''/>"
    return (
        f"<figure class='anim'><button type='button' data-play='{key}' data-poster='{poster}'>"
        f"Play the animation</button>{image}"
        f"<figcaption>{_esc(path.name)} ({path.stat().st_size / 1e6:.1f} MB)</figcaption></figure>"
    )


# ── Checks: words ────────────────────────────────────────────────────────────


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _unit(row: dict[str, Any]) -> str:
    return str(row.get("unit") or "")


def _state(row: dict[str, Any]) -> str:
    """The state of a check row; a row without ``passed`` is a context comparison."""
    if "passed" not in row:
        return "context"
    state = str(row.get("state") or ("passed" if row.get("passed") else "unexplained"))
    return state if state in STATE_LABEL else "unexplained"


def _has_limit(row: dict[str, Any]) -> bool:
    return row.get("low") is not None or row.get("high") is not None


def _reference_words(row: dict[str, Any]) -> str:
    if row.get("reference") is None:
        return ""
    name = str(row.get("reference_name") or "reference")
    return f"{name}: {format_value(row['reference'], _unit(row))}"


def check_words(row: dict[str, Any]) -> str:
    """One check as a sentence built from its own fields: value, limit, reference."""
    value = row.get("value")
    if isinstance(value, bool):
        said = f"the answer is {'yes' if value else 'no'}"
        said += "" if "passed" not in row else "; it must be yes"
    else:
        said = f"the value is {format_value(value, _unit(row))}"
        if _has_limit(row):
            said += f"; allowed: {format_limit(row)}"
    reference = _reference_words(row)
    return f"{said}; {reference}" if reference else said


def quantity_words(row: dict[str, Any]) -> str:
    """The check's quantity in words, with its run when several runs share the wording."""
    quantity = str(row.get("quantity"))
    run = str(row.get("run") or "")
    return f"{quantity} (run {run})" if run and run not in quantity else quantity


def _explanation(row: dict[str, Any]) -> dict[str, Any] | None:
    found = row.get("explanation")
    return cast("dict[str, Any]", found) if isinstance(found, dict) else None


def _cause_open(row: dict[str, Any]) -> bool:
    """An explained, unchanged failure whose explanation does not establish the cause."""
    return (
        _state(row) == "explained" and (_explanation(row) or {}).get("cause_known", True) is False
    )


def _written_words(row: dict[str, Any]) -> str:
    explanation = _explanation(row) or {}
    was = format_value(explanation.get("value_when_written"), _unit(row))
    return f"{was} when the explanation was written on {explanation.get('written_on')}"


# ── Checks: the chart ────────────────────────────────────────────────────────

# The allowed range takes the middle third of a cell when both limits exist, the left
# two thirds for an upper limit alone (the left edge is zero) and the right two thirds
# for a lower limit alone. So a value at a limit is always at a third or two thirds.
_THIRD = 1.0 / 3.0


def placement(row: dict[str, Any]) -> tuple[float, float, float, bool, float | None] | None:
    """Where a check's value sits in its cell: (value, band start, band end, clipped,
    reference), each a fraction of the cell's width. None when there is nothing to scale:
    a yes-or-no check, no value, or a comparison without a limit.
    """
    value, low, high = row.get("value"), row.get("low"), row.get("high")
    if not _is_number(value) or not (_is_number(low) or _is_number(high)):
        return None
    v = float(cast("float", value))
    reference: float | None = None
    if _is_number(low) and _is_number(high):
        lo, hi = float(cast("float", low)), float(cast("float", high))
        width = hi - lo
        if width <= 0.0:
            u = 0.5 if v == lo else (0.0 if v < lo else 1.0)
            return max(0.03, min(0.97, u)), 0.49, 0.51, v != lo, None
        u = _THIRD + _THIRD * (v - lo) / width
        if _is_number(row.get("reference")):
            r = _THIRD + _THIRD * (float(row["reference"]) - lo) / width
            reference = r if 0.0 <= r <= 1.0 else None
        start, end = _THIRD, 2 * _THIRD
    elif _is_number(high):
        hi = float(cast("float", high))
        u = 2 * _THIRD * v / hi if hi > 0.0 else (_THIRD if v <= hi else 1.0)
        start, end = 0.0, 2 * _THIRD
    else:
        lo = float(cast("float", low))
        u = _THIRD * v / lo if lo > 0.0 else (2 * _THIRD if v >= lo else 0.0)
        start, end = _THIRD, 1.0
    clipped = u < 0.0 or u > 1.0
    return max(0.03, min(0.97, u)), start, end, clipped, reference


def _cell_title(row: dict[str, Any]) -> str:
    text = f"{quantity_words(row)}: {check_words(row)}. {STATE_LABEL[_state(row)].capitalize()}."
    if row.get("reason"):
        text += f" Not judged: {row['reason']}"
    return _esc(text)


def _track(row: dict[str, Any], css: str = "") -> str:
    """One check as a mark on its allowed range; text when there is no range to draw."""
    state = _state(row)
    title = _cell_title(row)
    place = placement(row)
    if place is None:
        value, reference = row.get("value"), row.get("reference")
        if isinstance(value, bool) or value is None:
            return (
                f"<span class='trk yn {css}' title=\"{title}\">"
                f"<b class='mk {state}' style='left:50%'></b></span>"
            )
        if _is_number(value) and _is_number(reference) and float(cast("float", reference)) != 0.0:
            ref = float(cast("float", reference))
            text = f"{(float(value) - ref) / abs(ref):+.2%} of ref."
        else:
            text = format_value(value, _unit(row))
        return f"<span class='trk txt {css}' title=\"{title}\">{_esc(text)}</span>"
    u, start, end, clipped, reference = place
    tick = "" if reference is None else f"<i class='ref' style='left:{reference:.1%}'></i>"
    return (
        f"<span class='trk {css}' title=\"{title}\">"
        f"<i class='band' style='left:{start:.1%};width:{end - start:.1%}'></i>{tick}"
        f"<b class='mk {state}{' clip' if clipped else ''}' style='left:{u:.1%}'></b></span>"
    )


def _split_id(row: dict[str, Any]) -> tuple[str, str, str]:
    """A check id as (run, point, quantity): ``run/point/quantity`` with any part absent."""
    run = str(row.get("run") or "")
    ident = str(row.get("id") or "")
    rest = ident[len(run) + 1 :] if run and ident.startswith(run + "/") else ident
    point, _, quantity = rest.rpartition("/")
    # A health check belongs to its run as a whole.
    return run, "" if point == "health" else point, quantity


def checks_matrix(rows: Sequence[dict[str, Any]]) -> str:
    """The checks as a grid: a row per run and point, a column per quantity.

    Works from the rows alone. Each cell is scaled to its own limit, so quantities with
    different units share the grid; the mark's shape and colour give the state.
    """
    columns: list[str] = []
    grid: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = {}
    # Rows of one run stay together, in the order the runs first appear.
    run_order = {run: i for i, run in enumerate(dict.fromkeys(_split_id(row)[0] for row in rows))}
    for row in sorted(rows, key=lambda row: run_order[_split_id(row)[0]]):
        run, point, quantity = _split_id(row)
        column, _, window = quantity.partition("@")
        key = (run, point)
        if column in grid.get(key, {}) and window:
            # A second time window of the same quantity at the same point: its own row.
            key = (run, f"{point} @{window}".strip())
        grid.setdefault(key, {}).setdefault(column, []).append(row)
        if column not in columns:
            columns.append(column)
    if not grid:
        return ""
    grouped = any(point for _, point in grid)
    head = "<th>run and point</th>" if grouped else "<th>run</th>"
    head += "".join(f"<th>{_esc(c.replace('_', ' '))}</th>" for c in columns)
    body: list[str] = []
    last_run: str | None = None
    for (run, point), cells in grid.items():
        if grouped and run != last_run:
            body.append(
                f"<tr class='group'><th colspan='{len(columns) + 1}'>{_esc(run or 'all runs')}"
                "</th></tr>"
            )
            last_run = run
        label = (point or "whole run") if grouped else (run or "all runs")
        tds = "".join(
            f"<td>{''.join(_track(r) for r in cells.get(column, []))}</td>" for column in columns
        )
        body.append(f"<tr><th>{_esc(label)}</th>{tds}</tr>")
    return _scroll(
        f"<table class='matrix'><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"
    )


def _matrix_legend(states: Iterable[str]) -> str:
    present = set(states)
    keys = "".join(
        f"<span><i class='key {state}'></i>{STATE_LABEL[state]}</span>"
        for state in STATE_ORDER
        if state in present
    )
    return (
        f"<div class='legend'>{keys}<span><i class='key band'></i>allowed range</span>"
        "<span><i class='key ref'></i>reference value</span>"
        "<span>dashed ring: beyond the drawn scale</span></div>"
        "<p class='note'>Each cell is scaled to its own limit, so different quantities can be "
        "read side by side: a mark inside the shaded part is inside the limit. With one "
        "limit only, the cell starts at zero or runs on to the right. Hover a mark for the "
        "numbers.</p>"
    )


def _old_band_rows(summary: dict[str, object]) -> list[dict[str, Any]]:
    """Band rows of a result from before the checks, as context rows the chart can draw."""
    report_only = summary.get("report_only")
    if not isinstance(report_only, dict):
        return []
    rows: list[dict[str, Any]] = []
    for row in _as_rows(cast("dict[str, object]", report_only).get("rows")):
        run, point, quantity = row.get("run"), row.get("point"), row.get("quantity")
        rows.append(
            {
                "id": "/".join(str(part) for part in (run, point, quantity) if part),
                "run": run,
                "quantity": f"{point} {quantity}",
                "value": row.get("value"),
                "low": row.get("low"),
                "high": row.get("high"),
                "unit": "",
                "reference": row.get("reference"),
                "reference_name": row.get("reference_name"),
                "reason": "recorded before comparisons became checks",
            }
        )
    return rows


def _checks_chart(block: dict[str, Any]) -> list[str]:
    """The pictures made from the checks block alone."""
    checks = _as_rows(block.get("checks"))
    context = _as_rows(block.get("context"))
    compared = [row for row in checks if row.get("kind") != "health"] + context
    health = [row for row in checks if row.get("kind") == "health"]
    parts: list[str] = []
    if compared:
        parts.append(
            f"<h3 id='{_esc(block.get('benchmark'))}-chart'>Every comparison with a reference</h3>"
        )
        parts.append(_matrix_legend(_state(row) for row in compared))
        parts.append(checks_matrix(compared))
    if health:
        failed = sum(1 for row in health if not row.get("passed"))
        runs = len({str(row.get("run")) for row in health})
        chart = _matrix_legend(_state(row) for row in health) + checks_matrix(health)
        summary = (
            f"Health of each run (finite values, no negative depth, volume balance): "
            f"{len(health)} check(s) over {runs} run(s), {failed} failed"
        )
        parts.append(f"<details{' open' if failed else ''}><summary>{_esc(summary)}</summary>")
        parts.append(f"{chart}</details>")
    return parts


# ── Checks: the failed ones, in words ────────────────────────────────────────


def _failure_item(row: dict[str, Any], *, basis: bool) -> str:
    said = check_words(row)
    said = said[0].upper() + said[1:] + "."
    if _explanation(row) is not None:
        said += f" It was {_written_words(row)}."
    limit = f"<span class='basis'>Limit from: {_esc(row.get('basis'))}</span>" if basis else ""
    return (
        f"<li><span class='q'>{_esc(quantity_words(row))}</span>"
        f"<span class='v'>{_track(row, 'inline')}{_esc(said)}</span>{limit}"
        f"<span class='basis'>check <code>{_esc(row.get('id'))}</code></span></li>"
    )


def _failure_card(state: str, rows: Sequence[dict[str, Any]]) -> str:
    """Failed checks that share one explanation (or have none), as one readable block."""
    explanation = _explanation(rows[0])
    bases = {str(row.get("basis")) for row in rows}
    shared_basis = len(bases) == 1 and len(rows) > 1
    parts = [
        f"<article class='failure {state}'><h4><i class='key {state}'></i>"
        f"{len(rows)} check(s) {STATE_LABEL[state]}"
        f"{', cause not known' if _cause_open(rows[0]) else ''}</h4>"
    ]
    if explanation is not None:
        parts.append(f"<p>{_esc(explanation.get('what'))}</p>")
        parts.append(f"<p><b>Why:</b> {_esc(explanation.get('why'))}</p>")
        parts.append(
            f"<p class='meta'>Documented in <code>{_esc(explanation.get('documented_in'))}</code>"
            "</p>"
        )
    else:
        parts.append("<p>No explanation is written at these checks.</p>")
    parts.append("<ul>")
    parts.extend(_failure_item(row, basis=not shared_basis) for row in rows)
    parts.append("</ul>")
    if shared_basis:
        parts.append(f"<span class='basis'>Limit of all of them from: {_esc(bases.pop())}</span>")
    parts.append("</article>")
    return "".join(parts)


def _failure_cards(checks: Sequence[dict[str, Any]]) -> list[str]:
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for row in checks:
        if row.get("passed") is not False:
            continue
        explanation = _explanation(row) or {}
        key = (
            _state(row),
            str(explanation.get("what")),
            str(explanation.get("why")),
            str(explanation.get("documented_in")),
        )
        groups.setdefault(key, []).append(row)
    ordered = sorted(groups.items(), key=lambda item: STATE_ORDER.index(item[0][0]))
    return [_failure_card(key[0], rows) for key, rows in ordered]


def _checks_table(rows: Sequence[dict[str, Any]], last: str) -> str:
    """Check rows as a table; ``last`` names the closing column: basis or reason."""
    head = "".join(
        f"<th>{h}</th>" for h in ("check", "quantity", "value", "limit", "reference", "state", last)
    )
    body = "".join(
        f"<tr class='{'failed' if row.get('passed') is False else ''}'>"
        f"<td>{_esc(row.get('id'))}</td><td class='text'>{_esc(row.get('quantity'))}</td>"
        f"<td class='num'>{_esc(format_value(row.get('value'), _unit(row)))}</td>"
        f"<td>{_esc(format_limit(row) if _has_limit(row) or 'passed' in row else '')}</td>"
        f"<td>{_esc(_reference_words(row))}</td><td>{_esc(STATE_LABEL[_state(row)])}</td>"
        f"<td class='text'>{_esc(row.get(last) or '')}</td></tr>"
        for row in rows
    )
    return _scroll(f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>")


def _counts_bar(counts: dict[str, int], css: str = "") -> str:
    """Passed and the three kinds of failed checks as one bar of their shares."""
    segments = "".join(
        f"<i class='{key}' style='flex:{counts.get(key, 0)}' "
        f"title='{counts.get(key, 0)} {STATE_LABEL[key]}'></i>"
        for key in ("passed", "explained", "moved", "unexplained")
        if counts.get(key, 0)
    )
    return f"<span class='bar {css}'>{segments}</span>"


def _checks_lists(block: dict[str, Any]) -> list[str]:
    """Failed checks in words, then everything else closed."""
    checks = _as_rows(block.get("checks"))
    parts: list[str] = []
    cards = _failure_cards(checks)
    if cards:
        parts.append("<h3>Failed checks</h3>")
        parts.extend(cards)
    stale = [row for row in checks if row.get("stale_explanation")]
    if stale:
        parts.append("<h3>Stale explanations: the check passes now</h3><ul class='attention'>")
        parts.extend(
            f"<li><i class='key passed'></i><span>{_esc(quantity_words(row))}: "
            f"{_esc(check_words(row))}. It was {_esc(_written_words(row))}.</span></li>"
            for row in stale
        )
        parts.append("</ul>")
    passed = [row for row in checks if row.get("passed")]
    if passed:
        parts.append(
            _collapsed(
                f"Passed checks: {len(passed)} row(s) with value, limit and the basis of the limit",
                _checks_table(passed, "basis"),
            )
        )
    context = _as_rows(block.get("context"))
    if context:
        parts.append(
            _collapsed(
                f"Context comparisons, shown and not judged: {len(context)} row(s), each with "
                "its reason",
                _checks_table(context, "reason"),
            )
        )
    skipped = _as_rows(block.get("not_checked"))
    if skipped:
        body = "".join(
            f"<tr><td>{_esc(row.get('id'))}</td><td>{_esc(row.get('quantity'))}</td>"
            f"<td class='text'>{_esc(row.get('reason'))}</td></tr>"
            for row in skipped
        )
        table = (
            "<table><thead><tr><th>check</th><th>quantity</th><th>reason</th></tr></thead>"
            f"<tbody>{body}</tbody></table>"
        )
        parts.append(
            _collapsed(f"Not checked: {len(skipped)} row(s), each with its reason", _scroll(table))
        )
    return parts


# ── One benchmark ────────────────────────────────────────────────────────────


def _link(anchor: str, title: str) -> str:
    return f"<a href='#{_esc(anchor)}'>{_esc(title)}</a>"


def _datasets_note(spec: SuiteSpec, record: RunRecord | None, status: str) -> str | None:
    """What a section says about the suite's external datasets for this run."""
    if record is None or not spec.datasets:
        return None
    absent = absent_datasets(spec, record)
    if absent is None:
        return f"reads {', '.join(spec.datasets)}; the run did not record which were present"
    if not absent:
        return f"datasets present: {', '.join(spec.datasets)}"
    fetch = " ".join(f"`{RECIPE} {key}`" for key in absent)
    if status == "SKIP":
        return f"datasets absent: {', '.join(absent)} ({fetch})"
    return (
        f"ran without {', '.join(absent)}: the parts that read them were left out, so this "
        f"run covers less than a complete one ({fetch})"
    )


def _state_note(status: str, record: RunRecord | None, log_text: str, *, has_summary: bool) -> str:
    """What happened to a run that is not simply finished, from its record and its log."""
    if status == NOT_RUN:
        return "Not run: this output directory has no run of it."
    if status == RECORDED:
        return (
            "Recorded before provenance: the folder has results but no run.json, so the exit "
            "code, wall time, commit and date of the run are unknown."
        )
    if status == "INTERRUPTED":
        return "Interrupted: the run started and never wrote its end."
    if status == "SKIP":
        reason = record.skip_reason if record is not None and record.skip_reason else "no reason"
        return f"Skipped, external data absent: {reason}"
    if status in ("PASS", KNOWN_FAILURES, "FAIL") and has_summary:
        return ""
    # ERROR, a FAIL without a result, and any status a newer runner writes.
    exit_code = "none" if record is None or record.exit_code is None else str(record.exit_code)
    text = f"Status {status}, exit code {exit_code}"
    if record is not None and record.wall_s is not None:
        text += f", after {_duration(record.wall_s)}"
    text += "; it left a result." if has_summary else "; it left no result."
    if record is not None and record.skip_reason:
        text += f" Reason recorded: {record.skip_reason}."
    last = _last_line(log_text)
    return text + (f" Last line of its log: {last}" if last else "")


def _attempts(record: RunRecord | None) -> list[dict[str, Any]]:
    """The attempts a newer runner records in run.json; empty for an older record."""
    found: object = getattr(record, "attempts", None)
    return _as_rows(found)


def _attempts_words(record: RunRecord | None) -> str:
    """Every attempt of a run in words: its status, time and exit code."""
    said: list[str] = []
    for attempt in _attempts(record):
        wall = attempt.get("wall_s")
        took = (
            f"after {_duration(float(wall))}"
            if isinstance(wall, int | float)
            else "no time recorded"
        )
        said.append(
            f"attempt {attempt.get('attempt')}: {attempt.get('status')}, {took}, exit code "
            f"{'none' if attempt.get('exit_code') is None else attempt.get('exit_code')}"
        )
    return "; ".join(said)


def _run_facts(record: RunRecord, newest: str | None, extra: Sequence[tuple[str, str]] = ()) -> str:
    """Where and how a run was made, as a list of facts from run.json."""
    commit = _short(record.git_sha)
    if record.git_dirty:
        commit += ", with uncommitted changes"
    if newest is not None and record.git_sha and record.git_sha != newest:
        commit += f", older than the newest commit here ({_short(newest)})"
    wall = _duration(record.wall_s)
    if record.beside:
        wall += f", measured beside {', '.join(record.beside)}"
    facts = [
        *extra,
        ("tier and depth", f"{record.tier}, {record.depth}"),
        ("wall time", wall),
        ("exit code", "none" if record.exit_code is None else str(record.exit_code)),
        ("commit", commit),
        ("started", f"{_date(record)} UTC"),
        ("machine", f"{record.platform}, python {record.python}"),
    ]
    if record.needs_gpu is False:
        facts.append(("GPU", "not used: the Vulkan binding was blocked for this run"))
    tried = _attempts_words(record)
    if tried:
        facts.append(("attempts", tried))
    items = "".join(f"<dt>{_esc(k)}</dt><dd>{_esc(v)}</dd>" for k, v in facts)
    return f"<dl class='facts'>{items}</dl><pre>{html.escape(shlex.join(record.argv))}</pre>"


def _figures(name: str, summary: dict[str, Any]) -> list[str]:
    """The figures drawn from this benchmark's own numbers, and a note for each one that
    could not be drawn."""
    drawn: list[str] = []
    notes: list[str] = []
    for figure in report_figures.build(name, summary):
        if figure.svg:
            note = f"<p class='note'>{_esc(figure.note)}</p>" if figure.note else ""
            drawn.append(
                f"<figure class='chart'><figcaption>{_esc(figure.title)}</figcaption>"
                f"{figure.svg}{note}</figure>"
            )
        else:
            notes.append(
                f"<p class='note'>Figure &ldquo;{_esc(figure.title)}&rdquo; is not drawn: "
                f"{_esc(figure.note or 'its fields hold no number to draw')}</p>"
            )
    parts: list[str] = []
    if drawn:
        parts.append(f"<div class='figures'>{''.join(drawn)}</div>")
    return parts + notes


def _old_format(summary: dict[str, object]) -> list[str]:
    """The harness's own tables, closed: gates, per-case numbers, order comparison, timing."""
    parts: list[str] = []
    gates = summary.get("gates")
    if isinstance(gates, dict):
        mapping = cast("dict[str, object]", gates)
        parts.append(
            _collapsed(f"Gates the harness wrote: {len(mapping)} value(s)", _mapping_table(mapping))
        )
    for key, what in (
        ("correctness", "Numbers of each case"),
        ("comparison", "First order against second order"),
        ("performance", "Run times and steps"),
    ):
        rows = _as_rows(summary.get(key))
        if rows:
            parts.append(_rows_details(what, cast("list[dict[str, object]]", rows)))
    report_only = summary.get("report_only")
    if isinstance(report_only, dict):
        bands = cast("dict[str, object]", report_only)
        for key, what in (
            ("rows", "Against published bands (older format: not judged)"),
            ("comparison", "Bands: first order against second order"),
        ):
            rows = _as_rows(bands.get(key))
            if rows:
                parts.append(_rows_details(what, cast("list[dict[str, object]]", rows)))
    return parts


def _suite_section(
    result: SuiteResult,
    newest: str | None = None,
    media: Media | None = None,
    not_started: str | None = None,
) -> str:
    """One benchmark: what it is, the verdict, pictures, failed checks, then the rest closed."""
    media = Media() if media is None else media
    spec, record, status = result.spec, result.record, result.status
    absent = absent_datasets(spec, record)
    without = f" <span class='flag'>without {_esc(', '.join(absent))}</span>" if absent else ""
    description = html.escape(spec.description).replace("\n", "<br/>")
    parts: list[str] = [
        f"<section class='page' id='{_esc(spec.name)}'>",
        f"<h2 class='title'>{_esc(spec.title)} {_badge(status)}{without}</h2>",
        f"<p class='meta'>{_esc(TIER_WORDS.get(spec.tier, spec.tier))}</p>",
        f"<p class='description'>{description}</p>",
    ]
    block = result.checks
    counts = result.counts
    if counts is not None:
        parts.append(f"<p>{_esc(checks_line(counts).capitalize())}.</p>")
        parts.append(_counts_bar(counts, "big"))
    note = _state_note(status, record, result.log_text, has_summary=result.summary is not None)
    if note:
        parts.append(f"<p>{_esc(note)}</p>")
    if not_started:
        parts.append(
            f"<p>In the newest invocation this benchmark was {_esc(not_started)}. What is "
            "shown here is what its folder held before.</p>"
        )
    if len(_attempts(record)) > 1:
        parts.append(f"<p>It took more than one attempt: {_esc(_attempts_words(record))}.</p>")
    datasets = _datasets_note(spec, record, status)
    if datasets is not None and absent:
        parts.append(f"<p>{_esc(datasets)}</p>")
    if result.summary is not None:
        if block is None:
            parts.append(
                "<p class='meta'>No check list: this harness, or this result, is from before "
                "comparisons became checks. Its verdict is the exit code of the harness's own "
                "gates, and its comparisons with published bands are not judged.</p>"
            )
        figures = _figures(spec.name, cast("dict[str, Any]", result.summary))
        if figures:
            parts.append("<h3>Figures from this run's numbers</h3>")
            parts.extend(figures)
        if block is not None:
            parts.extend(_checks_chart(block))
        else:
            old = _old_band_rows(result.summary)
            if old:
                parts.append("<h3>Comparisons with published bands (not judged)</h3>")
                parts.append(_matrix_legend(["context"]))
                parts.append(checks_matrix(old))
    if result.graph_paths:
        parts.append(f"<h3>Plots drawn by the harness ({len(result.graph_paths)})</h3>")
        parts.append("<p class='note'>Click a plot for its full width.</p><div class='figures'>")
        parts.extend(_png_figure(p, media) for p in result.graph_paths)
        parts.append("</div>")
    if result.gif_paths:
        parts.append(f"<h3>Animations ({len(result.gif_paths)})</h3><div class='figures'>")
        parts.extend(_gif_figure(p, media) for p in result.gif_paths)
        parts.append("</div>")
    if block is not None:
        parts.extend(_checks_lists(block))
    if result.summary is not None:
        tables = _old_format(result.summary)
        if tables:
            parts.append("<h3>Tables the harness wrote</h3>")
            parts.extend(tables)
    if record is not None:
        parts.append("<h3>Run</h3>")
        extra = [("module", spec.module)]
        if datasets is not None:
            extra.append(("datasets", datasets))
        parts.append(_collapsed("Run details and command", _run_facts(record, newest, extra)))
        parts.append(_log_details("Console log", result.log_text))
    parts.append("</section>")
    return "\n".join(parts)


def _pytest_section(result: PytestResult, newest: str | None) -> str:
    record, status = result.record, result.status
    parts = [
        f"<section class='page' id='{_esc(result.spec.folder)}'>",
        f"<h2 class='title'>{_esc(result.spec.title)} {_badge(status)}</h2>",
    ]
    note = _state_note(status, record, result.log_text, has_summary=False)
    if status in ("PASS", "FAIL"):
        note = f"Last line of pytest: {_last_line(result.log_text)}"
    parts.append(f"<p>{_esc(note)}</p>")
    if record is not None:
        parts.append(_collapsed("Run details and command", _run_facts(record, newest)))
        parts.append(_log_details("pytest output", result.log_text))
    parts.append("</section>")
    return "\n".join(parts)


# ── The top of the report ────────────────────────────────────────────────────


def newest_invocation(invocations: Sequence[Invocation]) -> Invocation | None:
    return max(invocations, key=lambda i: i.started_utc) if invocations else None


def _not_started(invocation: Invocation | None) -> dict[str, str]:
    """Runs the newest invocation left out, with the reason a newer runner records."""
    found: object = getattr(invocation, "not_started", None)
    if not isinstance(found, dict):
        return {}
    return {str(k): str(v) for k, v in cast("dict[object, object]", found).items()}


def attention_items(
    pytest_results: Sequence[PytestResult],
    results: Sequence[SuiteResult],
    newest: str | None,
    not_started: dict[str, str] | None = None,
) -> list[tuple[str, str]]:
    """Everything that needs a reader's eye, one (kind, HTML sentence) per item.

    Built from the records and the check rows only: runs that are not finished or carry a
    status this module does not know, failed checks without explanation, explained ones
    whose value moved, stale explanations, runs on an older commit, with uncommitted
    changes or without a dataset, and results without a check list.
    """
    items: list[tuple[str, str]] = []
    left_out = not_started or {}
    for p in pytest_results:
        who = _link(p.spec.folder, p.spec.title)
        if p.status not in QUIET_STATUSES:
            note = _state_note(p.status, p.record, p.log_text, has_summary=False)
            items.append(("status", f"{who}: {_esc(note)}"))
        if p.spec.folder in left_out:
            items.append(("status", f"{who}: {_esc(left_out[p.spec.folder])}."))
        if len(_attempts(p.record)) > 1:
            items.append(("attempts", f"{who}: {_esc(_attempts_words(p.record))}."))
    for r in results:
        who = _link(r.spec.name, r.spec.title)
        has_summary = r.summary is not None
        if r.spec.name in left_out:
            items.append(
                ("status", f"{who}: {_esc(left_out[r.spec.name])} in the newest invocation; "
                 "its page shows what its folder held before.")
            )  # fmt: skip
        if len(_attempts(r.record)) > 1:
            items.append(("attempts", f"{who}: {_esc(_attempts_words(r.record))}."))
        if r.status not in QUIET_STATUSES:
            note = _state_note(r.status, r.record, r.log_text, has_summary=has_summary)
            if note:
                items.append(("status", f"{who}: {_esc(note)}"))
        block = r.checks
        for row in _as_rows(block.get("checks")) if block else []:
            state = _state(row)
            words = f"{who}: {_esc(quantity_words(row))}: {_esc(check_words(row))}."
            if row.get("stale_explanation"):
                items.append(
                    ("stale", f"{words} It passes now and still carries an explanation; it was "
                     f"{_esc(_written_words(row))}.")
                )  # fmt: skip
            elif state == "unexplained":
                items.append(("unexplained", f"{words} No explanation is written."))
            elif state == "moved":
                items.append(("moved", f"{words} It was {_esc(_written_words(row))}."))
            elif _cause_open(row):
                why = (_explanation(row) or {}).get("why")
                items.append(("cause_open", f"{words} {_esc(why)}"))
        if has_summary and block is None:
            items.append(("format", f"{who}: its result has no check list (older format)."))
        record = r.record
        if record is not None and record.git_sha and newest and record.git_sha != newest:
            items.append(
                ("commit", f"{who}: recorded on commit {_esc(_short(record.git_sha))}, not on the "
                 f"newest commit here ({_esc(_short(newest))}).")
            )  # fmt: skip
        if record is not None and record.git_dirty:
            items.append(("commit", f"{who}: recorded with uncommitted changes in the tree."))
        absent = absent_datasets(r.spec, record)
        if absent:
            skipped = "was skipped" if r.status == "SKIP" else "ran thinner"
            items.append(
                ("dataset", f"{who}: {skipped} without the dataset(s) {_esc(', '.join(absent))}.")
            )
    return items


_ATTENTION_HEADINGS = (
    (
        "status",
        "Runs that did not finish, did not start, or ended in a state that is not a verdict",
    ),
    ("attempts", "Runs that took more than one attempt"),
    ("unexplained", "Failed checks without an explanation"),
    ("moved", "Failed checks whose value moved since their explanation was written"),
    ("cause_open", "Failed checks whose explanation does not establish the cause"),
    ("stale", "Explanations on checks that pass now"),
    ("commit", "Recorded on another commit, or on changed code"),
    ("dataset", "Runs made without a dataset"),
    ("format", "Results without a check list"),
)
_ATTENTION_KEY = {
    "unexplained": "unexplained",
    "moved": "moved",
    "cause_open": "explained",
    "stale": "passed",
}


def _attention_section(items: Sequence[tuple[str, str]], not_run: Sequence[str]) -> list[str]:
    parts = [f"<h3 id='attention'>Needs attention ({len(items)})</h3>"]
    if not items:
        parts.append("<p>Nothing: no item of the kinds listed in this report was found.</p>")
    for kind, heading in _ATTENTION_HEADINGS:
        found = [text for k, text in items if k == kind]
        if not found:
            continue
        key = _ATTENTION_KEY.get(kind)
        mark = f"<i class='key {key}'></i>" if key else "<span class='dot other'></span>"
        parts.append(f"<h4>{_esc(heading)} ({len(found)})</h4><ul class='attention'>")
        parts.extend(f"<li>{mark}<span>{text}</span></li>" for text in found)
        parts.append("</ul>")
    if not_run:
        parts.append(f"<p class='meta'>Not run in this directory ({len(not_run)}): ")
        parts.append(f"{', '.join(not_run)}.</p>")
    return parts


def _totals(results: Sequence[SuiteResult]) -> list[str]:
    """The checks of every benchmark that has a check list, counted by state."""
    total = total_counts([r.counts for r in results])
    if total is None:
        return ["<p class='meta'>No benchmark here has a check list.</p>"]
    with_list = sum(1 for r in results if r.counts is not None)
    tiles = (
        ("passed", "passed", "passed"),
        ("explained", "failed, explained, unchanged", "explained"),
        ("moved", "failed, explained, but moved", "moved"),
        ("unexplained", "failed, no explanation", "unexplained"),
        ("context", "context, not judged", "context"),
        ("not_checked", "not checked", ""),
    )
    cells = "".join(
        f"<div class='tile'><b>{total.get(key, 0)}</b><span>"
        f"{f'<i class={chr(34)}key {css}{chr(34)}></i>' if css else ''}{label}</span></div>"
        for key, label, css in tiles
    )
    return [
        f"<h3>Checks: {total['passed']} of {total['checks']} passed, in {with_list} benchmark(s) "
        "with a check list</h3>",
        f"<div class='tiles'>{cells}</div>",
        _counts_bar(total, "big"),
        f"<p class='meta'>{total['explained'] - total.get('cause_open', 0)} known failure(s): "
        "explained, unchanged and of a known cause. They count as failed, and a benchmark with no other kind of failure is KNOWN FAILURES, not "
        f"PASS. {needs_attention(total)} failed check(s) need attention today (moved, without "
        f"explanation, or explained without a known cause: {total.get('cause_open', 0)}); "
        f"{total.get('stale', 0)} explanation(s) are stale.</p>",
    ]


def _what_ran(
    records: Sequence[RunRecord | None],
    newest: str | None,
    shown: Sequence[tuple[Invocation, list[str]]],
) -> str:
    """Commit, dates, machine, depth and time of the runs in the directory."""
    found = [r for r in records if r is not None]
    if not found:
        return "<p class='meta'>No run is recorded in this directory.</p>"
    on_newest = sum(1 for r in found if r.git_sha == newest)
    starts = sorted(_date(r) for r in found)
    depths = sorted({r.depth for r in found})
    depth = ", ".join(f"{d} ({sum(1 for r in found if r.depth == d)} run(s))" for d in depths)
    machines = sorted({f"{r.platform}, python {r.python}" for r in found})
    walls = [r.wall_s for r in found if r.wall_s is not None]
    elapsed = [i.elapsed_s for i, _ in shown if i.elapsed_s is not None]
    time_text = f"{_duration(sum(walls))} as the sum of {len(walls)} run(s)"
    if shown:
        time_text += f"; {_duration(sum(elapsed))} elapsed over {len(shown)} invocation(s)"
        if len(elapsed) < len(shown):
            time_text += f", {len(shown) - len(elapsed)} of which did not reach its end"
    facts = (
        ("commit", f"{_short(newest)}: {on_newest} of {len(found)} recorded run(s) are on it"),
        ("started", f"{starts[0]} to {starts[-1]} UTC"),
        ("machine", "; ".join(machines)),
        ("depth", depth),
        ("time", time_text),
    )
    return "<dl class='facts'>" + "".join(
        f"<dt>{_esc(k)}</dt><dd>{_esc(v)}</dd>" for k, v in facts
    ) + "</dl>"  # fmt: skip


def _checks_cell(counts: dict[str, int] | None, *, ran: bool) -> str:
    """The overview's bar and count of checks, with the failed ones by state."""
    if counts is None:
        return "<span class='flag'>no check list</span>" if ran else "&mdash;"
    text = f"{_counts_bar(counts)}{counts['passed']}/{counts['checks']}"
    for key, word in (
        ("explained", "explained"),
        ("cause_open", "of them cause not known"),
        ("moved", "moved"),
        ("unexplained", "unexplained"),
        ("stale", "stale"),
    ):
        if counts.get(key):
            text += f" <span class='flag'>{counts[key]} {word}</span>"
    return text


def _overview_row(
    anchor: str, title: str, status: str, record: RunRecord | None, checks: str, newest: str | None
) -> str:
    commit = "&mdash;"
    if record is not None and record.git_sha:
        commit = _esc(_short(record.git_sha))
        if record.git_dirty:
            commit += " <span class='flag'>dirty</span>"
        if newest is not None and record.git_sha != newest:
            commit += " <span class='flag'>older commit</span>"
    wall = "&mdash;" if record is None else _esc(_duration(record.wall_s))
    if record is not None and record.beside:
        wall += (
            f" <span class='flag' title='measured beside {_esc(', '.join(record.beside))}'>"
            "under load</span>"
        )
    return (
        f"<tr><td>{_link(anchor, title)}</td><td>{_badge(status)}</td>"
        f"<td class='checks'>{checks}</td><td class='num'>{wall}</td>"
        f"<td>{_esc(record.depth) if record else '&mdash;'}</td><td>{commit}</td>"
        f"<td>{_esc(_date(record)) if record else '&mdash;'}</td></tr>"
    )


def _group_row(title: str, records: Sequence[RunRecord | None]) -> str:
    walls = [r.wall_s for r in records if r is not None and r.wall_s is not None]
    return (
        f"<tr class='group'><th colspan='7'>{_esc(title)}: {_esc(_duration(sum(walls)))} in "
        f"{len(walls)} of {len(records)} with a recorded run</th></tr>"
    )


def _overview_table(
    pytest_results: Sequence[PytestResult], results: Sequence[SuiteResult], newest: str | None
) -> str:
    rows: list[str] = []
    if pytest_results:
        rows.append(_group_row("Unit tests", [p.record for p in pytest_results]))
    rows.extend(
        _overview_row(p.spec.folder, p.spec.title, p.status, p.record, "&mdash;", newest)
        for p in pytest_results
    )
    for tier in TIERS:
        in_tier = [r for r in results if r.spec.tier == tier]
        if in_tier:
            rows.append(_group_row(TIER_WORDS.get(tier, tier), [r.record for r in in_tier]))
        for r in in_tier:
            checks = _checks_cell(r.counts, ran=r.summary is not None)
            absent = absent_datasets(r.spec, r.record)
            if absent:
                checks += f" <span class='flag'>without {_esc(', '.join(absent))}</span>"
            rows.append(
                _overview_row(r.spec.name, r.spec.title, r.status, r.record, checks, newest)
            )
    head = "".join(
        f"<th>{h}</th>"
        for h in ("benchmark", "status", "checks", "wall time", "depth", "commit", "started UTC")
    )
    return _scroll(
        f"<table class='overview'><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody>"
        "</table>"
    )


def _invocations_table(shown: Sequence[tuple[Invocation, list[str]]]) -> str:
    """Elapsed time of each invocation beside the sum of its runs' times."""
    if not shown:
        return ""
    rows = "".join(
        f"<tr><td>{html.escape(i.started_utc[:16].replace('T', ' '))}</td>"
        f"<td>{len(i.runs)}, {len(current)} still shown: {html.escape(', '.join(current))}</td>"
        f"<td class='num'>{i.cpu_jobs}</td>"
        f"<td class='num'>{'did not finish' if i.elapsed_s is None else f'{i.elapsed_s:.1f}'}</td>"
        f"<td class='num'>{i.sum_wall_s:.1f}</td></tr>"
        for i, current in shown
    )
    head = "".join(
        f"<th>{h}</th>"
        for h in ("invocation", "runs", "cpu jobs", "elapsed s", "sum of run times s")
    )
    return _collapsed(
        f"Invocations that made the runs shown here: {len(shown)} row(s)",
        "<p class='meta'>Runs that need no GPU go beside the others, so an invocation can take "
        "less time than its runs add up to.</p>"
        + _scroll(f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"),
    )


def _nav(pytest_results: Sequence[PytestResult], results: Sequence[SuiteResult]) -> str:
    def item(anchor: str, title: str, status: str, counts: dict[str, int] | None) -> str:
        right = status if counts is None else f"{counts['passed']}/{counts['checks']}"
        if counts is None and status == "PASS":
            right = ""
        return (
            f"<a href='#{_esc(anchor)}' title='{_esc(title)}: {_esc(status)}'>{_dot(status)}"
            f"<span class='t'>{_esc(title)}</span><span class='n'>{_esc(right)}</span></a>"
        )

    parts = [
        "<nav class='side'><div class='brand'>Inundation validation</div>",
        "<div class='sub'>status and checks passed of each benchmark</div>",
        "<a href='#overview'><span></span><span class='t'>Overview</span><span></span></a>",
    ]
    if pytest_results:
        parts.append("<h2>Unit tests</h2>")
        parts.extend(item(p.spec.folder, p.spec.title, p.status, None) for p in pytest_results)
    for tier in TIERS:
        in_tier = [r for r in results if r.spec.tier == tier]
        if in_tier:
            parts.append(f"<h2>{_esc(TIER_WORDS.get(tier, tier))}</h2>")
        parts.extend(item(r.spec.name, r.spec.title, r.status, r.counts) for r in in_tier)
    parts.append("</nav>")
    return "".join(parts)


def _broken_section(result: SuiteResult, exc: Exception) -> str:
    """The page of a benchmark whose result this module could not draw: the error and the log."""
    return (
        f"<section class='page' id='{_esc(result.spec.name)}'>"
        f"<h2 class='title'>{_esc(result.spec.title)} {_badge(result.status)}</h2>"
        f"<p>This page could not be drawn from the benchmark's files: {_esc(repr(exc))}. "
        "The run itself is as its status says; its files are in its folder.</p>"
        f"{_log_details('Console log', result.log_text)}</section>"
    )


def _broken_list(broken: Sequence[str]) -> list[str]:
    if not broken:
        return []
    items = "".join(
        f"<li><span class='dot other'></span><span>{text}</span></li>" for text in broken
    )
    return [
        f"<h4>Pages the report could not draw ({len(broken)})</h4>",
        f"<ul class='attention'>{items}</ul>",
    ]


def overall_status(statuses: Sequence[str]) -> str:
    """FAIL when any run is not quiet, else KNOWN FAILURES when any has them, else PASS.

    NOT RUN when nothing ran.
    """
    if any(status not in QUIET_STATUSES for status in statuses):
        return "FAIL"
    if KNOWN_FAILURES in statuses:
        return KNOWN_FAILURES
    return "PASS" if any(status in ("PASS", "SKIP", RECORDED) for status in statuses) else NOT_RUN


def render_results(
    pytest_results: Sequence[PytestResult],
    results: Sequence[SuiteResult],
    invocations: Sequence[Invocation] = (),
) -> str:
    """The standalone report for loaded results: one file, images inside it."""
    statuses = [p.status for p in pytest_results] + [r.status for r in results]
    records = [p.record for p in pytest_results] + [r.record for r in results]
    newest = newest_commit(records)
    shown = current_invocations(invocations, records)
    seen = list(dict.fromkeys(statuses))
    counts = ", ".join(f"{statuses.count(s)} {s}" for s in seen)
    generated = datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M UTC")
    not_run = [p.spec.title for p in pytest_results if p.status == NOT_RUN]
    not_run += [r.spec.title for r in results if r.status == NOT_RUN]
    media = Media()
    last = newest_invocation(invocations)
    skipped = _not_started(last)
    live = ""
    if last is not None and last.elapsed_s is None:
        live = (
            f" The newest invocation, started {_esc(last.started_utc[:16].replace('T', ' '))} "
            "UTC, has not written its end: it is still running, or it was stopped from "
            "outside."
        )
    until: object = getattr(last, "until", None)
    if until:
        live += f" It was given the time {_esc(until)} to end by."
    sections = [_pytest_section(p, newest) for p in pytest_results]
    broken: list[str] = []
    for r in results:
        try:
            sections.append(_suite_section(r, newest, media, skipped.get(r.spec.name)))
        except Exception as exc:  # noqa: BLE001  # one odd result must not cost the whole report
            broken.append(f"{_link(r.spec.name, r.spec.title)}: {_esc(repr(exc))}")
            sections.append(_broken_section(r, exc))
    overview = [
        "<section class='page' id='overview'>",
        f"<h1>Validation report {_badge(overall_status(statuses))}</h1>",
        f"<p class='meta'>Rendered {generated} from the output directory. Benchmarks and unit "
        f"test levels by status: {_esc(counts)}. The verdict fails on any run that failed "
        f"beyond its known failures, crashed, stalled or did not finish, and does not count the ones not run.{live}</p>",
        _what_ran(records, newest, shown),
        *_totals(results),
        *_attention_section(attention_items(pytest_results, results, newest, skipped), not_run),
        *_broken_list(broken),
        "<h3>Every benchmark</h3>",
        _overview_table(pytest_results, results, newest),
        _invocations_table(shown),
        "</section>",
    ]
    body = "\n".join([*overview, *sections])
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'/>"
        "<title>Inundation validation report</title>"
        f"<style>{_CSS}</style></head><body>{_nav(pytest_results, results)}"
        f"<main>{body}<noscript><p class='note'>The plots and animations of this page are "
        "attached when JavaScript runs.</p></noscript></main>"
        f"{''.join(media.blocks)}<script>{_JS}</script></body></html>"
    )
