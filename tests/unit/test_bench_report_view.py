"""The rendering half of the validation report, from synthetic output folders (CPU-only)."""

from __future__ import annotations

import html
import json
from typing import TYPE_CHECKING, Any

import pytest

from inundation.bench import common, report_figures, report_view
from inundation.bench.report import (
    PYTEST_LEVELS,
    SUITES,
    SuiteResult,
    render_html,
    render_results,
)
from inundation.bench.report_view import (
    Media,
    attention_items,
    check_words,
    checks_matrix,
    overall_status,
    placement,
)

from .test_bench_report import (
    BY_NAME,
    _checks_summary,  # pyright: ignore[reportPrivateUsage]
    _mixed_directory,  # pyright: ignore[reportPrivateUsage]
    _record,  # pyright: ignore[reportPrivateUsage]
    _write_run,  # pyright: ignore[reportPrivateUsage]
)

if TYPE_CHECKING:
    from pathlib import Path

_PLAN = "docs/implementation/72-checks-and-explanations/plan.md"


def _page(rendered: str, name: str) -> str:
    start = rendered.index(f"<section class='page' id='{name}'>")
    return rendered[start : rendered.index("</section>", start)]


# ── The page ─────────────────────────────────────────────────────────────────


def test_every_suite_has_a_page_with_its_description_and_a_navigation_entry() -> None:
    results = [SuiteResult(spec=spec, record=_record(spec.name), summary={}) for spec in SUITES]

    rendered = render_results([], results)

    assert rendered.count("<section class='page' id=") == len(SUITES) + 1
    for spec in SUITES:
        assert html.escape(spec.description).replace("\n", "<br/>") in _page(rendered, spec.name)
        assert f"<a href='#{spec.name}' title=" in rendered
    # The navigation names the tiers in words.
    for words in report_view.TIER_WORDS.values():
        assert f"<h2>{html.escape(words)}</h2>" in rendered


def test_the_page_is_full_width_and_tables_scroll_in_their_own_box() -> None:
    summary: dict[str, object] = {
        "correctness": [{"case": "a", "<future&field>": 1.5, "passed": True}]
    }
    result = SuiteResult(spec=SUITES[0], record=_record(SUITES[0].name), summary=summary)

    rendered = render_results([], [result])

    assert "grid-template-columns: 19rem minmax(0, 1fr)" in rendered
    assert "max-width: 1200px" not in rendered
    # A table of the harness is closed, says what it holds, and sits in a scrolling box.
    assert "<summary>Numbers of each case: 1 row(s), 3 column(s)</summary><div class='scroll'>" in (
        rendered
    )
    assert "position: sticky; top: 0" in rendered
    assert 'title="Benchmark scenario or sub-case."' in rendered
    assert 'title="Undocumented benchmark field: &lt;future&amp;field&gt;."' in rendered
    assert "<details open>" not in rendered


def test_plots_and_animations_are_kept_as_text_until_their_page_is_opened(tmp_path: Path) -> None:
    graph = tmp_path / "bad<&graph.png"
    gif = tmp_path / "animation.gif"
    graph.write_bytes(b"png")
    gif.write_bytes(b"gif")
    result = SuiteResult(
        spec=SUITES[0],
        record=_record(SUITES[0].name),
        summary={},
        graph_paths=[graph],
        gif_paths=[gif],
    )
    media = Media()

    section = report_view._suite_section(result, None, media)  # pyright: ignore[reportPrivateUsage]

    assert section.index("Plots drawn by the harness (1)") < section.index("Animations (1)")
    assert "bad&lt;&amp;graph.png" in section
    # No image data in the section itself: the browser gets it when the page is shown.
    assert "base64" not in section and "<img data-media='media-0'" in section
    assert media.blocks[0].startswith(
        "<script type='text/plain' id='media-0'>data:image/png;base64,"
    )
    # An animation waits for its button; b"gif" is no image, so it has no still.
    assert "<button type='button' data-play='media-1' data-poster=''>Play the animation" in section
    assert media.bytes == 6
    rendered = render_results([], [result])
    assert rendered.index("</main>") < rendered.index("data:image/gif;base64,")


def test_the_report_is_rendered_from_the_directory_with_every_state(tmp_path: Path) -> None:
    _mixed_directory(tmp_path)

    rendered = render_html(tmp_path)

    dambreak = _page(rendered, "dambreak")
    assert '<span class="badge pass">PASS</span>' in dambreak
    assert "older than the newest commit here (bbbbbbb)" in dambreak
    assert "with uncommitted changes" not in dambreak
    assert "with uncommitted changes" in _page(rendered, "parabolic_bowl")
    assert "older than" not in _page(rendered, "merewether")
    assert "<dd>field, full</dd>" in _page(rendered, "merewether")
    assert "log of dambreak" in dambreak and "Console log: 1 line(s)" in dambreak
    coruna = _page(rendered, "coruna")
    assert '<span class="badge recorded">RECORDED</span>' in coruna
    assert "Recorded before provenance" in coruna and "depth.png" in coruna
    liege = _page(rendered, "liege")
    assert '<span class="badge not-run">NOT RUN</span>' in liege
    assert "no run of it" in liege and "Console log" not in liege
    overview = _page(rendered, "overview")
    assert "<dd>bbbbbbb: 1 of 3 recorded run(s) are on it</dd>" in overview
    assert "<dd>full (1 run(s)), standard (2 run(s))</dd>" in overview
    assert "Analytical: against exact solutions: 36.5 s in 2 of 7 with a recorded run" in overview
    assert "Field: against surveyed events: 12.5 s in 1 of 2 with a recorded run" in overview
    # Older commits and changed code are listed; not-run suites are named on one line.
    assert "recorded on commit aaaaaaa, not on the newest commit here (bbbbbbb)" in overview
    assert "recorded with uncommitted changes in the tree" in overview
    assert f"Not run in this directory ({len(SUITES) - 4 + len(PYTEST_LEVELS)})" in overview
    # A recorded failure-free directory passes; not-run and pre-provenance suites do not count.
    assert 'Validation report <span class="badge pass">PASS</span>' in rendered


@pytest.mark.parametrize(
    "status", ["STALLED", "not started: would not finish before 06:30", "INTERRUPTED", "ERROR"]
)
def test_a_status_the_page_does_not_know_is_shown_as_written(tmp_path: Path, status: str) -> None:
    _write_run(tmp_path, "malpasset", status=status, exit_code=None, skip_reason="deadline 06:30")
    _write_run(tmp_path, "dambreak", summary=_checks_summary("dambreak"))

    rendered = render_html(tmp_path)

    css = {"INTERRUPTED": "interrupted", "ERROR": "error", "STALLED": "error"}.get(status, "other")
    page = _page(rendered, "malpasset")
    assert f'<span class="badge {css}">{html.escape(status)}</span>' in page
    assert f"Status {html.escape(status)}, exit code none" in page or status == "INTERRUPTED"
    overview = _page(rendered, "overview")
    assert "did not start, or ended in a state that is not a verdict (1)" in overview
    assert "Last line of its log: log of malpasset" in overview or status == "INTERRUPTED"
    assert "Reason recorded: deadline 06:30" in overview or status == "INTERRUPTED"
    assert 'Validation report <span class="badge fail">FAIL</span>' in rendered
    assert overall_status([status, "PASS"]) == "FAIL"


def test_attempts_and_runs_not_started_for_time_are_shown(tmp_path: Path) -> None:
    attempts = [
        {"attempt": 1, "started_utc": "2026-12-28T10:00:00Z", "wall_s": 120.0, "exit_code": 1,
         "status": "STALLED"},
        {"attempt": 2, "started_utc": "2026-12-28T11:00:00Z", "wall_s": 30.0, "exit_code": 0,
         "status": "PASS"},
    ]  # fmt: skip
    started = "2026-12-28T10:00:00.000000Z"
    _write_run(
        tmp_path, "dambreak", summary=_checks_summary("dambreak"), attempts=attempts,
        invocation=started, status="FAIL", exit_code=1,
    )  # fmt: skip
    _write_run(tmp_path, "malpasset", summary=_checks_summary(), status="FAIL", exit_code=1)
    # A run without one of its datasets stands before malpasset in the registry.
    _write_run(tmp_path, "network_stress", summary=_checks_summary("network_stress"),
               datasets={"swmm-qa": False})  # fmt: skip
    late = "not started: would not finish before 06:30"
    (tmp_path / "invocations.json").write_text(
        json.dumps([{"started_utc": started, "cpu_jobs": 1, "runs": {"dambreak": 30.0},
                     "elapsed_s": None, "until": "2026-12-29T06:30:00+01:00",
                     "not_started": {"malpasset": late}}]),
        encoding="utf-8",
    )  # fmt: skip

    rendered = render_html(tmp_path)
    overview = _page(rendered, "overview")

    said = (
        "attempt 1: STALLED, after 2.0 min, exit code 1; attempt 2: PASS, after 30.0 s, exit code 0"
    )
    assert "Runs that took more than one attempt (1)" in overview and said in overview
    assert (
        f"{late} in the newest invocation; its page shows what its folder held before" in overview
    )
    assert (
        "has not written its end: it is still running, or it was stopped from outside" in overview
    )
    assert "It was given the time 2026-12-29T06:30:00+01:00 to end by." in overview
    assert f"It took more than one attempt: {said}." in _page(rendered, "dambreak")
    assert f"<dt>attempts</dt><dd>{said}</dd>" in _page(rendered, "dambreak")
    assert f"In the newest invocation this benchmark was {late}." in _page(rendered, "malpasset")
    assert "ran thinner without the dataset(s) swmm-qa" in overview


def test_the_verdict_of_a_directory() -> None:
    assert overall_status([]) == "NOT RUN"
    assert overall_status(["NOT RUN", "NOT RUN"]) == "NOT RUN"
    assert overall_status(["PASS", "SKIP", "NOT RUN", "RECORDED"]) == "PASS"
    assert overall_status(["PASS", "FAIL"]) == "FAIL"


# ── The top of the report ────────────────────────────────────────────────────


def test_the_top_counts_checks_and_lists_what_needs_attention_in_words(tmp_path: Path) -> None:
    _write_run(tmp_path, "malpasset", summary=_checks_summary(), status="FAIL", exit_code=1)
    _write_run(tmp_path, "dambreak", summary={"correctness": [{"case": "a", "passed": True}]})

    rendered = render_html(tmp_path)
    overview = _page(rendered, "overview")

    assert "Checks: 5 of 8 passed, in 1 benchmark(s) with a check list" in overview
    for count, label in (
        (5, "passed"),
        (1, "failed, explained, unchanged"),
        (1, "failed, explained, but moved"),
        (1, "failed, no explanation"),
        (1, "context, not judged"),
        (1, "not checked"),
    ):
        assert f"<div class='tile'><b>{count}</b><span>" in overview
        assert f"{label}</span></div>" in overview
    assert "2 failed check(s) need attention today" in overview
    assert "1 explanation(s) are stale" in overview
    # One line per item, in words built from the check's own fields.
    assert "Failed checks without an explanation (1)" in overview
    assert (
        "arrival at S10 (run dx20): the value is 150 s; allowed: 90 to 110 s; measured: 100 s. "
        "No explanation is written." in overview
    )
    assert "Failed checks whose value moved since their explanation was written (1)" in overview
    assert (
        "arrival at S9 (run dx20): the value is 140 s; allowed: 90 to 110 s; measured: 100 s. "
        "It was 125 s when the explanation was written on 2026-12-28." in overview
    )
    assert "Explanations on checks that pass now (1)" in overview
    assert "arrival at B (run dx20): the value is 99 s" in overview
    assert "Results without a check list (1)" in overview
    # The overview row: a bar of the four states, the count, and the failed ones by state.
    assert (
        "title='5 passed'></i>" in overview and "title='1 failed, no explanation'></i>" in overview
    )
    assert (
        "</span>5/8 <span class='flag'>1 explained</span> <span class='flag'>1 moved</span> "
        "<span class='flag'>1 unexplained</span> <span class='flag'>1 stale</span></td>" in overview
    )
    assert "<span class='flag'>no check list</span>" in overview
    # An explanation does not turn the verdict.
    assert 'Validation report <span class="badge fail">FAIL</span>' in rendered


def test_attention_is_empty_for_a_clean_directory(tmp_path: Path) -> None:
    block = _checks_summary()
    block["checks"]["checks"] = [row for row in block["checks"]["checks"] if row["passed"]]
    for row in block["checks"]["checks"]:
        row["stale_explanation"] = False
    _write_run(tmp_path, "malpasset", summary=block)
    from inundation.bench.report import load_results

    pytest_results, results = load_results(tmp_path)

    assert attention_items(pytest_results, results, "a" * 40) == []
    assert "Nothing: no item of the kinds listed in this report was found." in render_html(tmp_path)


# ── One benchmark ────────────────────────────────────────────────────────────


def test_a_benchmark_page_shows_pictures_then_the_failed_checks_in_words(tmp_path: Path) -> None:
    _write_run(tmp_path, "malpasset", summary=_checks_summary(), status="FAIL", exit_code=1)

    page = _page(render_html(tmp_path), "malpasset")

    assert "Checks: 5 of 8 passed; 3 failed: 1 explained and unchanged" in page
    order = [
        page.index(text)
        for text in (
            "Every comparison with a reference",
            "<h3>Failed checks</h3>",
            "<h3>Stale explanations",
            "Passed checks: 5 row(s)",
            "Context comparisons, shown and not judged: 1 row(s)",
            "Not checked: 1 row(s)",
            "Run details and command",
            "Console log",
        )
    ]
    assert order == sorted(order)
    failed = page[page.index("<h3>Failed checks</h3>") : page.index("<h3>Stale")]
    # Without explanation first, then moved, then explained and unchanged.
    cards = [
        failed.index(f"<article class='failure {s}'>")
        for s in ("unexplained", "moved", "explained")
    ]
    assert cards == sorted(cards)
    assert "No explanation is written at these checks." in failed
    assert "the wave is late at the gauge &lt;S8&gt;" in failed
    assert "<b>Why:</b> one roughness cannot fit both data sets" in failed
    assert f"Documented in <code>{_PLAN}</code>" in failed
    assert "The value is 125 s; allowed: 90 to 110 s; measured: 100 s." in failed
    assert "It was 125 s when the explanation was written on 2026-12-28." in failed
    assert "Limit from: worst published model" in failed
    assert "the mark lies below the ground of the 1931 map" in page
    assert "identical repeats need two or more" in page
    # The health checks are a second, closed chart when none of them failed.
    assert "Health of each run (finite values, no negative depth, volume balance): 3 check(s) " in (
        page
    )


def test_a_summary_without_the_block_still_renders_and_draws_its_bands(tmp_path: Path) -> None:
    band = {"run": "a", "point": "P1", "quantity": "peak_level_m", "value": 3.0, "low": 1.0,
            "high": 2.0, "reference": 1.5, "reference_name": "measured", "verdict": "above"}  # fmt: skip
    old = {
        "correctness": [{"case": "a", "passed": True}],
        "report_only": {"rows": [band], "comparison": []},
    }
    _write_run(tmp_path, "valley_flooding", summary=old)

    page = _page(render_html(tmp_path), "valley_flooding")

    assert "No check list: this harness, or this result, is from before" in page
    assert "Comparisons with published bands (not judged)" in page
    assert "<b class='mk context' style='left:97.0%'></b>" in page
    assert "Against published bands (older format: not judged): 1 row(s)" in page
    assert "<h3>Failed checks</h3>" not in page


# ── The chart of checks ──────────────────────────────────────────────────────


def _row(**fields: Any) -> dict[str, Any]:
    base: dict[str, Any] = {"id": "r/p/q", "run": "r", "quantity": "q", "unit": "m", "passed": True,
                            "state": "passed", "low": None, "high": None, "reference": None}  # fmt: skip
    return {**base, **fields}


def _placed(**fields: Any) -> tuple[float, float, float, bool, float | None]:
    found = placement(_row(**fields))
    assert found is not None
    u, start, end, clipped, reference = found
    rounded = None if reference is None else round(reference, 4)
    return round(u, 4), round(start, 4), round(end, 4), clipped, rounded


def test_a_value_is_placed_on_its_own_limit() -> None:
    # Both limits: the range is the middle third, the reference a tick inside it.
    assert _placed(value=15.0, low=10.0, high=20.0, reference=12.5) == (
        0.5,
        0.3333,
        0.6667,
        False,
        0.4167,
    )
    # Far outside: drawn at the edge and flagged.
    assert _placed(value=99.0, low=10.0, high=20.0) == (0.97, 0.3333, 0.6667, True, None)
    # An upper limit alone: zero at the left edge, the limit at two thirds.
    assert _placed(value=0.5, high=1.0) == (0.3333, 0.0, 0.6667, False, None)
    assert _placed(value=1e-9, high=1.0) == (0.03, 0.0, 0.6667, False, None)
    assert _placed(value=3.0, high=1.0) == (0.97, 0.0, 0.6667, True, None)
    # A lower limit alone: the limit at one third.
    assert _placed(value=2.0, low=1.0) == (0.6667, 0.3333, 1.0, False, None)
    # Nothing to scale: yes-or-no, no value, no limit.
    assert placement(_row(value=True)) is None
    assert placement(_row(value=None, low=1.0, high=2.0)) is None
    assert placement(_row(value=3.0)) is None
    assert placement(_row(value=float("nan"), high=2.0)) is None


def test_the_chart_is_made_from_the_checks_block_alone() -> None:
    block = _checks_summary()["checks"]
    rows = [r for r in block["checks"] if r["kind"] != "health"] + block["context"]

    chart = checks_matrix(rows)

    # A row per point of the run, a column per quantity, a mark in each state.
    assert "<tr class='group'><th colspan='3'>dx20</th></tr>" in chart
    for point in ("A", "S8", "S9", "S10", "B", "P13"):
        assert f"<tr><th>{point}</th>" in chart
    assert "<th>arrival s</th><th>peak</th>" in chart
    for state in ("passed", "explained", "moved", "unexplained"):
        assert f"<b class='mk {state}" in chart
    # 150 s against 90 to 110 s is beyond the cell: clipped. The context row has no limit.
    assert "<b class='mk unexplained clip' style='left:97.0%'></b>" in chart
    assert "<span class='trk txt '" in chart and ">21</span>" in chart
    assert (
        "arrival at S10 (run dx20): the value is 150 s; allowed: 90 to 110 s; measured: 100 s."
        in (chart)
    )
    assert checks_matrix([]) == ""


def test_health_checks_are_a_row_per_run_and_a_second_window_gets_its_own_row() -> None:
    health = [r for r in _checks_summary()["checks"]["checks"] if r["kind"] == "health"]
    chart = checks_matrix(health)
    assert "<th>run</th><th>finite</th><th>min depth m</th><th>volume balance</th>" in chart
    assert "<tr><th>dx20</th>" in chart and "class='group'" not in chart
    # Yes-or-no: a mark without a range.
    assert "<span class='trk yn '" in chart

    windows = [
        _row(id="r/P1/level_m@600s", value=1.0, low=0.0, high=2.0),
        _row(id="r/P1/level_m@1200s", value=1.5, low=0.0, high=2.0),
    ]
    chart = checks_matrix(windows)
    assert chart.count("<th>level m</th>") == 1
    assert "<tr><th>P1</th>" in chart and "<tr><th>P1 @1200s</th>" in chart


def test_a_check_in_words() -> None:
    assert (
        check_words(_row(value=1.5, low=1.0, high=2.0)) == "the value is 1.5 m; allowed: 1 to 2 m"
    )
    assert check_words(_row(value=False, unit="")) == "the answer is no; it must be yes"
    assert check_words(_row(value=None, high=2.0)) == "the value is no value; allowed: at most 2 m"
    context = {"id": "a", "quantity": "q", "value": 2.0, "reference": 1.0, "reference_name": "lab"}
    assert check_words(context) == "the value is 2; lab: 1"


def test_the_checks_file_of_a_real_harness_shape_round_trips_through_json(tmp_path: Path) -> None:
    # What the page reads is what json wrote: NaN and None values must not break a cell.
    summary = _checks_summary()
    summary["checks"]["checks"][0]["value"] = None
    summary["checks"]["context"][0]["value"] = float("nan")
    _write_run(tmp_path, "malpasset", summary=json.loads(json.dumps(summary)))
    assert "Every comparison with a reference" in _page(render_html(tmp_path), "malpasset")
    assert BY_NAME["malpasset"].title in render_html(tmp_path)


# ── Figures from a benchmark's own numbers ───────────────────────────────────


def _band_check(run: str, point: str, value: float) -> dict[str, Any]:
    band = {"run": run, "point": point, "quantity": "peak_level_m", "window": [None, 600.0]}
    return {"id": f"{run}/{point}/peak_level_m@600s", "run": run, "quantity": f"{point} peak",
            "value": value, "low": 9.0, "high": 11.0, "reference": 10.0,
            "reference_name": "measured", "passed": 9.0 <= value <= 11.0, "band": band}  # fmt: skip


def test_band_checks_become_one_figure_per_quantity() -> None:
    rows = [_band_check(run, point, value) for run, point, value in
            (("a", "P1", 10.5), ("a", "P2", 12.0), ("b", "P1", 9.5), ("b", "P2", 10.0))]  # fmt: skip
    [figure] = report_figures.build("any_benchmark", {"checks": {"checks": rows, "context": []}})

    assert figure.title == "peak level m: each point against its published range"
    assert figure.svg.startswith("<svg") and figure.note == ""
    # A row per point with its window, a mark per run, the range as a bar.
    assert ">P1 to 600 s</text>" in figure.svg and ">P2 to 600 s</text>" in figure.svg
    assert figure.svg.count("<circle class='s1 pt'") == 2 + 1  # two marks and the legend
    assert figure.svg.count("<circle class='s2 pt'") == 2 + 1
    assert figure.svg.count("<rect class='band'") == 2 + 1
    assert "peak level m minus the reference (measured)" in figure.svg
    assert "<title>P2 to 600 s, a: 2</title>" in figure.svg
    # A fourth run is left out and named.
    more = rows + [_band_check(run, "P1", 10.0) for run in ("c", "d")]
    [figure] = report_figures.build("any_benchmark", {"checks": {"checks": more}})
    assert figure.note == "Not drawn, to keep the runs apart: d."


def test_band_rows_of_a_result_from_before_the_checks_are_drawn_too() -> None:
    old = [
        {"run": "a", "point": point, "quantity": "arrival_s", "window": [None, None],
         "value": value, "low": 90.0, "high": 110.0}
        for point, value in (("S6", 100.0), ("S7", 130.0))
    ]  # fmt: skip
    [figure] = report_figures.build("malpasset", {"report_only": {"rows": old}})
    assert "arrival s minus the middle of the allowed range" in figure.svg
    assert ">S6</text>" in figure.svg and ">S7</text>" in figure.svg


@pytest.mark.parametrize(
    ("name", "summary", "titles"),
    [
        (
            "merewether",
            {"published_levels": [
                {"run": "fv1_heun", "point": "M1", "source": source, "published_m": level,
                 "run_m": 23.5}
                for source, level in (("field", 23.4), ("physical_model", 23.3), ("tuflow_1m", 23.6))
            ]},
            ["Final level at the flood marks"],
        ),
        (
            "coruna",
            {"correctness": [{"case": "T01", "share_measured": [0.4, 0.6], "share_model": [0.5, 0.5],
                              "inlet_t_rise_measured_s": [170.0, 180.0],
                              "inlet_t_rise_model_s": [160.0, float("nan")],
                              "inlet_t_fall_measured_s": [370.0], "inlet_t_fall_model_s": [380.0]}]},
            ["Share of the flow", "Inlet rise time", "Inlet fall time"],
        ),
        (
            "dambreak_building",
            {"lab_velocity": {"windows": [
                {"run": run, "point": "G3", "quantity": "mean_speed_ms", "window": [t, t + 2.0],
                 "value": 1.0 + shift, "low": 0.8, "high": 1.3, "measured_median": 1.1}
                for run, shift in (("6A-fv1_heun", 0.0), ("6A-muscl_heun", 0.2))
                for t in (4.0, 6.0, 8.0)
            ]}},
            ["Velocity at the laboratory gauges"],
        ),
        (
            "liege",
            {"correctness": [{"series": "Fr0_2", "split_pct": {"1": 30.0, "2": 70.0},
                              "measured_split_pct": {"1": 29.0, "2": 71.0},
                              "depth_m": {"A": 0.2}, "measured_depth_m": {"A": 0.21}}]},
            ["Outflow split", "Depth at the three inlets"],
        ),
        (
            "exact_solutions",
            {"correctness": [{"case": "toro1", "scheme": scheme, "nx": [100, 200], "l1": [0.02, 0.01]}
                             for scheme in ("fv1_heun", "muscl_heun")]},
            ["Error against grid size"],
        ),
        (
            "urban_surcharge",
            {"manhole_series": {
                "fv1_heun": {"t_min": [0.0, 1.0, 2.0], "q_m3s": [0.0, 2.0, 1.0]},
                "one-way reference": {"t_min": [0.0, 1.0, 2.0], "q_m3s": [0.0, 2.1, 0.9]},
            }},
            ["Discharge out of the surcharging manhole"],
        ),
        (
            "flood_propagation",
            {"correctness": [{"gauge_radii_m": [10.0, 20.0], "arrival_s": [1.0, 2.0],
                              "arrival_ref_s": [1.1, 2.1]}]},
            ["Arrival time, depth and speed"],
        ),
    ],
)  # fmt: skip
def test_a_benchmark_figure_is_drawn_from_its_summary_and_degrades_to_a_note(
    name: str, summary: dict[str, Any], titles: list[str]
) -> None:
    drawn = report_figures.build(name, summary)
    assert [f.title.startswith(t) for f, t in zip(drawn, titles, strict=True)] == [True] * len(
        titles
    )
    assert all(f.svg and "NaN" not in f.svg and "nan" not in f.svg for f in drawn)

    # Without its fields every figure is a note naming what is absent, and nothing raises.
    absent = report_figures.build(name, {"correctness": [{"case": "a"}]})
    assert len(absent) == len(titles)
    assert all(not f.svg and "no" in f.note for f in absent)
    # A field of the wrong shape is not drawn either.
    wrong = dict.fromkeys(summary, "text")
    assert all(not f.svg for f in report_figures.build(name, wrong))


def test_a_benchmark_without_a_builder_or_bands_has_no_figure() -> None:
    assert report_figures.build("parabolic_bowl", {"correctness": [{"case": "a"}]}) == []


def test_the_page_shows_the_figures_and_the_notes_of_the_absent_ones(tmp_path: Path) -> None:
    summary = _checks_summary("coruna")
    summary["correctness"] = [{"case": "T01", "share_measured": [0.4], "share_model": [0.5]}]
    _write_run(tmp_path, "coruna", summary=summary, status="FAIL", exit_code=1)

    page = _page(render_html(tmp_path), "coruna")

    assert "<h3>Figures from this run's numbers</h3>" in page
    assert "<figure class='chart'><figcaption>Share of the flow taken by each inlet" in page
    assert (
        "Figure &ldquo;Inlet rise time, model beside measured&rdquo; is not drawn: no case of "
        "summary.json has inlet_t_rise_measured_s and inlet_t_rise_model_s" in page
    )
    assert page.index("Figures from this run") < page.index("Every comparison with a reference")


def test_charts_scale_and_skip_what_cannot_be_drawn() -> None:
    assert report_figures.xy_chart([], x_label="x", y_label="y") == ""
    nan = float("nan")
    series = [report_figures.Series("a", [1.0, 2.0, 3.0], [nan, 5.0, 7.0])]
    chart = report_figures.xy_chart(series, x_label="x", y_label="y", log_y=True)
    assert chart.count("<circle class='s1 pt'") == 2 + 1 and "nan" not in chart
    assert report_figures.range_chart([], x_label="x") == ""


def test_a_result_the_page_cannot_draw_costs_one_page_not_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_run(tmp_path, "malpasset", summary=_checks_summary(), status="FAIL", exit_code=1)
    _write_run(tmp_path, "dambreak", summary=_checks_summary("dambreak"))

    def build(name: str, summary: dict[str, Any]) -> list[report_figures.Figure]:
        if name == "malpasset":
            raise RuntimeError("odd <shape>")
        del summary
        return []

    monkeypatch.setattr(report_figures, "build", build)

    rendered = render_html(tmp_path)

    assert "Pages the report could not draw (1)" in _page(rendered, "overview")
    broken = _page(rendered, "malpasset")
    assert (
        "could not be drawn from the benchmark's files: RuntimeError(&#x27;odd &lt;shape&gt;&#x27;)"
        in (broken)
    )
    assert "log of malpasset" in broken
    assert "Every comparison with a reference" in _page(rendered, "dambreak")


# ── KNOWN FAILURES ───────────────────────────────────────────────────────────


def _failing_summary(*, value: float = 125.0, cause_known: bool | None = True) -> dict[str, Any]:
    """One failed check, explained at 125 s; ``cause_known`` None is a result from before it."""
    explained = common.Explanation(
        what="the wave is late", why="two candidates", written_on="2026-12-28",
        documented_in="docs/implementation/72-checks-and-explanations/plan.md",
        value_when_written=125.0, cause_known=cause_known is not False,
    )  # fmt: skip
    check = common.check_near(
        "a/arrival_s",
        "arrival",
        value,
        100.0,
        10.0,
        basis="the laboratory",
        reference_name="measured",
        explained=explained,
    )
    block = common.checks_summary("malpasset", [check])
    if cause_known is None:
        del block["checks"][0]["explanation"]["cause_known"]
    return {"checks": block}


@pytest.mark.parametrize(
    ("summary", "status", "code"),
    [
        (_failing_summary(), "KNOWN FAILURES", 0),
        (_failing_summary(cause_known=None), "KNOWN FAILURES", 0),
        (_failing_summary(cause_known=False), "FAIL", 1),
        (_failing_summary(value=140.0), "FAIL", 1),
        (_failing_summary(value=115.0), "FAIL", 1),  # better, and still moved
        (_checks_summary(), "FAIL", 1),
    ],
)
def test_only_explained_unchanged_failures_of_a_known_cause_are_known_failures(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    summary: dict[str, Any],
    status: str,
    code: int,
) -> None:
    from inundation.bench.report import main

    _write_run(tmp_path, "malpasset", summary=summary, status="FAIL", exit_code=1)

    assert main(["--render-only", "--output-dir", str(tmp_path)]) == code

    assert capsys.readouterr().out.rstrip().endswith(f"RESULT: {status}")
    page = (tmp_path / "report.html").read_text(encoding="utf-8")
    css = "known" if code == 0 else "fail"
    assert f'Validation report <span class="badge {css}">{status}</span>' in page
    assert f'<span class="badge {css}">{status}</span>' in _page(page, "malpasset")


def test_an_explanation_without_a_known_cause_needs_attention(tmp_path: Path) -> None:
    summary = _failing_summary(cause_known=False)
    _write_run(tmp_path, "malpasset", summary=summary, status="FAIL", exit_code=1)
    rendered = render_html(tmp_path)
    overview = _page(rendered, "overview")
    assert "Failed checks whose explanation does not establish the cause (1)" in overview
    assert "1 failed check(s) need attention today" in overview
    assert "failed, explained, unchanged, cause not known</h4>" in _page(rendered, "malpasset")


def test_a_crash_or_a_failure_without_failed_checks_is_never_a_known_failure() -> None:
    from inundation.bench.report import check_counts, verdict

    known = check_counts(_failing_summary()["checks"])
    assert verdict("ERROR", known) == "ERROR"
    assert verdict("STALLED", known) == "STALLED"
    assert verdict("FAIL", None) == "FAIL"
    assert verdict("FAIL", {**known, "failed": 0, "explained": 0}) == "FAIL"
    assert overall_status(["PASS", "KNOWN FAILURES"]) == "KNOWN FAILURES"
    assert overall_status(["KNOWN FAILURES", "STALLED"]) == "FAIL"
