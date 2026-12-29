"""Tests for the checks, context comparisons and explanations of bench/common.py.

No GPU and no solver: the rule of docs/implementation/72-checks-and-explanations/plan.md
on made-up values.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from inundation.bench.common import (
    REPO_ROOT,
    Band,
    Check,
    Context,
    Explanation,
    NotChecked,
    band_check,
    band_context,
    band_placement,
    band_rows,
    check_limit,
    check_near,
    check_range,
    check_true,
    checks_line,
    checks_summary,
    context,
    format_checks,
    health_checks,
    merge_check_blocks,
)
from inundation.bench.report import SUITES

NAN = float("nan")
DOCS = "docs/implementation/72-checks-and-explanations/plan.md"


def explanation(value: float | bool | None = 12.0, **changes: Any) -> Explanation:
    fields: dict[str, Any] = {
        "what": "the front is late",
        "why": "cause not investigated",
        "documented_in": DOCS,
        "value_when_written": value,
        "written_on": "2026-12-28",
    }
    return Explanation(**(fields | changes))


def late(value: float, explained: Explanation | None = None, check_id: str = "a/late") -> Check:
    return check_range(
        check_id, "arrival", value, 0.0, 10.0, basis="the laboratory's ±5 s", explained=explained
    )


def by_id(block: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["id"]: row for row in block["checks"]}


# ── A check ──────────────────────────────────────────────────────────────────


def test_a_check_passes_inside_its_limits_and_fails_outside() -> None:
    assert late(10.0).passed
    assert not late(10.01).passed
    assert check_limit("e", "error", 0.2, 0.3, basis="exact solution").passed
    assert not check_limit("e", "error", 0.31, 0.3, basis="exact solution").passed
    near = check_near("t", "time", 104.0, 100.0, 5.0, basis="±5 s", reference_name="measured")
    assert (near.low, near.high, near.reference, near.passed) == (95.0, 105.0, 100.0, True)
    assert check_range("l", "level", 3.0, 2.0, None, basis="b").passed


@pytest.mark.parametrize("value", [NAN, float("inf")])
def test_a_value_that_is_not_finite_fails_and_is_stored_as_no_value(value: float) -> None:
    check = late(value)
    assert (check.value, check.passed) == (None, False)
    json.dumps(checks_summary("x", [check]), allow_nan=False)


def test_a_check_needs_the_basis_of_its_limit_and_a_limit() -> None:
    with pytest.raises(ValueError, match="basis"):
        check_range("a", "q", 1.0, 0.0, 2.0, basis=" ")
    with pytest.raises(ValueError, match="needs a limit"):
        check_range("a", "q", 1.0, None, None, basis="b")


def test_passed_cannot_be_set_against_the_value() -> None:
    with pytest.raises(ValueError, match="does not follow"):
        Check("a", "q", 11.0, 0.0, 10.0, "b", passed=True)
    with pytest.raises(ValueError, match="does not follow"):
        Check("a", "q", None, 0.0, 10.0, "b", passed=True)


def test_an_id_has_no_spaces_and_starts_with_its_run() -> None:
    with pytest.raises(ValueError, match="without spaces"):
        check_true("T01 free", "q", True, basis="b")
    with pytest.raises(ValueError, match="must start with its run"):
        check_true("other/q", "q", True, basis="b", run="T01")
    assert check_true("T01/q", "q", True, basis="b", run="T01").run == "T01"


# ── An explanation ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"what": " "}, "non-empty what"),
        ({"why": ""}, "non-empty why"),
        ({"documented_in": ""}, "non-empty documented_in"),
        ({"documented_in": "docs/no-such-file.md"}, "path in the repository"),
        ({"documented_in": "/etc/hosts"}, "path in the repository"),
        ({"written_on": "28.12.2026"}, "written_on"),
        ({"value_when_written": NAN}, "finite"),
        ({"tolerance": -1.0}, "tolerance"),
    ],
)
def test_an_explanation_is_checked_when_it_is_made(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        explanation(**changes)


def test_the_documented_path_may_carry_an_anchor() -> None:
    assert explanation(documented_in=DOCS + "#the-rule").documented_in.endswith("#the-rule")


def test_the_same_explanation_serves_another_check_with_its_own_value() -> None:
    other = explanation(12.0).at(40.0)
    assert (other.value_when_written, other.why) == (40.0, "cause not investigated")


# ── The states of rule 3, and stale ──────────────────────────────────────────


def test_failed_and_explained_and_unchanged() -> None:
    block = checks_summary("x", [late(12.0, explanation(12.0))])
    row = block["checks"][0]
    assert (row["passed"], row["state"]) == (False, "explained")
    assert row["explanation"]["documented_in"] == DOCS
    assert block["passed"] is False


@pytest.mark.parametrize("value", [12.2, 11.8, 30.0, NAN])
def test_failed_and_explained_but_moved_in_either_direction(value: float) -> None:
    # 1 % of 12 is 0.12: 11.8 is nearer the limit and has moved all the same.
    block = checks_summary("x", [late(value, explanation(12.0))])
    assert block["checks"][0]["state"] == "moved"
    assert block["counts"]["moved"] == 1


def test_within_the_tolerance_the_failure_has_not_moved() -> None:
    assert checks_summary("x", [late(12.1, explanation(12.0))])["checks"][0]["state"] == "explained"
    wide = explanation(12.0, tolerance=1.0)
    assert checks_summary("x", [late(12.9, wide)])["checks"][0]["state"] == "explained"
    assert checks_summary("x", [late(13.1, wide)])["checks"][0]["state"] == "moved"


def test_no_value_and_yes_or_no_checks_compare_exactly() -> None:
    assert checks_summary("x", [late(NAN, explanation(None))])["checks"][0]["state"] == "explained"
    assert checks_summary("x", [late(12.0, explanation(None))])["checks"][0]["state"] == "moved"
    dry = check_true("dry", "stays dry", False, basis="b", explained=explanation(False))
    assert checks_summary("x", [dry])["checks"][0]["state"] == "explained"


def test_failed_without_an_explanation() -> None:
    block = checks_summary("x", [late(12.0)])
    assert (block["checks"][0]["state"], block["checks"][0]["explanation"]) == ("unexplained", None)


def test_an_explanation_on_a_check_that_passes_is_stale_and_the_check_still_passes() -> None:
    block = checks_summary("x", [late(9.0, explanation(12.0))])
    row = block["checks"][0]
    assert (row["passed"], row["state"], row["stale_explanation"]) == (True, "passed", True)
    assert (block["passed"], block["counts"]["stale"]) == (True, 1)
    assert any(line.startswith("  STALE") for line in format_checks(block))


def test_the_verdict_fails_in_all_three_states_and_the_counts_keep_them_apart() -> None:
    block = checks_summary(
        "x",
        [
            late(5.0, check_id="a/ok"),
            late(12.0, explanation(12.0), "a/explained"),
            late(15.0, explanation(12.0), "a/moved"),
            late(12.0, check_id="a/unexplained"),
            late(9.0, explanation(12.0), "a/stale"),
            context("a/gauge", "depth", 1.0, reason="below the survey's accuracy"),
            NotChecked("a/repeats", "repeats", "one run"),
        ],
    )
    assert block["passed"] is False
    assert block["counts"] == {
        "checks": 5,
        "passed": 2,
        "failed": 3,
        "explained": 1,
        "moved": 1,
        "unexplained": 1,
        "stale": 1,
        "context": 1,
        "not_checked": 1,
    }
    assert checks_line(block["counts"]) == (
        "checks: 2 of 5 passed; 3 failed: 1 explained and unchanged, 1 explained but moved, "
        "1 without explanation; 1 stale explanation(s); 1 context, 1 not checked"
    )
    for state in ("explained", "moved", "unexplained"):
        only = [late(1.0, check_id="a/ok"), late(12.0, check_id=f"a/{state}")]
        assert checks_summary("x", only)["passed"] is False


def test_every_check_passing_passes() -> None:
    block = checks_summary("x", [late(1.0)])
    assert block["passed"] is True
    assert checks_line(block["counts"]) == "checks: 1 of 1 passed; 0 context, 0 not checked"


# ── Context, and what the summary refuses ────────────────────────────────────


def test_a_comparison_without_a_verdict_needs_its_reason() -> None:
    with pytest.raises(ValueError, match="needs the reason"):
        context("g", "depth at the gauge", 1.0, reason="  ")
    with pytest.raises(ValueError, match="needs the reason"):
        Context("g", "depth", 1.0, "")
    shown = context("g", "depth", NAN, reason="the rise is below the survey's accuracy")
    assert (shown.value, "passed" in shown.to_row()) == (None, False)


def test_the_summary_takes_checks_context_and_not_checked_only() -> None:
    row: Any = band_placement(_band(), 1.0)
    with pytest.raises(TypeError, match="a comparison is a check, or context with its reason"):
        checks_summary("x", [late(1.0), row])


def test_a_benchmark_without_a_check_and_a_repeated_id_are_refused() -> None:
    with pytest.raises(ValueError, match="no check"):
        checks_summary("x", [context("g", "depth", 1.0, reason="r")])
    with pytest.raises(ValueError, match="more than once"):
        checks_summary("x", [late(1.0), late(2.0)])


# ── Bands ────────────────────────────────────────────────────────────────────


def _band(uncertainty: float = 0.5) -> Band:
    return Band("G1", "peak_level_m", NAN, 100.0, 1.0, 2.0, uncertainty, NAN, NAN, 1.4, "lab",
                "Figure 4", "p. 12")  # fmt: skip


def test_a_band_becomes_a_check_on_its_widened_range() -> None:
    check = band_check(_band(), 2.4, run="dx20")
    assert (check.id, check.low, check.high, check.passed) == (
        "dx20/G1/peak_level_m@100s", 0.5, 2.5, True
    )  # fmt: skip
    assert check.basis == "Figure 4, p. 12; widened by its uncertainty of 0.5"
    assert (check.reference, check.reference_name) == (1.4, "lab")
    outside = band_check(_band(), 2.6, run="dx20")
    assert not outside.passed
    (row,) = band_rows([outside])
    assert (row["verdict"], row["passed"], "report_only" in row) == ("above", False, False)


def test_a_band_as_context_needs_a_reason_and_keeps_its_row() -> None:
    with pytest.raises(ValueError, match="needs the reason"):
        band_context(_band(), 2.6, reason="")
    shown = band_context(_band(), 2.6, reason="every published model misses this mark")
    (row,) = band_rows([shown])
    assert (row["verdict"], "passed" in row) == ("above", False)


# ── Health ───────────────────────────────────────────────────────────────────


def _health(**changes: Any) -> list[Any]:
    arguments: dict[str, Any] = {
        "finite": True,
        "min_depth_m": 0.0,
        "repeats": 2,
        "repeats_identical": True,
        "volume_error": 1e-9,
        "volume_limit": 1e-5,
        "volume_basis": "the plan's limit",
    }
    return health_checks("r", **(arguments | changes))


def test_health_checks_are_four_checks_that_reach_the_verdict() -> None:
    items = _health()
    assert [i.id for i in items] == [
        "r/health/finite",
        "r/health/min_depth_m",
        "r/health/volume_balance",
        "r/health/repeats",
    ]
    assert all(isinstance(i, Check) and i.kind == "health" and i.passed for i in items)
    assert checks_summary("x", items)["passed"] is True


@pytest.mark.parametrize(
    ("changes", "failed"),
    [
        ({"finite": False}, "r/health/finite"),
        ({"min_depth_m": -1e-6}, "r/health/min_depth_m"),
        ({"min_depth_m": NAN}, "r/health/min_depth_m"),
        ({"volume_error": 2e-5}, "r/health/volume_balance"),
        ({"volume_error": -2e-5}, "r/health/volume_balance"),
        ({"repeats_identical": False}, "r/health/repeats"),
    ],
)
def test_each_health_failure_fails_the_benchmark(changes: dict[str, Any], failed: str) -> None:
    block = checks_summary("x", _health(**changes))
    assert block["passed"] is False
    assert [row["id"] for row in block["checks"] if not row["passed"]] == [failed]


def test_one_run_leaves_the_repeat_row_not_checked_not_passed() -> None:
    items = _health(repeats=1, repeats_identical=True)
    block = checks_summary("x", items)
    assert "r/health/repeats" not in by_id(block)
    assert block["not_checked"] == [
        {
            "id": "r/health/repeats",
            "run": "r",
            "quantity": "repeat runs identical",
            "reason": "1 run was made; identical repeats need two or more",
        }
    ]
    assert block["counts"]["checks"] == 3


def test_health_arguments_that_say_nothing_are_refused() -> None:
    with pytest.raises(ValueError, match="say whether they were identical"):
        _health(repeats_identical=None)
    with pytest.raises(ValueError, match="why it is not checked"):
        _health(volume_error=None)
    with pytest.raises(ValueError, match="needs a limit"):
        _health(volume_limit=None)
    with pytest.raises(ValueError, match="basis"):
        _health(volume_basis="")
    with pytest.raises(ValueError, match="not among"):
        _health(explained={"volume": explanation()})
    (_, _, volume, _) = _health(volume_error=None, volume_not_checked="open sea boundary")
    assert isinstance(volume, NotChecked)


def test_a_health_failure_can_be_explained_and_a_small_round_off_allowed() -> None:
    items = _health(volume_error=2e-5, explained={"volume_balance": explanation(2e-5)})
    assert by_id(checks_summary("x", items))["r/health/volume_balance"]["state"] == "explained"
    assert _health(min_depth_m=-1e-7, min_depth_tol=1e-6)[1].passed


# ── Blocks of separate processes ─────────────────────────────────────────────


def test_blocks_of_separate_processes_merge_into_one_verdict() -> None:
    first = checks_summary("x", [late(1.0, check_id="a/ok"), NotChecked("a/repeats", "r", "one")])
    second = checks_summary("x", [late(12.0, explanation(12.0), "b/late")])
    merged = json.loads(json.dumps(merge_check_blocks("x", [first, second])))
    assert merged["passed"] is False
    assert (merged["counts"]["checks"], merged["counts"]["explained"]) == (2, 1)
    assert merged["counts"]["not_checked"] == 1
    with pytest.raises(ValueError, match="more than once"):
        merge_check_blocks("x", [first, first])


# ── The harnesses that write checks ──────────────────────────────────────────


def _harnesses_with_checks() -> list[str]:
    return [spec.name for spec in SUITES if "checks_summary(" in _source(spec.module)]


def _source(module: str) -> str:
    return (REPO_ROOT / (module.replace(".", "/") + ".py")).read_text(encoding="utf-8")


def test_every_benchmark_writes_checks() -> None:
    assert _harnesses_with_checks() == [spec.name for spec in SUITES]


@pytest.mark.parametrize("name", _harnesses_with_checks())
def test_a_harness_that_writes_checks_builds_them_in_a_unit_test(name: str) -> None:
    # The checks cannot be listed without a run's values, so each harness builds them
    # from recorded or made-up values in a test without a GPU. Building them also makes
    # every Explanation, which checks its fields and that its path exists.
    tests = [
        path.name
        for path in (REPO_ROOT / "tests" / "unit").glob("test_bench_*.py")
        if f"inundation.bench.{name} import" in (text := path.read_text(encoding="utf-8"))
        and "checks_summary(" in text
    ]
    assert tests, f"no test builds the checks of {name}"
