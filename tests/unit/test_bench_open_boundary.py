"""The check list of the open-boundary harness, built from recorded values.

No GPU, no solver run: the rows are those of the run of 2026-12-28 (first order, one run
per case) and, for the second order, the figures of effort 63.
"""

from __future__ import annotations

from typing import Any

import pytest

from inundation.bench.common import Check, Context, checks_summary
from inundation.bench.open_boundary import (
    BENCHMARK,
    EXPLAINED_MUSCL,
    UNIFORM_ORDER_FLOOR,
    row_checks,
)

HEALTH = {"finite": True, "min_depth_m": 0.0}
# .tmp/validate/open_boundary/summary.json, 2026-12-28. The lake's balance was not
# recorded then (the harness did not compute one); 1e-9 stands in for it.
RECORDED: list[dict[str, Any]] = [
    {"case": "uniform-200", "depth_error_rel": 0.008466, "discharge_error_rel": 8.689e-09,
     "inflow_error_rel": 0.0, "balance_rel": 5.051e-12, "clamp_rel": 0.0},
    {"case": "uniform-400", "depth_error_rel": 0.003753, "discharge_error_rel": 6.292e-10,
     "inflow_error_rel": 0.0, "balance_rel": 2.49e-09, "clamp_rel": 0.0, "order": 1.174,
     "order_dt": 1.502, "coarse_depth_error_rel": 0.008466},
    {"case": "ritter", "difference_from_long_m": 0.0, "wall_difference_m": 0.6507,
     "l1_error_rel": 0.003892, "balance_rel": 1.59e-11, "clamp_rel": 0.0},
    {"case": "stoker-free", "reflection_rel": 0.01147, "balance_rel": 2.274e-09, "clamp_rel": 0.0},
    {"case": "stoker-normal", "reflection_rel": 0.5161, "balance_rel": 2.241e-09,
     "clamp_rel": 0.0},
    {"case": "stoker-stage", "reflection_rel": 1.376, "balance_rel": 2.096e-09, "clamp_rel": 0.0},
    {"case": "lake", "level_error_m": 6.392e-07, "speed_max_ms": 3.328e-06, "balance_rel": 1e-9,
     "clamp_rel": 0.0},
    {"case": "backwater-m1", "profile_error_rel": 0.004299, "end_error_rel": 0.0003094,
     "discharge_error_rel": 1.757e-08, "balance_rel": 2.01e-09, "clamp_rel": 0.0},
    {"case": "backwater-m2", "profile_error_rel": 0.01323, "end_error_rel": 0.00811,
     "discharge_error_rel": 1.668e-09, "balance_rel": 5.47e-10, "clamp_rel": 0.0},
    {"case": "basins", "passed_error_rel": 1.617e-09, "depth_difference_rel": 0.006726,
     "outflow_difference_rel": 0.007933, "upper_balance_rel": 1.516e-10,
     "balance_rel": 5.808e-10, "clamp_rel": 0.0},
]  # fmt: skip


def _rows(**changes: dict[str, Any]) -> list[dict[str, Any]]:
    return [row | HEALTH | changes.get(row["case"].replace("-", "_"), {}) for row in RECORDED]


def _block(scheme: str = "fv1_heun", /, **changes: dict[str, Any]) -> dict[str, Any]:
    items = [item for row in _rows(**changes) for item in row_checks(row, scheme=scheme)]
    return checks_summary(BENCHMARK, items)


def _failed(block: dict[str, Any]) -> dict[str, str]:
    return {row["id"]: row["state"] for row in block["checks"] if not row["passed"]}


def test_the_recorded_first_order_run_passes_every_check() -> None:
    block = _block()
    counts = block["counts"]
    # Ten rows with four health checks each (finite, depth, balance, clamp), the upper
    # basin's balance, and 19 comparisons with an exact solution or the uncut channel.
    assert counts["checks"] == 10 * 4 + 1 + 19
    assert (counts["failed"], counts["stale"]) == (0, 0)
    assert block["passed"] is True
    assert {row["id"] for row in block["context"]} == {
        "ritter/l1_error_rel",
        "stoker-normal/reflection_rel",
        "stoker-stage/reflection_rel",
        "backwater-m1/end_error_rel",
        "backwater-m2/end_error_rel",
    }
    assert counts["not_checked"] == 10  # the repeats of each row


def test_a_reflecting_outlet_has_no_verdict_and_says_why() -> None:
    by_id = {row["id"]: row for row in _block()["context"]}
    for outlet in ("normal", "stage"):
        assert (
            "a reflection is the correct answer"
            in by_id[f"stoker-{outlet}/reflection_rel"]["reason"]
        )
    worse = _block(stoker_stage={"reflection_rel": 5.0})
    assert worse["passed"] is True


@pytest.mark.parametrize(
    ("case", "change", "failed"),
    [
        ("uniform_200", {"depth_error_rel": 0.011}, "uniform-200/depth_error_rel"),
        ("uniform_200", {"discharge_error_rel": 2e-3}, "uniform-200/discharge_error_rel"),
        ("uniform_200", {"inflow_error_rel": 1e-6}, "uniform-200/inflow_error_rel"),
        ("uniform_400", {"order": 0.85}, "uniform-400/order"),
        ("ritter", {"difference_from_long_m": 2e-3}, "ritter/difference_from_long_m"),
        ("ritter", {"wall_difference_m": 0.05}, "ritter/wall_difference_m"),
        ("stoker_free", {"reflection_rel": 0.06}, "stoker-free/reflection_rel"),
        ("lake", {"level_error_m": 2e-4}, "lake/level_error_m"),
        ("lake", {"speed_max_ms": 2e-3}, "lake/speed_max_ms"),
        ("lake", {"balance_rel": 2e-7}, "lake/health/volume_balance"),
        ("backwater_m2", {"profile_error_rel": 0.0169}, "backwater-m2/profile_error_rel"),
        ("backwater_m1", {"discharge_error_rel": 2e-3}, "backwater-m1/discharge_error_rel"),
        ("basins", {"passed_error_rel": 2e-6}, "basins/passed_error_rel"),
        ("basins", {"depth_difference_rel": 0.024}, "basins/depth_difference_rel"),
        ("basins", {"outflow_difference_rel": 0.03}, "basins/outflow_difference_rel"),
        ("basins", {"upper_balance_rel": 2e-7}, "basins/health/upper_volume_balance"),
        ("stoker_normal", {"clamp_rel": 1e-8}, "stoker-normal/health/clamp_rel"),
        ("stoker_stage", {"finite": False}, "stoker-stage/health/finite"),
        ("ritter", {"min_depth_m": -1e-6}, "ritter/health/min_depth_m"),
        ("uniform_400", {"balance_rel": 2e-7}, "uniform-400/health/volume_balance"),
    ],
)
def test_each_limit_fails_the_benchmark(case: str, change: dict[str, Any], failed: str) -> None:
    block = _block(**{case: change})
    assert _failed(block) == {failed: "unexplained"}
    assert block["passed"] is False


def test_the_order_has_no_verdict_below_the_error_floor() -> None:
    row = _rows()[1] | {"coarse_depth_error_rel": 0.9 * UNIFORM_ORDER_FLOOR, "order": 0.58}
    (order,) = [item for item in row_checks(row) if item.id == "uniform-400/order"]
    assert isinstance(order, Context)
    assert "have no order" in order.reason


# Effort 63, GPU run of 2026-12-23 at second order (then called muscl): uniform flow
# 0.540 and 0.315 %, order 0.7754; Stoker free outflow 5.876 %; M1 and M2 0.261 and
# 1.129 %; Ritter through the cut 8.69e-4 m.
SECOND_ORDER: dict[str, dict[str, Any]] = {
    "uniform_200": {"depth_error_rel": 0.00540},
    "uniform_400": {"depth_error_rel": 0.00315, "order": 0.7754, "coarse_depth_error_rel": 0.0054},
    "stoker_free": {"reflection_rel": 0.05876},
    "ritter": {"difference_from_long_m": 8.69e-4},
    "backwater_m1": {"profile_error_rel": 0.00261},
    "backwater_m2": {"profile_error_rel": 0.01129},
}


def test_the_second_order_run_fails_its_two_known_checks_and_both_are_explained() -> None:
    block = _block("muscl_heun", **SECOND_ORDER)
    assert _failed(block) == {
        "uniform-400-muscl_heun/order": "explained",
        "stoker-free-muscl_heun/reflection_rel": "explained",
    }
    counts = block["counts"]
    assert (counts["explained"], counts["moved"], counts["unexplained"]) == (2, 0, 0)
    assert block["passed"] is False
    assert all(row["id"].split("/")[0].endswith("-muscl_heun") for row in block["checks"])


def test_the_explanations_are_for_second_order_only_and_follow_their_values() -> None:
    assert set(EXPLAINED_MUSCL) == {("uniform-400", "order"), ("stoker-free", "reflection_rel")}
    first = _block(stoker_free={"reflection_rel": 0.06})
    assert _failed(first) == {"stoker-free/reflection_rel": "unexplained"}
    moved = _block("muscl_heun", **(SECOND_ORDER | {"stoker_free": {"reflection_rel": 0.07}}))
    assert _failed(moved)["stoker-free-muscl_heun/reflection_rel"] == "moved"
    fixed = _block("muscl_heun", **(SECOND_ORDER | {"stoker_free": {"reflection_rel": 0.033}}))
    assert fixed["counts"]["stale"] == 1


def test_repeats_are_checked_only_when_more_than_one_run_was_made() -> None:
    row = _rows()[0]
    for identical in (True, False):
        items = row_checks(row, repeats=2, repeats_identical=identical)
        (repeat,) = [item for item in items if item.id == "uniform-200/health/repeats"]
        assert isinstance(repeat, Check)
        assert repeat.passed is identical


def test_an_unknown_row_is_refused() -> None:
    with pytest.raises(ValueError, match="no checks are defined"):
        row_checks({"case": "weir", "balance_rel": 0.0, "clamp_rel": 0.0} | HEALTH)
