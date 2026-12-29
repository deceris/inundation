# pyright: reportUnknownMemberType=false
"""The parabolic-bowl reference must solve the shallow-water equations.

Also the harness's check list, built from recorded values. No GPU, no solver run.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from inundation.bench.common import Check, Context, NotChecked, checks_summary
from inundation.bench.parabolic_bowl import (
    BENCHMARK,
    BOWL_RADIUS_M,
    CENTRE_DEPTH_M,
    SWING_M,
    BowlMetrics,
    bed,
    bowl_checks,
    exact,
    omega,
    period_s,
)
from inundation.tuning import GRAVITY_G

if TYPE_CHECKING:
    from numpy.typing import NDArray

D = 1e-4


def _points() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    # Well inside the wet region at every phase of the swing.
    r: NDArray[np.float64] = np.linspace(0.0, 0.2, 9, dtype=np.float64)
    th: NDArray[np.float64] = np.linspace(0.0, 2.0 * np.pi, 13, dtype=np.float64)
    return np.outer(r, np.cos(th)).ravel(), np.outer(r, np.sin(th)).ravel()


@pytest.mark.parametrize("t", [0.0, 0.37, 1.1, 2.9])
def test_continuity(t: float) -> None:
    x, y = _points()
    h, u, v = exact(x, y, t)
    h_t = (exact(x, y, t + D)[0] - exact(x, y, t - D)[0]) / (2 * D)
    qx = (exact(x + D, y, t)[0] * u - exact(x - D, y, t)[0] * u) / (2 * D)
    qy = (exact(x, y + D, t)[0] * v - exact(x, y - D, t)[0] * v) / (2 * D)
    assert (h > 0).all()
    np.testing.assert_allclose(h_t + qx + qy, 0.0, atol=1e-6)


@pytest.mark.parametrize("t", [0.0, 0.37, 1.1, 2.9])
def test_momentum(t: float) -> None:
    x, y = _points()
    u_t = (exact(x, y, t + D)[1] - exact(x, y, t - D)[1]) / (2 * D)
    v_t = (exact(x, y, t + D)[2] - exact(x, y, t - D)[2]) / (2 * D)

    def eta(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
        return exact(a, b, t)[0] + bed(a, b)

    np.testing.assert_allclose(
        u_t + GRAVITY_G * (eta(x + D, y) - eta(x - D, y)) / (2 * D), 0.0, atol=1e-6
    )
    np.testing.assert_allclose(
        v_t + GRAVITY_G * (eta(x, y + D) - eta(x, y - D)) / (2 * D), 0.0, atol=1e-6
    )


def test_the_solution_repeats_every_period() -> None:
    x, y = _points()
    np.testing.assert_allclose(exact(x, y, period_s())[0], exact(x, y, 0.0)[0], atol=1e-12)


def test_the_shoreline_moves_across_cells_that_wet_and_dry() -> None:
    # A point that is dry half the time is what makes this a wetting test.
    x, y = np.array([BOWL_RADIUS_M + SWING_M * 0.6]), np.array([0.0])
    depths = [float(exact(x, y, t)[0][0]) for t in np.linspace(0.0, period_s(), 41)]
    assert max(depths) > 0.0
    assert min(depths) == 0.0


def test_frequency_matches_the_bowl() -> None:
    assert omega() == pytest.approx(math.sqrt(2.0 * GRAVITY_G * CENTRE_DEPTH_M) / BOWL_RADIUS_M)


def _metrics(**changes: Any) -> BowlMetrics:
    """The run recorded on 2026-12-28: first order, nx 200, three periods, one run."""
    values: dict[str, Any] = {
        "nx": 200,
        "cfl": 0.8,
        "periods": 3,
        "steps": 4648,
        "depth_l1_rel_mean": 0.17270090790042839,
        "depth_l1_rel_final": 0.3090159452403147,
        "wet_cells_wrong_mean": 0.03463333333333333,
        "speed_l1_rel_final": 0.37401872909120604,
        "film_speed_max_ms": 0.6738795070021925,
        "volume_drift_rel": 3.101261157861208e-09,
        "clamp_rel": 0.0,
        "finite": True,
        "min_depth_m": 0.0,
    }
    return BowlMetrics(**(values | changes))


def test_the_recorded_run_passes_every_check() -> None:
    block = checks_summary(BENCHMARK, bowl_checks(_metrics()))
    counts = block["counts"]
    # finite, depth, volume, clamp; mean depth error, film speed.
    assert (counts["checks"], counts["failed"], counts["stale"]) == (6, 0, 0)
    assert {row["id"].split("/", 1)[1] for row in block["context"]} == {
        "depth_l1_rel_final",
        "speed_l1_rel_final",
        "wet_cells_wrong_mean",
    }
    assert all("no document gives a limit" in row["reason"] for row in block["context"])
    assert [row["id"] for row in block["not_checked"]] == ["thacker-fv1_heun/health/repeats"]
    assert block["passed"] is True


@pytest.mark.parametrize(
    ("changes", "failed"),
    [
        ({"depth_l1_rel_mean": 0.181}, "depth_l1_rel_mean"),
        ({"film_speed_max_ms": 2.09}, "film_speed_max_ms"),
        ({"clamp_rel": 1e-12}, "health/clamp_rel"),
        ({"volume_drift_rel": 2e-7}, "health/volume_balance"),
        ({"min_depth_m": -1e-7}, "health/min_depth_m"),
        ({"finite": False}, "health/finite"),
        ({"depth_l1_rel_mean": float("nan")}, "depth_l1_rel_mean"),
    ],
)
def test_each_limit_fails_the_benchmark(changes: dict[str, Any], failed: str) -> None:
    block = checks_summary(BENCHMARK, bowl_checks(_metrics(**changes)))
    assert block["passed"] is False
    assert [row["id"] for row in block["checks"] if not row["passed"]] == [
        f"thacker-fv1_heun/{failed}"
    ]


def test_the_final_errors_do_not_fail_the_benchmark() -> None:
    worse = _metrics(depth_l1_rel_final=0.9, speed_l1_rel_final=0.9, wet_cells_wrong_mean=0.5)
    assert checks_summary(BENCHMARK, bowl_checks(worse))["passed"] is True


def test_off_the_judged_grid_the_mean_error_is_context_and_health_still_decides() -> None:
    items = bowl_checks(_metrics(nx=100, depth_l1_rel_mean=0.324), scheme="muscl_heun")
    by_id = {item.id: item for item in items}
    mean = by_id["thacker-muscl_heun-nx100/depth_l1_rel_mean"]
    assert isinstance(mean, Context)
    assert "nx 200 only" in mean.reason
    assert checks_summary(BENCHMARK, items)["passed"] is True
    broken = bowl_checks(_metrics(nx=100, finite=False))
    assert checks_summary(BENCHMARK, broken)["passed"] is False


def test_repeats_are_checked_only_when_more_than_one_run_was_made() -> None:
    one = {i.id: i for i in bowl_checks(_metrics())}
    assert isinstance(one["thacker-fv1_heun/health/repeats"], NotChecked)
    for identical in (True, False):
        two = {i.id: i for i in bowl_checks(_metrics(), repeats=2, repeats_identical=identical)}
        row = two["thacker-fv1_heun/health/repeats"]
        assert isinstance(row, Check)
        assert row.passed is identical
