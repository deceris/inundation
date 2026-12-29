"""Tests for the disconnected-water-body benchmark (EA Test 1, 2010 dataset).

No GPU and no solver run: the published level table as phases, the bed the run sees and
its sill, and the check list on made-up series and on recorded values. The run itself
is bench/disconnected_water_body.py.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from inundation.bench.common import Check, NotChecked, checks_summary
from inundation.bench.disconnected_water_body import (
    BC_FILENAME,
    BENCHMARK,
    DEFAULT_DATASET_DIR,
    DX_DEFAULT_M,
    GAUGES_FILENAME,
    PEAK_LEVEL_M,
    REPORT_FINAL_LEVEL_M,
    T_END_S,
    Case,
    build_case,
    evaluate,
    level_phases,
    load_level_table,
    load_points,
    run_checks,
)

from ._fixtures import requires_ea_dataset


def test_the_level_table_becomes_phases_that_cover_the_run() -> None:
    times = np.array([0.0, 300.0, 3600.0, 39600.0, 43200.0, 72000.0])
    levels = np.array([9.7, 9.7, 10.35, 10.35, 9.7, 9.7])
    phases = level_phases(times, levels, 72000.0)
    assert sum(d for d, _ in phases) == 72000.0
    # one phase per constant stretch, 60 s phases on the two ramps
    assert len(phases) == 3 + 55 + 60
    assert phases[0] == (300.0, 9.7)
    # the first ramp phase holds the level of its middle
    rise_per_s = (10.35 - 9.7) / 3300.0
    assert abs(phases[1][1] - (9.7 + 30.0 * rise_per_s)) < 1e-12
    # a ramp held at mid-phase levels has the table's own time integral
    ramp = phases[1:56]
    assert abs(sum(d * level for d, level in ramp) - 3300.0 * (9.7 + 10.35) / 2.0) < 1e-9


def test_a_run_cut_short_stops_at_its_end() -> None:
    times = np.array([0.0, 300.0, 3600.0])
    levels = np.array([9.7, 9.7, 10.35])
    assert sum(d for d, _ in level_phases(times, levels, 900.0)) == 900.0


@requires_ea_dataset
def test_the_published_table_is_the_specifications() -> None:
    times, levels = load_level_table(DEFAULT_DATASET_DIR / BC_FILENAME)
    assert times[-1] == T_END_S
    assert levels.max() == PEAK_LEVEL_M
    assert levels[0] == levels[-1] == 9.7


@requires_ea_dataset
def test_the_ten_metre_bed_has_its_sill_at_the_reports_level() -> None:
    case = build_case(DEFAULT_DATASET_DIR, DX_DEFAULT_M)
    assert case.bed.shape == (10, 70)
    # the bed does not vary across the floodplain
    assert float(np.ptp(case.bed, axis=0).max()) < 1e-9
    points = load_points(DEFAULT_DATASET_DIR / GAUGES_FILENAME)
    assert points.tolist() == [[400.0, 50.0], [600.0, 50.0]]
    summary = evaluate(case, _run(case, final=10.25, peak=10.35), points)
    assert abs(summary["sill_m"] - REPORT_FINAL_LEVEL_M) < 1e-3
    assert _failed(summary) == []


def _run(
    case: Case, *, final: float, peak: float, balance: float = 0.0, clamp: float = 0.0
) -> dict[str, Any]:
    level = np.array([[np.nan, np.nan], [peak, peak], [final, final]])
    return {
        "level_m": level,
        "h_final": np.zeros(case.nx * case.ny, dtype=np.float32),
        "volume_initial_m3": 0.0,
        "volume_in_m3": 1.0,
        "volume_out_m3": 0.0,
        "volume_final_m3": 1.0,
        "balance_rel": balance,
        "clamp_m3": clamp,
        "steps": 1,
        "wall_s": 0.0,
    }


def _bowl() -> tuple[Case, np.ndarray[Any, np.dtype[np.float64]]]:
    """A bed falling to a hollow behind a sill at 10.25 m, and two points in the hollow."""
    profile = np.array([9.6, 10.0, 10.25, 10.0, 9.8, 10.0, 10.4])
    case = Case(nx=7, ny=1, dx_m=100.0, bed=profile[None, :])
    return case, np.array([[350.0, 50.0], [450.0, 50.0]])


def _block(summary: dict[str, Any], scheme: str = "fv1_heun", **repeat: Any) -> dict[str, Any]:
    return checks_summary(BENCHMARK, run_checks(scheme, summary["correctness"], **repeat))


def _failed(summary: dict[str, Any]) -> list[str]:
    return [row["id"] for row in _block(summary)["checks"] if not row["passed"]]


def test_a_pond_left_at_its_sill_passes() -> None:
    case, points = _bowl()
    summary = evaluate(case, _run(case, final=10.252, peak=10.351), points)
    assert summary["sill_m"] == 10.25
    block = _block(summary)
    # Health: finite, depth, balance, clamp. Report: one sill, the sill's level, the peak
    # and the final level at two points, the pond level.
    assert block["counts"]["checks"] == 4 + 7
    assert block["passed"] is True
    assert block["counts"]["context"] == 0
    assert block["counts"]["not_checked"] == 1
    assert not any("passed" in row or "fail_reasons" in row for row in summary["correctness"])


@pytest.mark.parametrize(
    ("change", "failed"),
    [
        ({"final": 10.27}, ["point_1/final_above_sill_m", "point_2/final_above_sill_m"]),
        ({"final": 10.24}, ["point_1/final_above_sill_m", "point_2/final_above_sill_m"]),
        ({"peak": 10.33}, ["point_1/peak_level_m", "point_2/peak_level_m"]),
        ({"balance": 1e-3}, ["health/volume_balance"]),
        ({"clamp": 1e-6}, ["health/clamp_m3"]),
    ],
)
def test_each_limit_fails_the_benchmark(change: dict[str, float], failed: list[str]) -> None:
    case, points = _bowl()
    run = _run(case, **({"final": 10.25, "peak": 10.35} | change))
    block = _block(evaluate(case, run, points))
    assert [row["id"] for row in block["checks"] if not row["passed"]] == [
        f"test1/{name}" for name in failed
    ]
    assert block["passed"] is False


def test_a_pond_that_is_not_level_fails() -> None:
    case, points = _bowl()
    run = _run(case, final=10.25, peak=10.35)
    run["level_m"][-1] = [10.25, 10.256]
    assert _failed(evaluate(case, run, points)) == ["test1/pond_level_spread_m"]


def test_a_broken_state_and_a_point_that_stays_dry_fail() -> None:
    case, points = _bowl()
    run = _run(case, final=10.25, peak=10.35)
    run["h_final"][0] = np.nan
    assert "test1/health/finite" in _failed(evaluate(case, run, points))
    run = _run(case, final=10.25, peak=10.35)
    run["h_final"][0] = -1e-3
    assert _failed(evaluate(case, run, points)) == ["test1/health/min_depth_m"]
    run = _run(case, final=10.25, peak=10.35)
    run["level_m"][:, 1] = np.nan
    with np.errstate(all="ignore"), pytest.warns(RuntimeWarning):
        dry = _failed(evaluate(case, run, points))
    assert {"test1/point_2/peak_level_m", "test1/point_2/final_above_sill_m"} <= set(dry)


def test_a_bed_whose_sill_is_not_the_reports_fails() -> None:
    profile = np.array([9.6, 10.0, 10.30, 10.0, 9.8, 10.0, 10.4])
    case = Case(nx=7, ny=1, dx_m=100.0, bed=profile[None, :])
    points = np.array([[350.0, 50.0], [450.0, 50.0]])
    assert _failed(evaluate(case, _run(case, final=10.30, peak=10.35), points)) == ["test1/sill_m"]


def test_repeats_are_judged_only_when_more_than_one_run_was_made() -> None:
    case, points = _bowl()
    summary = evaluate(case, _run(case, final=10.25, peak=10.35), points)
    (one,) = [i for i in run_checks("fv1_heun", summary["correctness"]) if "repeats" in i.id]
    assert isinstance(one, NotChecked)
    differ = _block(summary, repeats=2, repeats_identical=False)
    assert [row["id"] for row in differ["checks"] if not row["passed"]] == ["test1/health/repeats"]
    assert _block(summary, repeats=2, repeats_identical=True)["passed"] is True


# The run of 2026-12-28 (10 m cells, one run per order): peak and final level at the two
# points, then the balance. The sill of the 10 m bed is 10.2493 m.
RECORDED = {
    "fv1_heun": ((10.351351, 10.351502), (0.001587, 0.001585), 1.889e-09),
    "muscl_heun": ((10.351740, 10.351940), (0.001762, 0.001762), 1.287e-09),
}
SILL_M = 10.2493


@pytest.mark.parametrize("scheme", sorted(RECORDED))
def test_the_recorded_run_passes_every_check(scheme: str) -> None:
    peaks, above, balance = RECORDED[scheme]
    rows: list[dict[str, Any]] = [
        {
            "case": f"point {k + 1}",
            "peak_level_m": peaks[k],
            "peak_minus_boundary_m": peaks[k] - PEAK_LEVEL_M,
            "final_level_m": SILL_M + above[k],
            "final_above_sill_m": above[k],
        }
        for k in range(2)
    ]
    rows.append(
        {
            "case": "run",
            "sill_m": SILL_M,
            "sill_spread_m": 0.0,
            "balance_rel": balance,
            "clamp_m3": 0.0,
            "finite": True,
            "min_depth_m": 0.0,
        }
    )
    items = run_checks(scheme, rows)
    block = checks_summary(BENCHMARK, items)
    assert block["passed"] is True
    assert block["counts"]["checks"] == 11
    suffix = "" if scheme == "fv1_heun" else "-muscl_heun"
    assert {i.run for i in items} == {f"test1{suffix}"}
    final = next(i for i in items if i.id == f"test1{suffix}/point_1/final_above_sill_m")
    assert isinstance(final, Check)
    assert (final.low, final.high) == (-0.005, 0.01)
