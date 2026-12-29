# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pytest.approx is loosely typed in pytest 9.0.2; see test_bench_gates.py.
"""Tests for the valley-flooding benchmark (EA Test 5, 2010 dataset).

No GPU and no solver run: the inflow table as phases, the mesh the published raster and
outline give, the inflow points, and the checks on made-up series and on the values
of a recorded run. The run itself is
bench/valley_flooding.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from inundation.bench.common import Band, Context, checks_summary, load_bands
from inundation.bench.valley_flooding import (
    BC_FILENAME,
    BENCHMARK,
    DEFAULT_DATASET_DIR,
    DX_DEFAULT_M,
    ENVELOPE_FILENAME,
    INFLOW_LINE,
    INFLOW_VOLUME_M3,
    T_END_S,
    block_mean,
    build_case,
    evaluate,
    first_arrival_h,
    inflow_schedule,
    inflow_sources,
    load_hydrograph,
    run_checks,
)

from ._fixtures import requires_ea_dataset

TIMES = np.array([0.0, 300.0, 600.0, 1200.0, 6000.0, 108000.0])
FLOW = np.array([0.0, 0.0, 3000.0, 3000.0, 0.0, 0.0])


def test_the_inflow_table_becomes_phases_that_hold_its_volume() -> None:
    schedule = inflow_schedule(TIMES, FLOW, T_END_S)
    assert sum(d for d, _ in schedule) == T_END_S
    # 100 one-minute phases while water enters, then one phase to the end
    assert len(schedule) == 101
    assert schedule[-1] == (T_END_S - 6000.0, 0.0)
    assert sum(d * q for d, q in schedule) == pytest.approx(INFLOW_VOLUME_M3, rel=1e-12)
    assert INFLOW_VOLUME_M3 == 9_450_000.0
    assert schedule[0][1] == 0.0
    assert schedule[5][1] == pytest.approx(300.0)  # half a minute into the rise
    assert schedule[12][1] == 3000.0


def test_a_run_cut_short_stops_at_its_end() -> None:
    schedule = inflow_schedule(TIMES, FLOW, 900.0)
    assert sum(d for d, _ in schedule) == 900.0


def test_a_block_with_a_missing_pixel_is_missing() -> None:
    z = np.arange(16, dtype=np.float64).reshape(4, 4)
    z[3, 3] = np.nan
    mean = block_mean(z, 2)
    assert mean[0, 0] == pytest.approx(2.5)
    assert np.isnan(mean[1, 1])


def test_arrival_is_the_first_output_with_the_arrival_depth() -> None:
    times = np.arange(5) * 1800.0
    assert first_arrival_h(times, np.array([0.0, 0.01, 0.2, 1.0, 0.5])) == 1.0
    assert np.isnan(first_arrival_h(times, np.zeros(5)))


@requires_ea_dataset
def test_the_published_data_give_the_specified_valley() -> None:
    times, flow = load_hydrograph(DEFAULT_DATASET_DIR / BC_FILENAME)
    np.testing.assert_array_equal(times, TIMES)
    np.testing.assert_array_equal(flow, FLOW)
    case = build_case(DEFAULT_DATASET_DIR, DX_DEFAULT_M)
    cells = int(case.open_cells.sum())
    # the specification: about 7 600 cells in a 19.02 km² area
    assert 7_500 < cells < 7_750
    assert cells * DX_DEFAULT_M**2 / 1e6 == pytest.approx(19.02, abs=0.15)
    assert case.points.shape == (7, 2)

    def cell(x: float, y: float) -> tuple[int, int]:
        return int((y - case.y0_m) // case.dx_m), int((x - case.x0_m) // case.dx_m)

    # every output point and every inflow point lies on a cell of the mesh
    for x, y in case.points:
        assert case.open_cells[cell(x, y)]
    sources = inflow_sources(case, 3000.0)
    assert sum(s.discharge_m3s for s in sources) == pytest.approx(3000.0)
    for source in sources:
        assert case.open_cells[cell(*source.center_xy)]
        assert source.radius_m > 0.5 * case.dx_m
    (xa, ya), (xb, yb) = INFLOW_LINE
    assert np.hypot(xb - xa, yb - ya) == pytest.approx(263.0, abs=7.0)
    # the valley falls from the inflow to point 5
    assert case.bed[cell(*sources[2].center_xy)] > case.bed[cell(*case.points[4])] + 50.0


def _run(*, arrival_5_h: float = 3.0, speed_4: float = 1.8, speed_7: float = 1.4) -> dict[str, Any]:
    times = np.arange(0.0, 30.0 * 3600.0 + 1.0, 600.0)
    depth = np.zeros((times.size, 7))
    for k in range(7):
        arrival = arrival_5_h if k == 4 else 1.0
        depth[times >= arrival * 3600.0, k] = 2.0
    speed = np.zeros_like(depth)
    speed[20, 3], speed[20, 6] = speed_4, speed_7
    return {
        "cells": 1,
        "area_km2": 19.0,
        "times_s": times,
        "depth_m": depth,
        "level_m": 150.0 + depth,
        "speed_ms": speed,
        "volume_injected_m3": INFLOW_VOLUME_M3,
        "volume_final_m3": INFLOW_VOLUME_M3,
        "clamp_m3": 0.0,
        "rest_speed_ms": 0.1,
        "h_min_m": 0.0,
        "finite": True,
    }


def _bands() -> list[Band]:
    return load_bands(DEFAULT_DATASET_DIR / ENVELOPE_FILENAME)


def _made_up_checks(run: dict[str, Any], repeats: int = 1) -> dict[str, Any]:
    bands = _bands()
    # Every band at its middle: the made-up series are not the valley's.
    values = [0.5 * (band.low + band.high) for band in bands]
    items = run_checks(
        "fv1_heun",
        evaluate(run)[-1],
        bands,
        values,
        [],
        repeats=repeats,
        repeats_identical=True if repeats > 1 else None,
    )
    return checks_summary(BENCHMARK, items)


def test_the_rows_are_numbers_without_a_verdict() -> None:
    rows = evaluate(_run())
    assert rows[4]["arrival_h"] == pytest.approx(3.0)
    assert rows[-1]["volume_balance_rel"] == 0.0
    assert not any("passed" in row for row in rows)


@requires_ea_dataset
def test_a_healthy_run_inside_every_band_passes() -> None:
    block = _made_up_checks(_run(), repeats=2)
    assert block["passed"] is True
    # four health checks, the inflow volume, the pond at rest and the 16 bands
    assert block["counts"]["checks"] == 22
    assert block["counts"]["not_checked"] == 0


@requires_ea_dataset
def test_each_health_check_fails_the_benchmark() -> None:
    def failed(run: dict[str, Any]) -> list[str]:
        block = _made_up_checks(run)
        assert block["passed"] is False
        return [row["id"] for row in block["checks"] if not row["passed"]]

    lost = _run()
    lost["volume_final_m3"] = 0.99 * INFLOW_VOLUME_M3
    assert failed(lost) == ["fv1_heun/health/volume_balance"]
    moving = _run()
    moving["speed_ms"][-1, 4] = 0.2
    assert failed(moving) == ["fv1_heun/P5/pond_speed_at_end_ms"]
    short = _run()
    short["volume_injected_m3"] = short["volume_final_m3"] = 0.9 * INFLOW_VOLUME_M3
    assert failed(short) == ["fv1_heun/inflow_volume_m3"]
    negative = _run()
    negative["h_min_m"] = -1e-3
    assert failed(negative) == ["fv1_heun/health/min_depth_m"]
    broken = _run()
    broken["finite"] = False
    assert failed(broken) == ["fv1_heun/health/finite"]


@requires_ea_dataset
def test_one_run_leaves_the_repeats_not_checked() -> None:
    block = _made_up_checks(_run())
    assert [row["id"] for row in block["not_checked"]] == ["fv1_heun/health/repeats"]


# ── Checks on the recorded values ────────────────────────────────────────────

RECORDED = Path(__file__).parent / "assets" / "valley_flooding_recorded.json"


def _recorded_items(scheme: str, change: dict[tuple[str, str], float] | None = None) -> list[Any]:
    run = json.loads(RECORDED.read_text(encoding="utf-8"))["runs"][scheme]
    bands = _bands()
    assert [(b.point, b.quantity) for b in bands] == [(p, q) for p, q, _ in run["bands"]]
    changed = change or {}
    values = [changed.get((p, q), float(value)) for p, q, value in run["bands"]]
    return run_checks(
        scheme, run["run"], bands, values, run["lisflood_fp8"], repeats=1, repeats_identical=None
    )


@requires_ea_dataset
@pytest.mark.parametrize("scheme", ["fv1_heun", "muscl_heun"])
def test_the_recorded_run_passes_every_check(scheme: str) -> None:
    block = checks_summary(BENCHMARK, _recorded_items(scheme))
    assert block["passed"] is True
    assert block["counts"] == {
        "checks": 21,
        "passed": 21,
        "failed": 0,
        "explained": 0,
        "moved": 0,
        "unexplained": 0,
        "stale": 0,
        "context": 21,
        "not_checked": 1,
    }
    by_id = {row["id"]: row for row in block["checks"]}
    arrival = by_id[f"{scheme}/P5/arrival_s"]
    # 10 080 to 12 060 s in Figure 4.16, read to 360 s
    assert (arrival["low"], arrival["high"]) == (9720.0, 12420.0)
    assert "Fig 4.16 P5" in arrival["basis"] and "before the first run" in arrival["basis"]
    assert by_id[f"{scheme}/health/volume_balance"]["high"] == 1e-6


@requires_ea_dataset
def test_both_orders_together_have_no_repeated_id() -> None:
    block = checks_summary(BENCHMARK, _recorded_items("fv1_heun") + _recorded_items("muscl_heun"))
    assert (block["counts"]["checks"], block["counts"]["context"]) == (42, 42)


@requires_ea_dataset
def test_a_value_outside_its_band_fails_without_an_explanation() -> None:
    # Point 5 an hour late: outside the packages by more than the reading uncertainty.
    items = _recorded_items("fv1_heun", {("P5", "arrival_s"): 15600.0})
    block = checks_summary(BENCHMARK, items)
    failed = {row["id"]: row["state"] for row in block["checks"] if not row["passed"]}
    assert failed == {"fv1_heun/P5/arrival_s": "unexplained"}
    assert block["passed"] is False


@requires_ea_dataset
def test_lisflood_is_context_with_its_reason_at_all_seven_points() -> None:
    shown = [i for i in _recorded_items("fv1_heun") if isinstance(i, Context)]
    assert {i.id.split("/")[1] for i in shown} == {f"P{k}" for k in range(1, 8)}
    assert all("one research code" in i.reason for i in shown)
    p5 = next(i for i in shown if i.id == "fv1_heun/P5/lisflood_fp8/arrival_s")
    assert (p5.value, p5.reference) == (12000.0, 11600.0)
