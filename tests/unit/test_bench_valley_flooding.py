# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pytest.approx is loosely typed in pytest 9.0.2; see test_bench_gates.py.
"""Tests for the valley-flooding benchmark (EA Test 5, 2010 dataset).

No GPU and no solver run: the inflow table as phases, the mesh the published raster and
outline give, the inflow points, and the gates on made-up series. The run itself is
bench/valley_flooding.py.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from inundation.bench.valley_flooding import (
    BC_FILENAME,
    DEFAULT_DATASET_DIR,
    DX_DEFAULT_M,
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


def test_a_run_inside_the_reports_ranges_passes() -> None:
    rows, reasons = evaluate(_run())
    assert reasons == []
    assert rows[4]["arrival_h"] == pytest.approx(3.0)
    assert all(row["passed"] for row in rows)


def test_each_gate_names_what_failed() -> None:
    assert evaluate(_run(arrival_5_h=4.0))[1] == ["point 5 arrival at 4.00 h"]
    assert evaluate(_run(speed_4=3.0))[1] == ["point 4 peak speed 3.00 m/s"]
    assert evaluate(_run(speed_7=0.5))[1] == ["point 7 peak speed 0.50 m/s"]
    lost = _run()
    lost["volume_final_m3"] = 0.99 * INFLOW_VOLUME_M3
    assert any("volume_rel" in reason for reason in evaluate(lost)[1])
    moving = _run()
    moving["speed_ms"][-1, 4] = 0.2
    assert any("pond speed" in reason for reason in evaluate(moving)[1])
