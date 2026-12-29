# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pytest.approx is loosely typed in pytest 9.0.2; see test_bench_gates.py.
"""Tests for the urban rain and point-source benchmark (EA Test 8A, 2010 dataset).

No GPU and no solver run: the tables as phases, the 2 m cells the rasters give, the bands
on made-up series, and the hint when the data is missing. The tests that read the dataset
skip unless ``just benchmark-data ea-test8`` has fetched it. The run itself is
bench/urban_rain_source.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from inundation.bench import urban_rain_source
from inundation.bench.common import Band, Check, band_rows, checks_summary, load_bands
from inundation.bench.external_data import EXTERNAL_ROOT, MissingDataError, hint, require
from inundation.bench.urban_rain_source import (
    BENCHMARK,
    DATASET_KEY,
    DEM_FILENAME,
    ENVELOPE_8A_FILENAME,
    ENVELOPE_DIR,
    FOLDER_8A,
    HEC_RAS_TOLERANCE_M,
    INFLOW_FILENAME,
    INFLOW_VOLUME_M3,
    MANNING_OTHER,
    MANNING_ROAD,
    POINTS_FILENAME,
    RAIN_DEPTH_M,
    RAIN_FILENAME,
    ROAD_FILENAME,
    T_END_S,
    band_label,
    block_share,
    build_case,
    dataset_folder,
    envelope_values,
    evaluate_8a,
    grid_cell_of,
    load_table,
    main,
    point_checks,
    run_checks,
    schedule_8a,
    single_value_comparison,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

DATASET_8A = EXTERNAL_ROOT / DATASET_KEY / FOLDER_8A
requires_test8a = pytest.mark.skipif(not DATASET_8A.is_dir(), reason=hint(DATASET_KEY))

RAIN = (np.array([0.0, 59.994, 60.0, 240.0, 240.006, 3600.0]), np.array([0, 0, 400, 400, 0, 0.0]))
INFLOW = (
    np.array([0.0, 1200.0, 1500.0, 1800.0, 3300.0, 18000.0]),
    np.array([0.0, 0.0, 2.0, 2.0, 0.0, 0.0]),
)


def test_the_tables_become_phases_that_hold_their_volumes() -> None:
    schedule = schedule_8a(RAIN, INFLOW, T_END_S)
    assert sum(d for d, _, _ in schedule) == T_END_S
    # 55 one-minute phases while either table is above zero, then one to the end
    assert len(schedule) == 56
    assert schedule[-1] == (T_END_S - 3300.0, 0.0, 0.0)
    rain_m = sum(d * r for d, r, _ in schedule)
    assert rain_m == pytest.approx(RAIN_DEPTH_M, rel=1e-12)
    assert RAIN_DEPTH_M == pytest.approx(0.02)
    assert [r > 0.0 for _, r, _ in schedule[:5]] == [False, True, True, True, False]
    inflow = sum(d * q for d, _, q in schedule)
    assert inflow == pytest.approx(0.5 * 300 * 2 + 300 * 2 + 0.5 * 1500 * 2, rel=1e-12)


def test_a_run_cut_short_stops_at_its_end() -> None:
    schedule = schedule_8a(RAIN, INFLOW, 150.0)
    assert sum(d for d, _, _ in schedule) == 150.0
    assert len(schedule) == 3


def test_a_cell_is_road_when_half_its_pixels_are() -> None:
    mask = np.zeros((4, 4), dtype=np.bool_)
    mask[:2, :2] = True  # top-left block wholly set
    mask[2, 2:] = True  # bottom-right block half set
    share = block_share(mask, 2)
    np.testing.assert_array_equal(share, [[1.0, 0.0], [0.0, 0.5]])


def test_a_point_on_an_edge_goes_east_and_north() -> None:
    cells = grid_cell_of(np.array([[4.0, 3.0], [3.9, 2.1]]), 0.0, 0.0, 2.0)
    np.testing.assert_array_equal(cells, [[1, 2], [1, 1]])


def _run(level: NDArray[np.float64], depth: NDArray[np.float64]) -> dict[str, Any]:
    times = np.arange(level.shape[0], dtype=np.float64) * 1800.0
    speed = np.zeros_like(level)
    return {
        "times_s": times,
        "level_m": level,
        "speed_ms": speed,
        "depth_m": depth,
        "scheme": "fv1_heun",
    }


def _bands() -> list[Band]:
    return load_bands(ENVELOPE_DIR / ENVELOPE_8A_FILENAME)


def test_the_band_file_holds_the_bands_fixed_in_the_plan() -> None:
    bands = _bands()
    assert len(bands) == 18
    by_key = {(b.point, b.quantity, b.t_from_s): b for b in bands}
    source = by_key[("P2", "peak_level_m", 1200.0)]
    assert (source.low, source.high, source.reference) == (28.71, 28.82, 28.806)
    assert source.wet_only == 0.01
    # HEC-RAS +- 0.04 m where no package band is given, at points 2 and 4
    hec = [b for b in bands if "+- 0.04" in b.figure]
    assert {b.point for b in hec} == {"P2", "P4"}
    assert all(b.high - b.low == pytest.approx(0.08) for b in hec)
    # every peak level counts wet outputs only
    assert all(b.wet_only == 0.01 for b in bands if b.quantity == "peak_level_m")


def test_values_take_the_peak_in_the_window_and_the_last_output() -> None:
    # outputs every 30 min to 5 h: 11 of them, at all nine points
    level = np.full((11, 9), 10.0)
    level[0, 1] = 99.0  # before the source window
    level[2, 1] = 28.8  # at 1 h: the source window
    level[-1, 2] = 24.5
    depth = np.full((11, 9), 0.5)
    bands = _bands()
    values = envelope_values(_run(level, depth), bands)
    rows = band_rows(point_checks("fv1_heun", bands, values, range_basis="the packages"))
    by_key = {(r["point"], r["quantity"], tuple(r["window"])): r for r in rows}
    source = by_key[("P2", "peak_level_m", (1200.0, 7200.0))]
    assert source["value"] == 28.8
    assert source["verdict"] == "inside"
    assert source["minus_reference"] == pytest.approx(28.8 - 28.806)
    final = by_key[("P3", "final_level_m", (None, None))]
    assert final["value"] == 24.5
    assert final["verdict"] == "above"
    assert final["off_by"] == pytest.approx(0.08)
    # the five rows with a single HEC-RAS value are no bands
    assert len(rows) == 13


def test_a_dry_point_has_no_peak_level_and_fails() -> None:
    level = np.full((11, 9), 10.0)
    bands = _bands()
    values = envelope_values(_run(level, np.zeros((11, 9))), bands)
    peaks = [v for b, v in zip(bands, values, strict=True) if b.quantity == "peak_level_m"]
    assert all(np.isnan(v) for v in peaks)
    items = point_checks("fv1_heun", bands, values, range_basis="the packages")
    by_id = {item.id: item for item in items if isinstance(item, Check)}
    assert not by_id["fv1_heun/P1/peak_level_m@0-1200s"].passed
    assert not by_id["fv1_heun/P5/peak_level_m@0-1200s"].passed  # a single HEC-RAS value


def _measured_run(**overrides: Any) -> dict[str, Any]:
    run: dict[str, Any] = {
        "depth_m": np.zeros((3, 2)),
        "level_m": np.zeros((3, 2)),
        "speed_ms": np.zeros((3, 2)),
        "point_bed_m": np.zeros(2),
        "volume_injected_m3": 100.0,
        "expected_injected_m3": 100.0,
        "volume_final_m3": 100.0,
        "cells": 4,
        "area_km2": 1.0,
        "clamp_m3": 0.0,
        "h_min_m": 0.0,
        "finite": True,
    }
    run.update(overrides)
    return run


def _health(repeats: int = 2, identical: bool | None = True, **overrides: Any) -> dict[str, Any]:
    rows = evaluate_8a(_measured_run(**overrides))
    assert all("passed" not in row and "fail_reasons" not in row for row in rows)
    items = run_checks("fv1_heun", rows[-1], [], [], repeats=repeats, repeats_identical=identical)
    return checks_summary(BENCHMARK, items)


def _failed(block: dict[str, Any]) -> dict[str, str]:
    return {row["id"]: row["state"] for row in block["checks"] if not row["passed"]}


def test_the_health_checks_decide_the_verdict() -> None:
    block = _health()
    assert block["passed"] is True
    assert block["counts"]["checks"] == 5
    assert all(row["kind"] == "health" for row in block["checks"])
    assert _failed(_health(volume_final_m3=100.01)) == {
        "fv1_heun/health/volume_balance": "unexplained"
    }
    assert _failed(_health(expected_injected_m3=101.0)) == {
        "fv1_heun/injected_volume_m3": "unexplained"
    }
    assert _failed(_health(h_min_m=-1e-9)) == {"fv1_heun/health/min_depth_m": "unexplained"}
    assert _failed(_health(identical=False)) == {"fv1_heun/health/repeats": "unexplained"}
    one = _health(repeats=1, identical=None)
    assert one["passed"] is True
    assert [row["id"] for row in one["not_checked"]] == ["fv1_heun/health/repeats"]


# ── Checks on the recorded values ────────────────────────────────────────────

RECORDED = Path(__file__).parent / "assets" / "urban_rain_source_recorded.json"
# The rows of the band file that hold one HEC-RAS value and no range.
SINGLE = [
    "P4/final_level_m",
    "P5/peak_level_m@0-1200s",
    "P5/final_level_m",
    "P6/peak_level_m@0-1200s",
    "P6/peak_level_m@1200-7200s",
]


def _recorded_block(scheme: str, change: dict[str, float] | None = None) -> dict[str, Any]:
    run = json.loads(RECORDED.read_text(encoding="utf-8"))["runs"][scheme]
    bands = _bands()
    assert [(b.point, b.quantity) for b in bands] == [(p, q) for p, q, _ in run["bands"]]
    changed = change or {}
    values = [
        changed.get(band_label(band), float(value))
        for band, (_, _, value) in zip(bands, run["bands"], strict=True)
    ]
    items = run_checks(scheme, run["run"], bands, values, repeats=1, repeats_identical=None)
    return checks_summary(BENCHMARK, items)


@pytest.mark.parametrize("scheme", ["fv1_heun", "muscl_heun"])
def test_the_recorded_run_fails_on_the_peak_at_point_2_alone(scheme: str) -> None:
    block = _recorded_block(scheme)
    # 2 mm above the packages while the source runs; no cause is recorded.
    assert _failed(block) == {f"{scheme}/P2/peak_level_m@1200-7200s": "unexplained"}
    # 3 health, the injected volume, 13 ranges, 5 single HEC-RAS values
    assert block["counts"] == {
        "checks": 22,
        "passed": 21,
        "failed": 1,
        "explained": 0,
        "moved": 0,
        "unexplained": 1,
        "stale": 0,
        "context": 0,
        "not_checked": 1,
    }
    by_id = {row["id"]: row for row in block["checks"]}
    peak = by_id[f"{scheme}/P2/peak_level_m@1200-7200s"]
    assert (peak["low"], peak["high"]) == (28.71, 28.82)
    assert peak["value"] == pytest.approx(28.8223, abs=1e-4)
    assert all(row["basis"] for row in block["checks"])


@pytest.mark.parametrize("scheme", ["fv1_heun", "muscl_heun"])
def test_a_single_hec_ras_value_is_judged_by_the_distance_from_it(scheme: str) -> None:
    by_id = {row["id"]: row for row in _recorded_block(scheme)["checks"]}
    for label in SINGLE:
        row = by_id[f"{scheme}/{label}"]
        assert row["passed"]
        assert row["high"] - row["low"] == pytest.approx(2 * HEC_RAS_TOLERANCE_M)
        assert row["reference_name"] == "HEC-RAS 5.0.4 (RD-51)"
        assert "points 2 and 4" in row["basis"]
        # the largest distance of the recorded runs is 0.020 m
        assert abs(row["value"] - row["reference"]) < 0.021
    assert HEC_RAS_TOLERANCE_M == 0.04


def test_a_value_past_the_distance_fails() -> None:
    block = _recorded_block("fv1_heun", {"P5/final_level_m": 24.39 + 0.041})
    assert _failed(block)["fv1_heun/P5/final_level_m"] == "unexplained"


def test_the_orders_are_compared_on_the_single_values_too() -> None:
    runs = json.loads(RECORDED.read_text(encoding="utf-8"))["runs"]
    bands = _bands()
    rows = single_value_comparison(
        bands,
        [float(v) for _, _, v in runs["fv1_heun"]["bands"]],
        [float(v) for _, _, v in runs["muscl_heun"]["bands"]],
    )
    assert [row["quantity"] for row in rows] == SINGLE
    # P6 while the source runs: first order 0.001 m below HEC-RAS, second order 0.015 above
    assert rows[-1]["closer"] == "first order"


def test_missing_data_names_the_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    empty = tmp_path / "external"

    def require_empty(key: str, *relative: str) -> Path:
        return require(key, *relative, root=empty)

    monkeypatch.setattr(urban_rain_source, "require", require_empty)
    with pytest.raises(MissingDataError, match="just benchmark-data ea-test8"):
        dataset_folder(FOLDER_8A, None)
    assert main(["--output-dir", str(tmp_path / "out")]) == 2
    err = capsys.readouterr().err
    assert err.count("\n") == 1
    assert "just benchmark-data ea-test8" in err


@requires_test8a
def test_the_published_tables_hold_the_stated_volumes() -> None:
    schedule = schedule_8a(
        load_table(DATASET_8A / RAIN_FILENAME), load_table(DATASET_8A / INFLOW_FILENAME), T_END_S
    )
    assert sum(d * q for d, _, q in schedule) == pytest.approx(INFLOW_VOLUME_M3, rel=1e-12)
    assert sum(d * r for d, r, _ in schedule) == pytest.approx(RAIN_DEPTH_M, rel=1e-12)
    assert max(q for _, _, q in schedule) == 5.0


@requires_test8a
def test_the_2m_mesh_from_the_published_rasters() -> None:
    case = build_case(
        DATASET_8A / DEM_FILENAME, DATASET_8A / ROAD_FILENAME, DATASET_8A / POINTS_FILENAME
    )
    assert case.bed.shape == (200, 482)
    assert case.cell_count == 95_719  # the count HEC-RAS used (RD-51)
    roughness = case.manning[case.open_cells]
    assert set(np.unique(roughness).tolist()) == {MANNING_ROAD, MANNING_OTHER}
    assert (roughness == MANNING_ROAD).sum() == 14_745
    assert case.points.shape == (9, 2)
    beds = case.bed[case.point_cells[:, 0], case.point_cells[:, 1]]
    # the cells' mean beds lie within 0.08 m of the 0.5 m DEM at the points
    assert np.abs(beds - case.point_pixel_bed).max() < 0.08
    # every output point is on a road
    assert (case.manning[case.point_cells[:, 0], case.point_cells[:, 1]] == MANNING_ROAD).all()
