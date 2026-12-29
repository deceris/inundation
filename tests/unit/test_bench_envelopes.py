# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pytest.approx is loosely typed in pytest 9.0.2; see test_bench_gates.py.
"""Tests for the packages' envelopes of EA Tests 2, 3, 5 and 6B.

No GPU and no solver run: the envelope files as published in benchmark_assets and each
harness placing a made-up run in its envelope. The shared band logic is tested in
test_bench_bands.py.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from inundation.bench import (
    dambreak_building,
    floodplain_depressions,
    momentum_obstruction,
    valley_flooding,
)
from inundation.bench.common import (
    BAND_COLUMNS,
    SERIES_QUANTITIES,
    Band,
    Check,
    band_rows,
    load_bands,
)

from ._fixtures import EA_DATASET_ROOT, requires_ea_dataset

if TYPE_CHECKING:
    from pathlib import Path


ENVELOPES = {
    "Test2 dataset 2010/Test2envelope.csv": (32, {f"P{k}" for k in range(1, 17)}),
    "Test3 dataset 2010/Test3envelope.csv": (7, {"P1", "P2"}),
    "Test5 dataset 2010/Test5envelope.csv": (16, {"P1", "P3", "P4", "P5", "P7"}),
    "Test6 dataset 2010/Test6Benvelope.csv": (21, {"G2", "G4", "G5", "G6", "XS1", "XS2"}),
}


@requires_ea_dataset
@pytest.mark.parametrize("name", sorted(ENVELOPES))
def test_each_published_envelope_loads_with_a_source_for_every_band(name: str) -> None:
    count, points = ENVELOPES[name]
    bands = load_bands(EA_DATASET_ROOT / name)
    assert len(bands) == count
    assert {b.point for b in bands} == points
    for band in bands:
        assert band.low <= band.high
        assert band.uncertainty > 0.0
        assert band.figure.startswith("Fig")
        assert band.page.startswith("p. ")
        assert band.quantity in (*SERIES_QUANTITIES, "xs_peak_speed_ms", "xs_peak_depth_m")
    # Every file says where it was read in its header.
    text = (EA_DATASET_ROOT / name).read_text()
    assert "SC120002" in text
    assert "Left out" in text or "Only full shallow-water packages" in text


@requires_ea_dataset
def test_the_envelopes_hold_the_values_the_survey_quoted() -> None:
    test3 = {
        (b.point, b.quantity): b
        for b in load_bands(EA_DATASET_ROOT / "Test3 dataset 2010/Test3envelope.csv")
    }
    assert (test3["P2", "level_m"].low, test3["P2", "level_m"].high) == (9.8, 9.83)
    assert test3["P2", "level_m"].reference == 9.829
    test6b = {
        (b.point, b.quantity): b
        for b in load_bands(EA_DATASET_ROOT / "Test6 dataset 2010/Test6Benvelope.csv")
    }
    g5 = test6b["G5", "peak_level_m"]
    assert (g5.low, g5.high, g5.t_s) == (1.85, 2.45, 600.0)


def _bands(path: Path, *rows: str) -> list[Band]:
    """Bands from rows written as point,quantity,t_s,low,high,uncertainty,rise_m,reference,..."""
    out: list[str] = []
    for row in rows:
        point, quantity, t_s, low, high, unc, rise, ref, figure, page = row.split(",")
        name = "HEC-RAS" if ref else ""
        out.append(
            ",".join([point, quantity, "", t_s, low, high, unc, rise, "", ref, name, figure, page])
        )
    file = path / "bands.csv"
    file.write_text("\n".join(["# test bands", ",".join(BAND_COLUMNS), *out]) + "\n")
    return load_bands(file)


def test_test2_places_each_point_by_its_column(tmp_path: Path) -> None:
    bands = _bands(
        tmp_path,
        "P2,level_m,600,8.8,8.9,0.005,,,Fig 4.5,p. 25",
        "P9,depth_m,600,0,0,0.01,,,Fig 4.5,p. 29",
        "P2,arrival_s,,0,400,100,0.01,,Fig 4.5,p. 25",
    )
    times = np.array([0.0, 300.0, 600.0])
    depth = np.zeros((3, 16))
    depth[1:, 1] = [0.2, 0.35]
    depth[2, 8] = 0.02
    bed = np.full(16, 8.5)
    values = floodplain_depressions.envelope_values(times, depth, bed, bands)
    assert values == pytest.approx([8.85, 0.02, 300.0])
    metrics = floodplain_depressions.CaseMetrics(
        "eggbox", "gpu_resident_batch", 0.0, 0.0, 1, 0.0, 0, 0.0, 1.0, 0.0, True, [], []
    )
    series = {"finite": True, "min_depth_m": 0.0, "volume_drift_rel": 0.0}
    items = floodplain_depressions.run_checks(
        "gpu_resident_batch", metrics, bands, values, series, repeats=1, repeat_diff_rel=None
    )
    rows = band_rows(items)
    assert [r["verdict"] for r in rows] == ["inside", "above", "inside"]
    assert [r["passed"] for r in rows] == [True, False, True]
    assert all(r["run"] == "gpu_resident_batch" for r in rows)


def test_test3_takes_speed_only_where_momentum_was_kept(tmp_path: Path) -> None:
    bands = _bands(
        tmp_path,
        "P1,peak_speed_ms,300,1.6,2.6,0.05,,2.05,Fig 4.8,p. 37",
        "P2,level_m,600,9.8,9.83,0.003,,9.829,Fig 4.8,p. 38",
    )
    series = {
        "times_s": np.array([0.0, 300.0, 600.0]),
        "level_m": np.array([[9.75, 9.75], [9.99, 9.78], [9.98, 9.79]]),
        "depth_m": np.array([[0.0, 0.0], [0.24, 0.03], [0.23, 0.048]]),
        "speed_ms": np.array([[0.0, 0.0], [2.1, 0.3], [0.1, 0.0]]),
    }
    values = momentum_obstruction.envelope_values(series, bands)
    metrics = momentum_obstruction.CaseMetrics(
        "obstruction", "gpu_resident_batch", 0.0, 0.0, 10.0, 0.24, 9.99, 0.0, 0.05, 9.79, 0.0, True
    )
    healthy = {"finite": True, "min_depth_m": 0.0, "volume_drift_rel": 0.0}
    items = momentum_obstruction.run_checks(
        "gpu_resident_batch", "fv1_heun", metrics, bands, values, healthy, healthy,
        repeats=1, repeat_diff_rel=None,
    )  # fmt: skip
    rows = band_rows(items)
    assert [r["verdict"] for r in rows] == ["inside", "below"]
    assert rows[1]["minus_reference"] == pytest.approx(-0.039)
    series["speed_ms"] = np.full((3, 2), np.nan)
    assert np.isnan(momentum_obstruction.envelope_values(series, bands)[0])


def _test5_run() -> dict[str, Any]:
    times = np.arange(0.0, 7201.0, 600.0)
    depth = np.zeros((times.size, 7))
    depth[3:, 0] = 2.0
    level = depth + 171.35
    speed = np.where(depth > 0.05, 2.2, 0.0)
    return {
        "scheme": "fv1_heun",
        "times_s": times,
        "depth_m": depth,
        "level_m": level,
        "speed_ms": speed,
    }


def test_test5_places_the_run_and_sets_it_beside_lisflood(tmp_path: Path) -> None:
    bands = _bands(
        tmp_path,
        "P1,arrival_s,,1260,1500,180,0.05,1380,Fig 4.16,p. 53",
        "P1,peak_speed_ms,7200,2.0,2.72,0.05,,2.05,Fig 4.17,p. 55",
    )
    run = _test5_run()
    values = valley_flooding.envelope_values(run, bands)
    assert values == [1800.0, 2.2]
    row = {"volume_injected_m3": 9.45e6, "volume_balance_rel": 0.0, "pond_speed_ms": 0.0,
           "min_depth_m": 0.0, "finite": True}  # fmt: skip
    items = valley_flooding.run_checks(
        "fv1_heun", row, bands, values, [], repeats=1, repeats_identical=None
    )
    assert [r["verdict"] for r in band_rows(items)] == ["above", "inside"]
    late = next(i for i in items if i.id == "fv1_heun/P1/arrival_s")
    assert isinstance(late, Check) and not late.passed and late.reference == 1380.0
    reference = [
        {
            "run": "DG2 10 m",
            "point": "P1",
            "arrival_s": 1600.0,
            "peak_level_m": 174.8,
            "level_m": 172.3,
            "peak_speed_ms": 2.23,
        },
        {
            "run": "FV1 50 m",
            "point": "P1",
            "arrival_s": 1601.0,
            "peak_level_m": 174.9,
            "level_m": 172.3,
            "peak_speed_ms": 2.07,
        },
    ]
    beside = valley_flooding.lisflood_rows(run, reference)
    arrival = next(r for r in beside if r["point"] == "P1" and r["quantity"] == "arrival_s")
    assert arrival["value"] == pytest.approx(1800.0)
    assert arrival["DG2 10 m"] == 1600.0 and arrival["FV1 50 m"] == 1601.0
    assert arrival["minus_dg2_10m"] == pytest.approx(200.0)
    assert next(r for r in beside if r["point"] == "P2")["minus_dg2_10m"] is None


@requires_ea_dataset
def test_test5_lisflood_numbers_load_for_four_runs_and_seven_points() -> None:
    rows = valley_flooding.load_lisflood(
        EA_DATASET_ROOT / "Test5 dataset 2010" / valley_flooding.LISFLOOD_FILENAME
    )
    assert len(rows) == 28
    assert {r["run"] for r in rows} == {"DG2 10 m", "FV1 10 m", "DG2 50 m", "FV1 50 m"}
    dg2 = {r["point"]: r for r in rows if r["run"] == "DG2 10 m"}
    assert dg2["P5"]["arrival_s"] == 11600.0
    assert np.isnan(dg2["P2"]["level_m"])
    assert (
        "CC-BY-4.0"
        in (EA_DATASET_ROOT / "Test5 dataset 2010" / valley_flooding.LISFLOOD_FILENAME).read_text()
    )


def test_6b_cross_sections_are_sampled_end_to_end() -> None:
    points = dambreak_building.cross_section_points((0.0, 0.0), (10.0, 0.0), 1.0)
    assert points.shape == (11, 2)
    assert points[0] == pytest.approx([0.0, 0.0]) and points[-1] == pytest.approx([10.0, 0.0])
    # The mapped lines are about as long as the report plots them (158 m and 76 m).
    for name, length in (("XS1", 158.0), ("XS2", 76.0)):
        start, end = dambreak_building.CROSS_SECTIONS_6B[name]
        assert np.hypot(end[0] - start[0], end[1] - start[1]) == pytest.approx(length, abs=4.0)


def test_6b_cross_section_peaks_skip_thin_water() -> None:
    depth = np.array([[1.0, 0.01], [2.5, 0.02]])
    hu = np.array([[3.0, 1.0], [5.0, 1.0]])
    peaks = dambreak_building.cross_section_peaks(depth, hu, np.zeros_like(hu), 0.05)
    assert peaks == {"xs_peak_depth_m": 2.5, "xs_peak_speed_ms": 3.0}


def test_6b_places_gauges_and_cross_sections(tmp_path: Path) -> None:
    bands = _bands(
        tmp_path,
        "G5,peak_level_m,600,1.85,2.45,0.05,,1.94,Fig 4.27,p. 76",
        "G2,peak_speed_ms,600,4.5,5.4,0.1,,4.1,Fig 4.28,p. 77",
        "G6,level_m,60,5.4,5.55,0.1,,5.4,Fig 4.27,p. 76",
        "XS1,xs_peak_speed_ms,,8.2,9.05,0.15,,8.55,Fig 4.30,p. 79",
    )
    times = np.arange(0.0, 601.0, 1.0)
    level = np.full((times.size, 6), 0.4)
    level[20:50, 4] = 1.69
    level[:, 5] = np.interp(times, [0.0, 60.0, 600.0], [8.0, 5.5, 1.3])
    speed = np.zeros((times.size, 6))
    speed[10, 1] = 5.0
    run = {
        "scheme": "fv1_heun",
        "times_s": times,
        "level_m": level,
        "speed_ms": speed,
        "u_ms": speed,
        "v_ms": np.zeros_like(speed),
        "cross_sections": {"XS1": {"xs_peak_speed_ms": 8.6, "xs_peak_depth_m": 8.0}},
    }
    values = dambreak_building.envelope_values(run, bands)
    assert values == pytest.approx([1.69, 5.0, 5.5, 8.6])
    row = {"finite": True, "min_depth_m": 0.0, "volume_balance_rel": 0.0}
    items = dambreak_building.run_checks(
        "6B", "fv1_heun", row, bands, values, None, repeats=1, repeats_identical=None
    )
    rows = band_rows(items)
    assert [r["verdict"] for r in rows] == ["below", "inside", "inside", "inside"]
    assert all(r["run"] == "6B-fv1_heun" for r in rows)
