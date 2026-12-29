# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pytest.approx is loosely typed in pytest 9.0.2; see test_bench_gates.py.
"""Tests for the shared report-only band checks in bench/common.py.

No GPU: the band file loader and its refusals, every series quantity on made-up series
(levels, depths, speeds, arrivals, hydrograph peaks and totals, windows and wet-only
samples), the verdict against the band widened by its uncertainty, and the summary.json
layout, in which an out-of-band row is recorded as below or above and never as passed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from inundation.bench.common import (
    BAND_COLUMNS,
    SERIES_QUANTITIES,
    Band,
    band_comparison,
    band_counts,
    band_placement,
    band_value,
    error_band,
    format_band_rows,
    load_bands,
    order_suffix,
    parse_schemes,
    run_band_comparison,
)

if TYPE_CHECKING:
    from pathlib import Path

HEADER = ",".join(BAND_COLUMNS)
NAN = float("nan")


def band(
    quantity: str,
    *,
    t_from_s: float = NAN,
    t_s: float = NAN,
    rise_m: float = NAN,
    wet_only: float = NAN,
    reference: float = 1.5,
) -> Band:
    return Band(
        "P1",
        quantity,
        t_from_s,
        t_s,
        1.0,
        2.0,
        0.1,
        rise_m,
        wet_only,
        reference,
        "ref",
        "Fig 0",
        "p. 0",
    )


def write(tmp_path: Path, *rows: str, header: str = HEADER) -> Path:
    path = tmp_path / "bands.csv"
    path.write_text("\n".join(["# where the bands come from", header, *rows]) + "\n")
    return path


def test_the_loader_reads_blank_cells_as_missing(tmp_path: Path) -> None:
    (b,) = load_bands(write(tmp_path, "P1,peak_level_m,,,1,2,0.1,,,,,Fig 1,p. 1"))
    assert (b.point, b.quantity) == ("P1", "peak_level_m")
    for value in (b.t_from_s, b.t_s, b.rise_m, b.wet_only, b.reference):
        assert np.isnan(value)
    assert b.window == [None, None]
    assert b.widened == (pytest.approx(0.9), pytest.approx(2.1))
    (b,) = load_bands(write(tmp_path, "Q,volume_m3,600,1200,5,6,0.5,,0.01,5.4,SWMM,Fig 2,p. 2"))
    assert (b.t_from_s, b.t_s, b.wet_only, b.reference, b.reference_name) == (
        600.0,
        1200.0,
        0.01,
        5.4,
        "SWMM",
    )
    assert b.window == [600.0, 1200.0]


@pytest.mark.parametrize(
    ("row", "header"),
    [
        ("P1,peak_level_m,,,2,1,0.1,,,,,Fig 1,p. 1", HEADER),  # low above high
        ("P1,peak_level_m,,,1,2,-0.1,,,,,Fig 1,p. 1", HEADER),  # negative uncertainty
        ("P1,peak_level_m,60,30,1,2,0.1,,,,,Fig 1,p. 1", HEADER),  # window ends first
        ("P1,arrival_s,,,1,2,0.1,,,,,Fig 1,p. 1", HEADER),  # arrival without a rise
        ("P1,level_m,,,1,2,0.1,,,,,Fig 1,p. 1", HEADER),  # level without a time
        ("P1,level_m,,5,1,2,0.1,,,1.5,,Fig 1,p. 1", HEADER),  # reference without a name
        ("P1,peak_level_m,,,1,2,0.1,,,,,Fig 1", HEADER.removesuffix(",page")),  # no page
    ],
)
def test_the_loader_refuses_a_band_it_cannot_use(tmp_path: Path, row: str, header: str) -> None:
    with pytest.raises(ValueError):
        load_bands(write(tmp_path, row, header=header))


TIMES = np.array([0.0, 10.0, 20.0, 30.0, 40.0])
LEVEL = np.array([5.0, 5.0, 7.0, 6.0, 5.5])
DEPTH = LEVEL - 5.0
SPEED = np.array([0.0, 0.0, 3.0, 1.0, 4.0])
FLOW = np.array([0.0, 2.0, 4.0, 2.0, 0.0])


def test_levels_depths_and_speeds_come_from_their_series() -> None:
    assert band_value(band("peak_level_m"), TIMES, level=LEVEL) == 7.0
    assert band_value(band("level_m", t_s=25.0), TIMES, level=LEVEL) == pytest.approx(6.5)
    assert band_value(band("final_level_m"), TIMES, level=LEVEL) == 5.5
    assert band_value(band("final_level_m", t_s=30.0), TIMES, level=LEVEL) == 6.0
    assert band_value(band("peak_level_time_s"), TIMES, level=LEVEL) == 20.0
    assert band_value(band("depth_m", t_s=40.0), TIMES, depth=DEPTH) == 0.5
    assert band_value(band("peak_depth_m"), TIMES, depth=DEPTH) == 2.0
    assert band_value(band("peak_speed_ms"), TIMES, speed=SPEED) == 4.0


def test_a_peak_is_taken_over_its_window_only() -> None:
    assert band_value(band("peak_speed_ms", t_s=30.0), TIMES, speed=SPEED) == 3.0
    assert band_value(band("peak_speed_ms", t_from_s=25.0), TIMES, speed=SPEED) == 4.0
    # An empty window gives no value.
    assert np.isnan(band_value(band("peak_speed_ms", t_from_s=21.0, t_s=29.0), TIMES, speed=SPEED))


def test_wet_only_keeps_samples_at_least_that_deep() -> None:
    wet = band("peak_speed_ms", wet_only=1.0)
    # The last sample is fastest but only 0.5 m deep.
    assert band_value(wet, TIMES, speed=SPEED, depth=DEPTH) == 3.0
    assert np.isnan(band_value(wet, TIMES, speed=SPEED))  # no depth to judge by


def test_an_arrival_is_the_first_rise_above_the_start() -> None:
    assert band_value(band("arrival_s", rise_m=1.5), TIMES, level=LEVEL) == 20.0
    assert np.isnan(band_value(band("arrival_s", rise_m=3.0), TIMES, level=LEVEL))


def test_a_hydrograph_gives_its_peak_its_time_and_its_volume() -> None:
    assert band_value(band("peak_discharge_m3s"), TIMES, discharge=FLOW) == 4.0
    assert band_value(band("peak_discharge_time_s"), TIMES, discharge=FLOW) == 20.0
    assert band_value(band("discharge_m3s", t_s=15.0), TIMES, discharge=FLOW) == 3.0
    # Trapezoids over 0 to 40 s: 10 * (1 + 3 + 3 + 1) = 80 m³.
    assert band_value(band("volume_m3"), TIMES, discharge=FLOW) == pytest.approx(80.0)
    assert band_value(band("volume_m3", t_from_s=10.0, t_s=30.0), TIMES, discharge=FLOW) == (
        pytest.approx(60.0)
    )


def test_a_mean_is_the_time_average_over_its_window_for_speed_u_and_v() -> None:
    # Trapezoids over 10 to 30 s: 10 * (1.5 + 2) / 20 s.
    mean = band("mean_speed_ms", t_from_s=10.0, t_s=30.0)
    assert band_value(mean, TIMES, speed=SPEED) == pytest.approx(1.75)
    assert band_value(band("mean_u_ms", t_from_s=10.0, t_s=30.0), TIMES, u=-SPEED) == (
        pytest.approx(-1.75)
    )
    assert band_value(band("mean_v_ms", t_from_s=20.0, t_s=20.0), TIMES, v=SPEED) == 3.0
    assert band_value(band("speed_ms", t_s=25.0), TIMES, speed=SPEED) == pytest.approx(2.0)
    assert np.isnan(band_value(band("mean_u_ms", t_from_s=10.0, t_s=30.0), TIMES, v=SPEED))


def test_a_missing_series_gives_no_value_and_an_unknown_quantity_raises() -> None:
    for quantity in SERIES_QUANTITIES:
        q = band(quantity, t_s=10.0, rise_m=0.1)
        assert np.isnan(band_value(q, TIMES))
    with pytest.raises(ValueError):
        band_value(band("xs_peak_speed_ms"), TIMES, level=LEVEL)


@pytest.mark.parametrize(
    ("value", "verdict", "off_by"),
    [
        (1.5, "inside", 0.0),
        (0.95, "inside", 0.0),
        (2.05, "inside", 0.0),
        (0.85, "below", 0.05),
        (2.2, "above", 0.1),
    ],
)
def test_the_verdict_uses_the_band_widened_by_its_uncertainty(
    value: float, verdict: str, off_by: float
) -> None:
    row = band_placement(band("peak_level_m"), value, run="fv1_heun")
    assert row["verdict"] == verdict
    assert row["off_by"] == pytest.approx(off_by)
    assert row["position"] == pytest.approx(value - 1.0)
    assert row["minus_reference"] == pytest.approx(value - 1.5)
    assert row["reference_name"] == "ref"
    assert row["source"] == "Fig 0, p. 0"
    assert row["run"] == "fv1_heun"
    # A placement has no verdict of its own: band_check or band_context gives it one.
    assert "passed" not in row and "report_only" not in row


def test_a_missing_value_is_reported_not_placed() -> None:
    row = band_placement(band("peak_level_m", reference=NAN), NAN)
    assert row["verdict"] == "no value"
    assert row["value"] is None and row["position"] is None and row["off_by"] is None
    assert row["reference"] is None and row["minus_reference"] is None
    assert "no value" in format_band_rows([row])[0]


def test_counts_per_run_and_the_order_comparison() -> None:
    first = [
        band_placement(band("peak_level_m"), 0.5, run="fv1_heun"),
        band_placement(band("level_m", t_s=1.0), 1.5, run="fv1_heun"),
    ]
    second = [
        band_placement(band("peak_level_m"), 1.2, run="muscl_heun"),
        band_placement(band("level_m", t_s=1.0), 3.0, run="muscl_heun"),
    ]
    assert band_counts(first) == {"inside": 1, "below": 1, "above": 0, "no value": 0}
    orders = band_comparison(first, second, "6B, ")
    assert [row["closer"] for row in orders] == ["second order", "first order"]
    assert [row["quantity"] for row in orders] == ["6B, P1, peak_level_m", "6B, P1, level_m at 1 s"]


def test_error_band_is_zero_to_its_limit_with_no_window() -> None:
    band = error_band("plane", "hydrograph_l1_rel", 0.05, "plan.md")
    assert (band.low, band.high, band.uncertainty) == (0.0, 0.05, 0.0)
    assert band.window == [None, None]
    assert band_placement(band, 0.07, run="muscl_heun")["verdict"] == "above"
    assert band_placement(band, 0.01)["verdict"] == "inside"
    assert band_placement(band, 0.01)["reference"] is None


def test_run_band_comparison_pairs_two_runs_and_adds_the_verdict() -> None:
    rows = [
        band_placement(band("peak_level_m"), 0.5, run="gpu_resident_batch"),
        band_placement(band("peak_level_m"), 1.5, run="gpu_resident_batch-muscl_heun"),
    ]
    orders = run_band_comparison(rows, "gpu_resident_batch", "gpu_resident_batch-muscl_heun", "x: ")
    assert [row["quantity"] for row in orders] == [
        "x: P1, peak_level_m",
        "closer on more quantities",
    ]
    assert orders[0]["first_order"] == 0.5
    assert orders[0]["second_order"] == 1.5
    assert orders[-1]["reference"] == "0 to 1 of 1"
    # Only one order ran: nothing to compare.
    assert (
        run_band_comparison(rows[:1], "gpu_resident_batch", "gpu_resident_batch-muscl_heun") == []
    )


def test_parse_schemes_keeps_order_and_refuses_unknown_names() -> None:
    assert parse_schemes("fv1_heun") == ["fv1_heun"]
    assert parse_schemes(" muscl_heun, fv1_heun ,muscl_heun") == ["muscl_heun", "fv1_heun"]
    for text in ("", "second_order", "fv1_heun,weno"):
        with pytest.raises(ValueError, match="unsupported scheme"):
            parse_schemes(text)


def test_order_suffix_leaves_first_order_names_unchanged() -> None:
    assert order_suffix("fv1_heun") == ""
    assert order_suffix("muscl_heun") == "-muscl_heun"
