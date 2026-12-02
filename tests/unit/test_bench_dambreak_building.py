# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pytest.approx is loosely typed in pytest 9.0.2; see test_bench_gates.py.
"""Tests for the dam-break-past-a-building benchmark (EA Tests 6A and 6B, 2010 dataset).

No GPU and no solver run: raster pixels to model cells, the mesh the published rasters
give, the initial water, and the gates on made-up series. The run itself is
bench/dambreak_building.py.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from inundation.bench.dambreak_building import (
    DEFAULT_DATASET_DIR,
    G6_FIGURE_6A,
    VARIANTS,
    block_bed,
    build_case,
    evaluate,
    first_arrival,
    initial_depth,
    laboratory_rms,
    load_laboratory,
)

from ._fixtures import requires_ea_dataset


def test_pixels_become_cells_and_a_half_walled_cell_is_wall() -> None:
    z = np.zeros((4, 6))
    z[0:2, 0:2] = [[0.1, 0.2], [0.3, 0.2]]  # bank: open, mean 0.2
    z[0:2, 2:4] = [[10.0, 0.1], [0.1, 0.1]]  # one wall pixel: open, mean of the other three
    z[0:2, 4:6] = [[10.0, 10.0], [0.0, 0.0]]  # half wall: wall
    z[2:4, 0:2] = 10.0
    bed = block_bed(z)
    assert bed.shape == (2, 3)
    assert bed[0, 0] == pytest.approx(0.2)
    assert bed[0, 1] == pytest.approx(0.1)
    assert np.isnan(bed[0, 2])
    assert np.isnan(bed[1, 0])
    assert bed[1, 1] == 0.0


@requires_ea_dataset
@pytest.mark.parametrize("name", ["6A", "6B"])
def test_the_published_raster_gives_the_specified_flume(name: str) -> None:
    variant = VARIANTS[name]
    case = build_case(DEFAULT_DATASET_DIR, variant)
    s = variant.scale
    assert case.dx_m == pytest.approx(0.1 * s)
    # the specification: about 36 000 cells inside the walls
    assert 35_000 < int(case.open_cells.sum()) < 36_500
    x = case.x0_m + (np.arange(case.nx) + 0.5) * case.dx_m
    y = case.y0_m + (np.arange(case.ny) + 0.5) * case.dx_m
    row = np.argmin(np.abs(y))

    def is_open(px: float, py: float) -> bool:
        return bool(case.open_cells[np.argmin(np.abs(y - py * s)), np.argmin(np.abs(x - px * s))])

    # the flume runs from about -7.5 m to 91.5 m and is 3.6 m wide
    open_x = x[case.open_cells[row]]
    assert open_x[0] == pytest.approx(-7.5 * s, abs=0.1 * s)
    assert open_x[-1] == pytest.approx(91.4 * s, abs=0.1 * s)
    assert is_open(10.0, 1.7)
    assert not is_open(10.0, 2.0)
    # the dam closes the flume but for a 1 m opening on the axis
    assert is_open(-0.4, 0.0)
    assert is_open(-0.4, 0.4)
    assert not is_open(-0.4, 0.7)
    assert not is_open(-0.4, -0.7)
    # the building stands in the flow, the six gauges do not stand in a wall
    assert not is_open(3.8, 0.2)
    for px, py in case.points:
        assert is_open(px / s, py / s)

    depth = initial_depth(case)
    assert depth[row, np.argmin(np.abs(x + 3.0 * s))] == pytest.approx(variant.level_up_m, abs=1e-3)
    assert depth[row, np.argmin(np.abs(x - 3.0 * s))] == pytest.approx(
        variant.level_down_m, abs=1e-3
    )
    assert (depth[~case.open_cells] == 0.0).all()
    # the banks hold less water than the floor
    assert (
        depth[np.argmin(np.abs(y - 1.7 * s)), np.argmin(np.abs(x + 3.0 * s))] < variant.level_up_m
    )


def test_arrival_is_the_first_time_the_level_stands_above_still_water() -> None:
    times = np.arange(6.0)
    level = np.array([0.02, 0.02, 0.025, 0.05, 0.08, 0.03])
    assert first_arrival(times, level, 0.02) == 3.0
    assert np.isnan(first_arrival(times, np.full(6, 0.02), 0.02))


def _run(variant: str = "6A", *, g5_peak: float = 0.09, g6_shift: float = 0.0) -> dict[str, Any]:
    scale = VARIANTS[variant].scale
    times = np.arange(0.0, 60.0 * np.sqrt(scale) + 1e-9, 0.1 * np.sqrt(scale))
    lab = times / np.sqrt(scale)
    level = np.full((times.size, 6), 0.02 * scale)
    level[:, 5] = (
        np.interp(lab, [t for t, _ in G6_FIGURE_6A], [v for _, v in G6_FIGURE_6A]) + g6_shift
    ) * scale
    level[(lab > 4.0) & (lab < 8.0), 4] = g5_peak * scale
    return {
        "variant": variant,
        "reconstruction": "muscl",
        "cells": 1,
        "times_s": times,
        "level_m": level,
        "volume_initial_m3": 100.0,
        "volume_final_m3": 100.0,
        "clamp_m3": 0.0,
        "h_min_m": 0.0,
        "finite": True,
    }


def test_a_run_on_the_figure_passes() -> None:
    row = evaluate(_run())
    assert row["passed"]
    assert row["g6_level_error_max_m"] == pytest.approx(0.0, abs=1e-9)
    assert row["g5_arrival_s"] == pytest.approx(4.1, abs=0.05)


def test_each_gate_names_what_failed() -> None:
    low = evaluate(_run(g5_peak=0.07))
    assert low["fail_reasons"] == ["g5 peak level 0.070 m"]
    shifted = evaluate(_run(g6_shift=0.03))
    assert any("g6 level" in reason for reason in shifted["fail_reasons"])
    lost = _run()
    lost["volume_final_m3"] = 99.0
    assert any("volume_rel" in reason for reason in evaluate(lost)["fail_reasons"])


def test_the_larger_test_is_read_in_laboratory_units_and_not_gated_on_levels() -> None:
    row = evaluate(_run("6B", g5_peak=0.07, g6_shift=0.03))
    assert row["passed"]
    assert row["g6_level_error_max_m"] == pytest.approx(0.03, abs=1e-6)


@requires_ea_dataset
def test_the_digitised_laboratory_levels_are_what_the_figure_shows() -> None:
    laboratory = load_laboratory(DEFAULT_DATASET_DIR)
    if not laboratory:
        pytest.skip("the digitised laboratory levels are kept out of the repo")
    assert sorted(laboratory) == ["G2", "G4", "G5"]
    for series in laboratory.values():
        assert series.shape[1] == 4
        assert (np.diff(series[:, 0]) > 0.0).all()
        assert series[-1, 0] < 30.0
        assert ((series[:, 2] <= series[:, 1]) & (series[:, 1] <= series[:, 3])).all()
    g2, g4 = laboratory["G2"], laboratory["G4"]
    # G2: about 0.04 m until the jump comes back at about 14 to 18 s, then about 0.10 m
    assert np.interp(12.0, g2[:, 0], g2[:, 1]) == pytest.approx(0.04, abs=0.01)
    assert np.interp(20.0, g2[:, 0], g2[:, 1]) == pytest.approx(0.10, abs=0.01)
    # G4: a first peak near 0.13 m at about 6 s
    assert g4[:, 1].max() == pytest.approx(0.128, abs=0.01)
    assert g4[np.argmax(g4[:, 1]), 0] == pytest.approx(5.75, abs=0.6)


def test_a_run_is_scored_against_the_laboratory_by_its_rms_difference() -> None:
    times = np.arange(0.0, 30.0, 0.1)
    laboratory = np.column_stack(
        [np.arange(1.0, 29.0), np.full(28, 0.05), np.full(28, 0.04), np.full(28, 0.06)]
    )
    assert laboratory_rms(times, np.full(times.size, 0.05), laboratory) == pytest.approx(0.0)
    assert laboratory_rms(times, np.full(times.size, 0.07), laboratory) == pytest.approx(0.02)
    run = _run()
    row = evaluate(run, {"G2": laboratory})
    assert row["g2_rms_m"] == pytest.approx(0.03)  # the made-up run stands at 0.02 m
    assert row["passed"]  # scored, not gated
    assert "g2_rms_m" not in evaluate(_run("6B"), {"G2": laboratory})
