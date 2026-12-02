"""Tests for the disconnected-water-body benchmark (EA Test 1, 2010 dataset).

No GPU and no solver run: the published level table as phases, the bed the run sees and
its sill, and the gates on made-up series. The run itself is
bench/disconnected_water_body.py.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from inundation.bench.disconnected_water_body import (
    BC_FILENAME,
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
    assert summary["fail_reasons"] == []


def _run(case: Case, *, final: float, peak: float, balance: float = 0.0) -> dict[str, Any]:
    level = np.array([[np.nan, np.nan], [peak, peak], [final, final]])
    return {
        "level_m": level,
        "h_final": np.zeros(case.nx * case.ny, dtype=np.float32),
        "volume_initial_m3": 0.0,
        "volume_in_m3": 1.0,
        "volume_out_m3": 0.0,
        "volume_final_m3": 1.0,
        "balance_rel": balance,
        "clamp_m3": 0.0,
        "steps": 1,
        "wall_s": 0.0,
    }


def _bowl() -> tuple[Case, np.ndarray[Any, np.dtype[np.float64]]]:
    """A bed falling to a hollow behind a sill at 10.25 m, and two points in the hollow."""
    profile = np.array([9.6, 10.0, 10.25, 10.0, 9.8, 10.0, 10.4])
    case = Case(nx=7, ny=1, dx_m=100.0, bed=profile[None, :])
    return case, np.array([[350.0, 50.0], [450.0, 50.0]])


def test_a_pond_left_at_its_sill_passes() -> None:
    case, points = _bowl()
    summary = evaluate(case, _run(case, final=10.252, peak=10.351), points)
    assert summary["sill_m"] == 10.25
    assert summary["fail_reasons"] == []


def test_each_gate_names_what_failed() -> None:
    case, points = _bowl()
    cases = {
        "final": _run(case, final=10.27, peak=10.35),
        "final ": _run(case, final=10.24, peak=10.35),
        "peak": _run(case, final=10.25, peak=10.33),
        "balance_rel": _run(case, final=10.25, peak=10.35, balance=1e-3),
    }
    for word, run in cases.items():
        reasons = evaluate(case, run, points)["fail_reasons"]
        assert reasons, word
        assert any(word.strip() in reason for reason in reasons), (word, reasons)


def test_a_pond_that_is_not_level_fails() -> None:
    case, points = _bowl()
    run = _run(case, final=10.25, peak=10.35)
    run["level_m"][-1] = [10.25, 10.256]
    assert any("not level" in r for r in evaluate(case, run, points)["fail_reasons"])
