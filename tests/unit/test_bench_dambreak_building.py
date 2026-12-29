# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false, reportPrivateUsage=false
# pytest.approx is loosely typed in pytest 9.0.2; see test_bench_gates.py.
"""Tests for the dam-break-past-a-building benchmark (EA Tests 6A and 6B, 2010 dataset).

No GPU and no solver run: raster pixels to model cells, the mesh the published rasters
give, the initial water, and the checks on made-up series and on the values of a
recorded run. The run itself is
bench/dambreak_building.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from inundation.bench.common import Check, Context, NotChecked, checks_summary, load_bands
from inundation.bench.dambreak_building import (
    BENCHMARK,
    DEFAULT_DATASET_DIR,
    ENVELOPE_6A_FILENAME,
    ENVELOPE_6B_FILENAME,
    G6_FIGURE_6A,
    VARIANTS,
    block_bed,
    build_case,
    evaluate,
    first_arrival,
    initial_depth,
    run_checks,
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
        "scheme": "muscl_heun",
        "cells": 1,
        "times_s": times,
        "level_m": level,
        "volume_initial_m3": 100.0,
        "volume_final_m3": 100.0,
        "clamp_m3": 0.0,
        "h_min_m": 0.0,
        "finite": True,
    }


def _checks(run: dict[str, Any], *, repeats: int = 1) -> dict[str, Any]:
    """The checks of a made-up run without envelope bands and with the laboratory not fetched."""
    items = run_checks(
        run["variant"],
        run["scheme"],
        evaluate(run),
        [],
        [],
        None,
        repeats=repeats,
        repeats_identical=True if repeats > 1 else None,
    )
    return checks_summary(BENCHMARK, items)


def _failed(block: dict[str, Any]) -> dict[str, str]:
    return {row["id"]: row["state"] for row in block["checks"] if not row["passed"]}


def test_a_run_on_the_figure_passes() -> None:
    row = evaluate(_run())
    assert "passed" not in row and "fail_reasons" not in row
    assert row["g6_level_error_max_m"] == pytest.approx(0.0, abs=1e-9)
    assert row["g5_arrival_s"] == pytest.approx(4.1, abs=0.05)
    block = _checks(_run(), repeats=2)
    assert block["passed"] is True
    # four health checks and the three of Figure 4.25
    assert block["counts"]["checks"] == 7
    # the laboratory's velocities were not fetched: said, not passed over
    assert [row["id"] for row in block["not_checked"]] == ["6A-muscl_heun/lab_velocity"]
    assert "benchmark-data ea-test6a-lab" in block["not_checked"][0]["reason"]


def test_each_limit_fails_the_benchmark() -> None:
    assert _failed(_checks(_run(g5_peak=0.07))) == {
        "6A-muscl_heun/G5/first_peak_level_m": "unexplained"
    }
    assert _failed(_checks(_run(g6_shift=0.03))) == {
        "6A-muscl_heun/G6/level_error_max_m": "unexplained"
    }
    lost = _run()
    lost["volume_final_m3"] = 99.0
    assert _failed(_checks(lost)) == {"6A-muscl_heun/health/volume_balance": "unexplained"}
    negative = _run()
    negative["h_min_m"] = -1e-4
    assert _failed(_checks(negative)) == {"6A-muscl_heun/health/min_depth_m": "unexplained"}


def test_the_larger_test_is_not_held_to_the_laboratory_figures() -> None:
    # 6B's n is not Froude-scaled from 6A's, so the 6A figure is no reference for it.
    run = _run("6B", g5_peak=0.07, g6_shift=0.03)
    assert "g6_level_error_max_m" not in evaluate(run)
    block = _checks(run)
    assert block["passed"] is True
    assert block["counts"]["checks"] == 3  # finite, depth, volume; one run, no repeats
    assert [row["id"] for row in block["not_checked"]] == ["6B-muscl_heun/health/repeats"]
    lost = _run("6B")
    lost["volume_final_m3"] = 99.0
    assert _failed(_checks(lost)) == {"6B-muscl_heun/health/volume_balance": "unexplained"}


# ── Checks on the recorded values ────────────────────────────────────────────

RECORDED = Path(__file__).parent / "assets" / "dambreak_building_recorded.json"
ENVELOPES = {"6A": ENVELOPE_6A_FILENAME, "6B": ENVELOPE_6B_FILENAME}


def _recorded_items(variant: str, scheme: str, *, as_scheme: str | None = None) -> list[Any]:
    run = json.loads(RECORDED.read_text(encoding="utf-8"))["runs"][f"{variant}-{scheme}"]
    bands = load_bands(DEFAULT_DATASET_DIR / ENVELOPES[variant])
    assert [(b.point, b.quantity) for b in bands] == [(p, q) for p, q, _ in run["bands"]]
    return run_checks(
        variant,
        as_scheme or scheme,
        run["row"],
        bands,
        [float(value) for _, _, value in run["bands"]],
        run.get("lab_series"),
        repeats=1,
        repeats_identical=None,
    )


def _recorded_block(variant: str, scheme: str) -> dict[str, Any]:
    return checks_summary(BENCHMARK, _recorded_items(variant, scheme))


@requires_ea_dataset
def test_recorded_6a_first_order_fails_on_the_peak_and_the_measured_velocities() -> None:
    block = _recorded_block("6A", "fv1_heun")
    run = "6A-fv1_heun"
    lab = {
        "G2_EA/mean_speed_ms": "explained",
        "G3_IMPACT/mean_speed_ms": "unexplained",
        "G3_IMPACT/mean_u_ms": "unexplained",
        "G4_EA/mean_speed_ms": "explained",
        "G4_IMPACT/mean_speed_ms": "explained",
        "G4_IMPACT/mean_u_ms": "explained",
        "G5_IMPACT/mean_speed_ms": "explained",
        "G5_IMPACT/mean_u_ms": "explained",
    }
    assert _failed(block) == {f"{run}/G5/first_peak_level_m": "explained"} | {
        f"{run}/{key}/windows_outside": state for key, state in lab.items()
    }
    # 3 health, 3 of Figure 4.25, 4 package bands, 8 measured series of u and speed
    assert block["counts"] == {
        "checks": 18,
        "passed": 9,
        "failed": 9,
        "explained": 7,
        "moved": 0,
        "unexplained": 2,
        "stale": 0,
        "context": 3,
        "not_checked": 1,
    }
    by_id = {row["id"]: row for row in block["checks"]}
    peak = by_id[f"{run}/G5/first_peak_level_m"]
    assert (peak["low"], peak["high"]) == (0.08, 0.125)
    assert peak["value"] == pytest.approx(0.0714, abs=1e-4)
    assert peak["explanation"]["documented_in"].startswith(
        "docs/implementation/40-dambreak-building/"
    )
    g2 = by_id[f"{run}/G2_EA/mean_speed_ms/windows_outside"]
    assert (g2["value"], g2["high"], g2["explanation"]["value_when_written"]) == (10.0, 0.0, 10)
    assert "effort 65" in g2["basis"]
    # The sideways velocity is context: the papers do not say which way its axis points.
    assert {row["id"] for row in block["context"]} == {
        f"{run}/{gauge}_IMPACT/mean_v_ms/windows_outside" for gauge in ("G3", "G4", "G5")
    }
    assert all("axis" in row["reason"] for row in block["context"])


@requires_ea_dataset
def test_recorded_6a_second_order_passes_the_peak_and_has_every_failure_explained() -> None:
    block = _recorded_block("6A", "muscl_heun")
    failed = _failed(block)
    assert set(failed.values()) == {"explained"}
    assert len(failed) == 9
    assert "6A-muscl_heun/G5/first_peak_level_m" not in failed
    # The jump has not come back past G2 at 25 s: faster than every package.
    speed = next(r for r in block["checks"] if r["id"] == "6A-muscl_heun/G2/speed_ms@25s")
    assert speed["value"] == pytest.approx(1.633, abs=1e-3)
    assert speed["high"] == pytest.approx(1.44)
    assert speed["explanation"]["tolerance"] == 0.03


@requires_ea_dataset
def test_a_measured_series_with_one_more_window_outside_has_moved() -> None:
    items = _recorded_items("6A", "fv1_heun")
    run = json.loads(RECORDED.read_text(encoding="utf-8"))["runs"]["6A-fv1_heun"]
    series = [dict(row) for row in run["lab_series"]]
    for row in series:
        if (row["point"], row["quantity"]) == ("G5 IMPACT", "mean_u_ms"):
            row["outside"] = 0  # passes now: its explanation is stale
        if (row["point"], row["quantity"]) == ("G4 EA", "mean_speed_ms"):
            row["outside"] = 11
    bands = load_bands(DEFAULT_DATASET_DIR / ENVELOPE_6A_FILENAME)
    values = [float(value) for _, _, value in run["bands"]]
    changed = run_checks(
        "6A", "fv1_heun", run["row"], bands, values, series, repeats=1, repeats_identical=None
    )
    assert len(changed) == len(items)
    block = checks_summary(BENCHMARK, changed)
    assert _failed(block)["6A-fv1_heun/G4_EA/mean_speed_ms/windows_outside"] == "moved"
    assert (block["counts"]["moved"], block["counts"]["stale"]) == (1, 1)


@requires_ea_dataset
def test_recorded_6b_fails_where_the_run_leaves_the_packages_without_an_explanation() -> None:
    first = _recorded_block("6B", "fv1_heun")
    assert _failed(first) == {"6B-fv1_heun/G6/level_m@90s": "unexplained"}
    assert first["counts"]["checks"] == 24  # 3 health and the 21 bands
    row = next(r for r in first["checks"] if r["id"] == "6B-fv1_heun/G6/level_m@90s")
    assert row["value"] == pytest.approx(4.567, abs=1e-3) and row["high"] == pytest.approx(4.55)
    second = _recorded_block("6B", "muscl_heun")
    assert _failed(second) == {
        "6B-muscl_heun/G6/level_m@60s": "unexplained",
        "6B-muscl_heun/XS1/xs_peak_speed_ms": "unexplained",
    }


@requires_ea_dataset
def test_all_four_recorded_runs_make_one_list_without_a_repeated_id() -> None:
    items = [
        item
        for variant in ("6A", "6B")
        for scheme in ("fv1_heun", "muscl_heun")
        for item in _recorded_items(variant, scheme)
    ]
    block = checks_summary(BENCHMARK, items)
    assert block["passed"] is False
    assert block["counts"]["checks"] == 18 + 18 + 24 + 24
    assert (block["counts"]["explained"], block["counts"]["unexplained"]) == (16, 5)
    assert all(isinstance(i, (Check, Context, NotChecked)) for i in items)


@requires_ea_dataset
def test_an_explanation_written_for_one_order_is_not_used_for_another() -> None:
    # First-order values judged as a scheme nobody wrote an explanation for.
    block = checks_summary(BENCHMARK, _recorded_items("6A", "fv1_heun", as_scheme="muscl_hancock"))
    assert set(_failed(block).values()) == {"unexplained"}


def test_the_animation_colours_the_flume_cells_and_leaves_the_building_grey(
    tmp_path: Path,
) -> None:
    pytest.importorskip("matplotlib")
    from PIL import Image, ImageSequence

    from inundation.bench.common import GIF_MAX_FRAMES, GIF_MAX_SIDE_PX
    from inundation.bench.dambreak_building import Case, _save_gif

    # 60 x 10 cells of 0.5 m from x = -10 m; a building block near the middle.
    bed = np.zeros((10, 60))
    bed[3:7, 30:34] = np.nan
    case = Case(
        variant=VARIANTS["6A"],
        dx_m=0.5,
        x0_m=-10.0,
        y0_m=0.0,
        nx=60,
        ny=10,
        bed=bed,
        points=np.array([[2.0, 1.0], [4.0, 1.0], [6.0, 1.0], [8.0, 1.0], [10.0, 1.0], [12.0, 4.0]]),
    )
    deep = np.where(np.isnan(bed), np.nan, VARIANTS["6A"].level_up_m)
    frames = [deep * (k + 1) / (GIF_MAX_FRAMES + 20) for k in range(GIF_MAX_FRAMES + 20)]
    run = {"frames": frames, "frame_times": [0.1 * k for k in range(len(frames))], "scheme": "s"}
    out = tmp_path / "building.gif"

    _save_gif(run, case, out)

    with Image.open(out) as image:
        shown = [np.asarray(f.convert("RGB"), np.int64) for f in ImageSequence.Iterator(image)]
    assert len(shown) == GIF_MAX_FRAMES
    height, width, _ = shown[0].shape
    assert max(height, width) == GIF_MAX_SIDE_PX
    last = shown[-1]
    # The last frame is full depth: the yellow end of viridis fills the flume, the building
    # stays the grey of a cell without a depth, and the red gauge marks lie over the water.
    yellow = (last[..., 0] > 200) & (last[..., 1] > 200) & (last[..., 2] < 90)
    grey = (np.abs(last - 0x44).max(axis=2) <= 10) & ~yellow
    red = (last[..., 0] > 150) & (last[..., 1] < 80) & (last[..., 2] < 80)
    assert yellow.sum() > 10 * grey.sum() > 0 and red.sum() > 10
    # The first frame is shallow: the dark end of the scale, no yellow in the flume.
    first = shown[0]
    assert (
        (first[..., 0] > 200) & (first[..., 1] > 200) & (first[..., 2] < 90)
    ).sum() < 0.2 * yellow.sum()
