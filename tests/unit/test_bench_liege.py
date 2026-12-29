# pyright: reportUnknownMemberType=false
"""CPU checks of the Liège harness: data, mesh outline, roughness and gates."""

from __future__ import annotations

import numpy as np
import pytest

from inundation.bench.liege import (
    LAYOUTS,
    colebrook_friction,
    edge_cells,
    judge,
    load_data,
    manning_n,
    street_mesh,
)

# Street area of each published outline [m²]: total street length times 0.2 m.
AREAS = {
    "district": 0.2 * (3.36 + 2.28 + 2.6 + 2.0) - 4 * 0.04,
    "junction": 0.2 * (2.08 + 0.8) - 0.04,
    "bifurcation": 0.2 * (2.08 + 2.08 - 0.6) - 0.04,
}


def test_data_holds_every_layout() -> None:
    runs = load_data()["runs"]
    assert {name: len(runs[name]) for name in LAYOUTS} == {
        "district": 42,
        "junction": 21,
        "bifurcation": 65,
    }


@pytest.mark.parametrize("name", sorted(LAYOUTS))
@pytest.mark.parametrize("dx", [0.01, 0.02])
def test_mesh_covers_the_outline(name: str, dx: float) -> None:
    outline = load_data()["geometry"][LAYOUTS[name].geometry]
    verts, quads = street_mesh(outline, dx)
    assert len(quads) * dx * dx == pytest.approx(AREAS[name], rel=1e-9)
    centres = verts[quads].mean(axis=1)
    for line in (*LAYOUTS[name].inlets.values(), *LAYOUTS[name].outlets.values()):
        assert edge_cells(centres, line, dx).sum() == round(0.2 / dx)


def test_colebrook_matches_smooth_pipe() -> None:
    # Smooth pipe at Re 1e5: f = 0.0180 (Moody chart).
    assert colebrook_friction(1e5, 0.0) == pytest.approx(0.0180, abs=2e-4)


def test_walls_raise_n_and_bed_only_is_strickler_like() -> None:
    bed = manning_n(15.0 / 3600.0, 0.05, walls=False)
    walls = manning_n(15.0 / 3600.0, 0.05, walls=True)
    assert 0.008 < bed < 0.012
    assert walls > bed


def test_judge_applies_the_gates() -> None:
    layout = LAYOUTS["bifurcation"]
    test = {"hB": 0.06, "h1": 0.05, "h3": 0.05, "QR1": 40.0, "QR3": 60.0, "Q1": 4.0, "Q3": 6.0}
    test["Diff_Q"] = 1.0
    row = {
        "depth_m": {"B": 0.06 + 1.5e-3 + 0.15 * 0.01 - 1e-5},
        "split_pct": {"1": 40.0 + 0.4 + 1.0 + 2.0 + 0.1, "3": 60.0},
        "steady_rel": 0.0,
        "balance_rel": 0.0,
    }
    judged = judge(layout, test, row)
    assert judged["gated"]
    assert len(judged["fail_reasons"]) == 1
    assert judged["fail_reasons"][0].startswith("QR1")
    assert np.isclose(judged["split_error_pt"]["1"], 3.5)


def test_judge_gates_depth_only_below_the_aspect_limit() -> None:
    layout = LAYOUTS["junction"]
    row = {"depth_m": {"A": 0.0, "B": 0.0}, "split_pct": {}, "steady_rel": 0.0, "balance_rel": 0.0}
    shallow = {"hA": 0.049, "hB": 0.049, "h3": 0.04, "Diff_Q": 0.0}
    deep = {"hA": 0.051, "hB": 0.051, "h3": 0.04, "Diff_Q": 0.0}
    assert len(judge(layout, shallow, row)["fail_reasons"]) == 2
    judged = judge(layout, deep, row)
    assert judged["fail_reasons"] == []
    assert np.isclose(judged["depth_error_m"]["A"], -0.051)
