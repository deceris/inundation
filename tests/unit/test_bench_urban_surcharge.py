# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pytest.approx is loosely typed in pytest 9.0.2; see test_bench_gates.py.
"""Tests for the urban surcharge benchmark (EA Test 8B, 2010 dataset).

No GPU and no solver run: the pipe table as phases after a spin-up, the pipe's nodes and
files, the manhole's discharge from the network's volumes, and the gates on made-up runs.
The tests that read the dataset skip unless ``just benchmark-data ea-test8`` has fetched
it. The run itself is bench/urban_surcharge.py.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from inundation.bench.common import Band, checks_summary, load_bands
from inundation.bench.external_data import EXTERNAL_ROOT, hint, require
from inundation.bench.urban_rain_source import (
    DATASET_KEY,
    DEM_FILENAME,
    ENVELOPE_DIR,
    POINTS_FILENAME,
    ROAD_FILENAME,
    T_END_S,
    Case,
    build_case,
    load_table,
)
from inundation.bench.urban_surcharge import (
    BASEFLOW_M3S,
    BENCHMARK,
    BUILDINGS_FILENAME,
    ENVELOPE_8B_FILENAME,
    FOLDER_8B,
    MANHOLE_NODE,
    PIPE_CHAINAGE_M,
    PIPE_INFLOW_FILENAME,
    SPINUP_S,
    crossing_min,
    evaluate_8b,
    main,
    manhole_discharge,
    manhole_values,
    one_way_checks,
    one_way_reference,
    pipe_nodes,
    report_values,
    run_checks,
    schedule_8b,
    two_way_deviation,
    write_network,
)
from inundation.links import read_link_rows
from inundation.network import OUTFALL_FREE

from ._network import Node, Pipe, network

DATASET_8B = EXTERNAL_ROOT / DATASET_KEY / FOLDER_8B
requires_test8b = pytest.mark.skipif(not DATASET_8B.is_dir(), reason=hint(DATASET_KEY))

TABLE = (
    np.array([0.0, 600.0, 1200.0, 1800.0, 18000.0]),
    np.array([1.6, 1.6, 4.0, 1.6, 1.6]),
)


def test_the_table_runs_after_a_spinup_with_equal_phases_merged() -> None:
    schedule = schedule_8b(TABLE, T_END_S)
    assert schedule[0] == (SPINUP_S, BASEFLOW_M3S)
    assert sum(d for d, _ in schedule) == SPINUP_S + T_END_S
    # 10 min at the baseflow merge into one phase; 20 one-minute phases on the bell
    assert schedule[1] == (600.0, 1.6)
    assert len(schedule) == 2 + 20 + 1
    assert schedule[-1] == (T_END_S - 1800.0, 1.6)
    volume = sum(d * q for d, q in schedule[1:])
    assert volume == pytest.approx(1.6 * T_END_S + 0.5 * 1200.0 * 2.4, rel=1e-12)


def _case() -> Case:
    bed = np.full((10, 40), 30.0)
    bed[0, :] = np.nan
    return Case(
        dx_m=2.0,
        x0_m=264860.0,
        y0_m=664730.0,
        bed=bed,
        manning=np.full((10, 40), 0.05),
        points=np.zeros((9, 2)),
        point_cells=np.zeros((9, 2), dtype=np.int64),
        point_pixel_bed=np.zeros(9),
    )


def test_the_pipe_nodes_and_their_files(tmp_path: Path) -> None:
    case = _case()
    nodes = pipe_nodes(case)
    assert len(nodes) == len(PIPE_CHAINAGE_M)
    manhole = nodes[MANHOLE_NODE]
    assert manhole.kind == "manhole"
    assert manhole.rim == pytest.approx(31.46)
    assert manhole.area_m2 == 1.0
    # the manhole's point is on a cell edge: it takes the cell to the east
    assert (manhole.x, manhole.y) == (264897.0, 664747.0)
    assert nodes[-1].kind == "outfall"
    sealed = [n for k, n in enumerate(nodes[:-1]) if k != MANHOLE_NODE]
    assert all(n.rim - n.invert == pytest.approx(100.0) for n in sealed)
    # every node on a modelled cell
    cells = {(n.x, n.y) for n in nodes}
    assert all(case.y0_m + 2.0 < y for _, y in cells)
    nodes_path = write_network(nodes, tmp_path, "pipe")
    node_rows = read_link_rows(nodes_path)
    conduit_rows = read_link_rows(tmp_path / "pipe.conduits.csv")
    assert [r["kind"] for r in node_rows][-1] == "outfall"
    assert node_rows[-1]["outfall"] == "free"
    assert node_rows[-1]["rim"] == ""
    assert len(conduit_rows) == len(nodes) - 1
    assert sum(float(r["length_m"]) for r in conduit_rows) == 1340.0
    assert {r["diameter_m"] for r in conduit_rows} == {"1.4"}


def test_the_manhole_discharge_is_the_returned_volume_per_interval() -> None:
    times = np.array([0.0, 30.0, 60.0, 90.0])
    returned = np.array([0.0, 0.0, 30.0, 90.0])
    t, q = manhole_discharge(times, returned)
    np.testing.assert_array_equal(t, [30.0, 60.0, 90.0])
    np.testing.assert_array_equal(q, [0.0, 1.0, 2.0])
    assert crossing_min(t, q, last=False) == 1.0
    assert crossing_min(t, q, last=True) == 1.5
    assert np.isnan(crossing_min(t, np.zeros(3), last=False))


def test_outputs_at_one_time_count_once() -> None:
    # a phase ends at 60 s and the next starts there: two outputs at 60 s
    times = np.array([0.0, 30.0, 60.0, 60.0, 90.0])
    returned = np.array([0.0, 0.0, 30.0, 30.0, 90.0])
    t, q = manhole_discharge(times, returned)
    np.testing.assert_array_equal(t, [30.0, 60.0, 90.0])
    np.testing.assert_array_equal(q, [0.0, 1.0, 2.0])


def _run(**overrides: Any) -> dict[str, Any]:
    times = np.arange(0.0, 9000.0 + 1.0, 30.0)
    q = np.where((times[1:] > 5000.0) & (times[1:] < 9000.0), 2.0, 0.0)
    run: dict[str, Any] = {
        "depth_m": np.zeros((times.size, 9)),
        "level_m": np.zeros((times.size, 9)),
        "speed_ms": np.zeros((times.size, 9)),
        "point_bed_m": np.zeros(9),
        "times_s": times,
        "manhole_times_s": times[1:],
        "manhole_q_m3s": q,
        "manhole_volume_m3": 5000.0,
        "manhole_street_level_m": np.full(times.size, 31.5),
        "manhole_rim_m": 31.46,
        "manhole_bed_m": 31.26,
        "returned_total_m3": 5000.0,
        "returned_before_start_m3": 0.0,
        "volume_final_m3": 5000.0,
        "network_inflow_m3": 60000.0,
        "expected_inflow_m3": 60000.0,
        "network_taken_m3": 0.0,
        "network_held_m3": 2000.0,
        "network_outfall_m3": 53000.0,
        "spinup_outfall_m3s": 1.6,
        "manhole_peak_depth_m": 2.4,
        "cells": 4,
        "area_km2": 1.0,
        "clamp_m3": 0.0,
        "h_min_m": 0.0,
        "finite": True,
    }
    run.update(overrides)
    return run


def _bands() -> list[Band]:
    return load_bands(ENVELOPE_DIR / ENVELOPE_8B_FILENAME)


def _failed(block: dict[str, Any]) -> dict[str, str]:
    return {row["id"]: row["state"] for row in block["checks"] if not row["passed"]}


def _health(
    overrides: dict[str, float] | None = None,
    *,
    repeats: int = 2,
    identical: bool | None = True,
) -> dict[str, Any]:
    rows = evaluate_8b(_run(**(overrides or {})))
    assert all("passed" not in row and "fail_reasons" not in row for row in rows)
    items = run_checks("muscl_heun", rows[-1], [], [], repeats=repeats, repeats_identical=identical)
    return checks_summary(BENCHMARK, items)


def test_the_health_checks_decide_the_verdict() -> None:
    block = _health()
    assert block["passed"] is True
    assert block["counts"]["checks"] == 8
    assert all(row["kind"] == "health" for row in block["checks"])
    for overrides, check in (
        ({"volume_final_m3": 5001.0}, "health/volume_balance"),
        ({"network_outfall_m3": 52990.0}, "health/network_balance"),
        ({"expected_inflow_m3": 60100.0}, "network_inflow_m3"),
        ({"returned_before_start_m3": 0.5}, "spinup/street_volume_m3"),
        ({"spinup_outfall_m3s": 1.5}, "spinup/outfall_m3s"),
        ({"h_min_m": -1e-9}, "health/min_depth_m"),
    ):
        assert _failed(_health(overrides)) == {f"muscl_heun/{check}": "unexplained"}, overrides
    assert _failed(_health(identical=False)) == {"muscl_heun/health/repeats": "unexplained"}
    one = _health(repeats=1, identical=None)
    assert one["passed"] is True
    assert [row["id"] for row in one["not_checked"]] == ["muscl_heun/health/repeats"]


def test_the_manhole_and_points_are_placed_in_the_fixed_bands() -> None:
    bands = _bands()
    assert len(bands) == 9
    run = _run(scheme="fv1_heun")
    values = report_values(run, bands)
    by_quantity = {(b.point, b.quantity): v for b, v in zip(bands, values, strict=True)}
    assert by_quantity[("manhole", "volume_m3")] == 5000.0
    assert by_quantity[("manhole", "peak_discharge_m3s")] == 2.0
    assert by_quantity[("manhole", "outflow_start_s")] == pytest.approx(5010.0)
    assert manhole_values(run, bands) == values[:5]
    items = run_checks(
        "fv1_heun", evaluate_8b(run)[-1], bands, values, repeats=1, repeats_identical=None
    )
    block = checks_summary(BENCHMARK, items)
    by_id = {row["id"]: row for row in block["checks"]}
    volume = by_id["fv1_heun/manhole/volume_m3"]
    assert volume["passed"]
    assert (volume["low"], volume["high"]) == (4954.0, 5840.0)
    # the made-up run stands still at the points: below the packages' speed
    assert not by_id["fv1_heun/P3/peak_speed_ms"]["passed"]
    # the three times of the outflow carry no verdict
    timing = {row["id"]: row for row in block["context"]}
    assert set(timing) == {
        "fv1_heun/manhole/outflow_start_s",
        "fv1_heun/manhole/peak_discharge_time_s",
        "fv1_heun/manhole/outflow_end_s",
    }
    assert all("sentences" in row["reason"] for row in timing.values())


# ── Checks on the recorded values ────────────────────────────────────────────

RECORDED = Path(__file__).parent / "assets" / "urban_surcharge_recorded.json"


def _recorded_items(scheme: str, change: dict[str, float] | None = None) -> list[Any]:
    run = json.loads(RECORDED.read_text(encoding="utf-8"))["runs"][scheme]
    bands = _bands()
    assert [(b.point, b.quantity) for b in bands] == [(p, q) for p, q, _ in run["bands"]]
    changed = change or {}
    values = [changed.get(q, float(value)) for _, q, value in run["bands"]]
    return run_checks(scheme, run["run"], bands, values, repeats=1, repeats_identical=None)


def test_recorded_first_order_fails_on_the_manhole_with_its_explanation() -> None:
    block = checks_summary(BENCHMARK, _recorded_items("fv1_heun"))
    assert _failed(block) == {
        "fv1_heun/manhole/volume_m3": "explained",
        "fv1_heun/manhole/peak_discharge_m3s": "explained",
    }
    # 3 health of every run, 4 of the pipe and the spin-up, 2 manhole and 4 point ranges
    assert block["counts"] == {
        "checks": 13,
        "passed": 11,
        "failed": 2,
        "explained": 2,
        "moved": 0,
        "unexplained": 0,
        "stale": 0,
        "context": 3,
        "not_checked": 1,
    }
    by_id = {row["id"]: row for row in block["checks"]}
    volume = by_id["fv1_heun/manhole/volume_m3"]
    assert volume["value"] == pytest.approx(4929.05, abs=0.01)
    assert volume["explanation"]["documented_in"].startswith("docs/implementation/58-ea-test8/")
    assert "both ways" in volume["explanation"]["why"]
    assert all(row["basis"] for row in block["checks"])


def test_recorded_second_order_passes_every_check() -> None:
    block = checks_summary(BENCHMARK, _recorded_items("muscl_heun"))
    assert block["passed"] is True
    assert block["counts"]["checks"] == 13
    assert block["counts"]["context"] == 3


def test_a_manhole_volume_further_below_has_moved_and_one_inside_is_stale() -> None:
    lower = checks_summary(BENCHMARK, _recorded_items("fv1_heun", {"volume_m3": 4900.0}))
    assert _failed(lower)["fv1_heun/manhole/volume_m3"] == "moved"
    inside = checks_summary(BENCHMARK, _recorded_items("fv1_heun", {"volume_m3": 5000.0}))
    assert "fv1_heun/manhole/volume_m3" not in _failed(inside)
    assert inside["counts"]["stale"] == 1
    # the explanation belongs to first order: second order below the packages is unexplained
    second = checks_summary(BENCHMARK, _recorded_items("muscl_heun", {"volume_m3": 4929.05}))
    assert _failed(second) == {"muscl_heun/manhole/volume_m3": "unexplained"}


def test_the_one_way_reference_is_context_with_its_own_health() -> None:
    recorded = json.loads(RECORDED.read_text(encoding="utf-8"))
    bands = _bands()
    values = [float(v) for _, v in recorded["one_way_reference"]]
    items = one_way_checks(bands, values)
    block = checks_summary(BENCHMARK, items)
    # 5 904 m³ at 2.28 m³/s, above the packages: shown, not judged
    assert block["passed"] is True
    assert [row["id"] for row in block["checks"]] == ["one_way_reference/health/finite"]
    assert len(block["context"]) == 5
    volume = block["context"][0]
    assert volume["value"] == pytest.approx(5903.93, abs=0.01)
    assert "not a result of the model" in volume["reason"]
    broken = checks_summary(BENCHMARK, one_way_checks(bands, [float("nan"), *values[1:]]))
    assert broken["passed"] is False
    # all three runs make one list without a repeated id
    everything = [*_recorded_items("fv1_heun"), *_recorded_items("muscl_heun"), *items]
    assert checks_summary(BENCHMARK, everything)["counts"]["checks"] == 27


def test_the_two_way_deviation_is_the_street_over_the_rim_while_flowing() -> None:
    deviation = two_way_deviation(_run())
    assert deviation["street_over_rim_max_m"] == pytest.approx(0.04)
    assert two_way_deviation(_run(manhole_q_m3s=np.zeros(300)))["street_over_rim_max_m"] == 0.0


def test_missing_data_names_the_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    empty = tmp_path / "external"

    def require_empty(key: str, *relative: str) -> Path:
        return require(key, *relative, root=empty)

    monkeypatch.setattr("inundation.bench.urban_rain_source.require", require_empty)
    assert main(["--output-dir", str(tmp_path / "out")]) == 2
    err = capsys.readouterr().err
    assert err.count("\n") == 1
    assert "just benchmark-data ea-test8" in err


@requires_test8b
def test_the_published_pipe_table() -> None:
    times, flow = load_table(DATASET_8B / PIPE_INFLOW_FILENAME)
    assert flow[0] == BASEFLOW_M3S
    assert flow.max() == pytest.approx(6.28111)
    assert times[int(np.argmax(flow))] == 118.0 * 60.0
    schedule = schedule_8b((times, flow), T_END_S)
    excess = sum(d * (q - BASEFLOW_M3S) for d, q in schedule[1:])
    assert excess == pytest.approx(22_679.3064, rel=1e-9)


@requires_test8b
def test_the_buildings_leave_the_mesh_and_the_pipe_sits_on_open_cells() -> None:
    case = build_case(
        DATASET_8B / DEM_FILENAME,
        DATASET_8B / ROAD_FILENAME,
        DATASET_8B / POINTS_FILENAME,
        buildings_path=DATASET_8B / BUILDINGS_FILENAME,
    )
    assert case.cell_count == 95_719 - 8_575
    nodes = pipe_nodes(case)
    assert len({(n.x, n.y) for n in nodes}) == len(nodes)
    manhole = nodes[MANHOLE_NODE]
    row = int((manhole.y - case.y0_m) // case.dx_m)
    col = int((manhole.x - case.x0_m) // case.dx_m)
    # the manhole's cell lies below its rim, in the hollow the report describes
    assert case.bed[row, col] < manhole.rim < 31.86


@pytest.mark.slow  # 3.2 s
def test_the_one_way_reference_floods_what_the_pipe_cannot_carry() -> None:
    """A steep pipe into a manhole over a nearly flat one: the excess leaves the manhole
    over its rim, and the pipe's water balances."""
    nodes = [
        Node(10.0, 110.0, area=1.0),
        Node(5.0, 7.0, area=1.0),
        Node(4.99, 4.99, outfall=OUTFALL_FREE, area=1.0),
    ]
    pipes = [Pipe(0, 1, 100.0, diameter=0.5), Pipe(1, 2, 100.0, diameter=0.5)]
    table = replace(network(nodes, pipes), node=np.arange(3, dtype=np.int64))
    calm = one_way_reference(table, [(60.0, 0.0), (300.0, 0.0)], spinup_s=60.0)
    assert calm["manhole_volume_m3"] == 0.0
    flood = one_way_reference(table, [(60.0, 0.0), (300.0, 1.0)], spinup_s=60.0)
    assert flood["manhole_volume_m3"] > 50.0
    assert flood["returned_before_start_m3"] == 0.0
    assert np.all(np.diff(flood["manhole_times_s"]) > 0.0)
    assert flood["manhole_times_s"][-1] == pytest.approx(300.0)
    q = flood["manhole_q_m3s"]
    assert q.max() < 1.0
    volume = float(np.sum(q * np.diff(np.append(0.0, flood["manhole_times_s"]))))
    assert volume == pytest.approx(flood["manhole_volume_m3"], rel=1e-9)
