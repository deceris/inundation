# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pytest.approx is loosely typed in pytest 9.0.2; see test_bench_gates.py.
"""Tests for the Merewether urban flood benchmark (ARR Project 15).

No GPU and no solver run: a made-up dataset in the published file layout, the reading-cell
rule, the steadiness measures, the published levels, the checks on made-up series and on
the recorded values of the last validation run, and the hint when the data is missing. The tests that read the dataset skip unless
``just benchmark-data merewether`` has fetched it. The run itself is bench/merewether.py.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from inundation.bench import merewether
from inundation.bench.common import Check, band_rows, checks_summary, load_bands
from inundation.bench.external_data import EXTERNAL_ROOT, MissingDataError, hint, require
from inundation.bench.merewether import (
    ASSET_DIR,
    BANDS_FILENAME,
    BENCHMARK,
    DATASET_KEY,
    DEM_FILENAME,
    HOUSE_FILENAMES,
    INFLOW_M3S,
    MANNING_OTHER,
    MANNING_ROAD,
    POINT_NAMES,
    POINTS_FILENAME,
    PUBLISHED_FILENAME,
    ROAD_FILENAME,
    build_case,
    dataset_folder,
    evaluate,
    level_checks,
    level_drift,
    load_published,
    main,
    open_edges,
    outflow_rate,
    published_rows,
    reading_cells,
    run_checks,
    steady_checks,
    write_case_mesh,
)

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

DATASET = EXTERNAL_ROOT / DATASET_KEY
requires_data = pytest.mark.skipif(not (DATASET / DEM_FILENAME).is_file(), reason=hint(DATASET_KEY))
NAMES = tuple(POINT_NAMES.values())


def _square(x0: float, y0: float, x1: float, y1: float) -> str:
    return f"{x0},{y0}\n{x1},{y0}\n{x1},{y1}\n{x0},{y1}\n"


def _fake_dataset(folder: Path) -> Path:
    """A 6 x 4 raster of 1 m cells at (1000, 2000), one no-data cell, a road along the
    south row, every building outline the same 2 x 1 block, and five points."""
    folder.mkdir()
    rows = [
        "-9999 5 5 5 5 5",
        "4 4 4 4 4 4",
        "3 3 3 3 3 3",
        "2 2 2 2 2 2",
    ]
    header = "ncols 6\nnrows 4\nxllcorner 1000\nyllcorner 2000\ncellsize 1\nNODATA_value -9999\n"
    (folder / DEM_FILENAME).write_text(header + "\n".join(rows) + "\n")
    for name in HOUSE_FILENAMES:
        (folder / name).write_text(_square(1002.0, 2001.0, 1004.0, 2002.0))
    (folder / ROAD_FILENAME).write_text(_square(999.0, 1999.0, 1007.0, 2001.0))
    lines = ["x, y, ID, stage (Draft Report), stage (ARR Report Final), TUFLOW (ARR Report Final)"]
    for k in POINT_NAMES:
        lines.append(f"{1000.5 + k},{2003.5},{k},1,1,1")
    (folder / POINTS_FILENAME).write_text("\n".join(lines) + "\n")
    return folder


def test_the_case_leaves_out_no_data_and_buildings(tmp_path: Path) -> None:
    case = build_case(_fake_dataset(tmp_path / "data"))
    assert case.bed.shape == (4, 6)
    assert case.dx_m == 1.0
    assert (case.x0_m, case.y0_m) == (1000.0, 2000.0)
    # the raster's first line is the north row; row 0 here is the south row
    assert case.bed[0, 0] == 2.0
    assert np.isnan(case.bed[3, 0])
    # overlapping outlines do not cancel: two cells inside, whatever the count of files
    assert case.building.sum() == 2
    assert case.building[1, 2] and case.building[1, 3]
    assert case.cell_count == 24 - 1 - 2
    assert (case.manning[0] == MANNING_ROAD).all()
    assert (case.manning[1:] == MANNING_OTHER).all()
    assert case.point_names == NAMES
    np.testing.assert_array_equal(case.cell_of(case.points)[:, 0], 3)


def test_the_mesh_holds_the_open_cells_only(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    case = build_case(_fake_dataset(tmp_path / "data"))
    flat = write_case_mesh(case, tmp_path / "mesh.parquet")
    assert flat.size == case.cell_count
    assert np.isfinite(case.bed.ravel()[flat]).all()


def test_the_open_edges_are_the_north_and_east_sides(tmp_path: Path) -> None:
    case = build_case(_fake_dataset(tmp_path / "data"))
    north, east = open_edges(case)
    assert (north.name, east.name) == ("north", "east")
    assert list(north.line) == [(1000.0, 2004.0), (1006.0, 2004.0)]
    assert list(east.line) == [(1006.0, 2000.0), (1006.0, 2004.0)]


def test_a_point_reads_the_nearest_wet_cell() -> None:
    centroid = np.array([[0.5, 0.5], [1.5, 0.5], [5.5, 0.5]])
    h = np.array([0.0, 0.005, 0.2])
    cells, distance = reading_cells(centroid, h, np.array([[0.4, 0.5]]))
    assert cells.tolist() == [2]
    assert distance[0] == pytest.approx(5.1)
    # nothing wet: the nearest cell
    cells, _ = reading_cells(centroid, np.zeros(3), np.array([[1.4, 0.5]]))
    assert cells.tolist() == [1]


def test_outflow_rate_and_level_drift_over_the_last_window() -> None:
    times = np.arange(0.0, 1001.0, 10.0)
    out = np.where(times < 500.0, 0.0, 19.7 * (times - 500.0))
    assert outflow_rate(times, out, 100.0) == pytest.approx(19.7)
    level = np.zeros((times.size, 2))
    level[:, 1] = np.where(times >= 950.0, 0.004, 0.0)
    level[-15, 0] = 1.0  # before the window: ignored
    np.testing.assert_allclose(level_drift(times, level, 100.0), [0.0, 0.004])


def _run(level: NDArray[np.float64], **overrides: Any) -> dict[str, Any]:
    times = np.arange(level.shape[0], dtype=np.float64) * 10.0
    run: dict[str, Any] = {
        "scheme": "fv1_heun",
        "times_s": times,
        "level_m": level,
        "depth_m": np.full_like(level, 0.3),
        "speed_ms": np.zeros_like(level),
        "cell_distance_m": np.zeros(level.shape[1]),
        "point_bed_m": level[-1] - 0.3,
        "own_cell_level_m": level[-1],
        "own_cell_bed_m": level[-1] - 0.3,
        "out_m3": INFLOW_M3S * times,
        "edge_in_m3": 0.0,
        "volume_injected_m3": INFLOW_M3S * 100.0,
        "volume_final_m3": 0.0,
        "clamp_m3": 0.0,
        "h_min_m": 0.0,
        "finite": True,
        "n_cells": 10,
        "t_end_s": 100.0,
    }
    run.update(overrides)
    return run


def test_the_band_file_holds_the_bands_fixed_in_the_plan() -> None:
    bands = load_bands(ASSET_DIR / BANDS_FILENAME)
    assert len(bands) == 10
    by_point = {b.point: b for b in bands}
    measured = by_point["MWR_0042"]
    assert (measured.low, measured.high, measured.reference) == (23.27, 23.36, 23.27)
    models = by_point["MWR_0042 models"]
    assert (models.low, models.high, models.reference) == (23.56, 23.57, 23.56)
    assert all(b.uncertainty == 0.10 for b in bands)
    assert all(b.quantity == "final_level_m" for b in bands)
    # every measured band is the physical model 0.09 m under the flood mark (Table 4)
    for b in bands:
        if not b.point.endswith("models"):
            assert b.high - b.low == pytest.approx(0.09)


def test_the_bands_take_the_last_level() -> None:
    bands = load_bands(ASSET_DIR / BANDS_FILENAME)
    level = np.zeros((11, 5))
    level[-1] = [23.30, 23.30, 22.70, 20.30, 18.30]
    items = level_checks(_run(level), NAMES, bands)
    assert all(isinstance(item, Check) for item in items)
    by_point = {r["point"]: r for r in band_rows(items)}
    assert by_point["MWR_0042"]["verdict"] == "inside"
    assert by_point["MWR_0042"]["minus_reference"] == pytest.approx(0.03)
    assert by_point["MWR_0042 models"]["verdict"] == "below"
    assert by_point["MWR_0042 models"]["off_by"] == pytest.approx(0.16)
    assert by_point["MWR_0031"]["verdict"] == "above"
    assert [r["passed"] for r in by_point.values()] == [
        r["verdict"] == "inside" for r in by_point.values()
    ]


def test_a_run_that_has_not_settled_fails() -> None:
    level = np.zeros((11, 5))
    level[-1, 2] = 0.05
    items = steady_checks(_run(level), NAMES)
    rows = {item.id: item for item in items if isinstance(item, Check)}
    assert len(rows) == 6
    assert rows["fv1_heun/steady/outflow_deficit_rel"].value == pytest.approx(0.0, abs=1e-12)
    assert rows["fv1_heun/steady/outflow_deficit_rel"].passed
    assert not rows["fv1_heun/steady/MWR_0044/level_drift_m"].passed
    assert rows["fv1_heun/steady/MWR_0042/level_drift_m"].passed
    # half the inflow leaves: not steady
    times = np.arange(11, dtype=np.float64) * 10.0
    (outflow, *_) = steady_checks(_run(level, out_m3=0.5 * INFLOW_M3S * times), NAMES)
    assert isinstance(outflow, Check)
    assert not outflow.passed


def test_the_published_levels_and_the_run_minus_each() -> None:
    published = load_published(ASSET_DIR / PUBLISHED_FILENAME)
    assert len(published) == 40
    sources = {str(p["source"]) for p in published}
    assert {"field", "physical_model", "mike_flood_1m", "tuflow_1m"} <= sources
    assert {str(p["point"]) for p in published} == set(NAMES)
    # Table 4: the physical model sits 0.09 m under every flood mark
    field = {p["point"]: p["level_m"] for p in published if p["source"] == "field"}
    model = {p["point"]: p["level_m"] for p in published if p["source"] == "physical_model"}
    for name in NAMES:
        assert field[name] - model[name] == pytest.approx(0.09)
    level = np.zeros((11, 5))
    level[-1] = [23.30, 23.0, 22.9, 19.9, 18.3]
    rows = published_rows(_run(level), NAMES, published)
    tuflow = next(r for r in rows if r["point"] == "MWR_0042" and r["source"] == "tuflow_1m")
    assert tuflow["run_minus_published_m"] == pytest.approx(23.30 - 23.56)
    assert tuflow["where"] == "Table 8, p. 41"


# ── Checks ───────────────────────────────────────────────────────────────────

# The validation run of 2026-12-28 (.tmp/validate/merewether/summary.json), one run per
# scheme: the final level at the five marks, the largest level change over the last 100 s,
# the outflow's relative distance from the inflow, and the volumes out and held.
RECORDED: dict[str, dict[str, Any]] = {
    "fv1_heun": {
        "level_m": [23.535797, 23.094257, 22.824177, 20.191889, 18.432965],
        "drift_m": [9.4e-08, 1.3e-07, 8.9e-08, 8.3e-07, 6.4e-05],
        "outflow_deficit_rel": 2.458801820844683e-04,
        "volume_out_m3": 10441.524988666995,
        "volume_final_m3": 9258.474961505433,
    },
    "muscl_heun": {
        "level_m": [23.513214, 23.055318, 22.807598, 20.187959, 18.417553],
        "drift_m": [7.2e-07, 3.5e-06, 5.1e-04, 5.9e-05, 1.3e-04],
        "outflow_deficit_rel": 1.8156315484414533e-04,
        "volume_out_m3": 10728.901846109258,
        "volume_final_m3": 8971.098019381676,
    },
}


def _recorded_run(scheme: str, **overrides: Any) -> dict[str, Any]:
    """A run with the recorded final values: the level steps by the recorded drift inside
    the last 100 s, and the outflow over them is the recorded one."""
    values = RECORDED[scheme]
    times = np.arange(0.0, 1001.0, 10.0)
    final = np.array(values["level_m"])
    level = np.tile(final, (times.size, 1))
    level[:-5] -= np.array(values["drift_m"])
    rate = INFLOW_M3S * (1.0 - values["outflow_deficit_rel"])
    out = values["volume_out_m3"] - rate * (times[-1] - times)
    run = _run(
        level,
        scheme=scheme,
        times_s=times,
        out_m3=out,
        volume_injected_m3=INFLOW_M3S * 1000.0,
        volume_final_m3=values["volume_final_m3"],
        t_end_s=1000.0,
    )
    run.update(overrides)
    return run


def _block(runs: list[dict[str, Any]], repeats: int = 1) -> dict[str, Any]:
    bands = load_bands(ASSET_DIR / BANDS_FILENAME)
    published = load_published(ASSET_DIR / PUBLISHED_FILENAME)
    items = [
        item
        for run in runs
        for item in run_checks(
            run,
            NAMES,
            bands,
            published,
            repeats=repeats,
            repeats_identical=True if repeats > 1 else None,
        )
    ]
    return checks_summary(BENCHMARK, items)


def _failed(block: dict[str, Any]) -> dict[str, str]:
    return {row["id"]: row["state"] for row in block["checks"] if not row["passed"]}


def test_the_recorded_runs_fail_on_six_explained_levels() -> None:
    block = _block([_recorded_run("fv1_heun"), _recorded_run("muscl_heun")])
    assert block["passed"] is False
    assert _failed(block) == {
        "fv1_heun/MWR_0042/final_level_m": "explained",
        "fv1_heun/MWR_0031/final_level_m": "explained",
        "fv1_heun/MWR_0031_models/final_level_m": "explained",
        "muscl_heun/MWR_0042/final_level_m": "explained",
        "muscl_heun/MWR_0044/final_level_m": "explained",
        "muscl_heun/MWR_0031/final_level_m": "explained",
    }
    counts = block["counts"]
    # per scheme: finite, depth, balance, injected volume, 6 on steadiness, 10 levels
    assert (counts["checks"], counts["failed"], counts["stale"]) == (40, 6, 0)
    # per scheme: 20 levels of Tables 9 and 10; one run, so the repeats are not checked
    assert (counts["context"], counts["not_checked"]) == (40, 2)
    assert all(row["reason"] for row in block["context"])
    assert all(row["basis"] for row in block["checks"])


def test_repeat_runs_are_checked_when_two_were_made() -> None:
    block = _block([_recorded_run("fv1_heun")], repeats=2)
    assert (block["counts"]["checks"], block["counts"]["not_checked"]) == (21, 0)


def test_a_level_that_moves_is_flagged_and_a_new_failure_has_no_explanation() -> None:
    values = RECORDED["fv1_heun"]["level_m"]
    moved = _recorded_run("fv1_heun")
    moved["level_m"] = moved["level_m"] + np.array([0.02, 0.0, 0.0, 0.0, 0.0])
    assert _failed(_block([moved]))["fv1_heun/MWR_0042/final_level_m"] == "moved"
    # MWR_0032 leaves both of its bands: nothing documents that
    high = _recorded_run("fv1_heun")
    high["level_m"] = high["level_m"] + np.array([0.0, 0.0, 0.0, 0.0, 18.60 - values[4]])
    failed = _failed(_block([high]))
    assert failed["fv1_heun/MWR_0032/final_level_m"] == "unexplained"
    assert failed["fv1_heun/MWR_0032_models/final_level_m"] == "unexplained"


def test_an_explanation_on_a_level_that_passes_is_stale() -> None:
    back = _recorded_run("fv1_heun")
    back["level_m"] = back["level_m"] - np.array([0.0, 0.0, 0.0, 0.05, 0.0])
    block = _block([back])
    stale = {row["id"] for row in block["checks"] if row["stale_explanation"]}
    assert stale == {"fv1_heun/MWR_0031_models/final_level_m"}


@pytest.mark.parametrize(
    ("overrides", "failed"),
    [
        ({"volume_final_m3": 9248.0}, "fv1_heun/health/volume_balance"),
        ({"volume_injected_m3": 19690.0}, "fv1_heun/health/injected_volume_rel"),
        ({"h_min_m": -1e-9}, "fv1_heun/health/min_depth_m"),
        ({"finite": False}, "fv1_heun/health/finite"),
    ],
)
def test_each_health_failure_reaches_the_verdict(overrides: dict[str, Any], failed: str) -> None:
    block = _block([_recorded_run("fv1_heun", **overrides)])
    assert block["passed"] is False
    assert _failed(block)[failed] == "unexplained"


def test_the_rows_of_numbers_carry_no_verdict() -> None:
    rows = evaluate(_recorded_run("fv1_heun"), NAMES)
    assert rows[0]["case"] == "MWR_0042"
    assert rows[-1]["balance_rel"] == pytest.approx(2.5e-9, abs=1e-9)
    assert all("passed" not in row for row in rows)


def test_missing_data_names_the_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    empty = tmp_path / "external"

    def require_empty(key: str, *relative: str) -> Path:
        return require(key, *relative, root=empty)

    monkeypatch.setattr(merewether, "require", require_empty)
    with pytest.raises(MissingDataError, match="just benchmark-data merewether"):
        dataset_folder(None)
    assert main(["--output-dir", str(tmp_path / "out")]) == 2
    err = capsys.readouterr().err
    assert err.count("\n") == 1
    assert "just benchmark-data merewether" in err


@requires_data
def test_the_published_case() -> None:
    case = build_case(DATASET)
    assert case.bed.shape == (416, 321)
    assert case.dx_m == pytest.approx(0.99993681)
    assert int(np.isnan(case.bed).sum()) == 73 + 5996
    assert int(case.building.sum()) == 5996
    assert int((case.manning[case.open_cells] == MANNING_ROAD).sum()) == 10_312
    assert case.cell_count == 127_467
    # MWR_0042's own cell lies above its mark: the reading-cell rule is needed
    row, col = case.cell_of(case.points)[0]
    assert case.bed[row, col] > 23.36
