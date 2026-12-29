# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pytest.approx is loosely typed in pytest 9.0.2; see test_bench_gates.py.
"""Tests for the Malpasset harness: no GPU, no solver run.

The Selafin reader on a file written here, the TIN interpolation on planes, the
initial condition, the committed reference tables and bands, the recorder's folding of
depth samples and the scoring of a made-up run. The run itself is bench/malpasset.py;
the tests that need the fetched TELEMAC mesh skip without it.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from inundation.bench.common import (
    Check,
    Context,
    NotChecked,
    checks_summary,
    hillshade,
    load_bands,
    save_raster_depth_gif,
)
from inundation.bench.external_data import EXTERNAL_ROOT
from inundation.bench.malpasset import (
    BANDS_PATH,
    BENCHMARK,
    DATASET,
    EXPLAINED_GAUGE_ARRIVAL,
    MESH_FILENAME,
    RESERVOIR_LEVEL_M,
    Grid,
    Recorder,
    RunSpec,
    Tin,
    build_grid,
    dam_side,
    evaluate,
    gauge_arrival_tolerance,
    initial_depth,
    load_published,
    make_bands,
    peak_level_at,
    points_of,
    published_rmse,
    rasterise_tin,
    read_selafin,
    run_checks,
    run_specs,
    to_raster,
    write_bands,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

MESH = EXTERNAL_ROOT / DATASET / MESH_FILENAME
requires_mesh = pytest.mark.skipif(
    not MESH.is_file(), reason=f"{MESH} missing: run `just benchmark-data malpasset`"
)


def _record(payload: bytes) -> bytes:
    return struct.pack(">i", len(payload)) + payload + struct.pack(">i", len(payload))


def _write_selafin(path: Path, x: list[float], y: list[float], tri: list[list[int]],
                   variables: dict[str, list[float]]) -> None:  # fmt: skip
    out = _record(b"TEST".ljust(80))
    out += _record(struct.pack(">2i", len(variables), 0))
    out += b"".join(_record(name.ljust(32).encode()) for name in variables)
    out += _record(struct.pack(">10i", 1, 0, 0, 0, 0, 0, 0, 0, 0, 0))
    out += _record(struct.pack(">4i", len(tri), len(x), 3, 1))
    out += _record(struct.pack(f">{3 * len(tri)}i", *[k + 1 for t in tri for k in t]))
    out += _record(struct.pack(f">{len(x)}i", *([0] * len(x))))
    out += _record(struct.pack(f">{len(x)}f", *x))
    out += _record(struct.pack(f">{len(y)}f", *y))
    out += _record(struct.pack(">f", 0.0))
    for values in variables.values():
        out += _record(struct.pack(f">{len(values)}f", *values))
    path.write_bytes(out)


def _plane_tin(a: float = 0.5, b: float = -0.25, c: float = 3.0) -> Tin:
    """A 100 m by 60 m rectangle in two triangles, z = a x + b y + c."""
    x = np.array([0.0, 100.0, 100.0, 0.0])
    y = np.array([0.0, 0.0, 60.0, 60.0])
    return Tin(x, y, a * x + b * y + c, np.array([[0, 1, 2], [0, 2, 3]]))


def test_the_selafin_reader_returns_the_mesh_and_the_variable(tmp_path: Path) -> None:
    path = tmp_path / "m.slf"
    _write_selafin(path, [0.0, 10.0, 0.0, 10.0], [0.0, 0.0, 5.0, 5.0], [[0, 1, 2], [1, 3, 2]],
                   {"VELOCITY U      M/S": [9.0] * 4, "BOTTOM          M": [1.0, 2.0, 3.0, 4.0]})  # fmt: skip
    tin = read_selafin(path)
    assert tin.triangles.tolist() == [[0, 1, 2], [1, 3, 2]]
    assert tin.z.tolist() == [1.0, 2.0, 3.0, 4.0]
    assert tin.x.tolist() == [0.0, 10.0, 0.0, 10.0]
    with pytest.raises(ValueError, match="no FREE"):
        read_selafin(path, "FREE SURFACE")


def test_a_plane_is_interpolated_exactly_and_nothing_outside_it() -> None:
    tin = _plane_tin()
    out = rasterise_tin(tin, -10.0, -10.0, 13, 9, 10.0)
    xs = -10.0 + (np.arange(13) + 0.5) * 10.0
    ys = -10.0 + (np.arange(9) + 0.5) * 10.0
    expect = 0.5 * xs[None, :] - 0.25 * ys[:, None] + 3.0
    inside = (xs[None, :] > 0) & (xs[None, :] < 100) & (ys[:, None] > 0) & (ys[:, None] < 60)
    assert np.array_equal(np.isfinite(out), inside)
    assert np.allclose(out[inside], expect[inside], atol=1e-9)


def test_the_cell_bed_is_the_mean_of_its_subsamples() -> None:
    # On a plane the cell mean is the value at the centre.
    grid = build_grid(_plane_tin(), 20.0, subsamples=4)
    cx, cy = grid.centres()
    assert (grid.nx, grid.ny) == (5, 3)
    assert grid.active.all()
    assert np.allclose(grid.bed, 0.5 * cx - 0.25 * cy + 3.0, atol=1e-9)
    assert grid.cell_of(25.0, 41.0) == (2, 1)


def test_the_dam_line_puts_the_reservoir_upstream() -> None:
    # The reservoir is west of the dam, the valley east (TELEMAC's distan sign).
    assert dam_side(np.array([4000.0]), np.array([4300.0]))[0] > 0.0
    assert dam_side(np.array([5550.0]), np.array([4400.0]))[0] < 0.0


def test_the_initial_state_fills_the_reservoir_and_the_sea_only() -> None:
    # (4000, 4300) and (4020, 4300) are upstream; the second is above 100 m.
    depth = initial_depth(Grid(3990.0, 4290.0, 20.0, np.array([[60.0, 105.0]])))
    assert depth.tolist() == [[RESERVOIR_LEVEL_M - 60.0, 0.0]]
    # (4400, 5350) is upstream too, but inside the circle that is not reservoir.
    assert dam_side(np.array([4400.0]), np.array([5350.0]))[0] > 0.0
    assert initial_depth(Grid(4390.0, 5340.0, 20.0, np.array([[60.0]]))).tolist() == [[0.0]]


def test_below_sea_level_downstream_starts_at_level_zero() -> None:
    grid = Grid(11990.0, 2690.0, 20.0, np.array([[-7.5, 3.0]]))
    assert initial_depth(grid).tolist() == [[7.5, 0.0]]


def test_the_published_table_has_every_point_and_two_models_each() -> None:
    published = load_published()
    points = points_of(published)
    assert [p for p, (k, _, _) in points.items() if k == "gauge"] == [f"S{k}" for k in range(6, 15)]
    assert [p for p, (k, _, _) in points.items() if k == "police"] == [
        f"P{k}" for k in range(1, 18)
    ]
    assert [p for p, (k, _, _) in points.items() if k == "transformer"] == ["A", "B", "C"]
    for point, quantity in {(r.point, r.quantity) for r in published}:
        models = {r.source for r in published if (r.point, r.quantity) == (point, quantity)}
        assert "measured" in models
        assert len(models - {"measured"}) >= 2, (point, quantity)


def test_the_rmse_of_the_published_models_is_the_one_li_and_duffy_print() -> None:
    # Li & Duffy 2011, Tables 4 and 5: RMSE per model against the measurements.
    published = load_published()
    for kind, source, printed in (
        ("gauge", "pihm_hydro", 3.55),
        ("gauge", "hervouet_petitjean_1999", 3.54),
        ("gauge", "valiani_2002", 3.66),
        ("gauge", "yoon_kang_2004", 3.97),
        ("police", "pihm_hydro", 3.44),
        ("police", "valiani_2002", 3.10),
        ("police", "yoon_kang_2004", 3.48),
    ):
        assert abs(published_rmse(published, kind, source) - printed) < 0.006, (kind, source)


def test_the_committed_bands_are_the_published_envelope(tmp_path: Path) -> None:
    fresh = tmp_path / "bands.csv"
    write_bands(make_bands(load_published()), fresh)
    assert fresh.read_text() == BANDS_PATH.read_text()
    assert len(load_bands(fresh)) == 9 * 2 + 17 + 3 + 2 + 2


def test_the_runs_vary_one_factor_at_a_time() -> None:
    specs = run_specs([20.0, 10.0], [30.0, 40.0], ["fv1_heun", "muscl_heun"])
    assert [s.label for s in specs] == ["dx20-K30", "dx10-K30", "dx20-K40", "dx20-K30-muscl_heun"]


def test_the_recorder_keeps_peaks_and_first_arrivals_and_no_samples() -> None:
    class Solver:
        marker = "inner"

        def run(self, **_: Any) -> tuple[list[NDArray[np.float32]], list[float]]:
            snaps = [np.array([0.0, 0.005, 2.0], dtype=np.float32),
                     np.array([0.5, 0.02, 1.0], dtype=np.float32),
                     np.array([0.1, 0.03, 3.0], dtype=np.float32)]  # fmt: skip
            return snaps, [1.0, 2.0, 3.0]

    recorder = Recorder(Solver(), np.array([1]), np.zeros(3, np.float32), np.full(3, np.inf))
    assert recorder.run(t_end=3.0) == ([], [])
    assert np.allclose(recorder.peak_h, [0.5, 0.03, 3.0])
    assert recorder.arrival_s.tolist() == [2.0, 2.0, 1.0]
    assert recorder.times == [1.0, 2.0, 3.0]
    assert np.allclose([float(h[0]) for h in recorder.point_h], [0.005, 0.02, 0.03])
    assert recorder.marker == "inner"


def test_the_recorder_keeps_gif_frames_only_when_asked_and_folds_the_same() -> None:
    snaps = [np.array([0.1 * k, 0.0, 1.0], dtype=np.float32) for k in range(1, 8)]
    times = [5.0, 10.0, 15.0, 20.0, 20.0, 30.0, 40.0]  # 20 s twice: a phase boundary

    class Solver:
        def run(self, **_: Any) -> tuple[list[NDArray[np.float32]], list[float]]:
            return snaps, times

    def recorder(every: float) -> Recorder:
        return Recorder(Solver(), np.array([0]), np.zeros(3, np.float32), np.full(3, np.inf),
                        frame_every_s=every, frame_end_s=30.0)  # fmt: skip

    plain, kept = recorder(0.0), recorder(10.0)
    plain.run()
    kept.run()
    assert plain.frames == [] and plain.frame_times == []
    assert kept.frame_times == [10.0, 20.0, 30.0]
    assert np.allclose([f[0] for f in kept.frames], [0.2, 0.4, 0.6])
    assert kept.frames[0] is not snaps[1]
    assert np.array_equal(plain.peak_h, kept.peak_h)
    assert np.array_equal(plain.arrival_s, kept.arrival_s)
    assert plain.times == kept.times


def test_solver_values_land_on_their_grid_cells() -> None:
    grid = Grid(0.0, 0.0, 10.0, np.array([[1.0, np.nan], [2.0, 3.0]]))
    raster = to_raster(grid, np.array([3, 0, 2]), np.array([7.0, 5.0, 6.0]))
    assert raster.shape == (2, 2)
    assert raster[0, 0] == 5.0 and raster[1, 0] == 6.0 and raster[1, 1] == 7.0
    assert np.isnan(raster[0, 1])


def test_the_hillshade_of_a_flat_bed_is_the_sun_height_and_keeps_holes() -> None:
    bed = np.full((4, 5), 12.0)
    bed[0, 0] = np.nan
    shade = hillshade(bed, 10.0, altitude_deg=30.0)
    assert np.isnan(shade[0, 0])
    assert np.allclose(shade[np.isfinite(bed)], 0.5)
    # A slope facing the light (north-west) is brighter than one facing away.
    rises_north_west = np.add.outer(np.arange(4.0), -np.arange(5.0)) * 5.0  # rows run north
    assert hillshade(-rises_north_west, 10.0).mean() > hillshade(rises_north_west, 10.0).mean()


def test_the_raster_animation_writes_one_frame_per_time(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from PIL import Image

    bed = np.add.outer(np.arange(6.0), np.arange(8.0))
    frames = [np.where(bed < k, 1.0, 0.0) for k in (2.0, 5.0, 9.0)]
    out = tmp_path / "depth.gif"
    save_raster_depth_gif(frames, [10.0, 20.0, 30.0], bed, out, extent=(0.0, 80.0, 0.0, 60.0),
                          vmax=1.0, contour_step_m=2.0, decorate=lambda ax: ax.plot([5], [5], "r^"),
                          figsize=(4.0, 3.0))  # fmt: skip
    with Image.open(out) as gif:
        assert getattr(gif, "n_frames", 1) == 3


def test_a_dry_mark_takes_its_highest_wet_neighbour() -> None:
    bed = np.array([[10.0, 11.0, 12.0], [13.0, 14.0, np.nan], [16.0, 17.0, 18.0]])
    grid = Grid(0.0, 0.0, 10.0, bed)
    peak = np.array([[0.5, 0.0, 0.0], [2.0, 0.005, 0.0], [0.0, 0.0, 0.0]])
    assert peak_level_at(grid, peak, 15.0, 15.0) == (15.0, True)
    assert peak_level_at(grid, peak, 5.0, 15.0) == (15.0, False)
    level, flag = peak_level_at(grid, np.zeros((3, 3)), 15.0, 15.0)
    assert np.isnan(level)
    assert not flag


def test_scoring_a_made_up_run() -> None:
    published = load_published()
    points = points_of(published)
    bands = load_bands(BANDS_PATH)
    # One cell per point on a grid wide enough for all of them; every point 2 m deep.
    grid = Grid(0.0, 0.0, 100.0, np.zeros((60, 140)))
    n = len(points)
    times = np.arange(0.0, 1501.0, 1.0)
    arrival = {"A": 100.0, "B": 1240.0, "C": 1420.0}
    depth = np.zeros((times.size, n))
    for k, name in enumerate(points):
        depth[times >= arrival.get(name, 50.0), k] = 2.0
    run = {
        "spec": RunSpec(100.0, 30.0, "fv1_heun"),
        "times_s": times,
        "point_depth_m": depth,
        "point_bed_m": np.zeros(n),
        "peak_depth_map": np.full((60, 140), 2.0),
        "h_final": np.zeros(4, dtype=np.float32),
        "volume_initial_m3": 1.0e6,
        "volume_final_m3": 1.0e6 + 3.0,
        "clamp_m3": 0.0,
    }
    result = evaluate(grid, run, points, published)
    values = result["values"]
    assert values[("B-A", "interval_s")] == 1140.0
    assert values[("C-A", "interval_s")] == 1320.0
    assert values[("S6", "peak_level_m")] == 2.0
    # 3 m³ in 1e6 m³ is 3e-6: inside the 1e-5 balance limit
    spec = RunSpec(20.0, 30.0, "fv1_heun")
    items = run_checks(spec, result, bands, published, repeats=1, repeats_identical=None)
    by_id = {i.id: i for i in items}
    balance = by_id["dx20-K30/health/volume_balance"]
    assert isinstance(balance, Check) and balance.passed
    interval = by_id["dx20-K30/B-A/interval_s"]
    assert isinstance(interval, Check) and interval.passed and interval.reference == 1140.0
    assert isinstance(by_id["dx20-K30/S6/peak_level_m"], Context)
    assert isinstance(by_id["dx20-K30/health/repeats"], NotChecked)
    run["volume_final_m3"] = 1.0e6 + 20.0
    failed = run_checks(
        spec, evaluate(grid, run, points, published), bands, published,
        repeats=2, repeats_identical=True,
    )  # fmt: skip
    block = checks_summary(BENCHMARK, failed)
    states = {row["id"]: row["state"] for row in block["checks"] if not row["passed"]}
    assert states["dx20-K30/health/volume_balance"] == "unexplained"
    assert block["passed"] is False


# ── Checks on the recorded values ────────────────────────────────────────────

RECORDED = Path(__file__).parent / "assets" / "malpasset_recorded.json"


def _recorded(label: str) -> dict[str, Any]:
    run = json.loads(RECORDED.read_text(encoding="utf-8"))["runs"][label]
    values = {
        tuple(key.split("|")): float("nan") if value is None else value
        for key, value in run["values"].items()
    }
    return {
        "values": values,
        "finite": True,
        "min_depth_m": run["min_depth_m"],
        "volume_balance_rel": run["volume_balance_rel"],
    }


def _recorded_block(spec: RunSpec, repeats: int = 1) -> dict[str, Any]:
    published = load_published()
    items = run_checks(
        spec,
        _recorded(RunSpec(spec.dx, spec.strickler, "fv1_heun").label),
        load_bands(BANDS_PATH),
        published,
        repeats=repeats,
        repeats_identical=True if repeats > 1 else None,
    )
    return checks_summary(BENCHMARK, items)


def test_the_recorded_20_m_run_passes_the_field_checks_and_fails_at_seven_gauges() -> None:
    block = _recorded_block(RunSpec(20.0, 30.0, "fv1_heun"), repeats=2)
    by_id = {row["id"]: row for row in block["checks"]}
    failed = {row["id"]: row["state"] for row in block["checks"] if not row["passed"]}
    assert failed == {f"dx20-K30/S{n}/arrival_s": "explained" for n in range(8, 15)}
    assert block["counts"] == {
        "checks": 20,
        "passed": 13,
        "failed": 7,
        "explained": 7,
        "moved": 0,
        "unexplained": 0,
        "stale": 0,
        "context": 26,
        "not_checked": 0,
    }
    # Field: the three transformers and the two travel times, inside the published envelope.
    for point, value in (("A", 99.0), ("B", 1278.0), ("C", 1413.0)):
        row = by_id[f"dx20-K30/{point}/arrival_s"]
        assert row["passed"] and row["value"] == value and "envelope of" in row["basis"]
    assert by_id["dx20-K30/B-A/interval_s"]["passed"]
    assert by_id["dx20-K30/C-A/interval_s"]["passed"]
    # The error over the marks and over the gauges, against the worst published model.
    police = by_id["dx20-K30/P1-P17/peak_level_rmse_m"]
    assert (police["passed"], police["high"]) == (True, 3.48)
    assert police["value"] == pytest.approx(3.18, abs=0.005)
    gauges = by_id["dx20-K30/S6-S14/peak_level_rmse_m"]
    assert (gauges["passed"], gauges["high"]) == (True, 3.97)
    assert gauges["value"] == pytest.approx(3.88, abs=0.005)
    # Gauge arrivals against the measurement: S7 equals it and passes.
    s7 = by_id["dx20-K30/S7/arrival_s"]
    assert (s7["value"], s7["reference"], s7["passed"]) == (100.0, 100.0, True)
    assert s7["high"] - s7["reference"] == pytest.approx(9.65 + 1.0)
    s14 = by_id["dx20-K30/S14/arrival_s"]
    assert s14["explanation"]["value_when_written"] == s14["value"] == 1438.0
    assert s14["explanation"]["documented_in"].startswith("docs/implementation/69-malpasset/")
    # Single marks and gauge peaks are context with the reason: 17 marks and 9 gauges.
    assert len(block["context"]) == 26
    assert all("cannot judge a run" in row["reason"] for row in block["context"])


@pytest.mark.parametrize(
    ("spec", "reason"),
    [
        (RunSpec(10.0, 30.0, "fv1_heun"), "sensitivity run on the 10 m grid"),
        (RunSpec(20.0, 40.0, "fv1_heun"), "another Strickler coefficient"),
    ],
)
def test_the_sensitivity_runs_are_health_checked_and_their_comparisons_context(
    spec: RunSpec, reason: str
) -> None:
    block = _recorded_block(spec)
    assert block["passed"] is True
    assert [row["kind"] for row in block["checks"]] == ["health"] * 3
    assert [row["id"] for row in block["not_checked"]] == [f"{spec.label}/health/repeats"]
    assert len(block["context"]) == 42
    assert all(reason in row["reason"] for row in block["context"])


def test_a_gauge_arrival_that_changes_is_moved_and_one_that_passes_is_stale() -> None:
    published, bands = load_published(), load_bands(BANDS_PATH)
    spec = RunSpec(20.0, 30.0, "fv1_heun")
    scored = _recorded(spec.label)
    scored["values"][("S8", "arrival_s")] = 215.0
    scored["values"][("S9", "arrival_s")] = 272.0
    block = checks_summary(
        BENCHMARK, run_checks(spec, scored, bands, published, repeats=1, repeats_identical=None)
    )
    by_id = {row["id"]: row for row in block["checks"]}
    assert by_id["dx20-K30/S8/arrival_s"]["state"] == "moved"
    assert by_id["dx20-K30/S9/arrival_s"]["stale_explanation"] is True
    assert (block["counts"]["moved"], block["counts"]["stale"]) == (1, 1)


def test_a_second_order_run_of_the_judged_setup_is_judged_without_the_explanations() -> None:
    block = _recorded_block(RunSpec(20.0, 30.0, "muscl_heun"))
    failed = {row["state"] for row in block["checks"] if not row["passed"]}
    assert failed == {"unexplained"}
    assert block["counts"]["failed"] == 7


def test_the_gauge_tolerance_comes_from_the_published_runs() -> None:
    published = load_published()
    assert gauge_arrival_tolerance(published, "S8") == pytest.approx(11.61 + 1.0)
    assert gauge_arrival_tolerance(published, "S14") == pytest.approx(143.12 + 1.0)
    assert set(EXPLAINED_GAUGE_ARRIVAL) == {f"S{n}" for n in range(8, 15)}


@requires_mesh
def test_the_telemac_mesh_gives_the_reservoir_of_the_papers() -> None:
    tin = read_selafin(MESH)
    assert tin.x.size == 13541
    assert tin.triangles.shape == (26000, 3)
    grid = build_grid(tin, 40.0)
    depth = initial_depth(grid)
    cx, cy = grid.centres()
    reservoir = float(depth[dam_side(cx, cy) > 0].sum()) * 40.0**2
    # about 48 to 49 million m³ behind the dam, 55 m deep at the most
    assert 47e6 < reservoir < 50e6
    assert 53.0 < float(depth.max()) <= 55.5
