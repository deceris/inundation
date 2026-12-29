"""Tests for the floodplain-depressions benchmark (EA Test 2, 2010 dataset).

Pure-NumPy validation of the published-dataset loaders (DEM raster, inflow
hydrograph, output points), the cell-averaged bed, and the inertia-free
fill-spill reference the harness gates against — no GPU, no solver run. The
solver-facing gates live in bench/floodplain_depressions.py (manual,
GPU-required).
"""

# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownArgumentType=false
# The harness's dataset helpers are module-private (leading underscore);
# exercising them here is intentional, so silence the private-usage warning.
# pytest.approx is loosely typed in pytest 9.0.2; see test_bench_gates.py.

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from inundation.bench.common import (
    AsciiGrid,
    Check,
    NotChecked,
    block_average_grid,
    checks_summary,
    depression_basin,
    load_ascii_grid,
    load_bands,
    resample_snapshots_uniform,
)
from inundation.bench.floodplain_depressions import (
    BENCHMARK,
    DEFAULT_DATASET_DIR,
    DOMAIN_L_M,
    ENVELOPE_FILENAME,
    CaseMetrics,
    DepressionSpec,
    _bed_grid,
    _hydrograph_phases,
    _injected_volume,
    _load_gauges,
    _load_hydrograph,
    run_checks,
)
from inundation.workflow import PointSource

from ._fixtures import requires_ea_dataset

# Published hydrograph: 0 -> 20 m^3/s over 5 min, 76 min plateau, 5 min recession.
PUBLISHED_VOLUME_M3 = 0.5 * 20.0 * 300.0 + 20.0 * 76.0 * 60.0 + 0.5 * 20.0 * 300.0


def _spec(**over: object) -> DepressionSpec:
    base: dict[str, object] = {
        "name": "eggbox",
        "nx": 100,
        "ny": 100,
        "domain_l_m": DOMAIN_L_M,
        "manning_n": 0.03,
        "t_end_s": 48.0 * 3600.0,
        "dt_max": 5.0,
        "cfl_interval": 10,
        "dataset_dir": DEFAULT_DATASET_DIR,
    }
    base.update(over)
    return DepressionSpec(**base)  # pyright: ignore[reportArgumentType]


@requires_ea_dataset
class TestDemRaster:
    def test_header_matches_published_raster(self) -> None:
        grid = load_ascii_grid(_spec().dem_path)
        assert grid.z.shape == (1201, 1201)
        assert grid.cellsize == 2.0
        # 2000 m modelled area plus a ~200 m apron on every side.
        assert grid.x[0] == pytest.approx(-199.0)
        assert grid.y[0] == pytest.approx(-199.0)
        assert grid.x[-1] == pytest.approx(2201.0)
        assert grid.y[-1] == pytest.approx(2201.0)

    def test_axes_ascend_and_no_nodata(self) -> None:
        grid = load_ascii_grid(_spec().dem_path)
        assert np.all(np.diff(grid.x) > 0.0)
        assert np.all(np.diff(grid.y) > 0.0)
        assert bool(np.isfinite(grid.z).all())

    def test_rows_are_flipped_to_y_ascending(self) -> None:
        # Within the modelled area the plane falls north -> south at 1:1500, so
        # a northern row must sit above a southern one once the file's
        # north-first row order has been flipped. (The 200 m apron outside the
        # modelled area does not continue the plane, so sample inside it.)
        grid = load_ascii_grid(_spec().dem_path)
        north = grid.z[int(np.argmin(np.abs(grid.y - 1900.0)))]
        south = grid.z[int(np.argmin(np.abs(grid.y - 100.0)))]
        assert float(north.mean()) > float(south.mean())


@requires_ea_dataset
class TestBedGrid:
    def test_shape_and_ordering(self) -> None:
        spec = _spec()
        zb = _bed_grid(spec)
        assert zb.shape == (spec.ny, spec.nx)
        assert bool(np.isfinite(zb).all())

    def test_northwest_is_the_high_corner(self) -> None:
        # Inflow enters at the NW corner, the highest ground; the SE corner is
        # the low end of the ~2 m diagonal drop.
        zb = _bed_grid(_spec())
        assert float(zb[-1, 0]) > float(zb[0, -1])

    def test_cell_average_stays_within_the_raster_range(self) -> None:
        spec = _spec()
        grid = load_ascii_grid(spec.dem_path)
        zb = _bed_grid(spec)
        assert float(zb.min()) >= float(np.nanmin(grid.z))
        assert float(zb.max()) <= float(np.nanmax(grid.z))

    def test_block_average_of_a_linear_ramp_is_the_midpoint(self) -> None:
        # 4 fine cells per coarse cell over a linear field: the coarse value is
        # the mean of the four, i.e. the coarse cell's centre value.
        spec = _spec()
        grid = load_ascii_grid(spec.dem_path)
        ramp = np.broadcast_to(grid.x, grid.z.shape).copy()
        averaged = block_average_grid(
            AsciiGrid(x=grid.x, y=grid.y, z=ramp, cellsize=grid.cellsize),
            x_edges=np.linspace(0.0, DOMAIN_L_M, 101),
            y_edges=np.linspace(0.0, DOMAIN_L_M, 101),
        )
        centres = (np.arange(100, dtype=np.float64) + 0.5) * 20.0
        assert np.allclose(averaged[0], centres)

    def test_mesh_outside_raster_coverage_is_rejected(self) -> None:
        spec = _spec()
        grid = load_ascii_grid(spec.dem_path)
        with pytest.raises(ValueError, match="beyond the raster coverage"):
            block_average_grid(
                grid,
                x_edges=np.linspace(0.0, 10_000.0, 3),
                y_edges=np.linspace(0.0, 10_000.0, 3),
            )


@requires_ea_dataset
class TestGauges:
    def test_sixteen_published_points(self) -> None:
        gauges = _load_gauges(_spec().gauges_path)
        assert gauges.shape == (16, 2)

    def test_column_major_ordering_from_the_southwest(self) -> None:
        # EA numbering: p = col*4 + row + 1, columns west->east, rows south->north.
        gauges = _load_gauges(_spec().gauges_path)
        assert np.allclose(gauges[0], (250.0, 250.0))  # p1  (SW)
        assert np.allclose(gauges[3], (250.0, 1750.0))  # p4  (NW, top of west column)
        assert np.allclose(gauges[12], (1750.0, 250.0))  # p13 (SE)
        assert np.allclose(gauges[15], (1750.0, 1750.0))  # p16 (NE)

    def test_points_sit_in_depressions(self) -> None:
        # Every output point is at the centre of a depression: its cell is at
        # the floor of the bowl (the sampled minimum can land a cell away, so
        # allow a centimetre) and well below the surrounding high ground.
        spec = _spec()
        zb = _bed_grid(spec)
        for gx, gy in _load_gauges(spec.gauges_path):
            i, j = int(gx // spec.dx_m), int(gy // spec.dy_m)
            assert float(zb[j, i]) <= float(zb[j - 1 : j + 2, i - 1 : i + 2].min()) + 0.01
            assert float(zb[j - 5 : j + 6, i - 5 : i + 6].max()) - float(zb[j, i]) > 0.3


@requires_ea_dataset
class TestHydrograph:
    def test_times_are_converted_from_minutes(self) -> None:
        t, q = _load_hydrograph(_spec().bc_path)
        assert t[0] == 0.0
        assert t[-1] == pytest.approx(2880.0 * 60.0)
        assert float(q.max()) == pytest.approx(20.0)

    def test_injected_volume_matches_the_published_hydrograph(self) -> None:
        # Midpoint sampling is volume-exact: every breakpoint is a whole minute.
        assert _injected_volume(_spec()) == pytest.approx(PUBLISHED_VOLUME_M3)

    def test_phase_durations_sum_to_t_end(self) -> None:
        spec = _spec()
        assert sum(p.duration_s for p in _hydrograph_phases(spec)) == pytest.approx(spec.t_end_s)

    def test_settle_tail_has_no_sources(self) -> None:
        phases = _hydrograph_phases(_spec())
        assert list(phases[-1].sources) == []
        # 91 min of inflow at 60 s per phase, then the settle tail.
        assert len(phases) == 91 + 1

    def test_sources_split_the_discharge_along_the_inflow_line(self) -> None:
        spec = _spec()
        peak = max(_hydrograph_phases(spec), key=lambda p: sum(s.discharge_m3s for s in p.sources))
        assert sum(s.discharge_m3s for s in peak.sources) == pytest.approx(20.0)
        points = [s for s in peak.sources if isinstance(s, PointSource)]
        assert len(points) == len(peak.sources)
        ys = sorted(s.center_xy[1] for s in points)
        assert ys[0] >= 1900.0
        assert ys[-1] <= 2000.0


class TestDepressionBasins:
    @requires_ea_dataset
    def test_every_output_point_sits_in_a_closed_basin(self) -> None:
        spec = _spec()
        zb = _bed_grid(spec)
        for gx, gy in _load_gauges(spec.gauges_path):
            cell = (int(gy // spec.dy_m), int(gx // spec.dx_m))
            sill, pool, capacity = depression_basin(zb, cell, cell_area=spec.cell_area_m2)
            assert sill > float(zb[cell])
            assert pool.size > 1
            assert capacity > 0.0

    @requires_ea_dataset
    def test_basin_storage_exceeds_the_injected_volume(self) -> None:
        # The floodplain can hold more than the hydrograph delivers, so the
        # far column cannot fill through — which is what the harness gates.
        spec = _spec()
        zb = _bed_grid(spec)
        capacity = sum(
            depression_basin(
                zb, (int(gy // spec.dy_m), int(gx // spec.dx_m)), cell_area=spec.cell_area_m2
            )[2]
            for gx, gy in _load_gauges(spec.gauges_path)
        )
        assert capacity > 2.0 * _injected_volume(spec)

    def test_sill_is_the_lowest_saddle(self) -> None:
        # A basin between two ridges spills over the lower one.
        zb = np.array([[5.0, 1.0, 3.0, 0.0, 4.0]], dtype=np.float64)
        sill, pool, capacity = depression_basin(zb, (0, 1), cell_area=1.0)
        assert sill == pytest.approx(3.0)
        assert sorted(pool.tolist()) == [1, 2]
        assert capacity == pytest.approx(2.0)

    def test_walks_downhill_to_the_basin_floor_first(self) -> None:
        # Seeding on the flank must find the same basin as seeding on the floor.
        zb = np.array([[5.0, 1.0, 2.0, 3.0, 4.0, 0.5, 6.0]], dtype=np.float64)
        assert depression_basin(zb, (0, 3), cell_area=1.0)[0] == pytest.approx(
            depression_basin(zb, (0, 1), cell_area=1.0)[0]
        )

    def test_rejects_a_cell_outside_the_bed(self) -> None:
        zb = np.zeros((2, 2), dtype=np.float64)
        with pytest.raises(ValueError, match="outside"):
            depression_basin(zb, (5, 5), cell_area=1.0)


class TestFrameResampling:
    def test_evenly_spaces_frames_bunched_by_phase_boundaries(self) -> None:
        # Mirrors the harness schedule: many short phases each force a
        # snapshot, then the settle tail reports on the output interval.
        times = [0.0, 1.0, 2.0, 3.0, 100.0, 200.0]
        snaps = [np.full(2, t, dtype=np.float32) for t in times]
        frames, frame_times = resample_snapshots_uniform(snaps, times, 5)
        assert frame_times == pytest.approx([0.0, 50.0, 100.0, 150.0, 200.0])
        assert [float(f[0]) for f in frames] == [0.0, 3.0, 100.0, 100.0, 200.0]

    def test_endpoints_are_preserved(self) -> None:
        times = [0.0, 7.0, 9.0]
        snaps = [np.zeros(1, dtype=np.float32) for _ in times]
        _frames, frame_times = resample_snapshots_uniform(snaps, times, 4)
        assert frame_times[0] == pytest.approx(0.0)
        assert frame_times[-1] == pytest.approx(9.0)

    def test_rejects_mismatched_lengths(self) -> None:
        with pytest.raises(ValueError, match="equal length"):
            resample_snapshots_uniform([np.zeros(1, dtype=np.float32)], [0.0, 1.0], 2)


# ── Checks on the recorded values ────────────────────────────────────────────

RECORDED = Path(__file__).parent / "assets" / "floodplain_depressions_recorded.json"
RUN = "gpu_resident_batch"
# The recorded run did not store the health numbers of its series run.
HEALTHY_SERIES = {"finite": True, "min_depth_m": 0.0, "volume_drift_rel": 0.0}


def _recorded_block(
    *,
    repeat_diff_rel: float | None = None,
    series: dict[str, Any] | None = None,
    **changes: Any,
) -> dict[str, Any]:
    run = json.loads(RECORDED.read_text(encoding="utf-8"))["runs"][RUN]
    bands = load_bands(DEFAULT_DATASET_DIR / ENVELOPE_FILENAME)
    assert [(b.point, b.quantity) for b in bands] == [(p, q) for p, q, _ in run["bands"]]
    moved = changes.pop("bands", {})
    values = [moved.get((p, q), float(value)) for p, q, value in run["bands"]]
    metrics = replace(CaseMetrics(**run["metrics"]), **changes)
    items = run_checks(
        RUN,
        metrics,
        bands,
        values,
        series or HEALTHY_SERIES,
        repeats=1 if repeat_diff_rel is None else 2,
        repeat_diff_rel=repeat_diff_rel,
    )
    assert all(isinstance(i, (Check, NotChecked)) for i in items)  # nothing is context
    return checks_summary(BENCHMARK, items)


def _failed(block: dict[str, Any]) -> dict[str, str]:
    return {row["id"]: row["state"] for row in block["checks"] if not row["passed"]}


@requires_ea_dataset
def test_the_recorded_run_passes_every_check() -> None:
    block = _recorded_block()
    assert block["passed"] is True
    # timed run: 3 health and 4 terrain bounds; series run: 3 health and 32 bands
    assert block["counts"]["checks"] == 42
    assert block["counts"]["context"] == 0
    assert [row["id"] for row in block["not_checked"]] == [
        f"{RUN}/health/repeats",
        f"{RUN}-series/health/repeats",
    ]
    by_id = {row["id"]: row for row in block["checks"]}
    # A point that stays dry in every package: depth 0, read to 0.01 m.
    dry = by_id[f"{RUN}/P13/depth_m@172800s"]
    assert (dry["value"], dry["low"], dry["high"]) == (0.0, -0.01, 0.01)
    assert "stays dry in every full shallow-water package" in dry["basis"]
    level = by_id[f"{RUN}/P12/level_m@86400s"]
    assert level["high"] == pytest.approx(8.9) and level["value"] == pytest.approx(8.8941, abs=1e-4)


@requires_ea_dataset
def test_a_level_outside_the_packages_fails_without_an_explanation() -> None:
    # 5 mm above the packages' highest final level at point 12, beyond the reading error.
    block = _recorded_block(bands={("P12", "level_m"): 8.906})
    assert _failed(block) == {f"{RUN}/P12/level_m@86400s": "unexplained"}
    assert block["passed"] is False


@requires_ea_dataset
@pytest.mark.parametrize(
    ("changes", "check"),
    [
        ({"volume_drift_rel": 3e-4}, "health/volume_balance"),
        ({"volume_drift_rel": float("inf")}, "health/volume_balance"),
        ({"h_final_finite": False}, "health/finite"),
        ({"min_depth_m": -1e-3}, "health/min_depth_m"),
        ({"max_above_sill_m": 0.04}, "terrain/pond_above_sill_m"),
        ({"full_basin_capacity_rel": 1.1}, "terrain/full_basin_capacity_rel"),
        ({"ponded_storage_frac": 0.8}, "terrain/ponded_storage_frac"),
        ({"far_column_max_depth_m": 0.06}, "terrain/far_column_depth_m"),
    ],
)
def test_each_limit_of_the_timed_run_fails_the_benchmark(
    changes: dict[str, Any], check: str
) -> None:
    assert _failed(_recorded_block(**changes)) == {f"{RUN}/{check}": "unexplained"}


@requires_ea_dataset
def test_the_series_run_has_its_own_health_checks() -> None:
    block = _recorded_block(series=HEALTHY_SERIES | {"volume_drift_rel": 1e-3})
    assert _failed(block) == {f"{RUN}-series/health/volume_balance": "unexplained"}


@requires_ea_dataset
def test_repeat_runs_are_judged_on_their_difference_when_there_are_two() -> None:
    block = _recorded_block(repeat_diff_rel=2e-6)
    row = next(r for r in block["checks"] if r["id"] == f"{RUN}/health/repeats")
    assert (row["value"], row["high"], row["passed"]) == (2e-6, 1e-4, True)
    assert _failed(_recorded_block(repeat_diff_rel=1e-3)) == {
        f"{RUN}/health/repeats": "unexplained"
    }
