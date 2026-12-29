"""EA Test 8A benchmark: rain and a point source over an urban area.

Runs Test 8A of the UK Environment Agency's "Benchmarking the latest generation of 2D
hydraulic modelling packages" (Néelz and Pender, 2013) from the published May-2010
dataset: Cockenzie Street, Glasgow, about 0.4 by 0.96 km of bare-earth LiDAR at 0.5 m,
modelled at 2 m. Manning's n is 0.02 on roads and pavements and 0.05 elsewhere. A
uniform 400 mm/h rain falls from minute 1 to minute 4 (20 mm), and a point source
(a surcharging culvert) gives a bell-shaped hydrograph from minute 20 to 55, 5 m³/s at
its top. Dry bed, closed boundaries, run to 5 hours. Levels and speeds are read every
30 s at the nine published output points.

The dataset carries no licence that lets the repo hold it; ``just benchmark-data
ea-test8`` downloads it (``inundation/bench/external_data.py``).

Checks (``run_checks``; the rule is docs/implementation/72-checks-and-explanations/plan.md).
Every check passes or fails and a failed one fails the benchmark, at each order:

- health: volume balance within 1e-6, depth finite and not negative, bit-identical
  repeat runs when more than one was made, and the injected volume against the tables;
- the 13 ranges of ``Test8Aenvelope.csv``: the spread of the packages read from the
  report's figures (the report has no measurement);
- the five values the file gives for HEC-RAS 2D alone (USACE RD-51), where the report
  draws no range: the run within 0.04 m of HEC-RAS, the spread the report states for the
  packages' peak levels at points 2 and 4 of this test.

The peak level at point 2 while the source runs is 2 mm above its range at both orders;
no cause is recorded, so the check fails without an explanation.

Run::

    .venv/bin/python -m inundation.bench.urban_rain_source
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from inundation.bench.common import (
    Band,
    add_flux_argument,
    band_check,
    band_comparison,
    band_rows,
    band_value,
    check_near,
    check_range,
    checks_summary,
    closer_to_target,
    comparison_row,
    comparison_verdict,
    format_band_rows,
    format_checks,
    hash_array,
    health_checks,
    load_ascii_grid,
    load_bands,
    nearest_cell_indices,
    parse_schemes,
    resample_snapshots_uniform,
    save_depth_gif,
    save_depth_png,
    second_order,
    write_mesh_parquet,
)
from inundation.bench.external_data import MissingDataError, require
from inundation.workflow import PointSource, SimulationPhase, SWEWorkflow, WorkflowConfig

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from inundation.bench.common import CheckItem
    from inundation.workflow import WorkflowResult

BENCHMARK = "urban_rain_source"
DATASET_KEY = "ea-test8"
FOLDER_8A = "Test8A dataset 2010"
DEM_FILENAME = "Test8DEM.asc"
ROAD_FILENAME = "Test8RoadPavement.asc"
POINTS_FILENAME = "Test8Output.csv"
RAIN_FILENAME = "Test8A-rainfall.csv"
INFLOW_FILENAME = "Test8A-point-inflow.csv"
INFLOW_LOCATION_FILENAME = "Test8A-inflow-location.csv"
# The bands are readings of the report's figures, not Environment Agency data: tracked.
ENVELOPE_DIR = Path(__file__).resolve().parents[2] / "benchmark_assets" / "Test8 envelope"
ENVELOPE_8A_FILENAME = "Test8Aenvelope.csv"

DX_M = 2.0
MANNING_ROAD = 0.02
MANNING_OTHER = 0.05
# A 2 m cell takes the road roughness (or is a building, in Test 8B) when at least half
# of its sixteen 0.5 m pixels are.
LAND_COVER_SHARE = 0.5
T_END_S = 5.0 * 3600.0
OUTPUT_INTERVAL_S = 30.0
DT_MAX_S = 5.0
# The step while the whole mesh is dry; the workflow's default.
DT_INIT_S = 1e-2
# The published tables are piecewise linear with whole-minute breakpoints; 60 s phases
# at mid-phase values hold their volumes exactly.
PHASE_S = 60.0
# The source spreads over the cells whose centres lie this close to its point.
SOURCE_RADIUS_M = 0.75 * DX_M
RAIN_DEPTH_M = 400.0e-3 * 3.0 / 60.0
INFLOW_VOLUME_M3 = 4291.875

# Speed is read where at least this much water stands.
WET_DEPTH_M = 0.01
GATE_VOLUME_REL = 1e-6
INJECTED_VOLUME_RTOL = 1e-6
# Where the report draws no range of the packages, the band file gives the HEC-RAS value
# alone (low = high). The run is held to that value within the spread the report states
# for the packages' peak levels at points 2 and 4 of this test (plan of effort 58), the
# only spread it gives where it draws none; the file's own ranges at points 2 and 4 use
# the same 0.04 m.
HEC_RAS_TOLERANCE_M = 0.04
GIF_FRAMES = 150
GIF_VMAX_M = 0.5


@dataclass(frozen=True)
class Case:
    """The 2 m grid the run sees: bed, roughness and the output points' cells."""

    dx_m: float
    x0_m: float
    y0_m: float
    bed: NDArray[np.float64]  # (ny, nx), NaN where the cell is not modelled
    manning: NDArray[np.float64]  # (ny, nx)
    points: NDArray[np.float64]  # (9, 2) published coordinates
    point_cells: NDArray[np.int64]  # (9, 2) grid (row, column) of each point
    point_pixel_bed: NDArray[np.float64]  # (9,) the 0.5 m DEM at each point

    @property
    def open_cells(self) -> NDArray[np.bool_]:
        return np.isfinite(self.bed)

    @property
    def cell_count(self) -> int:
        return int(self.open_cells.sum())

    @property
    def area_m2(self) -> float:
        return self.cell_count * self.dx_m**2


def dataset_folder(folder: str, given: Path | None) -> Path:
    """``given``, or the fetched dataset; ``MissingDataError`` names the recipe."""
    if given is not None:
        if not given.is_dir():
            raise MissingDataError(f"{given} is not a folder")
        return given
    return require(DATASET_KEY, folder)


def block_mean(z: NDArray[np.float64], block: int) -> NDArray[np.float64]:
    """Mean over ``block`` x ``block`` pixels; NaN where any pixel is NaN. Pixels past the
    last whole block are dropped."""
    ny, nx = z.shape[0] // block, z.shape[1] // block
    return z[: ny * block, : nx * block].reshape(ny, block, nx, block).mean(axis=(1, 3))


def block_share(mask: NDArray[np.bool_], block: int) -> NDArray[np.float64]:
    """Share of each block's pixels that are set."""
    return block_mean(mask.astype(np.float64), block)


def grid_cell_of(xy: NDArray[np.float64], x0: float, y0: float, dx: float) -> NDArray[np.int64]:
    """(row, column) of the cell holding each point; a point on an edge goes to the cell
    to its east or north, the one that holds the 0.5 m pixel whose corner it is."""
    pts = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    cols = np.floor((pts[:, 0] - x0) / dx).astype(np.int64)
    rows = np.floor((pts[:, 1] - y0) / dx).astype(np.int64)
    return np.column_stack([rows, cols])


def build_case(
    dem_path: Path,
    road_path: Path,
    points_path: Path,
    *,
    dx_m: float = DX_M,
    buildings_path: Path | None = None,
) -> Case:
    """The 2 m cells from the 0.5 m rasters: the mean bed, n 0.02 where at least half the
    pixels are road or pavement, and with ``buildings_path`` no cell where at least half
    the pixels are building. A cell with a pixel of no data is not modelled."""
    dem = load_ascii_grid(dem_path)
    road = load_ascii_grid(road_path)
    block = round(dx_m / dem.cellsize)
    if not math.isclose(block * dem.cellsize, dx_m):
        raise ValueError(f"dx {dx_m} m is not a whole number of {dem.cellsize} m pixels")
    if road.z.shape != dem.z.shape:
        raise ValueError("the road raster and the DEM differ in shape")
    bed = block_mean(dem.z, block)
    road_share = block_share(np.isfinite(road.z), block)
    manning = np.where(road_share >= LAND_COVER_SHARE, MANNING_ROAD, MANNING_OTHER)
    if buildings_path is not None:
        buildings = load_ascii_grid(buildings_path)
        if buildings.z.shape != dem.z.shape:
            raise ValueError("the building raster and the DEM differ in shape")
        building = block_share(np.isfinite(buildings.z), block) >= LAND_COVER_SHARE
        bed = np.where(building, np.nan, bed)
    x0 = float(dem.x[0] - 0.5 * dem.cellsize)
    y0 = float(dem.y[0] - 0.5 * dem.cellsize)
    points = np.loadtxt(points_path, delimiter=",", skiprows=1, usecols=(1, 2), dtype=np.float64)
    cells = grid_cell_of(points, x0, y0, dx_m)
    pixels = grid_cell_of(points, x0, y0, dem.cellsize)
    pixel_bed = dem.z[pixels[:, 0], pixels[:, 1]]
    if not np.isfinite(bed[cells[:, 0], cells[:, 1]]).all():
        raise ValueError("an output point falls on a cell that is not modelled")
    return Case(dx_m, x0, y0, bed, manning, points, cells, pixel_bed)


def write_case_mesh(case: Case, path: Path) -> NDArray[np.int64]:
    """The quad mesh of the open cells, with per-cell Manning; returns each file row's
    flat grid index."""
    ny, nx = case.bed.shape
    xs = case.x0_m + np.arange(nx + 1) * case.dx_m
    ys = case.y0_m + np.arange(ny + 1) * case.dx_m
    xv, yv = np.meshgrid(xs, ys)
    verts = np.column_stack([xv.ravel(), yv.ravel()])
    rows, cols = np.nonzero(case.open_cells)
    corner = rows * (nx + 1) + cols
    quads = np.column_stack([corner, corner + 1, corner + nx + 2, corner + nx + 1]).astype(np.int32)
    write_mesh_parquet(
        path,
        verts,
        quads,
        case.bed[rows, cols].astype(np.float32),
        manning_n=case.manning[rows, cols],
    )
    return (rows * nx + cols).astype(np.int64)


def load_table(path: Path) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """A published table as (seconds, value). Its minutes carry float noise
    (19.99999998); they are rounded to the microminute."""
    table = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    return np.round(table[:, 0], 6) * 60.0, table[:, 1]


def schedule_8a(
    rain: tuple[NDArray[np.float64], NDArray[np.float64]],
    inflow: tuple[NDArray[np.float64], NDArray[np.float64]],
    t_end_s: float,
) -> list[tuple[float, float, float]]:
    """(duration, rain [m/s], discharge [m³/s]) phases: 60 s at mid-phase values while
    either table is above zero, then one phase without either to the end."""
    last = 0.0
    for times, values in (rain, inflow):
        above = np.flatnonzero(values > 0.0)
        if above.size:
            last = max(last, float(times[min(int(above.max()) + 1, times.size - 1)]))
    count = min(math.ceil(last / PHASE_S), math.floor(t_end_s / PHASE_S))
    phases: list[tuple[float, float, float]] = []
    for k in range(count):
        mid = (k + 0.5) * PHASE_S
        mm_h = float(np.interp(mid, *rain))
        phases.append((PHASE_S, mm_h / 1000.0 / 3600.0, float(np.interp(mid, *inflow))))
    rest = t_end_s - count * PHASE_S
    if rest > 0.0:
        phases.append((rest, 0.0, 0.0))
    return phases


def phases_8a(
    schedule: Sequence[tuple[float, float, float]], source_xy: tuple[float, float]
) -> list[SimulationPhase]:
    return [
        SimulationPhase(
            duration,
            [PointSource(q, source_xy, SOURCE_RADIUS_M)] if q > 0.0 else [],
            rain_m_per_s=rain,
        )
        for duration, rain, q in schedule
    ]


def envelope_values(run: Mapping[str, Any], bands: Sequence[Band]) -> list[float]:
    """The run's value for each band of an output point, in the bands' order."""
    values: list[float] = []
    for band in bands:
        k = int(band.point.removeprefix("P")) - 1
        values.append(
            band_value(
                band,
                run["times_s"],
                level=run["level_m"][:, k],
                depth=run["depth_m"][:, k],
                speed=run["speed_ms"][:, k],
            )
        )
    return values


def is_single_value(band: Band) -> bool:
    """A row of the band file that holds one model's value and no range."""
    return band.low == band.high


def band_label(band: Band) -> str:
    """``P2/peak_level_m@1200-7200s``: the point, the quantity and the window."""
    start, end = band.window
    window = "" if end is None else f"@{end:g}s" if start is None else f"@{start:g}-{end:g}s"
    return f"{band.point}/{band.quantity}{window}"


def point_checks(
    run: str,
    bands: Sequence[Band],
    values: Sequence[float],
    *,
    range_basis: str,
) -> list[CheckItem]:
    """The checks at the output points: a range of the packages as it stands, a single
    HEC-RAS value by the distance from it."""
    items: list[CheckItem] = []
    for band, value in zip(bands, values, strict=True):
        if not is_single_value(band):
            items.append(
                band_check(
                    band, value, run=run, basis=f"{band.figure} ({band.page}): {range_basis}"
                )
            )
            continue
        items.append(
            check_near(
                f"{run}/{band_label(band)}",
                f"{band.point} {band.quantity} against {band.reference_name}",
                value,
                band.reference,
                HEC_RAS_TOLERANCE_M,
                basis=f"{band.figure}: the report draws no range of the packages here, so "
                "the run is held to HEC-RAS 2D within 0.04 m, the spread the report states "
                "for the packages' peak levels at points 2 and 4 of this test (plan of "
                "effort 58); a single value cannot be a range",
                reference_name=band.reference_name,
                run=run,
                unit="m",
            )
        )
    return items


def run_checks(
    scheme: str,
    run_row: Mapping[str, Any],
    bands: Sequence[Band],
    values: Sequence[float],
    *,
    repeats: int,
    repeats_identical: bool | None,
) -> list[CheckItem]:
    """Every check of one run. No solver.

    ``run_row`` is the "run" row of ``evaluate_8a``, ``values`` the run's value for each
    band (``envelope_values``).
    """
    items = health_checks(
        scheme,
        finite=bool(run_row["finite"]),
        min_depth_m=float(run_row["min_depth_m"]),
        repeats=repeats,
        repeats_identical=repeats_identical,
        volume_error=float(run_row["volume_balance_rel"]),
        volume_limit=GATE_VOLUME_REL,
        volume_basis="1e-6 of what went in, the limit of effort 58: the boundaries are "
        "closed and the bed starts dry, so the rain and the inflow are still there at the end",
    )
    expected = float(run_row["volume_expected_m3"])
    tolerance = INJECTED_VOLUME_RTOL * expected
    items.append(
        check_range(
            f"{scheme}/injected_volume_m3",
            "volume the run injected, rain and point source",
            float(run_row["volume_injected_m3"]),
            expected - tolerance,
            expected + tolerance,
            basis="the rain depth times the modelled area plus the volume under the "
            "published inflow table, to 1e-6: the 60 s phases at mid-phase values hold "
            "both volumes exactly",
            run=scheme,
            unit="m³",
            reference=expected,
            reference_name="Test8A-rainfall.csv and Test8A-point-inflow.csv",
            kind="health",
        )
    )
    items += point_checks(
        scheme,
        bands,
        values,
        range_basis="the spread of the packages, as read in the survey and used as it "
        "stands (uncertainty 0); fixed on 2026-12-22 in the plan of effort 58, before the "
        "first run",
    )
    return items


def single_value_comparison(
    bands: Sequence[Band], first: Sequence[float], second: Sequence[float]
) -> list[dict[str, Any]]:
    """First order against second order on the rows that hold a single HEC-RAS value."""
    return [
        comparison_row(
            band_label(band),
            f"{band.reference:g} ({band.reference_name})",
            one,
            two,
            closer_to_target(one, two, band.reference, tie=0.001),
        )
        for band, one, two in zip(bands, first, second, strict=True)
        if is_single_value(band)
    ]


def run_workflow(
    case: Case,
    work_dir: Path,
    phases: Sequence[SimulationPhase],
    *,
    name: str,
    cfl: float | None,
    scheme: str,
    flux: str,
    network_source: Path | None = None,
    dt_init: float = DT_INIT_S,
) -> tuple[SWEWorkflow, WorkflowResult, NDArray[np.int64], float]:
    """Run the phases on the case's mesh; returns the workflow, its result, the solver
    index of each output point and the wall time."""
    work_dir.mkdir(parents=True, exist_ok=True)
    mesh_path = work_dir / f"{name}.parquet"
    write_case_mesh(case, mesh_path)
    workflow = SWEWorkflow(
        WorkflowConfig(
            mesh_source=str(mesh_path),
            # Built here from the published rasters: pavé never judged it.
            allow_unverified_mesh=True,
            manning_n=MANNING_OTHER,
            output_interval_s=OUTPUT_INTERVAL_S,
            dt_max=DT_MAX_S,
            dt_init=dt_init,
            cfl_interval=1,
            cfl=cfl,
            progress=False,
            track_clamp_mass=True,
            capture_momentum_snapshots=True,
            scheme=scheme,
            flux=flux,
            network_source=network_source,
            use_network=network_source is not None,
            use_links=False,
            use_infiltration=False,
        )
    )
    workflow.prepare()
    start = time.perf_counter()
    result = workflow.run(phases)
    wall_s = time.perf_counter() - start
    geom = workflow.geom
    if geom is None or result.hu_snapshots is None or result.hv_snapshots is None:
        raise RuntimeError("the run returned no geometry or no momentum")
    centroid = np.asarray(geom.world_centroid, dtype=np.float64)
    centres = np.column_stack(
        [
            case.x0_m + (case.point_cells[:, 1] + 0.5) * case.dx_m,
            case.y0_m + (case.point_cells[:, 0] + 0.5) * case.dx_m,
        ]
    )
    cells = nearest_cell_indices(centroid[:, 0], centroid[:, 1], centres)
    return workflow, result, cells, wall_s


def point_series(
    workflow: SWEWorkflow, result: WorkflowResult, cells: NDArray[np.int64]
) -> dict[str, Any]:
    """Times, depth, level and speed at the output points, the peak depth of every cell,
    and the run's balance and health."""
    geom = workflow.geom
    if geom is None or result.hu_snapshots is None or result.hv_snapshots is None:
        raise RuntimeError("the run returned no geometry or no momentum")
    bed = np.asarray(geom.zb, dtype=np.float64)
    times = np.asarray(result.snap_times, dtype=np.float64)
    depth = np.stack([snap[cells] for snap in result.snapshots]).astype(np.float64)
    hu = np.stack([snap[cells] for snap in result.hu_snapshots]).astype(np.float64)
    hv = np.stack([snap[cells] for snap in result.hv_snapshots]).astype(np.float64)
    wet = depth >= WET_DEPTH_M
    speed = np.where(wet, np.hypot(hu, hv) / np.maximum(depth, WET_DEPTH_M), 0.0)
    peak_depth = np.zeros(geom.N, dtype=np.float32)
    for snap in result.snapshots:
        np.maximum(peak_depth, snap, out=peak_depth)
    h_final = np.asarray(result.h_final, dtype=np.float64)
    return {
        "times_s": times,
        "depth_m": depth,
        "level_m": bed[cells] + depth,
        "speed_ms": speed,
        "point_bed_m": bed[cells],
        "peak_depth_m": peak_depth,
        "cells": int(geom.N),
        "area_km2": float(np.asarray(geom.area, dtype=np.float64).sum() / 1e6),
        "volume_injected_m3": result.volume_injected_m3,
        "volume_final_m3": result.volume_final_m3,
        "clamp_m3": float(result.clamp_mass_m3 or 0.0),
        "h_min_m": float(h_final.min()),
        "finite": bool(np.isfinite(h_final).all()),
        "hash": hash_array(result.h_final),
        "steps": result.steps_total,
    }


def run_8a(
    case: Case,
    dataset_dir: Path,
    work_dir: Path,
    *,
    t_end_s: float,
    cfl: float | None,
    scheme: str,
    flux: str,
) -> dict[str, Any]:
    schedule = schedule_8a(
        load_table(dataset_dir / RAIN_FILENAME),
        load_table(dataset_dir / INFLOW_FILENAME),
        t_end_s,
    )
    location = np.loadtxt(
        dataset_dir / INFLOW_LOCATION_FILENAME, delimiter=",", skiprows=1, dtype=np.float64
    )
    source_xy = (float(location[0]), float(location[1]))
    workflow, result, cells, wall_s = run_workflow(
        case,
        work_dir,
        phases_8a(schedule, source_xy),
        name=f"test8a-{case.bed.shape[1]}x{case.bed.shape[0]}",
        cfl=cfl,
        scheme=scheme,
        flux=flux,
    )
    run = point_series(workflow, result, cells)
    run.update(
        scheme=scheme,
        wall_s=wall_s,
        expected_injected_m3=float(sum(d * (r * case.area_m2 + q) for d, r, q in schedule)),
        workflow=workflow,
        snapshots=result.snapshots,
        snap_times=result.snap_times,
    )
    return run


def evaluate_8a(run: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per point for the record and a "run" row with the balance and health
    numbers. No verdicts: those are in the checks."""
    rows: list[dict[str, Any]] = []
    for k in range(run["depth_m"].shape[1]):
        rows.append(
            {
                "case": f"point {k + 1}",
                "bed_m": float(run["point_bed_m"][k]),
                "peak_level_m": float(run["level_m"][:, k].max()),
                "peak_depth_m": float(run["depth_m"][:, k].max()),
                "peak_speed_ms": float(run["speed_ms"][:, k].max()),
                "final_level_m": float(run["level_m"][-1, k]),
                "final_depth_m": float(run["depth_m"][-1, k]),
            }
        )
    injected = run["volume_injected_m3"]
    rows.append(
        {
            "case": "run",
            "cells": run["cells"],
            "area_km2": run["area_km2"],
            "volume_injected_m3": injected,
            "volume_expected_m3": run["expected_injected_m3"],
            "volume_final_m3": run["volume_final_m3"],
            "volume_balance_rel": (run["volume_final_m3"] - injected) / injected,
            "clamp_m3": run["clamp_m3"],
            "min_depth_m": run["h_min_m"],
            "finite": run["finite"],
        }
    )
    return rows


def save_series(
    runs: Sequence[dict[str, Any]],
    out_dir: Path,
    *,
    prefix: str,
    title: str,
    bands: Sequence[Band] = (),
) -> None:
    """Level and speed at the nine points against time, the bands drawn as bars."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt_any: Any = plt
    for name, key, unit in (
        ("levels", "level_m", "Water level [m]"),
        ("speeds", "speed_ms", "Speed [m/s]"),
    ):
        fig, axes = plt_any.subplots(5, 2, figsize=(12, 14), sharex=True)
        n_points = runs[0][key].shape[1]
        for k in range(n_points):
            ax = axes[k // 2][k % 2]
            for run in runs:
                wet = run["depth_m"][:, k] >= WET_DEPTH_M
                ax.plot(
                    run["times_s"] / 3600.0,
                    np.where(wet, run[key][:, k], np.nan),
                    label=run["scheme"],
                )
            t_last = float(runs[0]["times_s"][-1])
            for band in bands:
                is_level = "level" in band.quantity
                speed_band = band.quantity == "peak_speed_ms"
                if band.point != f"P{k + 1}" or not (is_level or speed_band):
                    continue
                if is_level != (key == "level_m"):
                    continue
                last = band.quantity == "final_level_m"
                t1 = band.t_s if np.isfinite(band.t_s) else t_last
                t0 = band.t_from_s if np.isfinite(band.t_from_s) else 0.0
                if last:
                    t0 = t1 - 0.05 * 3600.0
                ax.fill_between(
                    [t0 / 3600.0, t1 / 3600.0], band.low, band.high, color="0.6", alpha=0.3
                )
            ax.set_title(f"{title}, point {k + 1}")
            ax.set_ylabel(unit)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7)
        axes[4][1].axis("off")
        axes[4][0].set_xlabel("Time [h]")
        axes[3][1].set_xlabel("Time [h]")
        fig.tight_layout()
        fig.savefig(out_dir / f"{prefix}-{name}.png", dpi=110)
        plt_any.close(fig)


def save_maps(run: dict[str, Any], out_dir: Path, *, prefix: str, title: str, gif: bool) -> None:
    workflow = run["workflow"]
    save_depth_png(
        workflow,
        run["peak_depth_m"].astype(np.float32),
        float(run["times_s"][-1]),
        out_dir / f"{prefix}-{run['scheme']}-peak-depth.png",
    )
    if gif:
        frames, frame_times = resample_snapshots_uniform(
            run["snapshots"], [float(t) for t in run["snap_times"]], GIF_FRAMES
        )
        save_depth_gif(
            workflow,
            frames,
            frame_times,
            out_dir / f"{prefix}-{run['scheme']}-depth-2d.gif",
            vmax=GIF_VMAX_M,
            title_prefix=f"{title}, {run['scheme']} — ",
        )


def repeat_rows(runs: Sequence[dict[str, Any]]) -> tuple[dict[str, Any], bool]:
    identical = len({run["hash"] for run in runs}) == 1
    return {"case": "repeat runs", "runs": len(runs), "bit_identical": identical}, identical


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path(".tmp/urban-rain-source-bench"))
    parser.add_argument("--t-end", type=float, default=T_END_S)
    parser.add_argument("--repeats", type=int, default=2, help="2 or more checks repeat runs")
    parser.add_argument("--warmup", type=int, default=0, help="untimed runs before the first")
    parser.add_argument("--cfl", type=float, default=None)
    parser.add_argument("--schemes", default="fv1_heun,muscl_heun")
    add_flux_argument(parser)
    parser.add_argument("--gif", action="store_true", help="depth animation")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    schemes = parse_schemes(args.schemes)
    second = second_order(schemes)
    try:
        dataset_dir = dataset_folder(FOLDER_8A, args.dataset_dir)
    except MissingDataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    case = build_case(
        dataset_dir / DEM_FILENAME, dataset_dir / ROAD_FILENAME, dataset_dir / POINTS_FILENAME
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    correctness: list[dict[str, Any]] = []
    performance: list[dict[str, Any]] = []
    bands = load_bands(ENVELOPE_DIR / ENVELOPE_8A_FILENAME)
    items: list[CheckItem] = []
    values: dict[str, list[float]] = {}
    shown: list[dict[str, Any]] = []
    for scheme in schemes:
        runs: list[dict[str, Any]] = []
        warmup = max(0, args.warmup)
        for k in range(warmup + max(1, args.repeats)):
            run = run_8a(
                case,
                dataset_dir,
                args.output_dir,
                t_end_s=args.t_end,
                cfl=args.cfl,
                scheme=scheme,
                flux=args.flux,
            )
            if k < warmup:
                continue
            if k == warmup:
                save_maps(run, args.output_dir, prefix="test8a", title="EA Test 8A", gif=args.gif)
            run["snapshots"], run["snap_times"], run["workflow"] = [], [], None
            runs.append(run)
        first = runs[0]
        rows = evaluate_8a(first)
        repeat, identical = repeat_rows(runs)
        values[scheme] = envelope_values(first, bands)
        items += run_checks(
            scheme,
            rows[-1],
            bands,
            values[scheme],
            repeats=len(runs),
            repeats_identical=identical if len(runs) > 1 else None,
        )
        rows.append(repeat)
        for row in rows:
            row["case"] = f"{scheme}: {row['case']}"
        correctness += rows
        performance.append(
            {
                "case": scheme,
                "solver_impl": "gpu_resident_batch",
                "cells": first["cells"],
                "steps": first["steps"],
                "wall_s": first["wall_s"],
            }
        )
        shown.append(first)
    save_series(shown, args.output_dir, prefix="test8a", title="Test 8A", bands=bands)
    envelope = band_rows(items)
    compared: list[dict[str, Any]] = []
    if {"fv1_heun", second} <= values.keys():
        compared = [
            *band_comparison(
                [row for row in envelope if row["run"] == "fv1_heun"],
                [row for row in envelope if row["run"] == second],
            ),
            *single_value_comparison(bands, values["fv1_heun"], values[second]),
        ]
    checks = checks_summary(BENCHMARK, items)
    summary = {
        "setup": {
            "cells": case.cell_count,
            "area_m2": case.area_m2,
            "road_cells": int((case.manning[case.open_cells] == MANNING_ROAD).sum()),
            "point_pixel_bed_m": case.point_pixel_bed.tolist(),
            "rain_depth_m": RAIN_DEPTH_M,
            "inflow_volume_m3": INFLOW_VOLUME_M3,
        },
        "correctness": correctness,
        "performance": performance,
        "comparison": [*compared, comparison_verdict(compared)] if compared else [],
        "checks": checks,
        "passed": checks["passed"],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("setup", "correctness", "performance")}, indent=2))
    for line in format_band_rows(envelope):
        print(line)
    print("\n".join(format_checks(checks)))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
