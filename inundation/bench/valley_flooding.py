"""EA Test 5 benchmark: valley flooding.

Runs Test 5 of the UK Environment Agency's "Benchmarking the latest generation of 2D
hydraulic modelling packages" (Néelz and Pender, 2013) from the published May-2010
dataset: a dam-failure wave down a real valley about 0.8 km wide and 17 km long, slope
about 0.01 at the top easing to 0.001. The inflow rises to 3 000 m³/s within ten minutes
and falls to zero at minute 100 (9.45 million m³). Dry bed, closed boundaries, Manning's
n 0.04, a 50 m grid over the 19 km² modelled area, run to 30 hours.

The published archive holds inputs only. The reference is the envelope of the full
shallow-water packages read from the report's Figures 4.16 and 4.17
(``Test5envelope.csv``): arrival, peak level, level at the end of each plot and peak
speed at points 1, 3, 4, 5 and 7.

Checks (``run_checks``; the rule is docs/implementation/72-checks-and-explanations/plan.md).
Every check passes or fails and a failed one fails the benchmark.

- Every run, at each order: volume balance within 1e-6 of the inflow, depth finite and
  not negative, bit-identical repeat runs when more than one was made, the injected
  volume equal to the published table's, and the pond at point 5 at rest at 30 hours.
- Every run, at each order: the 16 values of the packages' envelope, each inside its
  band widened by the reading uncertainty. They cover what the report states in words
  (almost 3 hours to point 5, peak speeds of 1.5 to 2.2 m/s at point 4 and 1.2 to
  1.6 m/s at point 7) with narrower ranges, so those sentences are no separate checks.

Shown as context, with the reason in the code: every run beside the LISFLOOD-FP 8.0
gauge series of Shaw et al. (2021) (``Test5lisflood_fp8.csv``).

The published inflow line lies 16 m inside the modelled area, not on its edge, so the
discharge enters as volume sources on the cells along the line, as in Test 2.

Run::

    .venv/bin/python -m inundation.bench.valley_flooding
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from inundation.bench.common import (
    add_flux_argument,
    band_check,
    band_comparison,
    band_counts,
    band_rows,
    band_value,
    check_limit,
    check_range,
    checks_summary,
    closer_to_range,
    closer_to_target,
    comparison_row,
    comparison_verdict,
    context,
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
    second_order,
    write_mesh_parquet,
)
from inundation.workflow import PointSource, SimulationPhase, SWEWorkflow, WorkflowConfig

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from inundation.bench.common import Band, CheckItem

BENCHMARK = "valley_flooding"

DEFAULT_DATASET_DIR = (
    Path(__file__).resolve().parents[2] / "benchmark_assets" / "Test5 dataset 2010"
)
DEM_FILENAME = "Test5DEM.asc"
BC_FILENAME = "Test5BC.csv"
GAUGES_FILENAME = "Test5output.csv"
AREA_FILENAME = "Test5ActiveArea_region.shp"
# The packages' envelope read from the report's figures, and numbers derived from the
# LISFLOOD-FP 8.0 gauge series (CC-BY-4.0); see the header of each file.
ENVELOPE_FILENAME = "Test5envelope.csv"
LISFLOOD_FILENAME = "Test5lisflood_fp8.csv"
# The inflow line, from Test5BC_backup.txt.
INFLOW_LINE = ((232595.0, 830480.0), (232785.0, 830290.0))
INFLOW_SOURCES = 5

DX_DEFAULT_M = 50.0
MANNING_N = 0.04
T_END_S = 30.0 * 3600.0
OUTPUT_INTERVAL_S = 60.0
# The hydrograph's breakpoints are whole minutes; 60 s phases at mid-phase values
# integrate the piecewise-linear table exactly.
INFLOW_PHASE_S = 60.0
INFLOW_VOLUME_M3 = 60.0 * (0.5 * 5.0 + 10.0 + 0.5 * 80.0) * 3000.0

# The water has arrived at a point when it stands this deep there.
ARRIVAL_DEPTH_M = 0.05
# What the report states in words, for the table of first order against second order:
# almost 3 h to point 5, and the ranges of peak speed of the full shallow-water packages.
# The checks use the figures' bands at the same points, which are narrower.
REPORT_POINT_5_ARRIVAL_H = 3.0
REPORT_PEAK_SPEED_MS = {4: (1.5, 2.2), 7: (1.2, 1.6)}
# Closed boundaries and a dry start: all the inflow is still there at the end.
GATE_VOLUME_REL = 1e-6
# The schedule must inject the volume of the published table.
INFLOW_VOLUME_RTOL = 1e-6
# At 30 h the pond at the bottom of the valley, where point 5 lies, is at rest. Higher
# up a few cells still drain from one hollow to the next; the largest speed among cells
# deeper than REST_DEPTH is stored and has no limit: nothing gives one.
REST_DEPTH_M = 0.1
GATE_POND_SPEED_MS = 0.01
# Points 2 and 6 are in no figure of the report, so they have no band.
LISFLOOD_REASON = (
    "LISFLOOD-FP 8.0 is one research code, not a range: nothing in it says how far "
    "another model may lie from it. The arrival is this harness's 0.05 m threshold "
    "applied to its gauge series. The packages' envelope is the check at the points the "
    "report plots; points 2 and 6 are in no figure of the report and have only this"
)
LISFLOOD_REFERENCE = "DG2 10 m"
LISFLOOD_UNITS = {"arrival_s": "s", "peak_level_m": "m", "peak_speed_ms": "m/s"}
GIF_FRAMES = 180
GIF_VMAX_M = 6.0


@dataclass(frozen=True)
class Case:
    """The mesh the run sees: the corner of the grid and the bed of every kept cell."""

    dx_m: float
    x0_m: float
    y0_m: float
    bed: NDArray[np.float64]  # (ny, nx), NaN outside the modelled area
    points: NDArray[np.float64]  # (7, 2)

    @property
    def open_cells(self) -> NDArray[np.bool_]:
        return np.isfinite(self.bed)


def load_hydrograph(path: Path) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The published inflow table as (seconds, m³/s)."""
    table = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    return table[:, 0] * 60.0, table[:, 1]


def inflow_schedule(
    times_s: NDArray[np.float64], flow_m3s: NDArray[np.float64], t_end_s: float
) -> list[tuple[float, float]]:
    """(duration, discharge) phases: 60 s at mid-phase values, then one phase without inflow."""
    last = float(times_s[int(np.flatnonzero(flow_m3s > 0.0).max()) + 1])
    count = round(min(last, t_end_s) / INFLOW_PHASE_S)
    schedule = [
        (INFLOW_PHASE_S, float(np.interp((k + 0.5) * INFLOW_PHASE_S, times_s, flow_m3s)))
        for k in range(count)
    ]
    rest = t_end_s - count * INFLOW_PHASE_S
    if rest > 0.0:
        schedule.append((rest, 0.0))
    return schedule


def block_mean(z: NDArray[np.float64], block: int) -> NDArray[np.float64]:
    """Mean over ``block`` x ``block`` pixels; NaN where any pixel is NaN."""
    ny, nx = z.shape[0] // block, z.shape[1] // block
    return z[: ny * block, : nx * block].reshape(ny, block, nx, block).mean(axis=(1, 3))


def build_case(dataset_dir: Path, dx_m: float) -> Case:
    import geopandas as gpd
    import shapely

    grid = load_ascii_grid(dataset_dir / DEM_FILENAME)
    block = round(dx_m / grid.cellsize)
    bed = block_mean(grid.z, block)
    x0 = float(grid.x[0] - 0.5 * grid.cellsize)
    y0 = float(grid.y[0] - 0.5 * grid.cellsize)
    cx = x0 + (np.arange(bed.shape[1]) + 0.5) * dx_m
    cy = y0 + (np.arange(bed.shape[0]) + 0.5) * dx_m
    frame: Any = gpd.read_file(dataset_dir / AREA_FILENAME)
    polygon: Any = frame.geometry.iloc[0]
    xx, yy = np.meshgrid(cx, cy)
    contains: Any = shapely.contains_xy
    inside = np.asarray(contains(polygon, xx, yy), dtype=np.bool_)
    if bool((inside & ~np.isfinite(bed)).any()):
        raise ValueError("the raster has no data under part of the modelled area")
    bed = np.where(inside, bed, np.nan)
    points = np.loadtxt(
        dataset_dir / GAUGES_FILENAME, delimiter=",", skiprows=1, usecols=(1, 2), dtype=np.float64
    )
    return Case(dx_m, x0, y0, bed, points)


def inflow_sources(case: Case, discharge_m3s: float) -> list[PointSource]:
    """The discharge split evenly over points along the published inflow line."""
    (xa, ya), (xb, yb) = INFLOW_LINE
    return [
        PointSource(
            discharge_m3s / INFLOW_SOURCES,
            (
                xa + (k + 0.5) / INFLOW_SOURCES * (xb - xa),
                ya + (k + 0.5) / INFLOW_SOURCES * (yb - ya),
            ),
            0.75 * case.dx_m,
        )
        for k in range(INFLOW_SOURCES)
    ]


def first_arrival_h(times_s: NDArray[np.float64], depth_m: NDArray[np.float64]) -> float:
    wet = np.flatnonzero(depth_m >= ARRIVAL_DEPTH_M)
    return float(times_s[wet[0]] / 3600.0) if wet.size else float("nan")


def run_case(
    case: Case,
    dataset_dir: Path,
    work_dir: Path,
    *,
    t_end_s: float,
    cfl: float | None,
    scheme: str = "fv1_heun",
    flux: str = "hllc",
) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    ny, nx = case.bed.shape
    mesh_path = work_dir / f"test5-{nx}x{ny}.parquet"
    xs = case.x0_m + np.arange(nx + 1) * case.dx_m
    ys = case.y0_m + np.arange(ny + 1) * case.dx_m
    xv, yv = np.meshgrid(xs, ys)
    verts = np.column_stack([xv.ravel(), yv.ravel()])
    rows, cols = np.nonzero(case.open_cells)
    corner = rows * (nx + 1) + cols
    quads = np.column_stack([corner, corner + 1, corner + nx + 2, corner + nx + 1]).astype(np.int32)
    write_mesh_parquet(mesh_path, verts, quads, case.bed[rows, cols].astype(np.float32))

    times_s, flow = load_hydrograph(dataset_dir / BC_FILENAME)
    schedule = inflow_schedule(times_s, flow, t_end_s)
    phases = [
        SimulationPhase(duration, inflow_sources(case, q) if q > 0.0 else [])
        for duration, q in schedule
    ]
    workflow = SWEWorkflow(
        WorkflowConfig(
            mesh_source=str(mesh_path),
            # A synthetic mesh: pavé never judged it.
            allow_unverified_mesh=True,
            manning_n=MANNING_N,
            output_interval_s=OUTPUT_INTERVAL_S,
            dt_max=10.0,
            cfl_interval=1,
            cfl=cfl,
            progress=False,
            track_clamp_mass=True,
            capture_momentum_snapshots=True,
            scheme=scheme,
            flux=flux,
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
    cells = nearest_cell_indices(centroid[:, 0], centroid[:, 1], case.points)
    bed = np.asarray(geom.zb, dtype=np.float64)
    area = np.asarray(geom.area, dtype=np.float64)
    times = np.asarray(result.snap_times, dtype=np.float64)
    depth = np.stack([snap[cells] for snap in result.snapshots]).astype(np.float64)
    hu = np.stack([snap[cells] for snap in result.hu_snapshots]).astype(np.float64)
    hv = np.stack([snap[cells] for snap in result.hv_snapshots]).astype(np.float64)
    wet = depth >= ARRIVAL_DEPTH_M
    speed = np.where(wet, np.hypot(hu, hv) / np.maximum(depth, ARRIVAL_DEPTH_M), 0.0)

    h_final = np.asarray(result.h_final, dtype=np.float64)
    hu_final = np.asarray(result.hu_final, dtype=np.float64)
    hv_final = np.asarray(result.hv_final, dtype=np.float64)
    deep = h_final > REST_DEPTH_M
    rest_speed = (
        float((np.hypot(hu_final, hv_final)[deep] / h_final[deep]).max()) if deep.any() else 0.0
    )
    return {
        "scheme": scheme,
        "cells": int(rows.size),
        "area_km2": float(area.sum() / 1e6),
        "times_s": times,
        "depth_m": depth,
        "level_m": bed[cells] + depth,
        "speed_ms": speed,
        "point_bed_m": bed[cells],
        "volume_injected_m3": result.volume_injected_m3,
        "volume_final_m3": result.volume_final_m3,
        "clamp_m3": float(result.clamp_mass_m3 or 0.0),
        "rest_speed_ms": rest_speed,
        "h_min_m": float(h_final.min()),
        "finite": bool(np.isfinite(h_final).all()),
        "hash": hash_array(result.h_final),
        "steps": result.steps_total,
        "wall_s": wall_s,
        "workflow": workflow,
        "snapshots": result.snapshots,
    }


def evaluate(run: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The run's numbers: one row per output point and one for the run. No verdicts."""
    times = run["times_s"]
    rows: list[dict[str, Any]] = []
    for k in range(run["depth_m"].shape[1]):
        rows.append(
            {
                "case": f"point {k + 1}",
                "arrival_h": first_arrival_h(times, run["depth_m"][:, k]),
                "peak_level_m": float(run["level_m"][:, k].max()),
                "peak_depth_m": float(run["depth_m"][:, k].max()),
                "peak_speed_ms": float(run["speed_ms"][:, k].max()),
                "final_level_m": float(run["level_m"][-1, k]),
                "final_depth_m": float(run["depth_m"][-1, k]),
            }
        )
    injected = float(run["volume_injected_m3"])
    rows.append(
        {
            "case": "run",
            "cells": run["cells"],
            "area_km2": run["area_km2"],
            "volume_injected_m3": injected,
            "volume_final_m3": run["volume_final_m3"],
            "volume_balance_rel": (float(run["volume_final_m3"]) - injected) / injected,
            "clamp_m3": run["clamp_m3"],
            "pond_speed_ms": float(run["speed_ms"][-1, 4]),
            "largest_speed_at_end_ms": run["rest_speed_ms"],
            "min_depth_m": run["h_min_m"],
            "finite": run["finite"],
        }
    )
    return rows


def envelope_values(run: Mapping[str, Any], bands: Sequence[Band]) -> list[float]:
    """The run's value for each band of the packages' envelope, in the bands' order."""
    values: list[float] = []
    for band in bands:
        k = int(band.point.removeprefix("P")) - 1
        values.append(
            band_value(
                band,
                run["times_s"],
                level=run["level_m"][:, k],
                speed=run["speed_ms"][:, k],
                depth=run["depth_m"][:, k],
            )
        )
    return values


def run_checks(
    scheme: str,
    run_row: Mapping[str, Any],
    bands: Sequence[Band],
    values: Sequence[float],
    beside_lisflood: Sequence[Mapping[str, Any]],
    *,
    repeats: int,
    repeats_identical: bool | None,
) -> list[CheckItem]:
    """Every check and context comparison of one run. No solver.

    ``run_row`` is the "run" row of ``evaluate``, ``values`` the run's value for each
    band (``envelope_values``), ``beside_lisflood`` the rows of ``lisflood_rows``.
    """
    items = health_checks(
        scheme,
        finite=bool(run_row["finite"]),
        min_depth_m=float(run_row["min_depth_m"]),
        repeats=repeats,
        repeats_identical=repeats_identical,
        volume_error=float(run_row["volume_balance_rel"]),
        volume_limit=GATE_VOLUME_REL,
        volume_basis="1e-6 of the inflow, the limit of effort 39: the boundaries are closed "
        "and the bed starts dry, so all the inflow is still there at the end",
    )
    tolerance = INFLOW_VOLUME_RTOL * INFLOW_VOLUME_M3
    items.append(
        check_range(
            f"{scheme}/inflow_volume_m3",
            "volume the run injected",
            float(run_row["volume_injected_m3"]),
            INFLOW_VOLUME_M3 - tolerance,
            INFLOW_VOLUME_M3 + tolerance,
            basis="the volume under the published inflow table (Test5BC.csv), to 1e-6: "
            "the 60 s phases at mid-phase values integrate the table exactly",
            run=scheme,
            unit="m³",
            reference=INFLOW_VOLUME_M3,
            reference_name="Test5BC.csv",
            kind="health",
        )
    )
    items.append(
        check_limit(
            f"{scheme}/P5/pond_speed_at_end_ms",
            "speed at point 5 at the end of the run",
            float(run_row["pond_speed_ms"]),
            GATE_POND_SPEED_MS,
            basis="the pond at the bottom of the valley is at rest at 30 h; 0.01 m/s is the "
            "limit of effort 39",
            run=scheme,
            unit="m/s",
            kind="health",
        )
    )
    for band, value in zip(bands, values, strict=True):
        items.append(
            band_check(
                band,
                value,
                run=scheme,
                basis=f"{band.figure} ({band.page}): the spread of the full shallow-water "
                f"packages, read by eye and widened by the reading uncertainty of "
                f"{band.uncertainty:g}; fixed on 2026-12-22 before the first run with it",
            )
        )
    for row in beside_lisflood:
        reference = row.get(LISFLOOD_REFERENCE)
        items.append(
            context(
                f"{scheme}/{row['point']}/lisflood_fp8/{row['quantity']}",
                f"{row['point']} {row['quantity']} beside LISFLOOD-FP 8.0",
                float(row["value"]),
                reason=LISFLOOD_REASON,
                run=scheme,
                unit=LISFLOOD_UNITS[str(row["quantity"])],
                reference=None if reference is None else float(reference),
                reference_name=f"LISFLOOD-FP 8.0 {LISFLOOD_REFERENCE}",
            )
        )
    return items


def load_lisflood(path: Path) -> list[dict[str, Any]]:
    """The LISFLOOD-FP 8.0 numbers, one dict per solver, grid and point."""
    lines = [line for line in path.read_text().splitlines() if not line.startswith("#")]
    rows: list[dict[str, Any]] = []
    for row in csv.DictReader(lines):
        rows.append(
            {
                "run": f"{row['solver']} {row['resolution_m']} m",
                "point": row["point"],
                **{
                    key: float(row[key]) if row[key] else float("nan")
                    for key in ("arrival_s", "peak_level_m", "level_m", "peak_speed_ms")
                },
            }
        )
    return rows


def lisflood_rows(run: dict[str, Any], lisflood: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The run's arrival, peak level and peak speed at each point beside LISFLOOD-FP 8.0's.

    Arrival is the first output time the depth reaches ARRIVAL_DEPTH_M, as for LISFLOOD-FP.
    Numbers only; ``run_checks`` shows them as context.
    """
    times = run["times_s"]
    rows: list[dict[str, Any]] = []
    for k in range(run["depth_m"].shape[1]):
        point = f"P{k + 1}"
        ours = {
            "arrival_s": first_arrival_h(times, run["depth_m"][:, k]) * 3600.0,
            "peak_level_m": float(run["level_m"][:, k].max()),
            "peak_speed_ms": float(run["speed_ms"][:, k].max()),
        }
        theirs = [ref for ref in lisflood if ref["point"] == point]
        for quantity, value in ours.items():
            row: dict[str, Any] = {
                "run": run["scheme"],
                "point": point,
                "quantity": quantity,
                "value": value,
            }
            for ref in theirs:
                row[ref["run"]] = ref[quantity]
            reference = next((ref for ref in theirs if ref["run"] == LISFLOOD_REFERENCE), None)
            row["minus_dg2_10m"] = None if reference is None else value - reference[quantity]
            rows.append(row)
    return rows


def compare_orders(
    correctness: Sequence[dict[str, Any]], scheme: str = "muscl_heun"
) -> list[dict[str, Any]]:
    """First order against second order on what the report gives a figure for."""
    by_case = {row["case"]: row for row in correctness}

    def pair(point: int, key: str) -> tuple[float, float] | None:
        first = by_case.get(f"fv1_heun: point {point}")
        second = by_case.get(f"{scheme}: point {point}")
        return None if first is None or second is None else (first[key], second[key])

    arrival = pair(5, "arrival_h")
    if arrival is None:
        return []
    rows = [
        comparison_row(
            "point 5, arrival [h]",
            "almost 3 (report)",
            arrival[0],
            arrival[1],
            closer_to_target(arrival[0], arrival[1], REPORT_POINT_5_ARRIVAL_H, tie=1.0 / 30.0),
        )
    ]
    for point, (low, high) in REPORT_PEAK_SPEED_MS.items():
        speed = pair(point, "peak_speed_ms")
        if speed is not None:
            rows.append(
                comparison_row(
                    f"point {point}, peak speed [m/s]",
                    f"{low} to {high} (report)",
                    speed[0],
                    speed[1],
                    closer_to_range(speed[0], speed[1], low, high),
                )
            )
    return [*rows, comparison_verdict(rows)]


def _save_series(runs: Sequence[dict[str, Any]], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt_any: Any = plt
    for name, key, unit in (
        ("levels", "level_m", "Water level [m]"),
        ("speeds", "speed_ms", "Speed [m/s]"),
    ):
        fig, axes = plt_any.subplots(4, 2, figsize=(12, 11), sharex=True)
        for k in range(runs[0][key].shape[1]):
            ax = axes[k // 2][k % 2]
            for run in runs:
                wet = run["depth_m"][:, k] >= ARRIVAL_DEPTH_M
                ax.plot(
                    run["times_s"] / 3600.0,
                    np.where(wet, run[key][:, k], np.nan),
                    label=run["scheme"],
                )
            ax.set_title(f"Test 5, point {k + 1}")
            ax.set_ylabel(unit)
            ax.grid(alpha=0.25)
            ax.legend()
        axes[3][1].axis("off")
        axes[3][0].set_xlabel("Time [h]")
        axes[2][1].set_xlabel("Time [h]")
        axes[0][0].set_xlim(0.0, 8.0)
        fig.tight_layout()
        fig.savefig(out_dir / f"test5-{name}.png", dpi=120)
        plt_any.close(fig)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path(".tmp/valley-flooding-bench"))
    parser.add_argument("--dx", type=float, default=DX_DEFAULT_M, help="grid size in metres")
    parser.add_argument("--t-end", type=float, default=T_END_S)
    parser.add_argument("--repeats", type=int, default=2, help="2 or more checks repeat runs")
    parser.add_argument("--warmup", type=int, default=0, help="untimed runs before the first")
    parser.add_argument("--cfl", type=float, default=None)
    parser.add_argument("--schemes", default="fv1_heun,muscl_heun")
    add_flux_argument(parser)
    parser.add_argument("--gif", action="store_true", help="depth animation of the valley")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    schemes = parse_schemes(args.schemes)
    case = build_case(args.dataset_dir, args.dx)
    correctness: list[dict[str, Any]] = []
    performance: list[dict[str, Any]] = []
    items: list[CheckItem] = []
    shown: list[dict[str, Any]] = []
    bands = load_bands(args.dataset_dir / ENVELOPE_FILENAME)
    lisflood_path = args.dataset_dir / LISFLOOD_FILENAME
    lisflood = load_lisflood(lisflood_path) if lisflood_path.exists() else []
    beside_lisflood: list[dict[str, Any]] = []
    for scheme in schemes:
        runs = [
            run_case(
                case,
                args.dataset_dir,
                args.output_dir,
                t_end_s=args.t_end,
                cfl=args.cfl,
                scheme=scheme,
                flux=args.flux,
            )
            for _ in range(max(0, args.warmup) + max(1, args.repeats))
        ][max(0, args.warmup) :]
        first = runs[0]
        rows = evaluate(first)
        beside = lisflood_rows(first, lisflood)
        beside_lisflood += beside
        identical = len({run["hash"] for run in runs}) == 1 if len(runs) > 1 else None
        items += run_checks(
            scheme,
            rows[-1],
            bands,
            envelope_values(first, bands),
            beside,
            repeats=len(runs),
            repeats_identical=identical,
        )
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
        if args.gif:
            # The first eight hours hold the wave; the rest is the pond settling.
            early = [k for k, t in enumerate(first["times_s"]) if t <= 8.0 * 3600.0]
            frames, frame_times = resample_snapshots_uniform(
                [first["snapshots"][k] for k in early],
                [float(first["times_s"][k]) for k in early],
                GIF_FRAMES,
            )
            save_depth_gif(
                first["workflow"],
                frames,
                frame_times,
                args.output_dir / f"test5-{scheme}-depth-2d.gif",
                vmax=GIF_VMAX_M,
                title_prefix=f"EA Test 5, {scheme} — ",
            )
        first["snapshots"] = []
        first["workflow"] = None
        shown.append(first)
    _save_series(shown, args.output_dir)
    second = second_order(schemes)
    envelope = band_rows(items)
    envelope_orders = band_comparison(
        [row for row in envelope if row["run"] == "fv1_heun"],
        [row for row in envelope if row["run"] == second],
        "envelope: ",
    )
    checks = checks_summary(BENCHMARK, items)
    summary = {
        "correctness": correctness,
        "performance": performance,
        "comparison": [
            *compare_orders(correctness, second),
            *([*envelope_orders, comparison_verdict(envelope_orders)] if envelope_orders else []),
        ],
        "lisflood_fp8": beside_lisflood,
        "checks": checks,
        "passed": checks["passed"],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("correctness", "performance")}, indent=2))
    for run in schemes:
        rows = [row for row in envelope if row["run"] == run]
        print(f"envelope of the packages, {run}: {band_counts(rows)}")
        print("\n".join(format_band_rows(rows)))
    print("\n".join(format_checks(checks)))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
