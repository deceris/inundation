"""EA Test 5 benchmark: valley flooding.

Runs Test 5 of the UK Environment Agency's "Benchmarking the latest generation of 2D
hydraulic modelling packages" (Néelz and Pender, 2013) from the published May-2010
dataset: a dam-failure wave down a real valley about 0.8 km wide and 17 km long, slope
about 0.01 at the top easing to 0.001. The inflow rises to 3 000 m³/s within ten minutes
and falls to zero at minute 100 (9.45 million m³). Dry bed, closed boundaries, Manning's
n 0.04, a 50 m grid over the 19 km² modelled area, run to 30 hours.

The published archive holds inputs only. The gates use what the report states in words
for the full shallow-water packages: a travel time of almost 3 hours to point 5 with the
packages within about 30 minutes, and peak speeds of 1.5 to 2.2 m/s at point 4 and 1.2
to 1.6 m/s at point 7.

The published inflow line lies 16 m inside the modelled area, not on its edge, so the
discharge enters as volume sources on the cells along the line, as in Test 2.

Run::

    .venv/bin/python -m inundation.bench.valley_flooding
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from inundation.bench.common import (
    add_flux_argument,
    closer_to_range,
    closer_to_target,
    comparison_row,
    comparison_verdict,
    hash_array,
    load_ascii_grid,
    nearest_cell_indices,
    parse_schemes,
    resample_snapshots_uniform,
    save_depth_gif,
    second_order,
    write_mesh_parquet,
)
from inundation.workflow import PointSource, SimulationPhase, SWEWorkflow, WorkflowConfig

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

DEFAULT_DATASET_DIR = (
    Path(__file__).resolve().parents[2] / "benchmark_assets" / "Test5 dataset 2010"
)
DEM_FILENAME = "Test5DEM.asc"
BC_FILENAME = "Test5BC.csv"
GAUGES_FILENAME = "Test5output.csv"
AREA_FILENAME = "Test5ActiveArea_region.shp"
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
# The report: almost 3 h to point 5, the packages within about 30 min of each other.
POINT_5_ARRIVAL_H = (2.5, 3.5)
REPORT_POINT_5_ARRIVAL_H = 3.0
# The report's ranges of peak speed for the full shallow-water packages.
REPORT_PEAK_SPEED_MS = {4: (1.5, 2.2), 7: (1.2, 1.6)}
# The report's ranges for the full shallow-water packages, widened by a tenth.
PEAK_SPEED_MS = {4: (1.5 / 1.1, 2.2 * 1.1), 7: (1.2 / 1.1, 1.6 * 1.1)}
# Closed boundaries and a dry start: all the inflow is still there at the end.
GATE_VOLUME_REL = 1e-6
# At 30 h the pond at the bottom of the valley, where point 5 lies, is at rest. Higher
# up a few cells still drain from one hollow to the next; the largest speed among cells
# deeper than REST_DEPTH is reported and not gated.
REST_DEPTH_M = 0.1
GATE_POND_SPEED_MS = 0.01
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


def evaluate(run: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """One row per output point and one for the run, with the reasons for any failure."""
    times = run["times_s"]
    reasons: list[str] = []
    rows: list[dict[str, Any]] = []
    for k in range(run["depth_m"].shape[1]):
        point = k + 1
        arrival = first_arrival_h(times, run["depth_m"][:, k])
        peak_speed = float(run["speed_ms"][:, k].max())
        own: list[str] = []
        if point == 5 and not POINT_5_ARRIVAL_H[0] <= arrival <= POINT_5_ARRIVAL_H[1]:
            own.append(f"point 5 arrival at {arrival:.2f} h")
        if point in PEAK_SPEED_MS:
            low, high = PEAK_SPEED_MS[point]
            if not low <= peak_speed <= high:
                own.append(f"point {point} peak speed {peak_speed:.2f} m/s")
        reasons += own
        rows.append(
            {
                "case": f"point {point}",
                "arrival_h": arrival,
                "peak_level_m": float(run["level_m"][:, k].max()),
                "peak_depth_m": float(run["depth_m"][:, k].max()),
                "peak_speed_ms": peak_speed,
                "final_level_m": float(run["level_m"][-1, k]),
                "final_depth_m": float(run["depth_m"][-1, k]),
                "passed": not own,
            }
        )
    volume_rel = abs(run["volume_final_m3"] - run["volume_injected_m3"]) / run["volume_injected_m3"]
    own = []
    if volume_rel >= GATE_VOLUME_REL:
        own.append(f"volume_rel {volume_rel:.2e}")
    if abs(run["volume_injected_m3"] - INFLOW_VOLUME_M3) > 1e-6 * INFLOW_VOLUME_M3:
        own.append(
            f"injected {run['volume_injected_m3']:.0f} m3, the table holds {INFLOW_VOLUME_M3:.0f}"
        )
    pond_speed = float(run["speed_ms"][-1, 4])
    if pond_speed >= GATE_POND_SPEED_MS:
        own.append(f"pond speed at point 5 {pond_speed:.3f} m/s")
    if not run["finite"] or run["h_min_m"] < 0.0:
        own.append("depth not finite or negative")
    reasons += own
    rows.append(
        {
            "case": "run",
            "cells": run["cells"],
            "area_km2": run["area_km2"],
            "volume_injected_m3": run["volume_injected_m3"],
            "volume_final_m3": run["volume_final_m3"],
            "volume_rel": volume_rel,
            "clamp_m3": run["clamp_m3"],
            "pond_speed_ms": pond_speed,
            "largest_speed_at_end_ms": run["rest_speed_ms"],
            "passed": not own,
        }
    )
    return rows, reasons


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
    reasons: list[str] = []
    shown: list[dict[str, Any]] = []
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
        rows, own = evaluate(first)
        identical = len({run["hash"] for run in runs}) == 1
        if len(runs) > 1 and not identical:
            own.append("repeat runs differ")
        rows.append(
            {
                "case": "repeat runs",
                "runs": len(runs),
                "bit_identical": identical,
                "passed": identical,
            }
        )
        for row in rows:
            row["case"] = f"{scheme}: {row['case']}"
        correctness += rows
        reasons += [f"{scheme}: {reason}" for reason in own]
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
    summary = {
        "gates": {
            "GATE_VOLUME_REL": GATE_VOLUME_REL,
            "POINT_5_ARRIVAL_H": list(POINT_5_ARRIVAL_H),
            "PEAK_SPEED_POINT_4_MS": list(PEAK_SPEED_MS[4]),
            "PEAK_SPEED_POINT_7_MS": list(PEAK_SPEED_MS[7]),
            "GATE_POND_SPEED_MS": GATE_POND_SPEED_MS,
        },
        "correctness": correctness,
        "performance": performance,
        "comparison": compare_orders(correctness, second_order(schemes)),
        "fail_reasons": reasons,
        "passed": not reasons,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
