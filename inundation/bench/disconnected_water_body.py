"""EA Test 1 benchmark: flooding a disconnected water body.

Runs Test 1 of the UK Environment Agency's "Benchmarking the latest generation of 2D
hydraulic modelling packages" (Néelz and Pender, 2013) from the published May-2010
dataset (``benchmark_assets/Test1 dataset 2010``): a 700 m by 100 m sloping floodplain
with one depression, a water level applied along the whole left-hand side (9.7 m, raised
to 10.35 m, held, lowered back), still water at 9.7 m to start, Manning's n 0.03, a 10 m
grid, run to 20 hours.

The water rises over the sill at x = 300 m, fills the depression until the surface is
level at 10.35 m, and stays behind at the level of the sill when the boundary falls. The
report's expected outcome is a peak of about 10.35 m and a final level of about 10.25 m
at both output points, with packages up to 0.01 m above it.

The checks (``run_checks``; the rule is
docs/implementation/72-checks-and-explanations/plan.md) use the sill of the bed the run
sees (``depression_basin`` on the 10 m bed), not the report's rounded figure. Every run:
finite, no negative depth, the balance through the open side, no water from the
positivity clamp, identical repeats when more than one run was made. Against the
report: the peak and the final level at both points, the pond level, and the bed's sill
against the report's figure. The limits are those of the plan of effort 38.

Run::

    .venv/bin/python -m inundation.bench.disconnected_water_body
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
    CheckItem,
    add_flux_argument,
    block_average_grid,
    build_channel_mesh,
    check_limit,
    check_near,
    check_range,
    check_true,
    checks_summary,
    closer_to_target,
    comparison_row,
    comparison_verdict,
    depression_basin,
    format_checks,
    hash_array,
    health_checks,
    load_ascii_grid,
    nearest_cell_indices,
    order_suffix,
    parse_schemes,
    resample_snapshots_uniform,
    save_depth_gif,
    save_line_plot,
    save_profile_gif,
    second_order,
    write_mesh_parquet,
)
from inundation.workflow import (
    OpenBoundary,
    SimulationPhase,
    Stage,
    SWEWorkflow,
    WorkflowConfig,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

DEFAULT_DATASET_DIR = (
    Path(__file__).resolve().parents[2] / "benchmark_assets" / "Test1 dataset 2010"
)
DEM_FILENAME = "test1DEM.asc"
BC_FILENAME = "Test1BC.csv"
GAUGES_FILENAME = "Test1output.csv"

# The modelled area per the specification; the raster carries a 20 m apron beyond it.
DOMAIN_LENGTH_M = 700.0
DOMAIN_WIDTH_M = 100.0
DX_DEFAULT_M = 10.0
MANNING_N = 0.03
INITIAL_LEVEL_M = 9.7
T_END_S = 20.0 * 3600.0
OUTPUT_INTERVAL_S = 60.0
# The level table is piecewise linear with whole-minute breakpoints; a ramp is applied
# as phases of this length at the mid-phase level.
RAMP_PHASE_S = 60.0
BOUNDARY_NAME = "left"

# The report: a peak of about 10.35 m and a final level of about 10.25 m at both points,
# packages up to 0.01 m above the latter.
PEAK_LEVEL_M = 10.35
REPORT_FINAL_LEVEL_M = 10.25
GATE_PEAK_LEVEL_M = 0.01
GATE_FINAL_ABOVE_SILL_M = 0.01
GATE_FINAL_BELOW_SILL_M = 0.005
GATE_POND_LEVEL_M = 0.002
# The 10 m bed's sill against the report's figure: the crest is rounded over one cell.
GATE_SILL_AGAINST_REPORT_M = 0.005
GATE_BALANCE_REL = 1e-6
# A point counts as wet above this depth; below it the level is the bed's, not water's.
WET_DEPTH_M = 1e-3
BENCHMARK = "disconnected_water_body"
PLAN_38 = "the plan of effort 38 (docs/implementation/38-disconnected-water-body)"
GIF_FRAMES = 160
# Deepest water in the run: the pond's floor at 9.75 m under a level of 10.35 m.
GIF_VMAX_M = 0.6


@dataclass(frozen=True)
class Case:
    """The mesh the run sees: bed per cell, row-major from the south-west corner."""

    nx: int
    ny: int
    dx_m: float
    bed: NDArray[np.float64]  # (ny, nx)

    @property
    def cell_area_m2(self) -> float:
        return self.dx_m * (DOMAIN_WIDTH_M / self.ny)


def load_level_table(path: Path) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The published boundary table as (seconds, level in metres)."""
    table = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    return table[:, 0] * 60.0, table[:, 1]


def level_phases(
    times_s: NDArray[np.float64], levels_m: NDArray[np.float64], t_end_s: float
) -> list[tuple[float, float]]:
    """The table as (duration, level) phases: one per constant stretch, 60 s on a ramp."""
    phases: list[tuple[float, float]] = []
    for t0, t1, l0, l1 in zip(times_s[:-1], times_s[1:], levels_m[:-1], levels_m[1:], strict=True):
        start, stop = float(t0), min(float(t1), t_end_s)
        if stop <= start:
            continue
        if l0 == l1:
            phases.append((stop - start, float(l0)))
            continue
        count = round((stop - start) / RAMP_PHASE_S)
        if abs(count * RAMP_PHASE_S - (stop - start)) > 1e-9:
            raise ValueError(f"ramp from {start} s to {stop} s is not whole phases")
        for k in range(count):
            mid = start + (k + 0.5) * RAMP_PHASE_S
            phases.append((RAMP_PHASE_S, float(np.interp(mid, times_s, levels_m))))
    return phases


def build_case(dataset_dir: Path, dx_m: float) -> Case:
    nx = round(DOMAIN_LENGTH_M / dx_m)
    ny = round(DOMAIN_WIDTH_M / dx_m)
    grid = load_ascii_grid(dataset_dir / DEM_FILENAME)
    bed = block_average_grid(
        grid,
        x_edges=np.linspace(0.0, DOMAIN_LENGTH_M, nx + 1),
        y_edges=np.linspace(0.0, DOMAIN_WIDTH_M, ny + 1),
    )
    return Case(nx, ny, dx_m, bed)


def load_points(path: Path) -> NDArray[np.float64]:
    return np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)[:, 1:3]


def run_case(
    case: Case,
    dataset_dir: Path,
    work_dir: Path,
    *,
    t_end_s: float,
    cfl: float | None = None,
    scheme: str = "fv1_heun",
    flux: str = "hllc",
) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    mesh_path = work_dir / f"test1-{case.nx}x{case.ny}.parquet"
    verts, quads = build_channel_mesh(case.nx, case.ny, DOMAIN_LENGTH_M, DOMAIN_WIDTH_M)
    bed_flat = case.bed.reshape(-1)
    write_mesh_parquet(mesh_path, verts, quads, bed_flat.astype(np.float32))

    depth0 = np.maximum(INITIAL_LEVEL_M - bed_flat, 0.0).astype(np.float32)
    zeros = np.zeros_like(depth0)
    times_s, levels_m = load_level_table(dataset_dir / BC_FILENAME)
    schedule = level_phases(times_s, levels_m, t_end_s)
    phases = [SimulationPhase(d, [], {BOUNDARY_NAME: Stage(level)}) for d, level in schedule]

    workflow = SWEWorkflow(
        WorkflowConfig(
            mesh_source=str(mesh_path),
            # A synthetic mesh: pavé never judged it.
            allow_unverified_mesh=True,
            manning_n=MANNING_N,
            output_interval_s=OUTPUT_INTERVAL_S,
            dt_max=5.0,
            cfl_interval=1,
            cfl=cfl,
            scheme=scheme,
            flux=flux,
            progress=False,
            track_clamp_mass=True,
            open_boundaries=[
                OpenBoundary(BOUNDARY_NAME, [(0.0, 0.0), (0.0, DOMAIN_WIDTH_M)], 0.25 * case.dx_m)
            ],
            initial_state_source={"h": depth0, "hu": zeros, "hv": zeros},
            initial_state_order="original",
        )
    )
    workflow.prepare()
    start = time.perf_counter()
    result = workflow.run(phases)
    wall_s = time.perf_counter() - start
    geom = workflow.geom
    if geom is None:
        raise RuntimeError("workflow lost its geometry")

    points = load_points(dataset_dir / GAUGES_FILENAME)
    centroid = geom.world_centroid
    cells = nearest_cell_indices(centroid[:, 0], centroid[:, 1], points)
    bed_solver = np.asarray(geom.zb, dtype=np.float64)
    times = np.asarray(result.snap_times, dtype=np.float64)
    depth = np.stack([snap[cells] for snap in result.snapshots]).astype(np.float64)
    level = np.where(depth > WET_DEPTH_M, bed_solver[cells] + depth, np.nan)

    moved = result.boundary_volumes_m3[BOUNDARY_NAME][-1]
    out_m3, in_m3 = float(moved[0]), float(moved[1])
    initial_m3 = float(depth0.astype(np.float64).sum() * case.cell_area_m2)
    residual = initial_m3 + in_m3 - out_m3 - result.volume_final_m3
    return {
        "times_s": times,
        "level_m": level,
        "point_bed_m": bed_solver[cells],
        "h_final": result.h_final,
        "workflow": workflow,
        "snapshots": result.snapshots,
        "volume_initial_m3": initial_m3,
        "volume_in_m3": in_m3,
        "volume_out_m3": out_m3,
        "volume_final_m3": result.volume_final_m3,
        "balance_rel": abs(residual) / max(in_m3, 1e-30),
        "clamp_m3": float(result.clamp_mass_m3 or 0.0),
        "steps": result.steps_total,
        "wall_s": wall_s,
    }


def evaluate(case: Case, run: dict[str, Any], points: NDArray[np.float64]) -> dict[str, Any]:
    """The numbers of one run against the sill of its bed; ``run_checks`` judges them."""
    level = run["level_m"]
    peak = np.nanmax(level, axis=0)
    final = level[-1]
    sills: list[float] = []
    capacities: list[float] = []
    for x, y in points:
        cell = (int(y // (DOMAIN_WIDTH_M / case.ny)), int(x // case.dx_m))
        sill, _pool, capacity = depression_basin(case.bed, cell, cell_area=case.cell_area_m2)
        sills.append(sill)
        capacities.append(capacity)
    sill = sills[0]
    h_final = np.asarray(run["h_final"], dtype=np.float64)

    correctness: list[dict[str, Any]] = [
        {
            "case": f"point {k + 1}",
            "peak_level_m": float(peak[k]),
            "peak_minus_boundary_m": float(peak[k] - PEAK_LEVEL_M),
            "final_level_m": float(final[k]),
            "final_above_sill_m": float(final[k] - sill),
        }
        for k in range(points.shape[0])
    ]
    correctness.append(
        {
            "case": "run",
            "sill_m": sill,
            "sill_spread_m": float(max(sills) - min(sills)),
            "pond_capacity_m3": capacities[0],
            "volume_in_m3": run["volume_in_m3"],
            "volume_out_m3": run["volume_out_m3"],
            "volume_final_m3": run["volume_final_m3"],
            "balance_rel": run["balance_rel"],
            "clamp_m3": run["clamp_m3"],
            "finite": bool(np.isfinite(h_final).all()),
            "min_depth_m": float(h_final.min()),
        }
    )
    return {
        "nx": case.nx,
        "ny": case.ny,
        "dx_m": case.dx_m,
        "gates": {
            "GATE_PEAK_LEVEL_M": GATE_PEAK_LEVEL_M,
            "GATE_FINAL_ABOVE_SILL_M": GATE_FINAL_ABOVE_SILL_M,
            "GATE_FINAL_BELOW_SILL_M": GATE_FINAL_BELOW_SILL_M,
            "GATE_POND_LEVEL_M": GATE_POND_LEVEL_M,
            "GATE_SILL_AGAINST_REPORT_M": GATE_SILL_AGAINST_REPORT_M,
            "GATE_BALANCE_REL": GATE_BALANCE_REL,
        },
        "correctness": correctness,
        "performance": [
            {
                "solver_impl": "gpu_resident_batch",
                "cells": case.nx * case.ny,
                "steps": run["steps"],
                "wall_s": run["wall_s"],
            }
        ],
        "sill_m": sill,
    }


def run_checks(
    scheme: str,
    correctness: Sequence[Mapping[str, Any]],
    *,
    repeats: int = 1,
    repeats_identical: bool | None = None,
) -> list[CheckItem]:
    """Every check of one run, from ``evaluate``'s rows (before the scheme prefix). No solver."""
    run = "test1" + order_suffix(scheme)
    by_case = {str(row["case"]): row for row in correctness}
    whole = by_case["run"]
    sill = float(whole["sill_m"])
    items: list[CheckItem] = health_checks(
        run,
        finite=bool(whole["finite"]),
        min_depth_m=float(whole["min_depth_m"]),
        repeats=repeats,
        repeats_identical=repeats_identical,
        volume_error=float(whole["balance_rel"]),
        volume_limit=GATE_BALANCE_REL,
        volume_basis="1e-6 of the volume that came in: the stored change equals what "
        f"crossed the open side ({PLAN_38})",
    )
    items.append(
        check_range(
            f"{run}/health/clamp_m3",
            "water added by the positivity clamp",
            float(whole["clamp_m3"]),
            0.0,
            0.0,
            basis="the clamp may create no water",
            run=run,
            unit="m3",
            kind="health",
        )
    )
    items.append(
        check_true(
            f"{run}/one_sill",
            "both output points drain over the same sill of the bed",
            float(whole["sill_spread_m"]) <= 1e-12,
            basis="the two points lie in the one depression of the test",
            run=run,
        )
    )
    items.append(
        check_near(
            f"{run}/sill_m",
            "sill of the 10 m bed",
            sill,
            REPORT_FINAL_LEVEL_M,
            GATE_SILL_AGAINST_REPORT_M,
            basis=f"0.005 m around the report's 10.25 m: the crest is rounded over one "
            f"cell of the 10 m bed ({PLAN_38})",
            run=run,
            unit="m",
            reference_name="Néelz and Pender (2013)",
        )
    )
    points = sorted(name for name in by_case if name.startswith("point "))
    for name in points:
        row = by_case[name]
        label = name.replace(" ", "_")
        items.append(
            check_near(
                f"{run}/{label}/peak_level_m",
                f"{name}: peak level",
                float(row["peak_level_m"]),
                PEAK_LEVEL_M,
                GATE_PEAK_LEVEL_M,
                basis="0.01 m around 10.35 m, the level the boundary holds and the peak "
                f"the report expects at both points ({PLAN_38})",
                run=run,
                unit="m",
                reference_name="Néelz and Pender (2013)",
            )
        )
        items.append(
            check_range(
                f"{run}/{label}/final_above_sill_m",
                f"{name}: final level above the sill",
                float(row["final_above_sill_m"]),
                -GATE_FINAL_BELOW_SILL_M,
                GATE_FINAL_ABOVE_SILL_M,
                basis="0.01 m above: the report's packages end up to 0.01 m above the sill "
                "level; 0.005 m below: water at rest behind a sill does not fall below it "
                f"({PLAN_38})",
                run=run,
                unit="m",
                reference=0.0,
                reference_name="the sill of the bed the run sees",
            )
        )
    if len(points) >= 2:
        finals = [float(by_case[name]["final_level_m"]) for name in points]
        items.append(
            check_limit(
                f"{run}/pond_level_spread_m",
                "difference of the final level between the output points",
                max(finals) - min(finals),
                GATE_POND_LEVEL_M,
                basis=f"0.002 m: water at rest stands level ({PLAN_38})",
                run=run,
                unit="m",
            )
        )
    return items


def compare_orders(
    correctness: Sequence[dict[str, Any]], scheme: str = "muscl_heun"
) -> list[dict[str, Any]]:
    """First order against second order on what the test has a target for."""
    by_case = {row["case"]: row for row in correctness}
    rows: list[dict[str, Any]] = []
    for point in (1, 2):
        first = by_case.get(f"fv1_heun: point {point}")
        second = by_case.get(f"{scheme}: point {point}")
        if first is None or second is None:
            return []
        for key, name, reference in (
            ("final_above_sill_m", "final level above the sill", "0 (the sill of the bed)"),
            ("peak_minus_boundary_m", "peak level above the boundary's", "0 (10.35 m)"),
        ):
            rows.append(
                comparison_row(
                    f"point {point}, {name} [m]",
                    reference,
                    first[key],
                    second[key],
                    closer_to_target(first[key], second[key], 0.0, tie=5e-4),
                )
            )
    return [*rows, comparison_verdict(rows)]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument(
        "--output-dir", type=Path, default=Path(".tmp/disconnected-water-body-bench")
    )
    parser.add_argument("--dx", type=float, default=DX_DEFAULT_M, help="grid size in metres")
    parser.add_argument("--t-end", type=float, default=T_END_S)
    parser.add_argument("--repeats", type=int, default=2, help="2 or more checks repeat runs")
    parser.add_argument("--warmup", type=int, default=0, help="untimed runs before the first")
    parser.add_argument("--cfl", type=float, default=None)
    parser.add_argument("--schemes", default="fv1_heun,muscl_heun")
    add_flux_argument(parser)
    parser.add_argument("--gif", action="store_true", help="depth map and profile animations")
    parser.add_argument("--gif-frames", type=int, default=GIF_FRAMES)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    schemes = parse_schemes(args.schemes)
    case = build_case(args.dataset_dir, args.dx)
    points = load_points(args.dataset_dir / GAUGES_FILENAME)
    summary: dict[str, Any] = {"correctness": [], "performance": []}
    items: list[CheckItem] = []
    series: list[NDArray[np.float64]] = []
    labels: list[str] = []
    times: list[float] = []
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
        one = evaluate(case, runs[0], points)
        # One run says nothing about repeats: None, and the check list says so.
        identical = (
            len({hash_array(run["h_final"]) for run in runs}) == 1 if len(runs) > 1 else None
        )
        items += run_checks(
            scheme, one["correctness"], repeats=len(runs), repeats_identical=identical
        )
        one["correctness"].append(
            {"case": "repeat runs", "runs": len(runs), "bit_identical": identical}
        )
        for row in one["correctness"]:
            row["case"] = f"{scheme}: {row['case']}"
        for row in one["performance"]:
            row["case"] = scheme
        summary["correctness"] += one["correctness"]
        summary["performance"] += one["performance"]
        for key in ("nx", "ny", "dx_m", "gates", "sill_m"):
            summary[key] = one[key]
        times = list(runs[0]["times_s"])
        for k in range(points.shape[0]):
            series.append(runs[0]["level_m"][:, k])
            labels.append(f"point {k + 1}, {scheme}")
        if args.gif:
            frames, frame_times = resample_snapshots_uniform(
                runs[0]["snapshots"], times, args.gif_frames
            )
            save_depth_gif(
                runs[0]["workflow"],
                frames,
                frame_times,
                args.output_dir / f"test1-{scheme}-depth-2d.gif",
                vmax=GIF_VMAX_M,
                title_prefix=f"EA Test 1, {scheme} — ",
            )
            save_profile_gif(
                runs[0]["workflow"],
                frames,
                frame_times,
                args.output_dir / f"test1-{scheme}-profile.gif",
                vmax=GIF_VMAX_M,
                title_prefix=f"EA Test 1, {scheme} — ",
            )
    checks = checks_summary(BENCHMARK, items)
    summary["passed"] = checks["passed"]
    summary["checks"] = checks
    summary["comparison"] = compare_orders(summary["correctness"], second_order(schemes))
    save_line_plot(
        times,
        series,
        labels,
        args.output_dir / "levels.png",
        ylabel="Water level [m]",
        title="EA Test 1: level in the depression",
        annotation=str(summary["sill_m"]),
    )
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n".join(format_checks(checks)))
    print(f"RESULT: {'PASS' if checks['passed'] else 'FAIL'}")
    return 0 if checks["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
