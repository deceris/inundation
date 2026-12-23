"""EA Tests 6A and 6B benchmark: dam break past a building.

Runs Tests 6A and 6B of the UK Environment Agency's "Benchmarking the latest generation
of 2D hydraulic modelling packages" (Néelz and Pender, 2013) from the published May-2010
dataset (``benchmark_assets/Test6 dataset 2010``). The case is the isolated-building
experiment of Soares-Frazão and Zech (2002): a reservoir behind a dam with a 1 m opening,
a flume 99 m long and 3.6 m wide with sloping banks, and one building set at an angle
3.4 m below the dam. 6A has the laboratory's dimensions; 6B is the same 20 times larger.

The published archive holds inputs only, and the laboratory series are not available as
numbers. The comparison values in this file were read from Figure 4.25 of the report, at
the gauge above the dam (G6) where every package and the measurements lie within a band
of about 0.01 m, and at the gauge behind the building (G5) for the arrival of the front
and its peak. They carry a reading error of about 0.005 m.

Run::

    .venv/bin/python -m inundation.bench.dambreak_building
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
    build_channel_mesh,
    closer_to_range,
    closer_to_target,
    comparison_row,
    comparison_verdict,
    hash_array,
    load_ascii_grid,
    nearest_cell_indices,
    parse_schemes,
    second_order,
    write_mesh_parquet,
)
from inundation.workflow import SimulationPhase, SWEWorkflow, WorkflowConfig

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

DEFAULT_DATASET_DIR = (
    Path(__file__).resolve().parents[2] / "benchmark_assets" / "Test6 dataset 2010"
)
# The model grid is two raster pixels wide in both tests (0.05 m to 0.1 m, 1 m to 2 m).
BLOCK = 2
# A raster pixel above this is wall, dam or building (10 m in the raster, with
# interpolated values down to 0.4 m on their edges); the banks reach 0.16 m.
WALL_PIXEL_M = 0.3
GAUGE_NAMES = ("G1", "G2", "G3", "G4", "G5", "G6")


@dataclass(frozen=True)
class Variant:
    """One of the two tests: the laboratory's size, or 20 times larger."""

    name: str
    dem: str
    gauges: str
    scale: float
    manning_n: float
    t_end_s: float
    output_s: float

    @property
    def level_up_m(self) -> float:
        return 0.4 * self.scale

    @property
    def level_down_m(self) -> float:
        return 0.02 * self.scale


VARIANTS = {
    "6A": Variant("6A", "Test6ADEM.asc", "Test6Aoutput.csv", 1.0, 0.01, 120.0, 0.1),
    "6B": Variant("6B", "Test6BDEM.asc", "Test6Boutput.csv", 20.0, 0.05, 1800.0, 1.0),
}

# Level at G6 in Test 6A, read from Figure 4.25 of the report: (time [s], level [m]).
G6_FIGURE_6A = (
    (5.0, 0.353),
    (12.0, 0.275),
    (22.0, 0.210),
    (30.0, 0.165),
    (40.0, 0.125),
    (50.0, 0.105),
    (60.0, 0.092),
)
# The packages' band at G6 (about 0.01 m), the reading error and the plot's line width.
GATE_G6_LEVEL_M = 0.02
# G5, behind the building, in Test 6A: the front arrives between these times, and the
# first peak lies between these levels, for every package and the measurements.
G5_ARRIVAL_S = (3.0, 5.0)
G5_PEAK_LEVEL_M = (0.08, 0.125)
G5_PEAK_WINDOW_S = 10.0
# The front has arrived when the level stands this far above the still water below the dam.
ARRIVAL_RISE_M = 0.01
# Closed walls and no source: the volume does not change.
GATE_VOLUME_REL = 1e-6
# Laboratory levels at three gauges of Test 6A, read from the report's figure (see the
# README beside the files): scored as a root-mean-square difference, not gated.
LABORATORY_DIR = "digitised"
LABORATORY_GAUGES = ("G2", "G4", "G5")
WET_DEPTH_M = 1e-4
GIF_FRAMES = 150
# The stretch of the flume shown in the animation, in laboratory metres.
GIF_X_RANGE_M = (-8.0, 14.0)
GIF_SECONDS = 30.0


@dataclass(frozen=True)
class Case:
    """The mesh of one test: bed per kept cell and where each kept cell sits in the grid."""

    variant: Variant
    dx_m: float
    x0_m: float
    y0_m: float
    nx: int
    ny: int
    bed: NDArray[np.float64]  # (ny, nx), NaN where the cell is wall
    points: NDArray[np.float64]  # (6, 2)

    @property
    def open_cells(self) -> NDArray[np.bool_]:
        return np.isfinite(self.bed)


def block_bed(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Raster pixels to model cells: NaN for a wall cell, else the mean of its open pixels.

    A cell is wall when half or more of its pixels are.
    """
    ny, nx = z.shape[0] // BLOCK, z.shape[1] // BLOCK
    blocks = z[: ny * BLOCK, : nx * BLOCK].reshape(ny, BLOCK, nx, BLOCK)
    is_wall = blocks > WALL_PIXEL_M
    open_count = (~is_wall).sum(axis=(1, 3))
    total = np.where(is_wall, 0.0, blocks).sum(axis=(1, 3))
    bed = np.full((ny, nx), np.nan)
    keep = open_count > BLOCK * BLOCK // 2
    bed[keep] = total[keep] / open_count[keep]
    return bed


def build_case(dataset_dir: Path, variant: Variant) -> Case:
    grid = load_ascii_grid(dataset_dir / variant.dem)
    bed = block_bed(grid.z)
    points = np.loadtxt(
        dataset_dir / variant.gauges, delimiter=",", skiprows=1, usecols=(1, 2), dtype=np.float64
    )
    return Case(
        variant=variant,
        dx_m=grid.cellsize * BLOCK,
        x0_m=float(grid.x[0] - 0.5 * grid.cellsize),
        y0_m=float(grid.y[0] - 0.5 * grid.cellsize),
        nx=bed.shape[1],
        ny=bed.shape[0],
        bed=bed,
        points=points,
    )


def load_laboratory(dataset_dir: Path) -> dict[str, NDArray[np.float64]]:
    """Digitised laboratory levels per gauge: columns time, level, 10th and 90th percentile.

    Empty when the files are not there.
    """
    series: dict[str, NDArray[np.float64]] = {}
    for gauge in LABORATORY_GAUGES:
        path = dataset_dir / LABORATORY_DIR / f"ucl_{gauge}.csv"
        if path.exists():
            series[gauge] = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(0, 1, 2, 3))
    return series


def laboratory_rms(
    times_s: NDArray[np.float64], level_m: NDArray[np.float64], laboratory: NDArray[np.float64]
) -> float:
    """Root-mean-square difference between a run's level and the laboratory's, over its bins."""
    model = np.interp(laboratory[:, 0], times_s, level_m)
    return float(np.sqrt(np.mean((model - laboratory[:, 1]) ** 2)))


def initial_depth(case: Case) -> NDArray[np.float64]:
    """Still water at the upper level for x < 0 and at the lower level beyond, (ny, nx)."""
    x = case.x0_m + (np.arange(case.nx) + 0.5) * case.dx_m
    level = np.where(x < 0.0, case.variant.level_up_m, case.variant.level_down_m)[None, :]
    return np.where(case.open_cells, np.maximum(level - np.nan_to_num(case.bed), 0.0), 0.0)


def first_arrival(
    times_s: NDArray[np.float64], level_m: NDArray[np.float64], still_m: float
) -> float:
    """The first output time the level stands ARRIVAL_RISE above the still water, else NaN."""
    risen = np.flatnonzero(level_m > still_m + ARRIVAL_RISE_M)
    return float(times_s[risen[0]]) if risen.size else float("nan")


def run_case(
    case: Case, work_dir: Path, *, scheme: str, flux: str, cfl: float | None, keep_frames: bool
) -> dict[str, Any]:
    variant = case.variant
    work_dir.mkdir(parents=True, exist_ok=True)
    mesh_path = work_dir / f"test{variant.name}-{case.nx}x{case.ny}.parquet"
    verts, quads = build_channel_mesh(case.nx, case.ny, case.nx * case.dx_m, case.ny * case.dx_m)
    world = verts.astype(np.float64) + np.array([case.x0_m, case.y0_m])
    open_flat = case.open_cells.reshape(-1)
    write_mesh_parquet(
        mesh_path, world, quads[open_flat], case.bed.reshape(-1)[open_flat].astype(np.float32)
    )
    depth0 = initial_depth(case).reshape(-1)[open_flat].astype(np.float32)
    zeros = np.zeros_like(depth0)
    workflow = SWEWorkflow(
        WorkflowConfig(
            mesh_source=str(mesh_path),
            # A synthetic mesh: pavé never judged it.
            allow_unverified_mesh=True,
            manning_n=variant.manning_n,
            output_interval_s=variant.output_s,
            dt_max=variant.output_s,
            cfl_interval=1,
            cfl=cfl,
            progress=False,
            track_clamp_mass=True,
            capture_momentum_snapshots=True,
            scheme=scheme,
            flux=flux,
            initial_state_source={"h": depth0, "hu": zeros, "hv": zeros},
            initial_state_order="original",
        )
    )
    workflow.prepare()
    start = time.perf_counter()
    result = workflow.run([SimulationPhase(variant.t_end_s, [], {})])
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
    speed = np.where(depth > WET_DEPTH_M, np.hypot(hu, hv) / np.maximum(depth, WET_DEPTH_M), 0.0)
    volume0 = float(depth0.astype(np.float64).sum() * case.dx_m**2)

    frames: list[NDArray[np.float32]] = []
    frame_times: list[float] = []
    if keep_frames:
        col = np.floor((centroid[:, 0] - case.x0_m) / case.dx_m).astype(np.int64)
        row = np.floor((centroid[:, 1] - case.y0_m) / case.dx_m).astype(np.int64)
        shown = np.flatnonzero(times <= GIF_SECONDS * np.sqrt(variant.scale) + 1e-9)
        for k in shown[:: max(1, shown.size // GIF_FRAMES)]:
            image = np.full((case.ny, case.nx), np.nan, dtype=np.float32)
            image[row, col] = result.snapshots[int(k)]
            frames.append(image)
            frame_times.append(float(times[k]))

    h_final = np.asarray(result.h_final, dtype=np.float64)
    return {
        "variant": variant.name,
        "scheme": scheme,
        "cells": int(open_flat.sum()),
        "times_s": times,
        "level_m": bed[cells] + depth,
        "speed_ms": speed,
        "volume_initial_m3": volume0,
        "volume_final_m3": float((h_final * area).sum()),
        "clamp_m3": float(result.clamp_mass_m3 or 0.0),
        "h_min_m": float(h_final.min()),
        "finite": bool(np.isfinite(h_final).all()),
        "hash": hash_array(result.h_final),
        "steps": result.steps_total,
        "wall_s": wall_s,
        "frames": frames,
        "frame_times": frame_times,
    }


def evaluate(
    run: dict[str, Any], laboratory: Mapping[str, NDArray[np.float64]] | None = None
) -> dict[str, Any]:
    """One row of the correctness table for a run, with the reason for each failure."""
    times = run["times_s"]
    level = run["level_m"]
    volume_rel = abs(run["volume_final_m3"] - run["volume_initial_m3"]) / run["volume_initial_m3"]
    reasons: list[str] = []
    if volume_rel >= GATE_VOLUME_REL:
        reasons.append(f"volume_rel {volume_rel:.2e}")
    if not run["finite"] or run["h_min_m"] < 0.0:
        reasons.append("depth not finite or negative")
    row: dict[str, Any] = {
        "case": f"{run['variant']} {run['scheme']}",
        "cells": run["cells"],
        "volume_rel": volume_rel,
        "clamp_m3": run["clamp_m3"],
    }
    scale = VARIANTS[run["variant"]].scale
    still = VARIANTS[run["variant"]].level_down_m
    g5, g6 = GAUGE_NAMES.index("G5"), GAUGE_NAMES.index("G6")
    arrival = first_arrival(times, level[:, g5], still)
    early = times <= G5_PEAK_WINDOW_S * np.sqrt(scale)
    peak = float(level[early, g5].max())
    row["g5_arrival_s"] = arrival
    row["g5_peak_level_m"] = peak
    # Read at the laboratory's times and lengths: 6B is 6A under Froude scaling apart
    # from its rougher bed, so its figures are reported in the same units and not gated.
    g6_level = np.interp([t * np.sqrt(scale) for t, _ in G6_FIGURE_6A], times, level[:, g6]) / scale
    worst = float(np.abs(g6_level - np.array([v for _, v in G6_FIGURE_6A])).max())
    row["g6_level_error_max_m"] = worst
    if run["variant"] == "6A":
        if not worst <= GATE_G6_LEVEL_M:
            reasons.append(f"g6 level off the figure by {worst:.3f} m")
        if not G5_ARRIVAL_S[0] <= arrival <= G5_ARRIVAL_S[1]:
            reasons.append(f"g5 arrival at {arrival:.2f} s")
        if not G5_PEAK_LEVEL_M[0] <= peak <= G5_PEAK_LEVEL_M[1]:
            reasons.append(f"g5 peak level {peak:.3f} m")
    if run["variant"] == "6A" and laboratory:
        for gauge, series in laboratory.items():
            row[f"{gauge.lower()}_rms_m"] = laboratory_rms(
                times, level[:, GAUGE_NAMES.index(gauge)], series
            )
    row["fail_reasons"] = reasons
    row["passed"] = not reasons
    return row


def compare_orders(
    correctness: Sequence[dict[str, Any]], scheme: str = "muscl_heun"
) -> list[dict[str, Any]]:
    """First order against second order on the figures read from the report, per test."""
    by_case = {row["case"]: row for row in correctness}
    rows: list[dict[str, Any]] = []
    for name, variant in VARIANTS.items():
        first, second = by_case.get(f"{name} fv1_heun"), by_case.get(f"{name} {scheme}")
        if first is None or second is None:
            continue
        lab_time, lab_length = np.sqrt(variant.scale), variant.scale
        units = "" if name == "6A" else ", at laboratory scale"
        rows.append(
            comparison_row(
                f"{name}, largest error of the level at G6 [m]{units}",
                "0 (Figure 4.25)",
                first["g6_level_error_max_m"],
                second["g6_level_error_max_m"],
                closer_to_target(
                    first["g6_level_error_max_m"], second["g6_level_error_max_m"], 0.0, tie=1e-3
                ),
            )
        )
        for gauge in LABORATORY_GAUGES:
            key = f"{gauge.lower()}_rms_m"
            if key in first and key in second:
                rows.append(
                    comparison_row(
                        f"{name}, level at {gauge} against the laboratory, RMS [m]",
                        "0 (laboratory, read from Figure 4.25)",
                        first[key],
                        second[key],
                        closer_to_target(first[key], second[key], 0.0, tie=1e-3),
                    )
                )
        peaks = (first["g5_peak_level_m"] / lab_length, second["g5_peak_level_m"] / lab_length)
        rows.append(
            comparison_row(
                f"{name}, first peak at G5 [m]{units}",
                f"{G5_PEAK_LEVEL_M[0]} to {G5_PEAK_LEVEL_M[1]} (Figure 4.25)",
                peaks[0],
                peaks[1],
                closer_to_range(peaks[0], peaks[1], *G5_PEAK_LEVEL_M),
            )
        )
        arrivals = (first["g5_arrival_s"] / lab_time, second["g5_arrival_s"] / lab_time)
        rows.append(
            comparison_row(
                f"{name}, front at G5 [s]{units}",
                f"{G5_ARRIVAL_S[0]} to {G5_ARRIVAL_S[1]} (Figure 4.25)",
                arrivals[0],
                arrivals[1],
                closer_to_range(arrivals[0], arrivals[1], *G5_ARRIVAL_S),
            )
        )
    return [*rows, comparison_verdict(rows)] if rows else []


def _save_series(
    runs: Sequence[dict[str, Any]],
    variant: Variant,
    out_path: Path,
    laboratory: Mapping[str, NDArray[np.float64]],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt_any: Any = plt
    fig, axes = plt_any.subplots(3, 2, figsize=(12, 9), sharex=True)
    window = 60.0 * np.sqrt(variant.scale)
    for k, name in enumerate(GAUGE_NAMES):
        ax = axes[k // 2][k % 2]
        for run in runs:
            keep = run["times_s"] <= window
            ax.plot(run["times_s"][keep], run["level_m"][keep, k], label=run["scheme"])
        if name in laboratory and variant.name == "6A":
            lab = laboratory[name]
            ax.fill_between(
                lab[:, 0], lab[:, 2], lab[:, 3], color="0.8", label="laboratory, spread"
            )
            ax.plot(lab[:, 0], lab[:, 1], "k.", markersize=4, label="laboratory, median")
        if name == "G6":
            ax.plot(
                [t * np.sqrt(variant.scale) for t, _ in G6_FIGURE_6A],
                [v * variant.scale for _, v in G6_FIGURE_6A],
                "k+",
                markersize=10,
                label="report, Figure 4.25" + ("" if variant.name == "6A" else " (scaled)"),
            )
        ax.set_title(f"Test {variant.name}, {name}")
        ax.set_ylabel("Water level [m]")
        ax.grid(alpha=0.25)
        ax.legend()
    for ax in axes[-1]:
        ax.set_xlabel("Time [s]")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt_any.close(fig)


def _save_gif(run: dict[str, Any], case: Case, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.animation as manimation
    import matplotlib.pyplot as plt

    plt_any: Any = plt
    scale = case.variant.scale
    x = case.x0_m + np.arange(case.nx + 1) * case.dx_m
    cols = np.flatnonzero(
        (x[:-1] >= GIF_X_RANGE_M[0] * scale) & (x[1:] <= GIF_X_RANGE_M[1] * scale)
    )
    extent = (
        float(x[cols[0]]),
        float(x[cols[-1] + 1]),
        case.y0_m,
        case.y0_m + case.ny * case.dx_m,
    )
    fig, ax = plt_any.subplots(figsize=(12, 3.6))
    cmap: Any = plt_any.get_cmap("viridis").copy()
    cmap.set_bad("#444444")
    image = ax.imshow(
        run["frames"][0][:, cols],
        origin="lower",
        extent=extent,
        vmin=0.0,
        vmax=case.variant.level_up_m,
        cmap=cmap,
        aspect="equal",
    )
    fig.colorbar(image, ax=ax, label="Depth [m]", shrink=0.8)
    ax.plot(case.points[:, 0], case.points[:, 1], "r+")
    title = ax.set_title("")

    def draw(k: int) -> list[Any]:
        image.set_data(run["frames"][k][:, cols])
        title.set_text(
            f"EA Test {case.variant.name}, {run['scheme']}: t = {run['frame_times'][k]:.1f} s"
        )
        return [image, title]

    animation: Any = manimation.FuncAnimation(fig, draw, frames=len(run["frames"]), blit=False)
    animation.save(out_path, writer=manimation.PillowWriter(fps=12))
    plt_any.close(fig)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path(".tmp/dambreak-building-bench"))
    parser.add_argument("--variants", default="6A,6B", help="CSV of 6A, 6B")
    parser.add_argument("--schemes", default="fv1_heun,muscl_heun")
    add_flux_argument(parser)
    parser.add_argument("--repeats", type=int, default=2, help="2 or more checks repeat runs")
    parser.add_argument("--warmup", type=int, default=0, help="untimed runs before the first")
    parser.add_argument("--cfl", type=float, default=None)
    parser.add_argument("--gif", action="store_true", help="depth animation near the building")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    schemes = parse_schemes(args.schemes)
    correctness: list[dict[str, Any]] = []
    performance: list[dict[str, Any]] = []
    for name in [v.strip() for v in args.variants.split(",") if v.strip()]:
        variant = VARIANTS[name]
        case = build_case(args.dataset_dir, variant)
        laboratory = load_laboratory(args.dataset_dir) if name == "6A" else {}
        shown: list[dict[str, Any]] = []
        for scheme in schemes:
            hashes: list[str] = []
            first: dict[str, Any] | None = None
            for k in range(max(0, args.warmup) + max(1, args.repeats)):
                run = run_case(
                    case,
                    args.output_dir,
                    scheme=scheme,
                    flux=args.flux,
                    cfl=args.cfl,
                    keep_frames=args.gif and k == max(0, args.warmup),
                )
                if k < max(0, args.warmup):
                    continue
                hashes.append(run["hash"])
                if first is None:
                    first = run
            if first is None:
                raise RuntimeError("no run was made")
            row = evaluate(first, laboratory)
            row["repeat_runs_identical"] = len(set(hashes)) == 1
            if len(hashes) > 1 and len(set(hashes)) != 1:
                row["fail_reasons"].append("repeat runs differ")
                row["passed"] = False
            correctness.append(row)
            performance.append(
                {
                    "case": row["case"],
                    "solver_impl": "gpu_resident_batch",
                    "cells": first["cells"],
                    "steps": first["steps"],
                    "wall_s": first["wall_s"],
                }
            )
            if args.gif:
                _save_gif(first, case, args.output_dir / f"test{name}-{scheme}-depth.gif")
            first["frames"] = []
            shown.append(first)
        _save_series(shown, variant, args.output_dir / f"test{name}-levels.png", laboratory)

    summary = {
        "gates": {
            "GATE_VOLUME_REL": GATE_VOLUME_REL,
            "GATE_G6_LEVEL_M": GATE_G6_LEVEL_M,
            "G5_ARRIVAL_S": list(G5_ARRIVAL_S),
            "G5_PEAK_LEVEL_M": list(G5_PEAK_LEVEL_M),
        },
        "correctness": correctness,
        "performance": performance,
        "comparison": compare_orders(correctness, second_order(schemes)),
        "passed": all(row["passed"] for row in correctness),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
