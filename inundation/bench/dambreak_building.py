"""EA Tests 6A and 6B benchmark: dam break past a building.

Runs Tests 6A and 6B of the UK Environment Agency's "Benchmarking the latest generation
of 2D hydraulic modelling packages" (Néelz and Pender, 2013) from the published May-2010
dataset (``benchmark_assets/Test6 dataset 2010``). The case is the isolated-building
experiment of Soares-Frazão and Zech (2002): a reservoir behind a dam with a 1 m opening,
a flume 99 m long and 3.6 m wide with sloping banks, and one building set at an angle
3.4 m below the dam. 6A has the laboratory's dimensions; 6B is the same 20 times larger.

The published archive holds inputs only, and the laboratory's level series are not
available as numbers. For 6A the comparison values were read from Figure 4.25 of the
report, at the gauge above the dam (G6) where every package and the measurements lie
within a band of about 0.01 m, and at the gauge behind the building (G5) for the arrival
of the front and its peak. They carry a reading error of about 0.005 m.

Test 6B is not 6A under Froude scaling: its Manning's n is 0.05 against 6A's 0.01, where
similarity would need about 0.0165. So 6B is not held to the 6A figures but to the
envelope of the packages read from the report's own 6B figures (4.27, 4.28, 4.30 and
4.31; ``Test6Benvelope.csv``): levels and speeds at G2, G4, G5 and G6, and the largest
speed and depth along the two cross-sections.

Test 6A's speeds are held to the packages' envelope read from the report's Figure 4.26
(``Test6Aenvelope.csv``) and to the laboratory's measured velocities: u at G3, G4 and G5
from the IMPACT benchmark paper and the speed at G2 and G4 from Figure 4.26, in 2 s
windows (``ea6a_lab_velocity``). The measurements carry no licence;
``just benchmark-data ea-test6a-lab`` fetches the two documents they are read from.

Checks (``run_checks``; the rule is docs/implementation/72-checks-and-explanations/plan.md).
Every check passes or fails and a failed one fails the benchmark; the written explanation
of a known failure stands beside its check in the code and does not change the verdict.

- Every run of both tests, at each order: volume balance within 1e-6, depth finite and
  not negative, bit-identical repeat runs when more than one was made.
- 6A: the level at G6 within 0.02 m of the figure, the front at G5 between 3 and 5 s,
  its first peak between 0.08 and 0.125 m (first order fails, with its explanation), the
  four speeds of the packages' envelope, and for each measured series of u or speed the
  number of 2 s windows in which the run's mean lies outside the measured spread, which
  must be none (all eight fail at both orders; six carry an explanation at first order,
  eight at second order).
- 6B: the 21 values of the packages' envelope.

Shown as context, with the reason in the code: the measured sideways velocity v of 6A.
Without the fetched documents the laboratory part is listed as not checked.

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
    Explanation,
    NotChecked,
    add_flux_argument,
    band_check,
    band_comparison,
    band_counts,
    band_rows,
    band_value,
    build_channel_mesh,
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
    gif_dpi,
    grid_cells,
    hash_array,
    health_checks,
    load_ascii_grid,
    load_bands,
    nearest_cell_indices,
    parse_schemes,
    second_order,
    thin_frames,
    write_depth_gif,
    write_mesh_parquet,
)
from inundation.bench.ea6a_lab_velocity import (
    DATASET as LAB_DATASET,
)
from inundation.bench.ea6a_lab_velocity import (
    ensure_measured,
    gauge_of,
    load_measured,
    measured_bands,
)
from inundation.bench.external_data import MissingDataError
from inundation.workflow import SimulationPhase, SWEWorkflow, WorkflowConfig

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from inundation.bench.common import Band, CheckItem
    from inundation.bench.ea6a_lab_velocity import Measured

BENCHMARK = "dambreak_building"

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
WET_DEPTH_M = 1e-4
# The packages' envelope for Test 6B, read from the report's figures; see the file's header.
ENVELOPE_6B_FILENAME = "Test6Benvelope.csv"
# The packages' envelope of Test 6A's speeds at G2 and G4, read from Figure 4.26.
ENVELOPE_6A_FILENAME = "Test6Aenvelope.csv"
# The cross-sections of the report's Figure 4.29, in 6B's coordinates. The figure has no
# coordinates: these ends come from fitting its pixels to the six published gauges.
CROSS_SECTIONS_6B = {
    "XS1": ((-34.4, 3.1), (126.0, -17.9)),
    "XS2": ((55.8, 30.1), (122.7, -3.8)),
}
CROSS_SECTION_STEP_M = 1.0
# Along a cross-section, speed is taken where the water is at least this deep.
CROSS_SECTION_WET_DEPTH_M = 0.05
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


def cross_section_points(
    start: tuple[float, float], end: tuple[float, float], step_m: float
) -> NDArray[np.float64]:
    """Points every ``step_m`` (or a little less) from ``start`` to ``end``, both included."""
    length = float(np.hypot(end[0] - start[0], end[1] - start[1]))
    s = np.linspace(0.0, 1.0, max(2, int(np.ceil(length / step_m)) + 1))
    return np.column_stack([start[0] + s * (end[0] - start[0]), start[1] + s * (end[1] - start[1])])


def cross_section_peaks(
    depth: NDArray[np.float64], hu: NDArray[np.float64], hv: NDArray[np.float64], wet_m: float
) -> dict[str, float]:
    """The largest depth and speed over time and along a line, from (time, cell) arrays."""
    speed = np.where(depth >= wet_m, np.hypot(hu, hv) / np.maximum(depth, wet_m), 0.0)
    return {"xs_peak_depth_m": float(depth.max()), "xs_peak_speed_ms": float(speed.max())}


def envelope_values(run: Mapping[str, Any], bands: Sequence[Band]) -> list[float]:
    """A run's value for each band of an envelope or measurement, in the bands' order.

    A band's point is a gauge, a gauge and the document it was read from (``G4 IMPACT``),
    or a 6B cross-section.
    """
    values: list[float] = []
    for band in bands:
        if band.point in run["cross_sections"]:
            values.append(float(run["cross_sections"][band.point][band.quantity]))
            continue
        k = GAUGE_NAMES.index(gauge_of(band.point))
        values.append(
            band_value(
                band,
                run["times_s"],
                level=run["level_m"][:, k],
                speed=run["speed_ms"][:, k],
                u=run["u_ms"][:, k],
                v=run["v_ms"][:, k],
            )
        )
    return values


def lab_velocity_windows(bands: Sequence[Band], values: Sequence[float]) -> list[dict[str, Any]]:
    """One row per 2 s window of a measured series: the run's mean beside the measured band.

    ``outside`` is true when the mean lies outside the 10th to 90th percentile of the
    measured values widened by the reading error, or has no value.
    """
    rows: list[dict[str, Any]] = []
    for band, value in zip(bands, values, strict=True):
        low, high = band.widened
        finite = bool(np.isfinite(value))
        rows.append(
            {
                "point": band.point,
                "quantity": band.quantity,
                "window": band.window,
                "value": value if finite else None,
                "low": low,
                "high": high,
                "measured_median": band.reference,
                "minus_median": value - band.reference if finite else None,
                "outside": not (finite and low <= value <= high),
                "source": f"{band.figure}, {band.page}",
            }
        )
    return rows


def lab_velocity_series(windows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Per measured point and quantity: how many windows lie outside their band, and the
    RMS and mean of (run - measured median) over the windows."""
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in windows:
        groups.setdefault((row["point"], row["quantity"]), []).append(row)
    out: list[dict[str, Any]] = []
    for (point, quantity), members in groups.items():
        diff = np.array(
            [m["minus_median"] for m in members if m["minus_median"] is not None],
            dtype=np.float64,
        )
        out.append(
            {
                "point": point,
                "quantity": quantity,
                "windows": len(members),
                "outside": sum(bool(m["outside"]) for m in members),
                "rms_ms": float(np.sqrt(np.mean(diff**2))) if diff.size else None,
                "bias_ms": float(diff.mean()) if diff.size else None,
            }
        )
    return out


def load_lab_velocity() -> list[Measured]:
    """The measured velocities of 6A, or none (with the fetch hint) when not fetched."""
    try:
        return load_measured(ensure_measured())
    except MissingDataError as exc:
        print(f"6A laboratory velocities skipped: {exc}")
        return []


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
    wet = depth > WET_DEPTH_M
    u = np.where(wet, hu / np.maximum(depth, WET_DEPTH_M), 0.0)
    v = np.where(wet, hv / np.maximum(depth, WET_DEPTH_M), 0.0)
    speed = np.hypot(u, v)
    volume0 = float(depth0.astype(np.float64).sum() * case.dx_m**2)

    cross_sections: dict[str, dict[str, float]] = {}
    if variant.name == "6B":
        for name, (start, end) in CROSS_SECTIONS_6B.items():
            line = np.unique(
                nearest_cell_indices(
                    centroid[:, 0],
                    centroid[:, 1],
                    cross_section_points(start, end, CROSS_SECTION_STEP_M),
                )
            )
            cross_sections[name] = cross_section_peaks(
                np.stack([snap[line] for snap in result.snapshots]).astype(np.float64),
                np.stack([snap[line] for snap in result.hu_snapshots]).astype(np.float64),
                np.stack([snap[line] for snap in result.hv_snapshots]).astype(np.float64),
                CROSS_SECTION_WET_DEPTH_M,
            )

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
        "u_ms": u,
        "v_ms": v,
        "cross_sections": cross_sections,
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


def evaluate(run: Mapping[str, Any]) -> dict[str, Any]:
    """One row of numbers for a run. No verdicts: those are in the checks."""
    times = run["times_s"]
    level = run["level_m"]
    initial = float(run["volume_initial_m3"])
    row: dict[str, Any] = {
        "case": f"{run['variant']} {run['scheme']}",
        "cells": run["cells"],
        "volume_balance_rel": (float(run["volume_final_m3"]) - initial) / initial,
        "clamp_m3": run["clamp_m3"],
        "min_depth_m": run["h_min_m"],
        "finite": run["finite"],
    }
    scale = VARIANTS[run["variant"]].scale
    still = VARIANTS[run["variant"]].level_down_m
    g5, g6 = GAUGE_NAMES.index("G5"), GAUGE_NAMES.index("G6")
    early = times <= G5_PEAK_WINDOW_S * np.sqrt(scale)
    row["g5_arrival_s"] = first_arrival(times, level[:, g5], still)
    row["g5_peak_level_m"] = float(level[early, g5].max())
    if run["variant"] == "6A":
        g6_level = np.interp([t for t, _ in G6_FIGURE_6A], times, level[:, g6])
        row["g6_level_error_max_m"] = float(
            np.abs(g6_level - np.array([v for _, v in G6_FIGURE_6A])).max()
        )
    return row


# ── Checks ──────────────────────────────────────────────────────────────────

_DOC_40 = "docs/implementation/40-dambreak-building/results.md#what-it-shows"
_DOC_65 = "docs/implementation/65-ea6a-lab-velocity/results.md#what-it-shows"

# The value is the first peak of the level at G5 [m] of the first-order run of 6A.
SMEARED_FRONT = Explanation(
    what="At first order the first peak of the level behind the building (G5) is 0.071 m, "
    "below every package and the measurements in the figure (0.08 m and up).",
    why="First order smears the front behind the building; the second-order scheme gives "
    "0.089 m, inside the range. The limit was left where the figure puts it.",
    documented_in=_DOC_40,
    value_when_written=0.0714,
    written_on="2026-12-28",
)
# The hydraulic jump that the building sends back up the flume. The value is the number
# of 2 s windows outside the measured spread at G2 (EA figure), first order.
RETURNING_JUMP = Explanation(
    what="The run's speed lies outside the measured spread in most 2 s windows: the flow "
    "behind the hydraulic jump that comes back up the flume stays too fast.",
    why="The jump returns at another time than measured and the flow behind it does not "
    "slow down as in the flume: at G2 the laboratory falls to 0.4 to 0.6 m/s after 18 s, "
    "first order drops at 10 s and rises again to 1.0 to 1.3 m/s, and second order's jump "
    "has not passed G2 by 30 s (1.4 to 1.9 m/s); at G4 after 14 s the laboratory holds "
    "0.8 m/s and the runs 1.1 to 1.27; at G3 second order is 0.25 m/s too fast from 4 s "
    "on. Solver behaviour, deferred: a 0.05 m grid and a depth-averaged eddy viscosity "
    "are the proposed work.",
    documented_in=_DOC_65,
    value_when_written=10,
    written_on="2026-12-28",
    tolerance=0.0,  # a count of windows: any change is a change
)
# The wake behind the building at G5. The value is the number of windows outside the
# measured spread of the speed at G5, first order.
WAKE_EDDIES = Explanation(
    what="At G5, in the wake of the building, the run's window means lie outside the "
    "measured spread.",
    why="The measured u and v swing with a period of 4 to 5 s in the wake. First order is "
    "smooth and slow (speed 0.43 m/s low on average); second order oscillates with a "
    "third to a half of the measured amplitude, out of phase, and its window means are "
    "no closer.",
    documented_in=_DOC_65,
    value_when_written=8,
    written_on="2026-12-28",
    tolerance=0.0,
)
# (scheme, point, quantity) -> the explanation with the count of windows outside on
# 2026-12-28. First order at G3 (5 of 13 windows below the spread) has no recorded cause.
EXPLAINED_LAB_VELOCITY: dict[tuple[str, str, str], Explanation] = {
    ("fv1_heun", "G2 EA", "mean_speed_ms"): RETURNING_JUMP,
    ("fv1_heun", "G4 EA", "mean_speed_ms"): RETURNING_JUMP.at(10),
    ("fv1_heun", "G4 IMPACT", "mean_speed_ms"): RETURNING_JUMP.at(10),
    ("fv1_heun", "G4 IMPACT", "mean_u_ms"): RETURNING_JUMP.at(10),
    ("fv1_heun", "G5 IMPACT", "mean_speed_ms"): WAKE_EDDIES,
    ("fv1_heun", "G5 IMPACT", "mean_u_ms"): WAKE_EDDIES.at(1),
    ("muscl_heun", "G2 EA", "mean_speed_ms"): RETURNING_JUMP.at(8),
    ("muscl_heun", "G3 IMPACT", "mean_speed_ms"): RETURNING_JUMP.at(12),
    ("muscl_heun", "G3 IMPACT", "mean_u_ms"): RETURNING_JUMP.at(13),
    ("muscl_heun", "G4 EA", "mean_speed_ms"): RETURNING_JUMP.at(10),
    ("muscl_heun", "G4 IMPACT", "mean_speed_ms"): RETURNING_JUMP.at(9),
    ("muscl_heun", "G4 IMPACT", "mean_u_ms"): RETURNING_JUMP.at(9),
    ("muscl_heun", "G5 IMPACT", "mean_speed_ms"): WAKE_EDDIES.at(6),
    ("muscl_heun", "G5 IMPACT", "mean_u_ms"): WAKE_EDDIES.at(6),
}
# (variant, scheme, point, quantity) of a band of the packages' envelope. The 6B misses
# (first order: G6 at 90 s; second order: G6 at 60 s and the peak speed along
# cross-section 1) have no recorded cause and carry no explanation.
EXPLAINED_BANDS: dict[tuple[str, str, str, str], Explanation] = {
    # Second order's speed at G2 at 25 s, where the jump has not yet come back [m/s].
    ("6A", "muscl_heun", "G2", "speed_ms"): RETURNING_JUMP.at(1.633, tolerance=0.03),
}
V_AXIS_REASON = (
    "the papers do not state which way the measured v axis points (the benchmark paper's "
    "gauge table has both coordinates negated), so a window of v outside its band may be "
    "the axis and not the run; u and the speed are the checks"
)
LAB_QUANTITY_WORDS = {
    "mean_speed_ms": "speed",
    "mean_u_ms": "velocity along the flume, u",
    "mean_v_ms": "velocity across the flume, v",
}


def run_label(variant: str, scheme: str) -> str:
    """The run of a check: the test and the scheme, as in ``6A-fv1_heun``."""
    return f"{variant}-{scheme}"


def run_checks(
    variant: str,
    scheme: str,
    row: Mapping[str, Any],
    bands: Sequence[Band],
    values: Sequence[float],
    lab_series: Sequence[Mapping[str, Any]] | None,
    *,
    repeats: int,
    repeats_identical: bool | None,
) -> list[CheckItem]:
    """Every check and context comparison of one run. No solver.

    ``row`` is ``evaluate``'s, ``values`` the run's value for each band of the packages'
    envelope (``envelope_values``), ``lab_series`` the rows of ``lab_velocity_series``
    for 6A, or None when the measured velocities were not fetched.
    """
    run = run_label(variant, scheme)
    items = health_checks(
        run,
        finite=bool(row["finite"]),
        min_depth_m=float(row["min_depth_m"]),
        repeats=repeats,
        repeats_identical=repeats_identical,
        volume_error=float(row["volume_balance_rel"]),
        volume_limit=GATE_VOLUME_REL,
        volume_basis="1e-6 of the initial volume, the limit of effort 40: the walls are "
        "closed and there is no source, so the volume does not change",
    )
    if variant == "6A":
        figure = "Figure 4.25 of the report (Néelz and Pender 2013), read to about 0.005 m"
        items += [
            check_limit(
                f"{run}/G6/level_error_max_m",
                "largest difference of the level above the dam (G6) from the figure, at "
                "seven times in the first minute",
                float(row["g6_level_error_max_m"]),
                GATE_G6_LEVEL_M,
                basis=f"{figure}: every package and the measurements lie within about "
                "0.01 m of each other at G6; 0.02 m adds the reading error and the plot's "
                "line width (effort 40)",
                run=run,
                unit="m",
            ),
            check_range(
                f"{run}/G5/arrival_s",
                "arrival of the front behind the building (G5)",
                float(row["g5_arrival_s"]),
                *G5_ARRIVAL_S,
                basis=f"{figure}: the front arrives between 3 and 5 s for every package "
                "and the measurements",
                run=run,
                unit="s",
            ),
            check_range(
                f"{run}/G5/first_peak_level_m",
                "first peak of the level behind the building (G5), in the first 10 s",
                float(row["g5_peak_level_m"]),
                *G5_PEAK_LEVEL_M,
                basis=f"{figure}: the first peak lies between 0.08 and 0.125 m for every "
                "package and the measurements",
                run=run,
                unit="m",
                explained=SMEARED_FRONT if scheme == "fv1_heun" else None,
            ),
        ]
    for band, value in zip(bands, values, strict=True):
        items.append(
            band_check(
                band,
                value,
                run=run,
                basis=f"{band.figure} ({band.page}): the spread of the packages, read from "
                f"the figure and widened by the reading uncertainty of {band.uncertainty:g}; "
                "fixed on 2026-12-22 before the first run with it",
                explained=EXPLAINED_BANDS.get((variant, scheme, band.point, band.quantity)),
            )
        )
    if variant != "6A":
        return items
    if lab_series is None:
        items.append(
            NotChecked(
                f"{run}/lab_velocity",
                "6A velocities against the laboratory's measurements",
                f"the two documents the measurements are read from were not fetched "
                f"(`just benchmark-data {LAB_DATASET}`)",
                run,
            )
        )
        return items
    for series in lab_series:
        point, quantity = str(series["point"]), str(series["quantity"])
        item_id = f"{run}/{point.replace(' ', '_')}/{quantity}/windows_outside"
        words = (
            f"{point}, {LAB_QUANTITY_WORDS[quantity]}: 2 s windows in which the run's mean "
            f"lies outside the measured spread, of {series['windows']}"
        )
        outside = float(series["outside"])
        if quantity == "mean_v_ms":
            items.append(context(item_id, words, outside, reason=V_AXIS_REASON, run=run))
            continue
        items.append(
            check_limit(
                item_id,
                words,
                outside,
                0.0,
                basis="the measured spread in each 2 s window from 2 to 30 s: the 10th to "
                "90th percentile of the readings, which holds the measured oscillation, "
                "widened by the reading error; fixed in the plan of effort 65 before the "
                "first run. A run that follows the measurement is inside in every window",
                run=run,
                explained=EXPLAINED_LAB_VELOCITY.get((scheme, point, quantity)),
            )
        )
    return items


def compare_orders(
    correctness: Sequence[dict[str, Any]], scheme: str = "muscl_heun"
) -> list[dict[str, Any]]:
    """First order against second order on the 6A figures read from the report.

    Test 6B is compared on its own envelope instead (``band_comparison``).
    """
    by_case = {row["case"]: row for row in correctness}
    first, second = by_case.get("6A fv1_heun"), by_case.get(f"6A {scheme}")
    if first is None or second is None:
        return []
    rows = [
        comparison_row(
            "6A, largest error of the level at G6 [m]",
            "0 (Figure 4.25)",
            first["g6_level_error_max_m"],
            second["g6_level_error_max_m"],
            closer_to_target(
                first["g6_level_error_max_m"], second["g6_level_error_max_m"], 0.0, tie=1e-3
            ),
        )
    ]
    peaks = (first["g5_peak_level_m"], second["g5_peak_level_m"])
    rows.append(
        comparison_row(
            "6A, first peak at G5 [m]",
            f"{G5_PEAK_LEVEL_M[0]} to {G5_PEAK_LEVEL_M[1]} (Figure 4.25)",
            peaks[0],
            peaks[1],
            closer_to_range(peaks[0], peaks[1], *G5_PEAK_LEVEL_M),
        )
    )
    arrivals = (first["g5_arrival_s"], second["g5_arrival_s"])
    rows.append(
        comparison_row(
            "6A, front at G5 [s]",
            f"{G5_ARRIVAL_S[0]} to {G5_ARRIVAL_S[1]} (Figure 4.25)",
            arrivals[0],
            arrivals[1],
            closer_to_range(arrivals[0], arrivals[1], *G5_ARRIVAL_S),
        )
    )
    return [*rows, comparison_verdict(rows)]


def _save_series(
    runs: Sequence[dict[str, Any]],
    variant: Variant,
    out_path: Path,
    bands: Sequence[Band] = (),
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt_any: Any = plt
    fig, axes = plt_any.subplots(3, 2, figsize=(12, 9), sharex=True)
    # The report plots 6A to 60 s and 6B to 600 s.
    window = 60.0 if variant.name == "6A" else 600.0
    for k, name in enumerate(GAUGE_NAMES):
        ax = axes[k // 2][k % 2]
        for run in runs:
            keep = run["times_s"] <= window
            ax.plot(run["times_s"][keep], run["level_m"][keep, k], label=run["scheme"])
        if name == "G6" and variant.name == "6A":
            ax.plot(
                [t for t, _ in G6_FIGURE_6A],
                [v for _, v in G6_FIGURE_6A],
                "k+",
                markersize=10,
                label="report, Figure 4.25",
            )
        shown = [b for b in bands if b.point == name and b.quantity == "level_m"]
        if shown:
            ax.errorbar(
                [b.t_s for b in shown],
                [0.5 * (b.low + b.high) for b in shown],
                yerr=[0.5 * (b.high - b.low) + b.uncertainty for b in shown],
                fmt="none",
                ecolor="k",
                capsize=3,
                label="packages, report figures",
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


# The velocity panels of Test 6A: (gauge, component); speed is the magnitude.
VELOCITY_PANELS = (
    ("G2", "speed"),
    ("G3", "speed"),
    ("G4", "speed"),
    ("G5", "speed"),
    ("G5", "u"),
    ("G5", "v"),
)


def _save_velocities(
    runs: Sequence[dict[str, Any]],
    out_path: Path,
    measured: Sequence[Measured],
    bands: Sequence[Band],
) -> None:
    """Speed at G2 to G5 and u, v at G5: runs, measurements and the packages' bands."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from inundation.bench.ea6a_lab_velocity import speed_from_components

    plt_any: Any = plt
    fig, axes = plt_any.subplots(3, 2, figsize=(12, 9), sharex=True)
    by_key = {(m.source, m.gauge, m.component): m for m in measured}
    for ax, (gauge, component) in zip(axes.flat, VELOCITY_PANELS, strict=True):
        k = GAUGE_NAMES.index(gauge)
        key = {"speed": "speed_ms", "u": "u_ms", "v": "v_ms"}[component]
        for run in runs:
            keep = run["times_s"] <= 30.0
            ax.plot(run["times_s"][keep], run[key][keep, k], label=run["scheme"])
        line = by_key.get(("IMPACT", gauge, component))
        if component == "speed" and ("IMPACT", gauge, "u") in by_key:
            t, value = speed_from_components(
                by_key[("IMPACT", gauge, "u")], by_key[("IMPACT", gauge, "v")]
            )
            ax.plot(t, value, color="0.3", lw=0.6, label="UCL, IMPACT paper")
        elif line is not None:
            ax.plot(line.t_s, line.value_ms, color="0.3", lw=0.6, label="UCL, IMPACT paper")
        dots = by_key.get(("EA", gauge, component))
        if dots is not None:
            ax.plot(dots.t_s, dots.value_ms, "m.", ms=3, label="UCL, EA Fig 4.26")
        shown = [
            b
            for b in bands
            if b.point == gauge
            and b.quantity in ("peak_speed_ms", "speed_ms")
            and component == "speed"
        ]
        if shown:
            ax.errorbar(
                [b.t_s for b in shown],
                [0.5 * (b.low + b.high) for b in shown],
                yerr=[0.5 * (b.high - b.low) + b.uncertainty for b in shown],
                fmt="none",
                ecolor="k",
                capsize=3,
                label="packages, Fig 4.26",
            )
        ax.set_title(f"Test 6A, {gauge}, {component}")
        ax.set_ylabel("Velocity [m/s]")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("Time [s]")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt_any.close(fig)


def _save_gif(run: dict[str, Any], case: Case, out_path: Path) -> None:
    """The depth over the part of the flume around the building; a building cell is grey.

    The figure is drawn once and each frame is a lookup of the pixel's grid cell
    (``write_depth_gif``); at most ``GIF_MAX_FRAMES`` of the kept frames are written.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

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
    frames, times = thin_frames(
        [np.asarray(frame)[:, cols] for frame in run["frames"]],
        [float(t) for t in run["frame_times"]],
    )
    figsize = (12.0, 3.6)
    fig, ax = plt_any.subplots(figsize=figsize, dpi=gif_dpi(figsize))
    cmap: Any = plt_any.get_cmap("viridis")
    # A cell without a depth (the building) shows the axes background.
    ax.set_facecolor("#444444")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    scale_bar: Any = plt_any.cm.ScalarMappable(
        norm=Normalize(vmin=0.0, vmax=case.variant.level_up_m), cmap=cmap
    )
    fig.colorbar(scale_bar, ax=ax, label="Depth [m]", shrink=0.8)

    def decorate(axes: Any) -> None:
        axes.plot(case.points[:, 0], case.points[:, 1], "r+")

    try:
        write_depth_gif(
            fig,
            ax,
            grid_cells(extent, int(cols.shape[0]), case.ny),
            frames,
            [f"EA Test {case.variant.name}, {run['scheme']}: t = {t:.1f} s" for t in times],
            out_path,
            vmax=case.variant.level_up_m,
            decorate=decorate,
            cmap=cmap,
            # Every modelled cell is coloured, also a dry one, as the image was before.
            dry_m=-1.0,
        )
    finally:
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
    items: list[CheckItem] = []
    lab_table: dict[str, Any] = {"series": [], "windows": []}
    lab_velocity: list[Measured] = []
    second = second_order(schemes)
    envelope_orders: list[dict[str, Any]] = []
    for name in [v.strip() for v in args.variants.split(",") if v.strip()]:
        variant = VARIANTS[name]
        case = build_case(args.dataset_dir, variant)
        # Both envelope files are tracked beside the dataset: a missing one is an error.
        lab_bands: list[Band] = []
        if name == "6B":
            bands = load_bands(args.dataset_dir / ENVELOPE_6B_FILENAME)
        else:
            bands = load_bands(args.dataset_dir / ENVELOPE_6A_FILENAME)
            lab_velocity = load_lab_velocity()
            lab_bands = measured_bands(lab_velocity)
        shown: list[dict[str, Any]] = []
        lab_by_scheme: dict[str, list[dict[str, Any]]] = {}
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
            row = evaluate(first)
            lab_series: list[dict[str, Any]] | None = None
            if lab_bands:
                windows = lab_velocity_windows(lab_bands, envelope_values(first, lab_bands))
                lab_series = lab_velocity_series(windows)
                label = run_label(name, scheme)
                lab_by_scheme[scheme] = lab_series
                lab_table["series"] += [{"run": label} | item for item in lab_series]
                lab_table["windows"] += [{"run": label} | item for item in windows]
            items += run_checks(
                name,
                scheme,
                row,
                bands,
                envelope_values(first, bands),
                lab_series,
                repeats=len(hashes),
                repeats_identical=len(set(hashes)) == 1 if len(hashes) > 1 else None,
            )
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
        _save_series(shown, variant, args.output_dir / f"test{name}-levels.png", bands)
        if name == "6A":
            _save_velocities(shown, args.output_dir / "test6A-velocities.png", lab_velocity, bands)
        envelope = band_rows(items)
        compared = band_comparison(
            [r for r in envelope if r["run"] == run_label(name, "fv1_heun")],
            [r for r in envelope if r["run"] == run_label(name, second)],
            f"{name}, ",
        )
        if "fv1_heun" in lab_by_scheme and second in lab_by_scheme:
            for one, other in zip(lab_by_scheme["fv1_heun"], lab_by_scheme[second], strict=True):
                compared.append(
                    comparison_row(
                        f"6A, {one['point']}, {one['quantity']}: windows outside the "
                        f"measured spread, of {one['windows']}",
                        "0 (laboratory)",
                        one["outside"],
                        other["outside"],
                        closer_to_target(one["outside"], other["outside"], 0.0, tie=0.5),
                    )
                )
        if compared:
            envelope_orders += [*compared, comparison_verdict(compared)]

    checks = checks_summary(BENCHMARK, items)
    summary = {
        "correctness": correctness,
        "performance": performance,
        "comparison": [*compare_orders(correctness, second), *envelope_orders],
        "lab_velocity": lab_table,
        "checks": checks,
        "passed": checks["passed"],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("correctness", "performance")}, indent=2))
    envelope = band_rows(items)
    for run in dict.fromkeys(str(row["run"]) for row in envelope):
        rows = [row for row in envelope if row["run"] == run]
        print(f"envelope of the packages, {run}: {band_counts(rows)}")
        print("\n".join(format_band_rows(rows)))
    for item in lab_table["series"]:
        print(
            f"6A against the laboratory, {item['run']:<14} {item['point']:<10} "
            f"{item['quantity']:<14} rms {item['rms_ms']:.3f} m/s, bias {item['bias_ms']:+.3f}, "
            f"{item['outside']}/{item['windows']} windows outside"
        )
    print("\n".join(format_checks(checks)))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
