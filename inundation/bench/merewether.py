"""Merewether urban flood: a steady 19.7 m³/s through a street block with 59 buildings.

The urban overland-flow case of Australian Rainfall and Runoff Project 15 (Smith and Wasko
2012, report P15/S2/023, CC BY 4.0): the floodway between Morgan Street and Selwyn Street in
Merewether, Newcastle (NSW), at the June 2007 peak. The setup follows the report's
numerical models (p. 40), as ANUGA's validation case writes it down:

- WRL's 1 m topography; cells inside a building outline are left out of the grid;
- Manning's n 0.02 on roads and 0.04 elsewhere;
- 19.7 m³/s over a 10 m circle at the upstream end;
- free outflow on the north and east edges, walls on the south and west;
- a dry start, run to 1 000 s.

The geometry is not in git: ``just benchmark-data merewether`` fetches ANUGA's copy
(``inundation/bench/external_data.py``).

Checks (``run_checks``; the rule is docs/implementation/72-checks-and-explanations/plan.md).
Every check passes or fails and a failed one fails the benchmark; the written explanation
of a known failure stands beside its check in the code and does not change the verdict.
Each scheme's run carries:

- health: depth finite and not negative, the balance through the edges and the injected
  volume within 1e-6, and bit-identical repeat runs when more than one was made;
- steadiness: the outflow over the last 100 s within 1 % of the inflow, and the level at
  each mark within 1 cm over the last 100 s;
- the steady level at each of the five flood marks inside the range of MIKE FLOOD and
  TUFLOW at 1 m (Table 8), and inside the range from the physical model to the June 2007
  mark (Table 4), both widened by 0.10 m. The marks the two packages miss fail here too.

Shown as context, with the reason in the code: the run minus the levels of Tables 9 and 10
(other grids, other building methods).

Run::

    .venv/bin/python -m inundation.bench.merewether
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
    Band,
    CheckItem,
    Explanation,
    add_flux_argument,
    band_check,
    band_rows,
    band_value,
    check_limit,
    checks_summary,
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
    run_band_comparison,
    save_depth_gif,
    save_depth_png,
    second_order,
    write_mesh_parquet,
)
from inundation.bench.external_data import MissingDataError, require
from inundation.workflow import (
    FreeOutflow,
    OpenBoundary,
    PointSource,
    SimulationPhase,
    SWEWorkflow,
    WorkflowConfig,
    select_cells_in_rings,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from inundation.workflow import WorkflowResult

DATASET_KEY = "merewether"
DEM_FILENAME = "topography1.asc"
ROAD_FILENAME = "RoadPolygon.csv"
POINTS_FILENAME = "ObservationPoints.csv"
# ANUGA's `holes` list (project.py): house030 lies inside another outline and is left out;
# house032_033 is houses 032 and 033 joined along their common wall.
HOUSE_FILENAMES = (
    *(f"house{k:03d}.csv" for k in range(59) if k not in (30, 32, 33)),
    "house032_033.csv",
)
# ObservationPoints.csv's ID column, matched to the flood marks by their levels.
POINT_NAMES = {2: "MWR_0042", 3: "MWR_0043", 4: "MWR_0044", 0: "MWR_0031", 1: "MWR_0032"}
# Tracked: numbers typed from the CC BY report's tables.
ASSET_DIR = Path(__file__).resolve().parents[2] / "benchmark_assets" / "merewether"
BANDS_FILENAME = "level_bands.csv"
PUBLISHED_FILENAME = "published_levels.csv"

MANNING_ROAD = 0.02
MANNING_OTHER = 0.04
INFLOW_M3S = 19.7
INFLOW_CENTRE = (382265.0, 6354280.0)
INFLOW_RADIUS_M = 10.0
T_END_S = 1000.0
OUTPUT_INTERVAL_S = 10.0
DT_MAX_S = 1.0
# Boundary edges this close to the raster's north and east sides open.
EDGE_TOLERANCE_M = 0.25
# A point reads the nearest cell holding at least this much water at the end.
WET_DEPTH_M = 0.01
BENCHMARK = "merewether"
GATE_BALANCE_REL = 1e-6
GATE_INJECTED_REL = 1e-6
# Steadiness over the last STEADY_WINDOW_S.
STEADY_WINDOW_S = 100.0
STEADY_OUTFLOW_REL = 0.01
STEADY_LEVEL_M = 0.01
GIF_FRAMES = 100
GIF_VMAX_M = 1.0


@dataclass(frozen=True)
class Case:
    """The grid the run sees, in the raster's frame (row 0 is the south row)."""

    dx_m: float
    x0_m: float
    y0_m: float
    bed: NDArray[np.float64]  # (ny, nx), NaN where the cell is not modelled
    building: NDArray[np.bool_]  # (ny, nx)
    manning: NDArray[np.float64]  # (ny, nx)
    point_names: tuple[str, ...]
    points: NDArray[np.float64]  # (k, 2) the flood marks' coordinates

    @property
    def open_cells(self) -> NDArray[np.bool_]:
        return np.isfinite(self.bed)

    @property
    def cell_count(self) -> int:
        return int(self.open_cells.sum())

    @property
    def extent(self) -> tuple[float, float, float, float]:
        ny, nx = self.bed.shape
        return self.x0_m, self.y0_m, self.x0_m + nx * self.dx_m, self.y0_m + ny * self.dx_m

    def centres(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Cell-centre coordinates, (ny, nx) each."""
        ny, nx = self.bed.shape
        xs = self.x0_m + (np.arange(nx) + 0.5) * self.dx_m
        ys = self.y0_m + (np.arange(ny) + 0.5) * self.dx_m
        cx, cy = np.meshgrid(xs, ys)
        return cx, cy

    def cell_of(self, xy: NDArray[np.float64]) -> NDArray[np.int64]:
        """(row, column) of the cell holding each point."""
        pts = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        cols = np.floor((pts[:, 0] - self.x0_m) / self.dx_m).astype(np.int64)
        rows = np.floor((pts[:, 1] - self.y0_m) / self.dx_m).astype(np.int64)
        return np.column_stack([rows, cols])


def load_polygon(path: Path) -> NDArray[np.float64]:
    """An outline as an (n, 2) array of x, y."""
    return np.loadtxt(path, delimiter=",", dtype=np.float64, ndmin=2)


def centres_in_polygons(
    cx: NDArray[np.float64],
    cy: NDArray[np.float64],
    polygons: Sequence[NDArray[np.float64]],
    origin: tuple[float, float],
) -> NDArray[np.bool_]:
    """Cells whose centre is inside any of ``polygons`` (each on its own, so overlapping
    outlines do not cancel). Worked in coordinates relative to ``origin``: the float32
    the selector takes cannot hold UTM northings to a centimetre."""
    local = np.column_stack([cx.ravel() - origin[0], cy.ravel() - origin[1]]).astype(np.float32)
    inside = np.zeros(local.shape[0], dtype=np.bool_)
    for polygon in polygons:
        ring = [(float(x) - origin[0], float(y) - origin[1]) for x, y in polygon]
        inside |= select_cells_in_rings(local, [ring])
    return inside.reshape(cx.shape)


def load_points(path: Path) -> tuple[tuple[str, ...], NDArray[np.float64]]:
    """The flood marks named in POINT_NAMES, in its order, and their coordinates."""
    table = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
    by_id = {int(row[2]): (float(row[0]), float(row[1])) for row in table}
    missing = sorted(set(POINT_NAMES) - set(by_id))
    if missing:
        raise ValueError(f"{path.name}: no point with ID {missing}")
    return tuple(POINT_NAMES.values()), np.array([by_id[k] for k in POINT_NAMES])


def build_case(folder: Path) -> Case:
    """The raster's own cells; no data and building cells are not modelled."""
    dem = load_ascii_grid(folder / DEM_FILENAME)
    x0 = float(dem.x[0] - 0.5 * dem.cellsize)
    y0 = float(dem.y[0] - 0.5 * dem.cellsize)
    cx, cy = np.meshgrid(dem.x, dem.y)
    houses = [load_polygon(folder / name) for name in HOUSE_FILENAMES]
    building = centres_in_polygons(cx, cy, houses, (x0, y0))
    road = centres_in_polygons(cx, cy, [load_polygon(folder / ROAD_FILENAME)], (x0, y0))
    bed = np.where(building, np.nan, dem.z)
    manning = np.where(road, MANNING_ROAD, MANNING_OTHER)
    names, points = load_points(folder / POINTS_FILENAME)
    return Case(dem.cellsize, x0, y0, bed, building, manning, names, points)


def write_case_mesh(case: Case, path: Path) -> NDArray[np.int64]:
    """The quad mesh of the open cells with per-cell Manning; each file row's flat grid
    index."""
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


def open_edges(case: Case) -> list[OpenBoundary]:
    """The raster's north and east sides."""
    x0, y0, x1, y1 = case.extent
    return [
        OpenBoundary("north", [(x0, y1), (x1, y1)], EDGE_TOLERANCE_M),
        OpenBoundary("east", [(x1, y0), (x1, y1)], EDGE_TOLERANCE_M),
    ]


def phases(t_end_s: float) -> list[SimulationPhase]:
    return [
        SimulationPhase(
            t_end_s,
            [PointSource(INFLOW_M3S, INFLOW_CENTRE, INFLOW_RADIUS_M)],
            boundaries={"north": FreeOutflow(), "east": FreeOutflow()},
        )
    ]


def reading_cells(
    centroid: NDArray[np.float64],
    h_final: NDArray[np.float64],
    points: NDArray[np.float64],
    wet_depth_m: float = WET_DEPTH_M,
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """For each point, the nearest cell with at least ``wet_depth_m`` of water (ANUGA's
    `plot_results.py` rule), and its distance; the nearest cell when none is wet."""
    wet = np.flatnonzero(h_final >= wet_depth_m)
    pool = wet if wet.size else np.arange(h_final.size)
    picked = pool[nearest_cell_indices(centroid[pool, 0], centroid[pool, 1], points)]
    distance = np.hypot(centroid[picked, 0] - points[:, 0], centroid[picked, 1] - points[:, 1])
    return picked.astype(np.int64), distance


def series_at(
    result: WorkflowResult, bed: NDArray[np.float64], cells: NDArray[np.int64]
) -> dict[str, NDArray[np.float64]]:
    """Depth, level and speed at ``cells`` for every output."""
    if result.hu_snapshots is None or result.hv_snapshots is None:
        raise RuntimeError("the run returned no momentum")
    depth = np.stack([snap[cells] for snap in result.snapshots]).astype(np.float64)
    hu = np.stack([snap[cells] for snap in result.hu_snapshots]).astype(np.float64)
    hv = np.stack([snap[cells] for snap in result.hv_snapshots]).astype(np.float64)
    wet = depth >= WET_DEPTH_M
    speed = np.where(wet, np.hypot(hu, hv) / np.maximum(depth, WET_DEPTH_M), 0.0)
    return {"depth_m": depth, "level_m": bed[cells] + depth, "speed_ms": speed}


def outflow_rate(
    times_s: NDArray[np.float64], out_m3: NDArray[np.float64], window_s: float
) -> float:
    """Mean outflow [m³/s] over the last ``window_s`` of cumulative ``out_m3``."""
    t_from = float(times_s[-1]) - window_s
    start = np.interp(t_from, times_s, out_m3)
    return float((out_m3[-1] - start) / window_s)


def level_drift(
    times_s: NDArray[np.float64], level: NDArray[np.float64], window_s: float
) -> NDArray[np.float64]:
    """Largest minus smallest level at each point over the last ``window_s``."""
    keep = times_s >= float(times_s[-1]) - window_s - 1e-9
    return level[keep].max(axis=0) - level[keep].min(axis=0)


def run_case(
    case: Case,
    work_dir: Path,
    *,
    t_end_s: float,
    cfl: float | None,
    scheme: str,
    flux: str,
) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    mesh_path = work_dir / "merewether.parquet"
    write_case_mesh(case, mesh_path)
    workflow = SWEWorkflow(
        WorkflowConfig(
            mesh_source=str(mesh_path),
            # Built here from WRL's raster: pavé never judged it.
            allow_unverified_mesh=True,
            manning_n=MANNING_OTHER,
            output_interval_s=OUTPUT_INTERVAL_S,
            dt_max=DT_MAX_S,
            cfl_interval=1,
            cfl=cfl,
            progress=False,
            track_clamp_mass=True,
            capture_momentum_snapshots=True,
            scheme=scheme,
            flux=flux,
            open_boundaries=open_edges(case),
            use_network=False,
            use_links=False,
            use_infiltration=False,
        )
    )
    workflow.prepare()
    start = time.perf_counter()
    result = workflow.run(phases(t_end_s))
    wall_s = time.perf_counter() - start
    geom = workflow.geom
    if geom is None:
        raise RuntimeError("the run returned no geometry")
    centroid = np.asarray(geom.world_centroid, dtype=np.float64)
    bed = np.asarray(geom.zb, dtype=np.float64)
    h_final = np.asarray(result.h_final, dtype=np.float64)
    cells, distance = reading_cells(centroid, h_final, case.points)
    own_cells = nearest_cell_indices(centroid[:, 0], centroid[:, 1], case.points)
    times = np.asarray(result.snap_times, dtype=np.float64)
    out = sum(volumes[:, 0] for volumes in result.boundary_volumes_m3.values())
    inflow = sum(volumes[:, 1] for volumes in result.boundary_volumes_m3.values())
    out_m3 = np.asarray(out, dtype=np.float64)
    series = series_at(result, bed, cells)
    peak_depth = np.zeros(geom.N, dtype=np.float32)
    for snap in result.snapshots:
        np.maximum(peak_depth, snap, out=peak_depth)
    return {
        "scheme": scheme,
        "times_s": times,
        **series,
        "cells": cells,
        "cell_xy": centroid[cells],
        "cell_distance_m": distance,
        "point_bed_m": bed[cells],
        "own_cell_bed_m": bed[own_cells],
        "own_cell_level_m": bed[own_cells] + h_final[own_cells],
        "own_cell_distance_m": np.hypot(
            centroid[own_cells, 0] - case.points[:, 0], centroid[own_cells, 1] - case.points[:, 1]
        ),
        "out_m3": out_m3,
        "edge_in_m3": float(np.asarray(inflow, dtype=np.float64)[-1]),
        "volume_injected_m3": result.volume_injected_m3,
        "volume_final_m3": result.volume_final_m3,
        "clamp_m3": float(result.clamp_mass_m3 or 0.0),
        "h_min_m": float(h_final.min()),
        "finite": bool(np.isfinite(h_final).all()),
        "hash": hash_array(result.h_final),
        "steps": result.steps_total,
        "n_cells": int(geom.N),
        "wall_s": wall_s,
        "t_end_s": t_end_s,
        "peak_depth_m": peak_depth,
        "h_final": result.h_final,
        "snapshots": result.snapshots,
        "snap_times": result.snap_times,
        "workflow": workflow,
    }


def volume_numbers(run: Mapping[str, Any]) -> dict[str, float]:
    """The run's volumes: injected, expected, out, held, and the two relative errors."""
    injected = float(run["volume_injected_m3"])
    expected = INFLOW_M3S * float(run["t_end_s"])
    out = float(run["out_m3"][-1])
    held = float(run["volume_final_m3"])
    residual = injected + float(run["edge_in_m3"]) - out - held
    return {
        "volume_injected_m3": injected,
        "volume_expected_m3": expected,
        "volume_out_m3": out,
        "volume_in_edges_m3": float(run["edge_in_m3"]),
        "volume_final_m3": held,
        "balance_rel": residual / injected if injected > 0.0 else float("nan"),
        "injected_rel": (injected - expected) / expected,
    }


def evaluate(run: Mapping[str, Any], names: Sequence[str]) -> list[dict[str, Any]]:
    """The run's numbers: one row per point and one for the volumes. No verdict here;
    ``run_checks`` judges them."""
    rows: list[dict[str, Any]] = []
    for k, name in enumerate(names):
        rows.append(
            {
                "case": name,
                "cell_distance_m": float(run["cell_distance_m"][k]),
                "bed_m": float(run["point_bed_m"][k]),
                "final_level_m": float(run["level_m"][-1, k]),
                "final_depth_m": float(run["depth_m"][-1, k]),
                "final_speed_ms": float(run["speed_ms"][-1, k]),
                "peak_level_m": float(run["level_m"][:, k].max()),
                "own_cell_level_m": float(run["own_cell_level_m"][k]),
                "own_cell_bed_m": float(run["own_cell_bed_m"][k]),
            }
        )
    rows.append(
        {
            "case": "run",
            "cells": run["n_cells"],
            **volume_numbers(run),
            "clamp_m3": run["clamp_m3"],
            "h_min_m": run["h_min_m"],
        }
    )
    return rows


# ── Checks ──────────────────────────────────────────────────────────────────

_PLAN_68 = "docs/implementation/68-merewether/plan.md"
_DOC_68 = "docs/implementation/68-merewether/results.md#3-levels-at-the-flood-marks"
# How far a level may differ from the one an explanation was written for before the
# failure counts as moved: the documented levels are given to a millimetre, and the
# first-order and second-order runs differ by 4 to 40 mm.
LEVEL_MOVED_M = 0.005

MEASURED_BASIS = (
    "the physical model's steady level to the June 2007 flood mark (Table 4, p. 29), "
    "widened by 0.10 m: the report calls a match within 90 mm acceptable for a flood "
    "study (p. 30); fixed in the plan of effort 68 before the first run"
)
MODELS_BASIS = (
    "MIKE FLOOD to TUFLOW on the 1 m grid with buildings excluded (Table 8, p. 41), "
    "widened by 0.10 m; fixed in the plan of effort 68 before the first run"
)
OTHER_SETUP_REASON = (
    "a level of another setup than the one this run reproduces: Table 9 is the 0.5 m and "
    "the 2 m grid, Table 10 the buildings as high roughness and as porous cells. The run "
    "is the 1 m grid with buildings cut out, and Table 8's two packages at that setup "
    "are the check"
)

# The run misses the measured range at the marks where MIKE FLOOD and TUFLOW miss it,
# in the same direction. The values are the run's final level [m AHD] on 2026-12-28.
SHARED_MISFIT = Explanation(
    what="The steady level is outside the range from the physical model to the flood mark "
    "by more than 0.10 m, at a mark where MIKE FLOOD and TUFLOW are outside it the same "
    "way (both are 0.20 m above the mark at MWR_0042 and 0.22 to 0.24 m below it at "
    "MWR_0044).",
    why="The report gives this pattern to the two-dimensional shallow-water approximation "
    "and to the physical model's supercritical jets (ARR P15/S2/023, section 6.4, pp. 43 "
    "to 46). The run shares it: it is within 0.06 m of both packages at these marks.",
    documented_in=_DOC_68,
    value_when_written=23.5358,
    written_on="2026-12-28",
    tolerance=LEVEL_MOVED_M,
)
HIGH_AT_0031 = Explanation(
    what="The steady level at MWR_0031 is 0.21 m above the flood mark and 0.10 to 0.11 m "
    "above MIKE FLOOD and TUFLOW, which are themselves 0.10 m above the mark.",
    why="Cause not isolated. Two candidates are recorded: the packages ran a hydrograph to "
    "a 17.8 m AHD tailwater and this run holds a steady inflow with free outflow; and the "
    "report's own grid sensitivity at this mark is 0.24 m between the 0.5 m and the 1 m "
    "grid (Table 9).",
    cause_known=False,
    documented_in=_DOC_68,
    value_when_written=20.1919,
    written_on="2026-12-28",
    tolerance=LEVEL_MOVED_M,
)
# (scheme, band point) to the explanation of its failure. A scheme that passes a band
# has no entry: an explanation on a check that passes is stale.
EXPLAINED_LEVEL: dict[tuple[str, str], Explanation] = {
    ("fv1_heun", "MWR_0042"): SHARED_MISFIT,
    ("fv1_heun", "MWR_0031"): HIGH_AT_0031,
    ("fv1_heun", "MWR_0031 models"): HIGH_AT_0031,
    ("muscl_heun", "MWR_0042"): SHARED_MISFIT.at(23.5132),
    ("muscl_heun", "MWR_0044"): SHARED_MISFIT.at(22.8076),
    ("muscl_heun", "MWR_0031"): HIGH_AT_0031.at(20.1880),
}


def level_checks(
    run: Mapping[str, Any], names: Sequence[str], bands: Sequence[Band]
) -> list[CheckItem]:
    """The final level at each flood mark against its two bands."""
    scheme = str(run["scheme"])
    items: list[CheckItem] = []
    for band in bands:
        k = names.index(band.point.split()[0])
        value = band_value(
            band, run["times_s"], level=run["level_m"][:, k], depth=run["depth_m"][:, k]
        )
        items.append(
            band_check(
                band,
                value,
                run=scheme,
                basis=MODELS_BASIS if band.point.endswith("models") else MEASURED_BASIS,
                explained=EXPLAINED_LEVEL.get((scheme, band.point)),
            )
        )
    return items


def steady_checks(run: Mapping[str, Any], names: Sequence[str]) -> list[CheckItem]:
    """Whether the run ended steady: the outflow against the inflow, and the level change
    at each point, over the last STEADY_WINDOW_S. The levels are compared with steady
    references, so a run that has not settled cannot be judged on them."""
    scheme = str(run["scheme"])
    basis = (
        "fixed in the plan of effort 68 before the first run: the references are steady "
        "levels, so the run must have settled"
    )
    rate = outflow_rate(run["times_s"], run["out_m3"], STEADY_WINDOW_S)
    items: list[CheckItem] = [
        check_limit(
            f"{scheme}/steady/outflow_deficit_rel",
            f"outflow over the last {STEADY_WINDOW_S:g} s, relative distance from the inflow",
            abs(rate - INFLOW_M3S) / INFLOW_M3S,
            STEADY_OUTFLOW_REL,
            basis=f"within 1 % of {INFLOW_M3S:g} m3/s; {basis}",
            run=scheme,
            kind="health",
        )
    ]
    drift = level_drift(run["times_s"], run["level_m"], STEADY_WINDOW_S)
    for k, name in enumerate(names):
        items.append(
            check_limit(
                f"{scheme}/steady/{name}/level_drift_m",
                f"{name}: level change over the last {STEADY_WINDOW_S:g} s",
                float(drift[k]),
                STEADY_LEVEL_M,
                basis=f"within 1 cm; {basis}",
                run=scheme,
                unit="m",
                kind="health",
            )
        )
    return items


def published_context(
    run: Mapping[str, Any], names: Sequence[str], published: Sequence[Mapping[str, Any]]
) -> list[CheckItem]:
    """The final level beside the levels of Tables 9 and 10, without a verdict. Tables 4
    and 8 are the bands of ``level_checks``."""
    scheme = str(run["scheme"])
    items: list[CheckItem] = []
    for entry in published:
        source = str(entry["source"])
        if not source.startswith(("grid_", "method_")):
            continue
        k = names.index(str(entry["point"]))
        items.append(
            context(
                f"{scheme}/published/{entry['point']}/{source}",
                f"{entry['point']}: final level beside {source} ({entry['table']})",
                float(run["level_m"][-1, k]),
                reason=OTHER_SETUP_REASON,
                run=scheme,
                unit="m",
                reference=float(entry["level_m"]),
                reference_name=source,
            )
        )
    return items


def run_checks(
    run: Mapping[str, Any],
    names: Sequence[str],
    bands: Sequence[Band],
    published: Sequence[Mapping[str, Any]],
    *,
    repeats: int,
    repeats_identical: bool | None,
) -> list[CheckItem]:
    """Every check and context comparison of one scheme's run. No solver: ``run`` holds
    the series at the marks and the volumes, so the list can be built from recorded
    values."""
    scheme = str(run["scheme"])
    volumes = volume_numbers(run)
    items = health_checks(
        scheme,
        finite=bool(run["finite"]),
        min_depth_m=float(run["h_min_m"]),
        repeats=repeats,
        repeats_identical=repeats_identical,
        volume_error=volumes["balance_rel"],
        volume_limit=GATE_BALANCE_REL,
        volume_basis="injected + in through the edges - out - held, within 1e-6 of the "
        "injected volume; fixed in the plan of effort 68 before the first run",
    )
    items.append(
        check_limit(
            f"{scheme}/health/injected_volume_rel",
            f"injected volume, relative distance from {INFLOW_M3S:g} m3/s x the run time",
            abs(volumes["injected_rel"]),
            GATE_INJECTED_REL,
            basis="the source must deliver the inflow the case specifies, within 1e-6; "
            "fixed in the plan of effort 68 before the first run",
            run=scheme,
            kind="health",
        )
    )
    items += steady_checks(run, names)
    items += level_checks(run, names, bands)
    items += published_context(run, names, published)
    return items


def load_published(path: Path) -> list[dict[str, Any]]:
    """The rows of published_levels.csv: point, source, level_m, table, page."""
    lines = [line for line in path.read_text().splitlines() if not line.startswith("#")]
    return [{**row, "level_m": float(row["level_m"])} for row in csv.DictReader(lines)]


def published_rows(
    run: Mapping[str, Any], names: Sequence[str], published: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """The run's final level minus every tabulated level: the table of numbers."""
    rows: list[dict[str, Any]] = []
    for entry in published:
        k = names.index(str(entry["point"]))
        value = float(run["level_m"][-1, k])
        rows.append(
            {
                "run": run["scheme"],
                "point": entry["point"],
                "source": entry["source"],
                "published_m": entry["level_m"],
                "run_m": value,
                "run_minus_published_m": value - float(entry["level_m"]),
                "where": f"{entry['table']}, {entry['page']}",
            }
        )
    return rows


def format_published(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    return [
        f"  {row['run']:<12} {row['point']:<9} {row['source']:<22} {row['published_m']:7.2f}"
        f"  run {row['run_m']:7.3f}  {row['run_minus_published_m']:+.3f}"
        for row in rows
    ]


def save_levels(
    runs: Sequence[Mapping[str, Any]], names: Sequence[str], bands: Sequence[Band], out: Path
) -> None:
    """Level against time at the five marks, with the two bands at the end."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt_any: Any = plt
    fig, axes = plt_any.subplots(len(names), 1, figsize=(9, 2.6 * len(names)), sharex=True)
    for k, name in enumerate(names):
        ax = axes[k]
        for run in runs:
            ax.plot(run["times_s"], run["level_m"][:, k], label=run["scheme"])
        t1 = float(runs[0]["times_s"][-1])
        for band in bands:
            if band.point.split()[0] != name:
                continue
            low, high = band.widened
            models = band.point.endswith("models")
            ax.fill_between(
                [t1 - 80.0, t1],
                low,
                high,
                color="tab:orange" if models else "0.5",
                alpha=0.25,
                label="MIKE/TUFLOW ±0.1" if models else "physical model to mark ±0.1",
            )
        ax.set_title(name)
        ax.set_ylabel("Level [m AHD]")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    axes[-1].set_xlabel("Time [s]")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt_any.close(fig)


def save_maps(run: Mapping[str, Any], out_dir: Path, *, gif: bool) -> None:
    workflow = run["workflow"]
    tag = run["scheme"]
    t_end = float(run["times_s"][-1])
    save_depth_png(workflow, run["h_final"], t_end, out_dir / f"merewether-{tag}-final-depth.png")
    if gif:
        frames, frame_times = resample_snapshots_uniform(
            run["snapshots"], [float(t) for t in run["snap_times"]], GIF_FRAMES
        )
        save_depth_gif(
            workflow,
            frames,
            frame_times,
            out_dir / f"merewether-{tag}-depth-2d.gif",
            vmax=GIF_VMAX_M,
            title_prefix=f"Merewether, {tag} — ",
        )


def _json_ready(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path(".tmp/merewether-bench"))
    parser.add_argument("--t-end", type=float, default=T_END_S)
    parser.add_argument("--repeats", type=int, default=2, help="2 or more checks repeat runs")
    parser.add_argument("--warmup", type=int, default=0, help="untimed runs before the first")
    parser.add_argument("--cfl", type=float, default=None)
    parser.add_argument("--schemes", default="fv1_heun,muscl_heun")
    add_flux_argument(parser)
    parser.add_argument("--gif", action="store_true", help="depth animation")
    return parser


def dataset_folder(given: Path | None) -> Path:
    """``given``, or the fetched dataset; ``MissingDataError`` names the recipe."""
    if given is not None:
        if not given.is_dir():
            raise MissingDataError(f"{given} is not a folder")
        return given
    return require(DATASET_KEY, DEM_FILENAME).parent


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    schemes = parse_schemes(args.schemes)
    second = second_order(schemes)
    try:
        folder = dataset_folder(args.dataset_dir)
    except MissingDataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    case = build_case(folder)
    names = case.point_names
    bands = load_bands(ASSET_DIR / BANDS_FILENAME)
    published = load_published(ASSET_DIR / PUBLISHED_FILENAME)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    correctness: list[dict[str, Any]] = []
    performance: list[dict[str, Any]] = []
    items: list[CheckItem] = []
    published_table: list[dict[str, Any]] = []
    shown: list[dict[str, Any]] = []
    for scheme in schemes:
        runs: list[dict[str, Any]] = []
        warmup = max(0, args.warmup)
        for k in range(warmup + max(1, args.repeats)):
            run = run_case(
                case,
                args.output_dir,
                t_end_s=args.t_end,
                cfl=args.cfl,
                scheme=scheme,
                flux=args.flux,
            )
            if k < warmup:
                continue
            if k == warmup:
                save_maps(run, args.output_dir, gif=args.gif)
            run["snapshots"], run["snap_times"], run["workflow"] = [], [], None
            runs.append(run)
        first = runs[0]
        rows = evaluate(first, names)
        identical = len({run["hash"] for run in runs}) == 1 if len(runs) > 1 else None
        rows.append({"case": "repeat runs", "runs": len(runs)})
        for row in rows:
            row["case"] = f"{scheme}: {row['case']}"
        correctness += rows
        items += run_checks(
            first, names, bands, published, repeats=len(runs), repeats_identical=identical
        )
        published_table += published_rows(first, names, published)
        performance.append(
            {
                "case": scheme,
                "solver_impl": "gpu_resident_batch",
                "cells": first["n_cells"],
                "steps": first["steps"],
                "wall_s": first["wall_s"],
            }
        )
        shown.append(first)
    save_levels(shown, names, bands, args.output_dir / "merewether-levels.png")
    checks = checks_summary(BENCHMARK, items)
    level_rows = band_rows(items)
    summary = {
        "gates": {"GATE_BALANCE_REL": GATE_BALANCE_REL, "GATE_INJECTED_REL": GATE_INJECTED_REL},
        "setup": {
            "dx_m": case.dx_m,
            "grid": list(case.bed.shape),
            "cells": case.cell_count,
            "building_cells": int(case.building.sum()),
            "road_cells": int((case.manning[case.open_cells] == MANNING_ROAD).sum()),
            "inflow_m3s": INFLOW_M3S,
            "t_end_s": args.t_end,
            "points": {
                name: {
                    "xy": case.points[k].tolist(),
                    "cell_xy": {r["scheme"]: _json_ready(r["cell_xy"][k]) for r in shown},
                    "cell_distance_m": {r["scheme"]: float(r["cell_distance_m"][k]) for r in shown},
                }
                for k, name in enumerate(names)
            },
        },
        "correctness": correctness,
        "performance": performance,
        "comparison": run_band_comparison(level_rows, "fv1_heun", second),
        "published_levels": published_table,
        "checks": checks,
        "passed": checks["passed"],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "checks"}, indent=2))
    for line in format_band_rows(level_rows):
        print(line)
    for line in format_published(published_table):
        print(line)
    print("\n".join(format_checks(checks)))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
