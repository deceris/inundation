"""A Coruña rain street: measured rainfall-runoff on a 100 m² laboratory street.

Data: "Experimental dataset on a large-scale urban drainage physical facility", E. Sañudo,
L. Cea, J. Puertas, J. Naves, J. Anta, University of A Coruña (CITEEC), Zenodo record
7941067, DOI 10.5281/zenodo.7941067, licence CC BY 4.0. The derived inputs in
``benchmark_assets/coruna/coruna.npz`` are cropped and resampled from that dataset
(``--build-assets`` rebuilds them from the downloaded files and checks their SHA-256).

The facility is a T-intersection street, 15 m by 3.1 m with a 2.5 m side street, under a
rainfall simulator. Rain falls for 240 s from t = 120 s of each 600 s record (the inlets
start to rise at 120 to 125 s and to fall at about 355 s in every test). Hyetographs H1,
H2 and H3 are 30, 50 and 80 mm/h; the measured intensity map of each falls on the cells.
Set 1 (T01 to T03) is rain only; Set 2 (T07 to T09) adds 1 L/s at each runoff generator,
at the west end of the street and at the end of the side street. The database labels
flows m³/s; they are L/s.

The street drains into a sewer this solver does not model. Water leaves the surface
through four kerb inlets (0.5 m by 0.2 m), four manhole covers (leaky lids) and a grate
across the roadway at the downstream end. The model:

- 5 cm quad cells, one per pixel of the dataset's 5 cm DEM, clipped to the street
  polygon of the dataset's Iber geometry and cut at the grate (about 19 000 cells).
  The DEM grid is the model grid, as in the EA benchmarks, so the mesh is built here
  and not by pavé (``allow_unverified_mesh``).
- Manning's n 0.016 on every cell, fixed before any run; 0.012 and 0.020 are reported.
- The grate is an overfall: a Stage open boundary far below the bed, so the ghost is
  dry and the water that reaches the edge falls out.
- The manhole covers take their measured steady flow (Set 1 only: Set 2 has no manhole
  data), shaped in time by the measured total inlet flow.
- Variant ``prescribed``: each inlet takes its measured flow as a sink, 5 s means. The
  inlet hydrographs are then inputs (reported only, see below).
- Variant ``free``: each inlet is a hole in the mesh with the grate's overfall on its
  edges, so all water that reaches it leaves. The solver predicts the inlet hydrographs.
- Set 2 starts from a 600 s spin-up with the generators on (and, for ``prescribed``,
  the pre-rain inlet flows), the steady state the tests start from.

Checks (``run_checks``; the rule is docs/implementation/72-checks-and-explanations/plan.md).
Every check passes or fails and a failed one fails the benchmark; the written explanation
of a known failure stands beside its check in the code and does not change the verdict.

- Every run: finite, no negative depth, the volume balance within 1e-4 of the water that
  entered (the limit effort 61 fixed for this street), and repeat runs bit-identical when
  more than one was made. The balance fails wherever a run has prescribed sinks (the
  covers of Set 1, the inlets of ``prescribed``): a sink on a dry cell drops the water it
  asked for without counting it.
- Variant ``free`` at n 0.016, every inlet of all six tests: time to half of the steady
  rise (mean over 300-350 s minus the mean over 60-115 s), and of the fall after the
  rain, within ±15 s of the measured one; its share of the total steady inlet flow within
  the measured closure error plus 5 points. The closure error is
  |(inlets + manholes + grate) / rain on the street - 1| of that test; Set 2 has no
  manhole or grate data, so its margin is the 5 points alone.
- The same runs of Set 1: the total steady inlet flow and the grate's steady flow, model
  over measured, within 1 ± (closure + 0.05), the band effort 61 fixed for steady flows
  against this laboratory.

The 15 s allowance: the rain start is known to about 5 s, and the travel time scales as
n^0.6, so n from 0.012 to 0.020 moves a 30 to 60 s rise by about 10 s. These limits were
fixed before any run (the timing and share ones in this harness, the flow ratio and the
balance in effort 61's plan); none was set from a result.

Shown as context, each with its reason in the code:

- The depths at the gauges, in every run. Their rises are 1.4 to 5.2 mm, below the
  lidar DEM's accuracy of about 5 mm. In the ``free`` run the median model/measured rise
  over gauges 2 to 8 is 1.3 to 1.5; gauges 3 and 4 sit in pits of the DEM (2 and 3 to 5
  times the measured rise). Gauges 1 and 9 rise less than 1 mm.
- The total inlet flow of Set 2: the model has no cover outflow there (none was
  measured), so its inlets take that water too.
- The inlet times and shares at n 0.012 and 0.020: runs with a roughness other than the
  one fixed for the test (they move the inlet times by 2 to 4 s and the shares by less
  than 1 point).
- The grate of the ``prescribed`` variant. A sink spread over an inlet's 40 cells cannot
  take its measured rate while part of the inlet is dry: 6 to 12 % of the inlet volume
  stays on the street, the gutter downstream runs deeper and the grate takes about 1.5
  times its measured flow. The variant tests that sink, not the surface flow; its inlet
  flows are inputs.

``prescribed`` and the two other roughness values carry the health checks only; the
validation report runs them at full depth.

Known findings (RTX 2060, 2026-12-19; M1 Max, 2026-12-28). T01 (30 mm/h): inlets 3 and 4
rise 24 s and 17 s early: the model has no initial losses, and the water the real
surface holds back counts most at low rain. Inlet 4's share is 10.7 points low (margin
9.4), and in every test inlets 2 and 3 take 5 to 11 points too much: a free sink takes
all the water that reaches it, where the real inlets pass about 15 to 20 % of their
approach flow on downstream (the inlets have no capture efficiency in the model).

Run::

    .venv/bin/python -m inundation.bench.coruna
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from inundation.bench.common import (
    CheckItem,
    Explanation,
    add_flux_argument,
    add_scheme_argument,
    check_near,
    check_true,
    checks_summary,
    context,
    format_checks,
    hash_array,
    health_checks,
    load_ascii_grid,
    merge_check_blocks,
    write_mesh_parquet,
)
from inundation.workflow import (
    Inflow,
    OpenBoundary,
    PolygonSource,
    SimulationPhase,
    Stage,
    SWEWorkflow,
    WorkflowConfig,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from numpy.typing import NDArray

    from inundation.workflow import BoundaryCondition, WorkflowResult

DEFAULT_ASSET = Path(__file__).resolve().parents[2] / "benchmark_assets" / "coruna" / "coruna.npz"
# SHA-256 of the dataset files the assets come from (Zenodo record 7941067).
RAW_SHA256 = {
    "02_Geometries.zip": "efc8394f6389a0de17361076d0ca0afb9458364739bc4baebc527f21bef1ed0d",
    "03_Rain_intensity_maps.zip": "09d479d85d53acb0c18b32778313f84b6bef3e1760f4c03de06051cbc1af3eeb",
    "04_Digital_Elevation_Models.zip": (
        "bb62325021656ecfd5024c78e4a411075467e859d198b5f5cc4e67c67f3f4b3f"
    ),
    "06_Hydraulic_tests_database.zip": (
        "fcd25ed7de5e0f37516dcca0e5815cdd2de63628fb728ef4a6c4d120a88e9750"
    ),
}


@dataclass(frozen=True)
class Test:
    """One laboratory test: its database table, the rain on it, and its set."""

    name: str
    table: str
    rain_mm_h: int
    generators: bool


TESTS = {
    t.name: t
    for t in (
        Test("T01", "T01_exp_post_block_wet_H1", 30, False),
        Test("T02", "T02_exp_post_block_wet_H2", 50, False),
        Test("T03", "T03_exp_post_block_wet_H3", 80, False),
        Test("T07", "T07_exp_post_block_runoff_H1", 30, True),
        Test("T08", "T08_exp_post_block_runoff_H2", 50, True),
        Test("T09", "T09_exp_post_block_runoff_H3", 80, True),
    )
}
VARIANTS = ("prescribed", "free")
N_INLETS = 4
N_GAUGES = 9
# The street ends at the grate's upstream edge; the grate spans the roadway.
GRATE_X_M = 7.306
ROADWAY_Y_M = (-1.25, 1.26)
SIDE_STREET_X_M = (0.043, 2.543)
GENERATOR_M3S = 1e-3
# The street's longitudinal slope; the generators' water enters by Manning conveyance.
GENERATOR_ENERGY_SLOPE = 0.01
# Far below the bed: the ghost beyond an inlet or the grate is dry.
OVERFALL_LEVEL_M = -10.0

MANNING_N = 0.016
RAIN_ON_S = 120.0
RAIN_OFF_S = 360.0
T_END_S = 600.0
SPINUP_S = 600.0
PHASE_S = 5.0
OUTPUT_S = 1.0
BASE_WINDOW_S = (60.0, 115.0)
STEADY_WINDOW_S = (300.0, 350.0)
SMOOTH_S = 5
GAUGES_SCORED = (2, 3, 4, 5, 6, 7, 8)
GATE_TIME_S = 15.0
GATE_SHARE_MARGIN = 0.05
# Steady flows, model over measured: 1 ± (closure + this), from effort 61's plan.
GATE_FLOW_RATIO = 0.05
# Volume balance, as a share of the water that entered: effort 61's plan, hard gate 4.
GATE_VOLUME_REL = 1e-4
# The runs judged against the laboratory: this variant at MANNING_N.
JUDGED_VARIANT = "free"
BENCHMARK = "coruna"


# --- assets -----------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _street_polygons(geometry_zip: Path) -> tuple[Any, list[Any], list[Any]]:
    """The street (cut at the grate), the four inlets and the four manhole covers, by x."""
    import geopandas as gpd
    import shapely
    from shapely.ops import polygonize, unary_union

    frame: Any = gpd.read_file(f"zip://{geometry_zip}!surface_geometry_input_Iber.shp")
    pieces: list[Any] = list(polygonize(unary_union(list(frame.geometry))))
    inlets = sorted((p for p in pieces if abs(p.area - 0.1) < 1e-3), key=lambda p: p.centroid.x)
    manholes = sorted(
        (p for p in pieces if abs(p.area - 0.2643) < 2e-3), key=lambda p: p.centroid.x
    )
    # Roofs are the big pieces beside the street; the outflow channel lies beyond the grate.
    street = [
        p
        for p in pieces
        if p.centroid.x < GRATE_X_M and not (p.area > 5.0 and abs(p.centroid.y) > 1.4)
    ]
    cut: Any = shapely.box(-100.0, -100.0, GRATE_X_M, 100.0)
    return unary_union(street).intersection(cut), inlets, manholes


def build_assets(raw_dir: Path, out_path: Path) -> None:
    """Crop and resample the downloaded dataset into the harness's npz (see module doc)."""
    import shapely

    for name, digest in RAW_SHA256.items():
        if _sha256(raw_dir / name) != digest:
            raise ValueError(f"{name} does not match its SHA-256")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name in ("03_Rain_intensity_maps.zip", "04_Digital_Elevation_Models.zip"):
            with zipfile.ZipFile(raw_dir / name) as archive:
                archive.extractall(work)
        with zipfile.ZipFile(raw_dir / "06_Hydraulic_tests_database.zip") as archive:
            archive.extract("experimental_database.db", work)
            archive.extract("measuring_points_info.csv", work)
        dem = load_ascii_grid(work / "SURFACE.asc")
        street, inlets, manholes = _street_polygons(raw_dir / "02_Geometries.zip")
        xx, yy = np.meshgrid(dem.x, dem.y)
        inside = np.asarray(shapely.contains_xy(street, xx, yy), dtype=np.bool_)
        if bool((inside & ~np.isfinite(dem.z)).any()):
            raise ValueError("the DEM has no data under part of the street")
        rain: dict[str, NDArray[np.float32]] = {}
        for mm in (30, 50, 80):
            grid = load_ascii_grid(work / f"rain_intensity_{mm}mmh.asc")
            col = np.clip(np.rint((xx - grid.x[0]) / grid.cellsize), 0, grid.x.size - 1)
            row = np.clip(np.rint((yy - grid.y[0]) / grid.cellsize), 0, grid.y.size - 1)
            rain[f"rain_{mm}"] = np.maximum(
                grid.z[row.astype(np.int64), col.astype(np.int64)], 0.0
            ).astype(np.float32)
        gauges = np.zeros((N_GAUGES, 2))
        for line in (
            (work / "measuring_points_info.csv").read_text(encoding="utf-8-sig").splitlines()
        ):
            fields = line.split(";")
            if fields[0].startswith("D_S"):
                gauges[int(fields[0][3:]) - 1] = (float(fields[3]), float(fields[4]))
        series: dict[str, NDArray[np.float64]] = {}
        db = sqlite3.connect(f"file:{work / 'experimental_database.db'}?mode=ro", uri=True)
        try:
            for test in TESTS.values():
                # The table names are this module's constants.
                cursor = db.execute(f'SELECT * FROM "{test.table}"')  # noqa: S608
                columns = [c[0] for c in cursor.description]
                rows = np.array(
                    [[np.nan if v is None else v for v in r] for r in cursor.fetchall()],
                    dtype=np.float64,
                )

                def col_of(
                    name: str,
                    rows: NDArray[np.float64] = rows,
                    columns: list[str] = columns,
                ) -> NDArray[np.float64]:
                    if name not in columns:
                        return np.full(rows.shape[0], np.nan)
                    return rows[:, columns.index(name)]

                # Flows are L/s in the database whatever their label says; stored in m³/s.
                series[f"{test.name}_time"] = col_of("Time[s]")
                series[f"{test.name}_inlets"] = 1e-3 * np.column_stack(
                    [col_of(f"Inlet_{k}[m3/s]") for k in range(1, N_INLETS + 1)]
                )
                series[f"{test.name}_manholes"] = 1e-3 * np.array(
                    [np.nanmean(col_of(f"In_Manhole_{k}[m3/s]")) for k in range(1, 5)]
                    if "In_Manhole_1[m3/s]" in columns
                    else [np.nan] * 4
                )
                series[f"{test.name}_grate"] = 1e-3 * np.array(
                    [np.nanmean(col_of("Inlet_5[m3/s]"))]
                    if bool(np.isfinite(col_of("Inlet_5[m3/s]")).any())
                    else [np.nan]
                )
                series[f"{test.name}_depth"] = np.column_stack(
                    [col_of(f"d_gauge_{k:02d}[m]") for k in range(1, N_GAUGES + 1)]
                )
        finally:
            db.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        dem_z=dem.z.astype(np.float32),
        dem_x0=np.float64(dem.x[0] - 0.5 * dem.cellsize),
        dem_y0=np.float64(dem.y[0] - 0.5 * dem.cellsize),
        dem_cell=np.float64(dem.cellsize),
        street_mask=inside,
        inlet_boxes=np.array([p.bounds for p in inlets]),
        manhole_boxes=np.array([p.bounds for p in manholes]),
        gauges=gauges,
        **rain,
        **{k: v.astype(np.float32) for k, v in series.items()},
    )


# --- case -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Assets:
    """The npz's arrays, by name."""

    data: Mapping[str, NDArray[Any]]

    def __getitem__(self, key: str) -> NDArray[Any]:
        return self.data[key]


def load_assets(path: Path) -> Assets:
    with np.load(path) as npz:
        return Assets({k: npz[k] for k in npz.files})


@dataclass(frozen=True)
class Mesh:
    """Kept DEM pixels as cells, with the rings of the inlet holes in the free variant."""

    cell: float
    x0: float
    y0: float
    keep: NDArray[np.bool_]  # (ny, nx)
    bed: NDArray[np.float64]  # (ny, nx)
    inlet_rings: list[list[tuple[float, float]]]  # each inlet's cells' outline

    def centre(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        ny, nx = self.keep.shape
        return (
            self.x0 + (np.arange(nx) + 0.5) * self.cell,
            self.y0 + (np.arange(ny) + 0.5) * self.cell,
        )


def _box_cells(mesh_x: NDArray[np.float64], mesh_y: NDArray[np.float64], box: Any) -> Any:
    xmin, ymin, xmax, ymax = (float(v) for v in box)
    cols = np.flatnonzero((mesh_x > xmin) & (mesh_x < xmax))
    rows = np.flatnonzero((mesh_y > ymin) & (mesh_y < ymax))
    return rows, cols


def build_mesh(assets: Assets, variant: str) -> Mesh:
    cell = float(assets["dem_cell"])
    x0, y0 = float(assets["dem_x0"]), float(assets["dem_y0"])
    keep = assets["street_mask"].astype(np.bool_).copy()
    ny, nx = keep.shape
    xs, ys = x0 + (np.arange(nx) + 0.5) * cell, y0 + (np.arange(ny) + 0.5) * cell
    rings: list[list[tuple[float, float]]] = []
    for box in assets["inlet_boxes"]:
        rows, cols = _box_cells(xs, ys, box)
        rx = (x0 + cols[0] * cell, x0 + (cols[-1] + 1) * cell)
        ry = (y0 + rows[0] * cell, y0 + (rows[-1] + 1) * cell)
        rings.append(
            [(rx[0], ry[0]), (rx[1], ry[0]), (rx[1], ry[1]), (rx[0], ry[1]), (rx[0], ry[0])]
        )
        if variant == "free":
            keep[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1] = False
    return Mesh(cell, x0, y0, keep, assets["dem_z"].astype(np.float64), rings)


def write_mesh(mesh: Mesh, path: Path) -> None:
    ny, nx = mesh.keep.shape
    xs = mesh.x0 + np.arange(nx + 1) * mesh.cell
    ys = mesh.y0 + np.arange(ny + 1) * mesh.cell
    xv, yv = np.meshgrid(xs, ys)
    verts = np.column_stack([xv.ravel(), yv.ravel()])
    rows, cols = np.nonzero(mesh.keep)
    corner = rows * (nx + 1) + cols
    quads = np.column_stack([corner, corner + 1, corner + nx + 2, corner + nx + 1]).astype(np.int32)
    write_mesh_parquet(path, verts, quads, mesh.bed[rows, cols].astype(np.float32))


def _ring(box: Sequence[float]) -> list[tuple[float, float]]:
    xmin, ymin, xmax, ymax = (float(v) for v in box)
    return [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax), (xmin, ymin)]


def boundaries(mesh: Mesh, test: Test, variant: str) -> list[OpenBoundary]:
    ny, nx = mesh.keep.shape
    tol = 0.25 * mesh.cell
    x_end = mesh.x0 + (int(np.flatnonzero(mesh.keep.any(axis=0)).max()) + 1) * mesh.cell
    stretches = [OpenBoundary("grate", [(x_end, ROADWAY_Y_M[0]), (x_end, ROADWAY_Y_M[1])], tol)]
    if variant == "free":
        stretches += [
            OpenBoundary(f"inlet{k + 1}", ring, tol) for k, ring in enumerate(mesh.inlet_rings)
        ]
    if test.generators:
        x_start = mesh.x0 + int(np.flatnonzero(mesh.keep.any(axis=0)).min()) * mesh.cell
        y_start = mesh.y0 + int(np.flatnonzero(mesh.keep.any(axis=1)).min()) * mesh.cell
        stretches += [
            OpenBoundary("sd1", [(x_start, ROADWAY_Y_M[0]), (x_start, ROADWAY_Y_M[1])], tol),
            OpenBoundary(
                "sd2", [(SIDE_STREET_X_M[0], y_start), (SIDE_STREET_X_M[1], y_start)], tol
            ),
        ]
    del ny, nx
    return stretches


def window_mean(
    times: NDArray[np.float64], values: NDArray[np.float64], start: float, end: float
) -> NDArray[np.float64]:
    """Mean over [start, end) of each column, ignoring NaN."""
    rows = (times >= start) & (times < end)
    return np.asarray(np.nanmean(values[rows], axis=0), dtype=np.float64)


def phases(assets: Assets, test: Test, variant: str) -> list[SimulationPhase]:
    """5 s phases over the record: rain, measured sinks and generators (see module doc)."""
    times = assets[f"{test.name}_time"]
    inlets = np.clip(np.nan_to_num(assets[f"{test.name}_inlets"]), 0.0, None)
    manholes = assets[f"{test.name}_manholes"]
    steady_total = float(window_mean(times, inlets, *STEADY_WINDOW_S).sum())
    inlet_rings = [_ring(b) for b in assets["inlet_boxes"]]
    manhole_rings = [_ring(b) for b in assets["manhole_boxes"]]
    rain = test.rain_mm_h / 3.6e6
    open_names = ["grate"] + ([f"inlet{k}" for k in range(1, 5)] if variant == "free" else [])
    overfall: dict[str, BoundaryCondition] = {n: Stage(OVERFALL_LEVEL_M) for n in open_names}
    if test.generators:
        overfall |= {
            "sd1": Inflow(GENERATOR_M3S, GENERATOR_ENERGY_SLOPE),
            "sd2": Inflow(GENERATOR_M3S, GENERATOR_ENERGY_SLOPE),
        }

    def sinks(q_inlets: NDArray[np.float64]) -> list[PolygonSource]:
        out: list[PolygonSource] = []
        if variant == "prescribed":
            out += [
                PolygonSource(-float(q), [ring])
                for q, ring in zip(q_inlets, inlet_rings, strict=True)
                if q > 0.0
            ]
        if bool(np.isfinite(manholes).all()) and steady_total > 0.0:
            shape = float(q_inlets.sum()) / steady_total
            out += [
                PolygonSource(-float(q) * shape, [ring])
                for q, ring in zip(manholes, manhole_rings, strict=True)
                if q * shape > 0.0
            ]
        return out

    schedule: list[SimulationPhase] = []
    if test.generators:
        base = window_mean(times, inlets, 0.0, RAIN_ON_S - 5.0)
        schedule.append(SimulationPhase(SPINUP_S, sinks(base), overfall))
    for k in range(round(T_END_S / PHASE_S)):
        start = k * PHASE_S
        q = window_mean(times, inlets, start, start + PHASE_S)
        raining = RAIN_ON_S <= start < RAIN_OFF_S
        schedule.append(
            SimulationPhase(PHASE_S, sinks(q), overfall, rain_m_per_s=rain if raining else 0.0)
        )
    return schedule


# --- run --------------------------------------------------------------------------------


def _unique_times(result: WorkflowResult) -> NDArray[np.int64]:
    """Indices of the last snapshot at each time (a phase repeats the previous one's end)."""
    times = np.asarray(result.snap_times, dtype=np.float64)
    keep = np.r_[np.diff(times) > 0.0, True]
    return np.flatnonzero(keep)


@dataclass(frozen=True)
class RunHooks:
    """What another harness changes in ``run_case``; the defaults change nothing.

    ``mesh_path`` is a mesh file the caller wrote (of ``build_mesh(assets, variant)``'s
    grid), ``config`` extra ``WorkflowConfig`` fields, ``schedule`` the phases in place of
    ``phases()``; ``prepared`` is called with the workflow after ``prepare()`` and
    ``finished`` with the run's result.
    """

    mesh_path: Path | None = None
    config: Mapping[str, Any] | None = None
    schedule: Sequence[SimulationPhase] | None = None
    prepared: Callable[[SWEWorkflow], None] | None = None
    finished: Callable[[WorkflowResult], None] | None = None


def run_case(
    assets: Assets,
    test: Test,
    variant: str,
    work_dir: Path,
    *,
    manning_n: float,
    cfl: float | None,
    scheme: str = "fv1_heun",
    flux: str = "hllc",
    hooks: RunHooks | None = None,
) -> dict[str, Any]:
    hooks = hooks or RunHooks()
    mesh = build_mesh(assets, variant)
    mesh_path = hooks.mesh_path or work_dir / f"coruna-{variant}.parquet"
    if not mesh_path.exists():
        write_mesh(mesh, mesh_path)
    workflow = SWEWorkflow(
        WorkflowConfig(
            mesh_source=str(mesh_path),
            # The DEM grid is the mesh; pavé never judged it.
            allow_unverified_mesh=True,
            manning_n=manning_n,
            output_interval_s=OUTPUT_S,
            dt_max=OUTPUT_S,
            cfl_interval=1,
            cfl=cfl,
            scheme=scheme,
            flux=flux,
            progress=False,
            track_clamp_mass=True,
            open_boundaries=boundaries(mesh, test, variant),
            **(hooks.config or {}),
        )
    )
    workflow.prepare()
    if hooks.prepared is not None:
        hooks.prepared(workflow)
    geom = workflow.geom
    if geom is None:
        raise RuntimeError("prepare() left no geometry")
    centroid = np.asarray(geom.world_centroid, dtype=np.float64)
    area = np.asarray(geom.area, dtype=np.float64)
    ny, nx = mesh.keep.shape
    col = np.floor((centroid[:, 0] - mesh.x0) / mesh.cell).astype(np.int64)
    row = np.floor((centroid[:, 1] - mesh.y0) / mesh.cell).astype(np.int64)
    rain_map = assets[f"rain_{test.rain_mm_h}"].astype(np.float64)[row, col]
    # Per-cell rain: the phase's nominal rate falls on area * map / nominal.
    workflow.rain_area = area * rain_map / test.rain_mm_h
    schedule = hooks.schedule or phases(assets, test, variant)
    start = time.perf_counter()
    result = workflow.run(schedule)
    wall_s = time.perf_counter() - start
    if hooks.finished is not None:
        hooks.finished(result)

    offset = SPINUP_S if test.generators else 0.0
    keep = _unique_times(result)
    times = np.asarray(result.snap_times, dtype=np.float64)[keep] - offset
    gauge_cells = [
        int(np.argmin(np.hypot(centroid[:, 0] - x, centroid[:, 1] - y)))
        for x, y in assets["gauges"]
    ]
    depth = np.stack([result.snapshots[int(k)][gauge_cells] for k in keep]).astype(np.float64)
    flows: dict[str, NDArray[np.float64]] = {}
    out_m3 = 0.0
    in_m3 = 0.0
    for name, volumes in result.boundary_volumes_m3.items():
        v = np.asarray(volumes, dtype=np.float64)[keep]
        flows[name] = np.r_[0.0, np.diff(v[:, 0] - v[:, 1]) / np.diff(times)]
        out_m3 += float(v[-1, 0])
        in_m3 += float(v[-1, 1])
    h_final = np.asarray(result.h_final, dtype=np.float64)
    injected = float(result.volume_injected_m3)
    clamp = float(result.clamp_mass_m3 or 0.0)
    # The source kernel clamps a sink at an empty cell without counting it: what the
    # measured sinks asked for and the model did not bring to them.
    shortfall = result.volume_final_m3 + out_m3 - in_m3 - injected - clamp
    del ny, nx
    return {
        "test": test.name,
        "variant": variant,
        "manning_n": manning_n,
        "cells": int(geom.N),
        "times_s": times,
        "depth_m": depth,
        "flows_m3s": flows,
        "rain_on_street_m3s": float((area * rain_map).sum() / 3.6e6),
        "sink_shortfall_m3": shortfall,
        "inflow_m3": in_m3,
        "clamp_m3": clamp,
        "finite": bool(np.isfinite(h_final).all()),
        "h_min_m": float(h_final.min()),
        "hash": hash_array(result.h_final),
        "steps": result.steps_total,
        "wall_s": wall_s,
    }


# --- scoring ----------------------------------------------------------------------------


def on_seconds(times: NDArray[np.float64], values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Mean of each column per whole second 0..T_END_S-1, then a SMOOTH_S s running mean."""
    bins = np.floor(times).astype(np.int64)
    out = np.full((round(T_END_S), values.shape[1]), np.nan)
    for s in range(out.shape[0]):
        rows = bins == s
        if rows.any():
            out[s] = np.nanmean(values[rows], axis=0)
    kernel = np.ones(SMOOTH_S) / SMOOTH_S
    pad = SMOOTH_S // 2
    padded = np.pad(out, ((pad, pad), (0, 0)), mode="edge")
    return np.stack(
        [np.convolve(padded[:, j], kernel, mode="valid") for j in range(out.shape[1])], axis=1
    )


@dataclass(frozen=True)
class Response:
    """A series' rise to rain: base, steady value, and times to half rise and half fall."""

    base: NDArray[np.float64]
    steady: NDArray[np.float64]
    t_rise_s: NDArray[np.float64]
    t_fall_s: NDArray[np.float64]

    @property
    def rise(self) -> NDArray[np.float64]:
        return self.steady - self.base


def response(per_second: NDArray[np.float64]) -> Response:
    t = np.arange(per_second.shape[0], dtype=np.float64)
    base = window_mean(t, per_second, *BASE_WINDOW_S)
    steady = window_mean(t, per_second, *STEADY_WINDOW_S)
    half = base + 0.5 * (steady - base)
    rises, falls = [], []
    for j in range(per_second.shape[1]):
        up = np.flatnonzero((t >= RAIN_ON_S) & (per_second[:, j] >= half[j]))
        down = np.flatnonzero((t >= RAIN_OFF_S) & (per_second[:, j] <= half[j]))
        rises.append(float(t[up[0]]) if up.size else np.nan)
        falls.append(float(t[down[0]]) if down.size else np.nan)
    return Response(base, steady, np.array(rises), np.array(falls))


def measured_closure(assets: Assets, test: Test, rain_m3s: float) -> float:
    """|(inlets + manholes + grate) / rain on the street - 1| over the steady window."""
    times = assets[f"{test.name}_time"]
    inlets = float(window_mean(times, assets[f"{test.name}_inlets"], *STEADY_WINDOW_S).sum())
    captured = (
        inlets
        + float(assets[f"{test.name}_manholes"].sum())
        + float(assets[f"{test.name}_grate"][0])
    )
    return abs(captured / rain_m3s - 1.0)


def evaluate(assets: Assets, run: dict[str, Any], gated: bool) -> dict[str, Any]:
    test = TESTS[run["test"]]
    times = assets[f"{test.name}_time"]
    reasons: list[str] = []
    if not run["finite"] or run["h_min_m"] < 0.0:
        reasons.append("depth not finite or negative")
    row: dict[str, Any] = {
        "case": f"{test.name} {run['variant']} n={run['manning_n']}",
        "cells": run["cells"],
        "sink_shortfall_m3": run["sink_shortfall_m3"],
        "clamp_m3": run["clamp_m3"],
        "grate_steady_m3s": float(
            window_mean(run["times_s"], run["flows_m3s"]["grate"][:, None], *STEADY_WINDOW_S)[0]
        ),
        "grate_measured_m3s": float(assets[f"{test.name}_grate"][0]),
    }
    # Depths at the gauges, both variants, reported only: the rises are below the DEM's
    # accuracy (module doc).
    measured = response(on_seconds(times, assets[f"{test.name}_depth"]))
    model = response(on_seconds(run["times_s"], run["depth_m"]))
    g = np.array(GAUGES_SCORED) - 1
    row |= {
        "rise_measured_mm": (1e3 * measured.rise).round(2).tolist(),
        "rise_model_mm": (1e3 * model.rise).round(2).tolist(),
        "t_rise_measured_s": measured.t_rise_s.tolist(),
        "t_rise_model_s": model.t_rise_s.tolist(),
        "t_fall_measured_s": measured.t_fall_s.tolist(),
        "t_fall_model_s": model.t_fall_s.tolist(),
        "median_rise_ratio": float(np.nanmedian((model.rise / measured.rise)[g])),
        "median_t_rise_diff_s": float(np.nanmedian((model.t_rise_s - measured.t_rise_s)[g])),
        "median_t_fall_diff_s": float(np.nanmedian((model.t_fall_s - measured.t_fall_s)[g])),
    }
    # The model predicts the inlets when the run carries their flows (free, network).
    if "inlet1" in run["flows_m3s"]:
        model_q = np.column_stack([run["flows_m3s"][f"inlet{k}"] for k in range(1, 5)])
        measured = response(on_seconds(times, np.nan_to_num(assets[f"{test.name}_inlets"])))
        model = response(on_seconds(run["times_s"], model_q))
        share_measured = measured.steady / measured.steady.sum()
        share_model = model.steady / model.steady.sum()
        row |= {
            "inlet_steady_measured_ls": (1e3 * measured.steady).round(4).tolist(),
            "inlet_steady_model_ls": (1e3 * model.steady).round(4).tolist(),
            "share_measured": share_measured.round(3).tolist(),
            "share_model": share_model.round(3).tolist(),
            "inlet_t_rise_measured_s": measured.t_rise_s.tolist(),
            "inlet_t_rise_model_s": model.t_rise_s.tolist(),
            "inlet_t_fall_measured_s": measured.t_fall_s.tolist(),
            "inlet_t_fall_model_s": model.t_fall_s.tolist(),
        }
        if gated:
            closure = measured_closure(assets, test, run["rain_on_street_m3s"])
            margin = closure + GATE_SHARE_MARGIN
            row["closure"] = closure
            for k in range(N_INLETS):
                d_rise = model.t_rise_s[k] - measured.t_rise_s[k]
                d_fall = model.t_fall_s[k] - measured.t_fall_s[k]
                if not abs(d_rise) <= GATE_TIME_S:
                    reasons.append(f"inlet {k + 1} rise time off by {d_rise:.0f} s")
                if not abs(d_fall) <= GATE_TIME_S:
                    reasons.append(f"inlet {k + 1} fall time off by {d_fall:.0f} s")
                d_share = share_model[k] - share_measured[k]
                if not abs(d_share) <= margin:
                    reasons.append(f"inlet {k + 1} share off by {100 * d_share:.1f} points")
    row["gated"] = gated
    row["fail_reasons"] = reasons
    row["passed"] = not reasons
    return row


# --- checks -----------------------------------------------------------------------------

_DOC_61 = "docs/implementation/61-coruna-network/results.md"
_WRITTEN = "2026-12-28"

GAUGE_REASON = (
    "the measured depth rises are 1.4 to 5.2 mm, below the lidar DEM's accuracy of about "
    "5 mm, so the gauges cannot judge the model"
)
SET2_TOTAL_REASON = (
    "Set 2 has no manhole-cover measurement, so the model has no cover outflow and its "
    "inlets take that water too: the measured inlet total is not what this setup predicts"
)
ROUGHNESS_REASON = (
    f"a run with a roughness other than the {MANNING_N} fixed for the test; it shows the "
    "sensitivity, and a miss here would say nothing about the solver"
)
PRESCRIBED_GRATE_REASON = (
    "the inlet sinks of this variant cannot take their measured rate while part of an "
    "inlet is dry, so 6 to 12 % of the inlet volume stays on the street and reaches the "
    "grate: the variant tests that sink, not the surface flow"
)

# T01, 30 mm/h: inlets 3 and 4 answer the rain too early. Values are the model's time to
# half rise [s]; the measured ones are 199 s and 193 s.
EARLY_RISE = Explanation(
    what="At 30 mm/h the inlet reaches half of its steady flow more than 15 s before the "
    "measured inlet (inlet 3: 24 s early, inlet 4: 17 s early).",
    why="The model has no initial losses: the water the real surface holds back before "
    "runoff starts counts most at the lowest rain. The gully pot's storage ahead of the "
    "measuring weir is not modelled either. Not separated further.",
    documented_in=_DOC_61 + "#inlets",
    value_when_written=175.0,
    written_on=_WRITTEN,
    tolerance=1.0,  # the times are whole seconds
)
EXPLAINED_RISE = {("T01", 3): EARLY_RISE, ("T01", 4): EARLY_RISE.at(176.0)}

# T01: inlet 4, the last before the grate, takes 22.0 % of the inlet flow against a
# measured 32.7 % (margin 9.4 points).
EXPLAINED_SHARE = {
    ("T01", 4): Explanation(
        what="Inlet 4 takes 10.7 points less of the total inlet flow than measured; "
        "inlets 2 and 3 take 3.5 and 4.8 points more.",
        why="A free inlet takes all the water that reaches it, where the real inlets "
        "pass about 15 to 20 % of their approach flow on downstream: the model has no "
        "capture efficiency. Deferred to an owner in the review list.",
        documented_in=_DOC_61 + "#what-the-generic-inlet-rating-gets-wrong",
        value_when_written=0.2203,
        written_on=_WRITTEN,
    )
}

# T03: the four free inlets together take 8.7 % more than measured (band 7.3 %).
EXPLAINED_TOTAL = {
    "T03": Explanation(
        what="At 80 mm/h the free inlets together take 8.7 % more than the measured "
        "inlets; the band is the closure error of 2.3 % plus 5 %.",
        why="Part of the excess is the cover sinks' shortfall, which stays on the street "
        "and reaches the inlets (see the volume balance of this run). How much of the "
        "8.7 % that is was not investigated.",
        cause_known=False,
        documented_in=_DOC_61 + "#inlets",
        value_when_written=1.0867,
        written_on=_WRITTEN,
    )
}

# Every run with prescribed sinks: the balance residual is the water the sinks asked for
# and did not get. The values [m³] are each run's residual: T01 to T03 free at n 0.016
# from the run of 2026-12-28, the others from the full runs of 2026-12-22 and 23, which
# the report makes at full depth only.
SINKS_DROP_WATER = Explanation(
    what="The volume balance does not close: the residual is the water the prescribed "
    "sinks (manhole covers, and the inlets of the prescribed variant) asked for and did "
    "not get. In the free runs the covers take 26 to 29 % less than their measured flow.",
    why="The source kernel cannot take a sink's rate from a cell that has run dry, and it "
    "does not count what it left, so the tally of injected volume is wrong by that "
    "amount. A solver change, deferred to an owner in the review list.",
    documented_in=_DOC_61 + "#hard-gates",
    value_when_written=0.006638,
    written_on=_WRITTEN,
)
SINK_RESIDUAL_M3 = {
    "T01-free-n0.016": 0.006638,
    "T02-free-n0.016": 0.012894,
    "T03-free-n0.016": 0.017254,
    "T01-free-n0.012": 0.006725,
    "T01-free-n0.02": 0.006553,
    "T02-free-n0.012": 0.013049,
    "T02-free-n0.02": 0.012774,
    "T03-free-n0.012": 0.017609,
    "T03-free-n0.02": 0.016791,
    "T01-prescribed-n0.016": 0.010651,
    "T01-prescribed-n0.012": 0.011100,
    "T01-prescribed-n0.02": 0.010306,
    "T02-prescribed-n0.016": 0.016655,
    "T02-prescribed-n0.012": 0.017593,
    "T02-prescribed-n0.02": 0.016334,
    "T03-prescribed-n0.016": 0.020885,
    "T03-prescribed-n0.012": 0.022787,
    "T03-prescribed-n0.02": 0.020261,
    "T07-prescribed-n0.016": 0.026766,
    "T07-prescribed-n0.012": 0.023073,
    "T07-prescribed-n0.02": 0.029875,
    "T08-prescribed-n0.016": 0.025579,
    "T08-prescribed-n0.012": 0.022049,
    "T08-prescribed-n0.02": 0.028539,
    "T09-prescribed-n0.016": 0.026018,
    "T09-prescribed-n0.012": 0.022433,
    "T09-prescribed-n0.02": 0.029026,
}


def run_label(test: str, variant: str, manning_n: float) -> str:
    """The run's name in check ids and file names: ``T01-free-n0.016``."""
    return f"{test}-{variant}-n{manning_n:g}"


def is_judged(variant: str, manning_n: float) -> bool:
    """Whether a run's inlet flows are judged against the laboratory."""
    return variant == JUDGED_VARIANT and manning_n == MANNING_N


def _inlet_checks(
    assets: Assets, run: Mapping[str, Any], label: str, measured: Response, model: Response
) -> list[CheckItem]:
    """The judged run's inlets against the laboratory: timing, share, and in Set 1 the flows."""
    test = TESTS[run["test"]]
    items: list[CheckItem] = []
    timing_basis = (
        "±15 s of the measured time: the rain start is known to about 5 s, and n from "
        "0.012 to 0.020 moves a 30 to 60 s rise by about 10 s; fixed before any run"
    )
    # Set 2 has no manhole or grate data, so no closure error can be added to its margin.
    closure = None if test.generators else measured_closure(assets, test, run["rain_on_street_m3s"])
    share_margin = GATE_SHARE_MARGIN + (closure or 0.0)
    share_basis = (
        "5 points; Set 2 has no manhole or grate data, so no closure error is added"
        if closure is None
        else f"the measured closure error of this test ({100 * closure:.1f} %) plus 5 points; "
        "fixed before any run"
    )
    share_measured = measured.steady / measured.steady.sum()
    share_model = model.steady / model.steady.sum()
    for k in range(N_INLETS):
        inlet = k + 1
        items += [
            check_near(
                f"{label}/inlet{inlet}/rise_time_s",
                f"{test.name} inlet {inlet}: time to half of the steady rise",
                float(model.t_rise_s[k]),
                float(measured.t_rise_s[k]),
                GATE_TIME_S,
                basis=timing_basis,
                reference_name="laboratory",
                run=label,
                unit="s",
                explained=EXPLAINED_RISE.get((test.name, inlet)),
            ),
            check_near(
                f"{label}/inlet{inlet}/fall_time_s",
                f"{test.name} inlet {inlet}: time to half of the fall after the rain",
                float(model.t_fall_s[k]),
                float(measured.t_fall_s[k]),
                GATE_TIME_S,
                basis=timing_basis,
                reference_name="laboratory",
                run=label,
                unit="s",
            ),
            check_near(
                f"{label}/inlet{inlet}/share",
                f"{test.name} inlet {inlet}: share of the total steady inlet flow",
                float(share_model[k]),
                float(share_measured[k]),
                share_margin,
                basis=share_basis,
                reference_name="laboratory",
                run=label,
                explained=EXPLAINED_SHARE.get((test.name, inlet)),
            ),
        ]
    total_ratio = float(model.steady.sum() / measured.steady.sum())
    if closure is None:
        items.append(
            context(
                f"{label}/inlets/total_flow_ratio",
                f"{test.name} total steady inlet flow, model over measured",
                total_ratio,
                reason=SET2_TOTAL_REASON,
                run=label,
                reference=1.0,
                reference_name="laboratory",
            )
        )
        return items
    flow_basis = (
        f"1 ± (the measured closure error of this test, {100 * closure:.1f} %, plus 5 %): "
        "the band effort 61 fixed for steady flows against this laboratory"
    )
    grate_measured = float(assets[f"{test.name}_grate"][0])
    grate_model = float(
        window_mean(run["times_s"], run["flows_m3s"]["grate"][:, None], *STEADY_WINDOW_S)[0]
    )
    items += [
        check_near(
            f"{label}/inlets/total_flow_ratio",
            f"{test.name} total steady inlet flow, model over measured",
            total_ratio,
            1.0,
            closure + GATE_FLOW_RATIO,
            basis=flow_basis,
            reference_name="laboratory",
            run=label,
            explained=EXPLAINED_TOTAL.get(test.name),
        ),
        check_near(
            f"{label}/grate/flow_ratio",
            f"{test.name} steady flow through the end grate, model over measured",
            grate_model / grate_measured,
            1.0,
            closure + GATE_FLOW_RATIO,
            basis=flow_basis,
            reference_name="laboratory",
            run=label,
        ),
    ]
    return items


def run_checks(
    assets: Assets, run: Mapping[str, Any], *, repeats: int, repeats_identical: bool | None
) -> list[CheckItem]:
    """Every check and context comparison of one run (module doc). No solver: a run is
    the dict ``run_case`` returns, so the list can be built from recorded series."""
    test = TESTS[run["test"]]
    variant, manning_n = str(run["variant"]), float(run["manning_n"])
    label = run_label(test.name, variant, manning_n)
    times = assets[f"{test.name}_time"]
    entered_m3 = run["rain_on_street_m3s"] * (RAIN_OFF_S - RAIN_ON_S) + run["inflow_m3"]
    residual = SINK_RESIDUAL_M3.get(label)
    items = health_checks(
        label,
        finite=bool(run["finite"]),
        min_depth_m=float(run["h_min_m"]),
        repeats=repeats,
        repeats_identical=repeats_identical,
        # Final volume + outflow - inflow - sources - clamp: 0 when the tally closes.
        volume_error=float(run["sink_shortfall_m3"]),
        volume_limit=GATE_VOLUME_REL * entered_m3,
        volume_basis="1e-4 of the water that entered (rain and generators): the limit "
        "effort 61 fixed for this street's balance",
        volume_unit="m³",
        explained=None if residual is None else {"volume_balance": SINKS_DROP_WATER.at(residual)},
    )
    # Gauge depths: context in every run.
    measured = response(on_seconds(times, assets[f"{test.name}_depth"]))
    model = response(on_seconds(run["times_s"], run["depth_m"]))
    g = np.array(GAUGES_SCORED) - 1
    for name, quantity, value, reference in (
        ("median_rise_ratio", "depth rise, model over measured, median of gauges 2 to 8",
         float(np.nanmedian((model.rise / measured.rise)[g])), 1.0),
        ("median_rise_time_diff_s", "time to half rise, model minus measured, median [s]",
         float(np.nanmedian((model.t_rise_s - measured.t_rise_s)[g])), 0.0),
        ("median_fall_time_diff_s", "time to half fall, model minus measured, median [s]",
         float(np.nanmedian((model.t_fall_s - measured.t_fall_s)[g])), 0.0),
    ):  # fmt: skip
        items.append(
            context(
                f"{label}/gauges/{name}",
                f"{test.name} gauges: {quantity}",
                value,
                reason=GAUGE_REASON,
                run=label,
                reference=reference,
                reference_name="laboratory",
            )
        )
    if "inlet1" in run["flows_m3s"]:
        model_q = np.column_stack([run["flows_m3s"][f"inlet{k}"] for k in range(1, 5)])
        measured = response(on_seconds(times, np.nan_to_num(assets[f"{test.name}_inlets"])))
        model = response(on_seconds(run["times_s"], model_q))
        if is_judged(variant, manning_n):
            items += _inlet_checks(assets, run, label, measured, model)
        else:
            shares = model.steady / model.steady.sum() - measured.steady / measured.steady.sum()
            for name, quantity, differences in (
                ("rise_time_diff_s", "time to half rise [s]", model.t_rise_s - measured.t_rise_s),
                ("fall_time_diff_s", "time to half fall [s]", model.t_fall_s - measured.t_fall_s),
                ("share_diff", "share of the inlet flow", shares),
            ):
                worst = float(differences[int(np.nanargmax(np.abs(differences)))])
                items.append(
                    context(
                        f"{label}/inlets/largest_{name}",
                        f"{test.name} inlets: {quantity}, model minus measured, largest of four",
                        worst,
                        reason=ROUGHNESS_REASON,
                        run=label,
                        reference=0.0,
                        reference_name="laboratory",
                    )
                )
    elif not test.generators:
        grate_model = float(
            window_mean(run["times_s"], run["flows_m3s"]["grate"][:, None], *STEADY_WINDOW_S)[0]
        )
        items.append(
            context(
                f"{label}/grate/flow_ratio",
                f"{test.name} steady flow through the end grate, model over measured",
                grate_model / float(assets[f"{test.name}_grate"][0]),
                reason=PRESCRIBED_GRATE_REASON,
                run=label,
                reference=1.0,
                reference_name="laboratory",
            )
        )
    return items


def aborted_run_checks(name: str) -> list[CheckItem]:
    """The one failing check of a test whose process ended without a summary."""
    return [
        check_true(
            f"{name}/health/finished",
            f"{name}: the run finished and wrote its results",
            False,
            basis="a run that aborts has no result",
            run=name,
            kind="health",
        )
    ]


def _save_plots(assets: Assets, runs: Sequence[dict[str, Any]], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt_any: Any = plt
    for name in sorted({r["test"] for r in runs}):
        times = assets[f"{name}_time"]
        mine = [r for r in runs if r["test"] == name]
        fig, axes = plt_any.subplots(4, 4, figsize=(16, 12), sharex=True)
        flat = [ax for line in axes for ax in line]
        depth = assets[f"{name}_depth"]
        base = window_mean(times, depth, *BASE_WINDOW_S)
        for j in range(N_GAUGES):
            ax = flat[j]
            ax.plot(times, 1e3 * (depth[:, j] - base[j]), "k-", lw=0.6, label="measured")
            for r in mine:
                if r["variant"] == "prescribed":
                    b = window_mean(r["times_s"], r["depth_m"], *BASE_WINDOW_S)
                    ax.plot(
                        r["times_s"], 1e3 * (r["depth_m"][:, j] - b[j]), label=f"n={r['manning_n']}"
                    )
            ax.set_title(f"{name} gauge {j + 1}: depth rise [mm]")
        inlets = assets[f"{name}_inlets"]
        for k in range(N_INLETS):
            ax = flat[N_GAUGES + k]
            ax.plot(times, 1e3 * inlets[:, k], "k-", lw=0.6, label="measured")
            for r in mine:
                if r["variant"] == "free":
                    ax.plot(
                        r["times_s"],
                        1e3 * r["flows_m3s"][f"inlet{k + 1}"],
                        label=f"free n={r['manning_n']}",
                    )
            ax.set_title(f"{name} inlet {k + 1} [L/s]")
        ax = flat[N_GAUGES + N_INLETS]
        for r in mine:
            ax.plot(
                r["times_s"],
                1e3 * r["flows_m3s"]["grate"],
                label=f"{r['variant']} n={r['manning_n']}",
            )
        grate = float(assets[f"{name}_grate"][0])
        if np.isfinite(grate):
            ax.axhline(1e3 * grate, color="k", ls="--", label="measured, steady")
        ax.set_title(f"{name} grate [L/s]")
        for ax in flat:
            ax.grid(alpha=0.25)
        flat[0].legend(fontsize=7)
        flat[N_GAUGES].legend(fontsize=7)
        flat[N_GAUGES + N_INLETS].legend(fontsize=7)
        for ax in flat[N_GAUGES + N_INLETS + 1 :]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / f"{name}.png", dpi=110)
        plt_any.close(fig)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--asset", type=Path, default=DEFAULT_ASSET)
    parser.add_argument("--build-assets", type=Path, metavar="RAW_DIR", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path(".tmp/coruna-bench"))
    parser.add_argument("--tests", default=",".join(TESTS))
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument(
        "--manning", default=f"{MANNING_N},0.012,0.02", help=f"{MANNING_N} is the judged one"
    )
    parser.add_argument("--repeats", type=int, default=2, help="2 or more checks repeat runs")
    parser.add_argument("--warmup", type=int, default=0, help="untimed runs before the first")
    parser.add_argument("--cfl", type=float, default=None)
    add_scheme_argument(parser)
    add_flux_argument(parser)
    return parser


def _write_summary(
    out_dir: Path,
    correctness: list[dict[str, Any]],
    performance: list[dict[str, Any]],
    checks: dict[str, Any],
) -> int:
    """summary.json with the rows and the checks block; exit code 0 when every check passed."""
    summary = {
        "gates": {
            "GATE_TIME_S": GATE_TIME_S,
            "GATE_SHARE_MARGIN": GATE_SHARE_MARGIN,
            "GATE_FLOW_RATIO": GATE_FLOW_RATIO,
            "GATE_VOLUME_REL": GATE_VOLUME_REL,
            "MANNING_N": MANNING_N,
        },
        "checks": checks,
        "correctness": correctness,
        "performance": performance,
        "passed": checks["passed"],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n".join(format_checks(checks)))
    print(json.dumps({"passed": summary["passed"]}))
    return 0 if summary["passed"] else 1


def _run_each_test_apart(args: argparse.Namespace, tests: Sequence[str]) -> int:
    """One process per test, then one summary: on NVIDIA a process that creates more
    Vulkan instances than about a dozen runs' worth aborts ("Invalid instance")."""
    import subprocess

    correctness: list[dict[str, Any]] = []
    performance: list[dict[str, Any]] = []
    blocks: list[dict[str, Any]] = []
    for name in tests:
        out = args.output_dir / name
        command = [
            sys.executable,
            "-m",
            "inundation.bench.coruna",
            *("--asset", str(args.asset), "--tests", name, "--variants", args.variants),
            *("--manning", args.manning, "--repeats", str(args.repeats)),
            *("--warmup", str(args.warmup), "--output-dir", str(out)),
            *("--scheme", args.scheme, "--flux", args.flux),
            *(("--cfl", str(args.cfl)) if args.cfl is not None else ()),
        ]
        subprocess.run(command, check=False)  # noqa: S603
        summary_path = out / "summary.json"
        if not summary_path.exists():
            correctness.append({"case": name, "aborted": True})
            blocks.append(checks_summary(BENCHMARK, aborted_run_checks(name)))
            continue
        child = json.loads(summary_path.read_text())
        correctness += child["correctness"]
        performance += child["performance"]
        blocks.append(child["checks"])
        for plot in out.glob("*.png"):
            plot.replace(args.output_dir / plot.name)
    return _write_summary(
        args.output_dir, correctness, performance, merge_check_blocks(BENCHMARK, blocks)
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.build_assets is not None:
        build_assets(args.build_assets, args.asset)
        print(f"wrote {args.asset}")
        return 0
    assets = load_assets(args.asset)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manning = [float(v) for v in args.manning.split(",") if v.strip()]
    correctness: list[dict[str, Any]] = []
    performance: list[dict[str, Any]] = []
    shown: list[dict[str, Any]] = []
    items: list[CheckItem] = []
    tests = [t.strip() for t in args.tests.split(",") if t.strip()]
    if len(tests) > 1:
        return _run_each_test_apart(args, tests)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    for _ in range(max(0, args.warmup)):
        run_case(
            assets,
            TESTS[tests[0]],
            variants[0],
            args.output_dir,
            manning_n=manning[0],
            cfl=args.cfl,
            scheme=args.scheme,
            flux=args.flux,
        )
    for name in tests:
        test = TESTS[name]
        for variant in variants:
            for k, n in enumerate(manning):
                gated = is_judged(variant, n) and not test.generators
                repeats = max(1, args.repeats) if k == 0 else 1
                hashes: list[str] = []
                first: dict[str, Any] | None = None
                for _ in range(repeats):
                    run = run_case(
                        assets,
                        test,
                        variant,
                        args.output_dir,
                        manning_n=n,
                        cfl=args.cfl,
                        scheme=args.scheme,
                        flux=args.flux,
                    )
                    hashes.append(run["hash"])
                    first = first or run
                if first is None:
                    raise RuntimeError("no run was made")
                row = evaluate(assets, first, gated)
                # The verdict is in the checks; the row keeps the numbers only.
                for key in ("gated", "passed", "fail_reasons"):
                    del row[key]
                row["repeats"] = len(hashes)
                items += run_checks(
                    assets,
                    first,
                    repeats=len(hashes),
                    repeats_identical=len(set(hashes)) == 1 if len(hashes) > 1 else None,
                )
                print(json.dumps(row), flush=True)
                correctness.append(row)
                performance.append(
                    {
                        "case": row["case"],
                        "cells": first["cells"],
                        "steps": first["steps"],
                        "wall_s": first["wall_s"],
                    }
                )
                np.savez_compressed(
                    args.output_dir / f"{run_label(name, variant, n)}.npz",
                    times_s=first["times_s"],
                    depth_m=first["depth_m"],
                    **{f"q_{k}": v for k, v in cast("dict[str, Any]", first["flows_m3s"]).items()},
                )
                shown.append(first)
    _save_plots(assets, shown, args.output_dir)
    return _write_summary(
        args.output_dir, correctness, performance, checks_summary(BENCHMARK, items)
    )


if __name__ == "__main__":
    sys.exit(main())
