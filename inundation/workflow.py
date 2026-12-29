"""Application-facing workflow wrapper for the mesh-based SWE GPU solver.

This module turns the notebook-style sequence into a reusable API that can be
called from an existing Python application.
"""

from __future__ import annotations

import functools
import os
import sys
import time
from dataclasses import astuple, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from .atmosphere import Atmosphere, forcing_fields
from .links import LinkReport, LinkTable, empty_links, links_sidecar, read_links
from .mesh.boundaries import conveyance_split, select_boundary_edges
from .mesh.cache import (
    check_mesh_matches_cache,
    geometry_cache_key,
    load_geometry_cache,
    load_geometry_cache_artifact,
    save_geometry_cache,
)
from .mesh.geometry import MeshGeometry, build_geometry, hilbert_reorder
from .mesh.loader import (
    check_mesh_verdict,
    load_mesh_cells,
    load_mesh_file,
    load_mesh_ids,
    load_mesh_infiltration,
    load_mesh_infiltration_decay,
    read_mesh_verdict,
)
from .mesh.roof_rain import RoofCatchment, roof_catchment
from .network import (
    CONDUITS_SUFFIX,
    NODES_SUFFIX,
    NetworkReport,
    NetworkTable,
    empty_network,
    lengthened,
    network_sidecars,
    read_network,
)
from .tuning import (
    ATMOSPHERE_BACKENDS,
    DRY_TOL_DEFAULT,
    FLUXES,
    GRAVITY_G,
    INFILTRATION_BACKENDS,
    INFILTRATION_COLUMN,
    LINK_BACKENDS,
    MIN_NDIM_NPY_INPUT,
    MM_PER_HOUR,
    MOMENTUM_SNAPSHOT_BACKENDS,
    NETWORK_BACKENDS,
    NETWORK_LENGTHEN_STEP_S,
    NPY_COLS_HUV,
    NPY_COLS_WITH_MANNING,
    OPEN_BOUNDARY_BACKENDS,
    OPEN_FREE,
    OPEN_INFLOW,
    OPEN_NORMAL,
    OPEN_STAGE,
    OPEN_WALL,
    REQUIRED_CLI_ARGS,
    SCHEMES,
    scheme_solver_args,
)
from .vulkan.shaders import SOURCE_GLSL, compile_all, compile_glsl

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import ArrayLike, NDArray

    from .vulkan.baseline import SWESolverBaseline
    from .vulkan.fixed_dt_batch_barrier import SWESolverFixedDtBatchBarrier
    from .vulkan.gpu_resident_batch import SWESolverGpuResidentBatch


# Metadata keys that ``_load_initial_state`` ignores rather than rejecting.
INITIAL_STATE_METADATA_KEYS = frozenset(
    {"saved_order", "mesh_source", "t_end_s", "dt_max", "cfl_interval"}
)


_RING_NDIM = 2
_RING_MIN_POINTS = 3


@dataclass(frozen=True)
class PointSource:
    """Volumetric source over a circular area.

    discharge_m3s: total discharge assigned to this source [m^3/s].
    center_xy:     source center in the mesh file's coordinates.
    radius_m:      source radius in mesh units.
    """

    discharge_m3s: float
    center_xy: tuple[float, float]
    radius_m: float


@dataclass(frozen=True)
class PolygonSource:
    """Volumetric source over an area, spread over its cells by their area.

    discharge_m3s: total discharge assigned to this source [m^3/s].
    rings:         closed rings in the mesh file's coordinates, with or without the
                   first point repeated at the end. A cell belongs to the source when
                   its centroid lies inside an odd number of rings, so a ring inside
                   another is a hole and separate rings are separate areas.
    """

    discharge_m3s: float
    rings: Sequence[Sequence[tuple[float, float]]]

    def __post_init__(self) -> None:
        if not np.isfinite(self.discharge_m3s):
            raise ValueError("discharge_m3s must be finite")
        if not self.rings:
            raise ValueError("a polygon source needs at least one ring")
        for ring in self.rings:
            points = np.asarray(ring, dtype=np.float64)
            if points.ndim != _RING_NDIM or points.shape[1] != _RING_NDIM:
                raise ValueError("a ring is a sequence of (x, y) points")
            if len(points) < _RING_MIN_POINTS or not np.isfinite(points).all():
                raise ValueError("a ring needs at least three finite points")


Source = PointSource | PolygonSource


@dataclass(frozen=True)
class OpenBoundary:
    """A stretch of mesh boundary that a phase can open.

    name:        how phases and results refer to the stretch.
    line:        polyline in the mesh file's coordinates.
    tolerance_m: boundary edges with midpoints this close to the line belong to it.
    """

    name: str
    line: Sequence[tuple[float, float]]
    tolerance_m: float


@dataclass(frozen=True)
class Wall:
    """The stretch stays closed for this phase."""


@dataclass(frozen=True)
class FreeOutflow:
    """Zero-gradient outflow. Exact for supercritical flow, partly reflects subcritical."""


@dataclass(frozen=True)
class NormalDepth:
    """Outflow at the Manning velocity of the local depth, for an energy slope."""

    energy_slope: float


@dataclass(frozen=True)
class Stage:
    """A water level beyond the boundary [m, same datum as the bed].

    With ``end_elevation_m`` the level moves linearly from ``elevation_m`` at
    the phase's start to ``end_elevation_m`` at its end, so phases whose levels
    join make a continuous piecewise-linear hydrograph (``stage_phases``), such
    as a tide or a storm surge at a river mouth. Without it the level holds.

    With ``WorkflowConfig.atmosphere`` the level is the one in calm air at the
    reference pressure: beyond the edge it stands at the inverse-barometer level
    of the cell inside, as still water there does. A series that already holds
    the inverse barometer needs it taken out.
    """

    elevation_m: float
    end_elevation_m: float | None = None


@dataclass(frozen=True)
class Inflow:
    """Discharge into the mesh, split over the section by Manning conveyance."""

    discharge_m3s: float
    energy_slope: float


BoundaryCondition = Wall | FreeOutflow | NormalDepth | Stage | Inflow


@dataclass(frozen=True)
class SimulationPhase:
    """One phase in a multi-phase hydrograph schedule."""

    duration_s: float
    sources: Sequence[Source]
    # The condition of every stretch in WorkflowConfig.open_boundaries, by name.
    boundaries: Mapping[str, BoundaryCondition] = field(
        default_factory=dict[str, BoundaryCondition]
    )
    # Rain on every cell [m/s of depth], on top of the sources. 90 mm/h is 2.5e-5.
    rain_m_per_s: float = 0.0
    # Wind and air pressure at the phase's start (WorkflowConfig.atmosphere runs
    # only), and with end_atmosphere the fields it moves to, linearly, by its end.
    # None is calm air at the reference pressure.
    atmosphere: Atmosphere | None = None
    end_atmosphere: Atmosphere | None = None
    # Lateral inflow into the drainage network for the phase [m^3/s], by the nodes file's
    # node number, from outside the model (a pipe entering the area, say). Needs a
    # network. It is not in volume_injected_m3; the network's volumes count it.
    network_inflow_m3s: Mapping[int, float] = field(default_factory=dict[int, float])

    def __post_init__(self) -> None:
        if not np.isfinite(self.rain_m_per_s) or self.rain_m_per_s < 0.0:
            raise ValueError("rain_m_per_s must be finite and not negative")
        for node, flow in self.network_inflow_m3s.items():
            if not np.isfinite(flow) or flow < 0.0:
                raise ValueError(f"network inflow into node {node} must be finite and not negative")
        if self.end_atmosphere is not None and self.atmosphere is None:
            raise ValueError("end_atmosphere needs an atmosphere to ramp from")


@dataclass(frozen=True)
class WorkflowConfig:
    """Runtime configuration for SWEWorkflow.

    ``mesh_source`` is required unless ``geometry_cache_source`` points at a
    prebuilt geometry-cache artifact (see ``inundation.mesh.build_geometry_cache``).
    With the artifact alone the mesh file is never opened. With both, the geometry
    comes from the artifact and the mesh file is read only for its per-cell columns
    (``id`` for links, ``infiltration_mm_h``, ``building_id`` for roof rain), after a
    check that its cells are the artifact's.
    """

    # None is only valid together with geometry_cache_source.
    mesh_source: str | None
    manning_n: float
    output_interval_s: float
    dt_max: float
    cfl_interval: int
    gravity: float = GRAVITY_G
    dry_tol: float = DRY_TOL_DEFAULT
    # None lets the backend choose: CFL_DEFAULT, or CFL_HOST_DRIVEN where dt is reused.
    cfl: float | None = None
    workgroup_size: int = 256
    dt_init: float = 1e-2
    use_hilbert_reorder: bool = True
    progress: bool = True
    area_tol: float = 1e-6
    initial_state_source: dict[str, object] | str | os.PathLike[str] | None = None
    initial_state_order: str = "solver"
    initial_state_id_col: str = "cell_id"
    # Accumulate the mass the positivity clamp creates (Vulkan only). Off by
    # default: it costs an extra buffer write per cell per RK stage.
    track_clamp_mass: bool = False
    geometry_cache_dir: str | os.PathLike[str] | None = None
    # Prebuilt artifact from inundation.mesh.build_geometry_cache(). When set it
    # takes precedence over geometry_cache_dir and mesh_source, which are then
    # never read.
    geometry_cache_source: str | os.PathLike[str] | None = None
    # Keep hu and hv of every snapshot in host memory, aligned with snapshots.
    # 8 bytes per cell per output on top of the depth. Only the backends in
    # MOMENTUM_SNAPSHOT_BACKENDS can do it; any other raises here.
    capture_momentum_snapshots: bool = False
    # Stretches of boundary that phases can open. The backends in
    # OPEN_BOUNDARY_BACKENDS only; gpu_resident_batch needs deterministic accumulation.
    open_boundaries: Sequence[OpenBoundary] = ()
    scheme: str = "fv1_heun"
    flux: str = "hllc"
    # Depth-averaged eddy viscosity nu_t = eddy_alpha u* h, u* from Manning's law
    # (docs/implementation/73-eddy-viscosity/results.md); 0 is none. gpu_resident_batch
    # at first order only.
    eddy_alpha: float = 0.0
    # Wind stress and air pressure on the water, from each phase's atmosphere
    # (docs/implementation/46-atmospheric-forcing/plan.md). ATMOSPHERE_BACKENDS only;
    # it costs six words per cell.
    atmosphere: bool = False
    # Culvert links (docs/implementation/35-culvert-links/plan.md), gpu_resident_batch
    # only. None reads ``<mesh name>.links.csv`` beside the mesh when it is there, which
    # is where pavé writes it; a path names another file.
    links_source: str | os.PathLike[str] | None = None
    # False runs without links whatever files exist.
    use_links: bool = True
    # Run the rows with cover under LINK_MIN_COVER_M too. They are skipped by default:
    # the terrain already has an open path where a line crosses no embankment.
    links_run_low_cover: bool = False
    # Drainage network (docs/implementation/49-drainage-network/plan.md),
    # gpu_resident_batch only. None reads ``<mesh name>.nodes.csv`` and
    # ``<mesh name>.conduits.csv`` beside the mesh when they are there; a path names
    # another nodes file, whose conduits file sits beside it as ``<name>.conduits.csv``.
    network_source: str | os.PathLike[str] | None = None
    # False runs without a network whatever files exist.
    use_network: bool = True
    # A conduit whose own step limit, running full, is under this [s] runs as a longer one
    # with the same friction loss (network.lengthened), so short pipes do not slow the
    # whole mesh. 0 keeps every length as the file gives it.
    network_lengthen_step_s: float = NETWORK_LENGTHEN_STEP_S
    # Infiltration: the loss rate of each cell is the mesh file's ``infiltration_mm_h``
    # column (docs/implementation/36-infiltration/plan.md). False runs without it.
    use_infiltration: bool = True
    # Rain on a building cell falls on the ground beside it (inundation/roof_rain.py,
    # docs/implementation/47-roof-rain-beside-cache/plan.md). Needs mesh_source for the
    # mesh's building_id; a mesh without that column rains on every cell as before.
    route_roof_rain: bool = False
    # Run a mesh (or a geometry cache built from one) that has no OK pavé quality
    # verdict, with a warning. For synthetic and benchmark meshes; the environment
    # variable INUNDATION_ALLOW_UNVERIFIED_MESH=1 does the same.
    allow_unverified_mesh: bool = False
    steps_per_graph: int | None = None
    # GPU-resident only: fixed-order flux sums (bit-identical repeat runs)
    # instead of float atomics. None keeps the backend default (on).
    deterministic: bool | None = None
    # GPU-resident only: depth as an exact float32 pair so sub-ulp increments
    # are not rounded away. None keeps the backend default (on).
    compensated: bool | None = None
    output_every_steps: int | None = None
    solver_impl: Literal[
        "baseline",
        "fixed_dt_batch_barrier",
        "gpu_resident_batch",
    ] = "gpu_resident_batch"

    def __post_init__(self) -> None:
        """Validate that required solver parameters are within sensible ranges."""
        if self.mesh_source is None and self.geometry_cache_source is None:
            raise ValueError(
                "mesh_source is required unless geometry_cache_source points at a "
                "prebuilt geometry-cache artifact"
            )
        if self.route_roof_rain and self.mesh_source is None:
            raise ValueError(
                "route_roof_rain reads the mesh's building_id, so it needs mesh_source"
            )
        if self.manning_n <= 0:
            raise ValueError(f"manning_n must be positive, got {self.manning_n}")
        if self.output_interval_s <= 0:
            raise ValueError(f"output_interval_s must be positive, got {self.output_interval_s}")
        if self.dt_max <= 0:
            raise ValueError(f"dt_max must be positive, got {self.dt_max}")
        if self.cfl_interval <= 0:
            raise ValueError(f"cfl_interval must be positive, got {self.cfl_interval}")
        if self.steps_per_graph is not None and self.steps_per_graph <= 0:
            raise ValueError(f"steps_per_graph must be positive, got {self.steps_per_graph}")
        if self.output_every_steps is not None and self.output_every_steps <= 0:
            raise ValueError(f"output_every_steps must be positive, got {self.output_every_steps}")
        if self.solver_impl not in {"baseline", "fixed_dt_batch_barrier", "gpu_resident_batch"}:
            raise ValueError(f"unsupported solver_impl: {self.solver_impl}")
        if self.capture_momentum_snapshots and self.solver_impl not in MOMENTUM_SNAPSHOT_BACKENDS:
            raise ValueError(
                f"capture_momentum_snapshots is not supported by solver_impl "
                f"{self.solver_impl!r}; use one of {sorted(MOMENTUM_SNAPSHOT_BACKENDS)}"
            )
        if self.scheme not in SCHEMES:
            raise ValueError(f"unsupported scheme: {self.scheme}")
        if self.flux not in FLUXES:
            raise ValueError(f"unsupported flux: {self.flux}")
        if self.eddy_alpha < 0.0:
            raise ValueError(f"eddy_alpha must not be negative: {self.eddy_alpha}")
        if self.eddy_alpha and (
            self.solver_impl != "gpu_resident_batch"
            or self.scheme != "fv1_heun"
            or self.deterministic is False
        ):
            raise ValueError(
                "eddy_alpha needs gpu_resident_batch, the fv1_heun scheme and "
                "deterministic accumulation"
            )
        if self.scheme != "fv1_heun" and (
            self.solver_impl != "gpu_resident_batch" or self.deterministic is False
        ):
            raise ValueError("muscl needs gpu_resident_batch and deterministic accumulation")
        if self.open_boundaries:
            if self.solver_impl not in OPEN_BOUNDARY_BACKENDS:
                raise ValueError(
                    f"open_boundaries is not supported by solver_impl {self.solver_impl!r}; "
                    f"use one of {sorted(OPEN_BOUNDARY_BACKENDS)}"
                )
            if self.deterministic is False:
                raise ValueError("open_boundaries need deterministic accumulation")
            names = [boundary.name for boundary in self.open_boundaries]
            if len(set(names)) != len(names):
                raise ValueError(f"open boundary names repeat: {sorted(names)}")
        if self.atmosphere and self.solver_impl not in ATMOSPHERE_BACKENDS:
            raise ValueError(
                f"atmosphere is not supported by solver_impl {self.solver_impl!r}; "
                f"use one of {sorted(ATMOSPHERE_BACKENDS)}"
            )


@dataclass
class WorkflowResult:
    """Primary outputs needed by application code."""

    snapshots: list[NDArray[np.float32]]
    snap_times: list[float]
    h_final: NDArray[np.float32]
    volume_final_m3: float
    volume_injected_m3: float
    wall_seconds: float
    steps_total: int
    # Momentum components of the final state, in solver (Hilbert) order.
    # Used to export complete warm starts and score velocity-based benchmarks.
    hu_final: NDArray[np.float32] | None = None
    hv_final: NDArray[np.float32] | None = None
    # Optional momentum arrays aligned one-for-one with snapshots/snap_times.
    hu_snapshots: list[NDArray[np.float32]] | None = None
    hv_snapshots: list[NDArray[np.float32]] | None = None
    # Volume created by the update kernel's positivity clamp over the run.
    # None unless config.track_clamp_mass is enabled.
    clamp_mass_m3: float | None = None
    # Per open stretch, (snapshots, 2) cumulative volume [m^3] out of and into the
    # mesh, aligned with snap_times. Measured through the stretch's edges.
    boundary_volumes_m3: dict[str, NDArray[np.float64]] = field(
        default_factory=dict[str, "NDArray[np.float64]"]
    )
    # Culvert links, one entry per link that ran, in the links file's order. ``link_ids``
    # is its ``link`` column. Volumes are (snapshots, links, 2) cumulative [m^3] from
    # inlet to outlet and back, aligned with snap_times; peaks are (links, 2) the largest
    # flow [m^3/s] each way; limited steps count the steps a link moved less than its
    # rating asked for. Links move water inside the mesh, so none of this is in
    # volume_injected_m3. None when no link ran.
    link_ids: NDArray[np.int64] | None = None
    link_volumes_m3: NDArray[np.float64] | None = None
    link_peak_m3s: NDArray[np.float64] | None = None
    link_limited_steps: NDArray[np.int64] | None = None
    # Drainage network, None when no network ran. ``network_node_ids`` and
    # ``network_conduit_ids`` are the files' numbers, in their order. Per snapshot
    # (aligned with snap_times), [m^3]: ``network_volumes_m3`` (snapshots, 5), the columns
    # network.NETWORK_VOLUME_COLUMNS: water held in the network then, and since the start
    # put into it from outside the model (lateral inflow), taken from the street, returned onto it
    # (flooding, and what cell outfalls pass on) and gone out of the model through
    # outfalls. Per node since the start: the largest depth [m], what it took from its
    # street and returned onto it [m^3] (net per step) and what left through it as an
    # outfall, the seconds it spent flooding and the run time it first did [s], NaN where
    # it never did; per conduit: the largest flow [m^3/s] and fill, its middle depth as a
    # share of its rise, 1 when full. A run's balance is the water at the start plus
    # volume_injected_m3 + lateral = volume_final_m3 + held + out + what left through
    # open edges and the ground.
    network_node_ids: NDArray[np.int64] | None = None
    network_conduit_ids: NDArray[np.int64] | None = None
    network_volumes_m3: NDArray[np.float64] | None = None
    network_peak_depth_m: NDArray[np.float64] | None = None
    network_taken_m3: NDArray[np.float64] | None = None
    network_returned_m3: NDArray[np.float64] | None = None
    network_outfall_m3: NDArray[np.float64] | None = None
    network_flooding_s: NDArray[np.float64] | None = None
    network_first_flooded_s: NDArray[np.float64] | None = None
    network_peak_m3s: NDArray[np.float64] | None = None
    network_peak_fill: NDArray[np.float64] | None = None
    # Infiltration: the volume [m^3] the ground took over the run, the same cumulative
    # at every snapshot (aligned with snap_times), and the depth [m] each cell lost, in
    # solver order. A run's balance is volume_injected_m3 = volume_final_m3 + what left
    # through open edges + infiltrated_m3. None when no cell has a rate.
    infiltrated_m3: float | None = None
    infiltrated_snapshots_m3: NDArray[np.float64] | None = None
    infiltrated_depth_m: NDArray[np.float64] | None = None


def inflow_phases(
    upstream: WorkflowResult,
    outlet: str,
    into: str,
    energy_slope: float,
    other_boundaries: Mapping[str, BoundaryCondition] | None = None,
    sources: Sequence[Source] = (),
) -> list[SimulationPhase]:
    """Phases passing the volume that left an upstream basin into the next basin.

    One phase per output window of the upstream run, at that window's measured
    mean discharge, so the volume of each window passes whole. ``outlet`` names
    the upstream stretch, ``into`` the downstream one, and ``other_boundaries``
    the conditions of the downstream basin's remaining stretches.
    """
    times = np.asarray(upstream.snap_times, dtype=np.float64)
    volumes = upstream.boundary_volumes_m3[outlet][:, 0]
    # Each phase's first snapshot repeats the previous phase's last.
    window_ends = np.flatnonzero(np.diff(times) > 0.0) + 1
    window_starts = np.r_[0, window_ends[:-1]]
    return [
        SimulationPhase(
            float(times[end] - times[start]),
            sources,
            {
                **(other_boundaries or {}),
                into: Inflow(
                    float((volumes[end] - volumes[start]) / (times[end] - times[start])),
                    energy_slope,
                ),
            },
        )
        for start, end in zip(window_starts.tolist(), window_ends.tolist(), strict=True)
    ]


def _point_in_polygon(point: NDArray[np.float64], polygon: NDArray[np.float64]) -> bool:
    """Return whether a point is inside or on the boundary of a polygon."""
    x, y = float(point[0]), float(point[1])
    scale = max(1.0, float(np.abs(polygon).max()), abs(x), abs(y))
    tolerance = 1e-10 * scale
    inside = False
    for start, end in zip(polygon, np.roll(polygon, -1, axis=0), strict=True):
        ax, ay = float(start[0]), float(start[1])
        bx, by = float(end[0]), float(end[1])
        cross = (x - ax) * (by - ay) - (y - ay) * (bx - ax)
        if (
            abs(cross) <= tolerance
            and min(ax, bx) - tolerance <= x <= max(ax, bx) + tolerance
            and min(ay, by) - tolerance <= y <= max(ay, by) + tolerance
        ):
            return True
        if (ay > y) != (by > y):
            x_intersection = ax + (y - ay) * (bx - ax) / (by - ay)
            if x < x_intersection:
                inside = not inside
    return inside


def select_cells_within_radius(
    centroid: NDArray[np.float32],
    center_xy: tuple[float, float],
    radius_m: float,
    valid_mask: NDArray[np.bool_] | None = None,
    cell_vertices: NDArray[np.float32] | None = None,
    cell_vertex_ptr: NDArray[np.int32] | None = None,
    cell_bbox: NDArray[np.float32] | None = None,
) -> NDArray[np.bool_]:
    """Return centroid-selected cells plus the cell containing the source."""
    center = np.asarray(center_xy, dtype=np.float64)
    if radius_m < 0.0:
        return np.zeros(centroid.shape[0], dtype=bool)

    dist = np.hypot(centroid[:, 0] - center[0], centroid[:, 1] - center[1])
    mask = dist <= float(radius_m)
    if valid_mask is not None:
        mask &= valid_mask
    if (
        cell_vertices is None
        or cell_vertex_ptr is None
        or cell_bbox is None
        or not centroid.shape[0]
    ):
        return mask

    bbox = np.asarray(cell_bbox, dtype=np.float64)
    candidate = (
        (bbox[:, 0] <= center[0])
        & (bbox[:, 1] >= center[0])
        & (bbox[:, 2] <= center[1])
        & (bbox[:, 3] >= center[1])
    )
    if valid_mask is not None:
        candidate &= valid_mask
    for cell_index in np.flatnonzero(candidate):
        start = int(cell_vertex_ptr[cell_index])
        end = int(cell_vertex_ptr[cell_index + 1])
        polygon = np.asarray(cell_vertices[start:end], dtype=np.float64)
        if _point_in_polygon(center, polygon):
            mask[cell_index] = True
    return mask


def select_cells_in_rings(
    centroid: NDArray[np.float32],
    rings: Sequence[Sequence[tuple[float, float]]],
    valid_mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.bool_]:
    """Cells whose centroids lie inside an odd number of ``rings`` (even-odd rule).

    Rings and centroids share one coordinate frame. Each ring edge is tested only
    against the cells in its span of y, found in the cells sorted by y.
    """
    order = np.argsort(centroid[:, 1], kind="stable")
    xs = centroid[order, 0].astype(np.float64)
    ys = centroid[order, 1].astype(np.float64)
    inside = np.zeros(centroid.shape[0], dtype=bool)
    for ring in rings:
        points = np.asarray(ring, dtype=np.float64)
        for (ax, ay), (bx, by) in zip(
            points.tolist(), np.roll(points, -1, axis=0).tolist(), strict=True
        ):
            if ay == by:
                continue
            # The same half-open span as ``(ay > y) != (by > y)``.
            first, last = np.searchsorted(ys, (min(ay, by), max(ay, by)), side="left").tolist()
            crossing = ax + (ys[first:last] - ay) * (bx - ax) / (by - ay)
            inside[first:last] ^= xs[first:last] < crossing
    mask = np.zeros(centroid.shape[0], dtype=bool)
    mask[order] = inside
    if valid_mask is not None:
        mask &= valid_mask
    return mask


def _open_stretch_edges(
    geom: MeshGeometry, boundaries: Sequence[OpenBoundary]
) -> list[NDArray[np.int64]]:
    """Each stretch's boundary edges. A stretch selecting nothing is a mistake, so it raises."""
    stretches = [
        select_boundary_edges(geom, boundary.line, boundary.tolerance_m) for boundary in boundaries
    ]
    for boundary, edges in zip(boundaries, stretches, strict=True):
        if not edges.size:
            raise ValueError(
                f"open boundary {boundary.name!r} selects no boundary edges within "
                f"{boundary.tolerance_m} m of its line"
            )
    all_edges = np.concatenate(stretches) if stretches else np.empty(0, dtype=np.int64)
    if np.unique(all_edges).size != all_edges.size:
        raise ValueError("open boundaries select the same edge twice")
    return stretches


def _open_conditions(
    geom: MeshGeometry,
    manning: NDArray[np.float32],
    boundary: OpenBoundary,
    condition: BoundaryCondition,
    edges: NDArray[np.int64],
) -> tuple[int, NDArray[np.float32]]:
    """Condition code and per-edge value of one stretch; see ``open_ghost`` in the kernels."""
    cells = geom.edge_cellL[edges]
    numbers = [field for field in astuple(condition) if field is not None]
    if not np.isfinite(numbers).all():
        raise ValueError(f"open boundary {boundary.name!r} has a non-finite value: {condition}")
    if isinstance(condition, Wall):
        return OPEN_WALL, np.zeros(edges.size, dtype=np.float32)
    if isinstance(condition, FreeOutflow):
        return OPEN_FREE, np.zeros(edges.size, dtype=np.float32)
    if isinstance(condition, NormalDepth):
        if condition.energy_slope <= 0.0:
            raise ValueError(f"open boundary {boundary.name!r} needs a positive energy slope")
        return OPEN_NORMAL, (np.sqrt(condition.energy_slope) / manning[cells]).astype(np.float32)
    if isinstance(condition, Stage):
        # A level below the bed stays as it is: the kernel adds the ramp's rise and
        # the pressure head and clamps the sum, so the ghost wets the edge only when
        # the level beyond it reaches the bed. Clamped here, a low would lift a
        # level that is below the bed off zero instead.
        depth = condition.elevation_m - geom.zb[cells].astype(np.float64)
        return OPEN_STAGE, depth.astype(np.float32)
    if condition.energy_slope <= 0.0:
        raise ValueError(f"open boundary {boundary.name!r} needs a positive energy slope")
    if condition.discharge_m3s < 0.0:
        raise ValueError(f"open boundary {boundary.name!r} has a negative inflow")
    return OPEN_INFLOW, conveyance_split(
        condition.discharge_m3s,
        geom.edge_len[edges],
        geom.zb[cells],
        manning[cells],
        condition.energy_slope,
    )


def _build_phase_open_conditions(
    geom: MeshGeometry,
    manning: NDArray[np.float32],
    boundaries: Sequence[OpenBoundary],
    stretches: Sequence[NDArray[np.int64]],
    phase: SimulationPhase,
) -> tuple[NDArray[np.uint32], NDArray[np.float32], NDArray[np.float32]]:
    """Per-edge condition codes, values and rates [per s] of one phase, in stretch order."""
    names = {boundary.name for boundary in boundaries}
    if set(phase.boundaries) != names:
        raise ValueError(
            f"phase boundaries {sorted(phase.boundaries)} must name every open boundary: "
            f"{sorted(names)}"
        )
    kinds: list[NDArray[np.uint32]] = []
    values: list[NDArray[np.float32]] = []
    rates: list[NDArray[np.float32]] = []
    for boundary, edges in zip(boundaries, stretches, strict=True):
        condition = phase.boundaries[boundary.name]
        kind, value = _open_conditions(geom, manning, boundary, condition, edges)
        kinds.append(np.full(edges.size, kind, dtype=np.uint32))
        values.append(value)
        rates.append(np.full(edges.size, _stage_rate(condition, phase), dtype=np.float32))
    return np.concatenate(kinds), np.concatenate(values), np.concatenate(rates)


def _build_phase_atmosphere(
    n_cells: int, phase: SimulationPhase
) -> tuple[NDArray[np.float32] | None, NDArray[np.float32] | None]:
    """Each cell's wind stress and pressure head at the phase's start, and their rates [per s]."""
    if phase.atmosphere is None:
        return None, None
    start = forcing_fields(phase.atmosphere, n_cells)
    if phase.end_atmosphere is None:
        return start.astype(np.float32), None
    end = forcing_fields(phase.end_atmosphere, n_cells)
    rates = (end - start) / phase.duration_s
    return start.astype(np.float32), rates.astype(np.float32)


def _stage_rate(condition: BoundaryCondition, phase: SimulationPhase) -> float:
    """How fast [m/s] a ramped stage moves over its phase; zero for any other condition."""
    if not isinstance(condition, Stage) or condition.end_elevation_m is None:
        return 0.0
    if phase.duration_s <= 0.0:
        raise ValueError("a ramped stage needs a phase of positive duration")
    return (condition.end_elevation_m - condition.elevation_m) / phase.duration_s


def stage_phases(
    times_s: ArrayLike,
    levels_m: ArrayLike,
    boundary: str,
    other_boundaries: Mapping[str, BoundaryCondition] | None = None,
    sources: Sequence[PointSource] = (),
    rain_m_per_s: float = 0.0,
    atmospheres: Sequence[Atmosphere] | None = None,
) -> list[SimulationPhase]:
    """Phases that follow a water-level series on one stretch, linearly between samples.

    ``times_s`` rise strictly from the first sample, which is the run's start;
    ``levels_m`` are the levels at those times [m, same datum as the bed]. One
    phase per interval, its ``Stage`` ramping from one sample to the next, so the
    level at ``boundary`` is continuous: a storm surge or tide pushes water up
    the river without the false bores of a stepped level. ``other_boundaries``
    holds the conditions of every other stretch, for every phase. ``atmospheres``,
    one per sample, move the wind and air pressure in step with the level, as a
    storm model writes both at the same times (``StormTrack.atmosphere``).
    """
    times = np.asarray(times_s, dtype=np.float64)
    levels = np.asarray(levels_m, dtype=np.float64)
    if times.ndim != 1 or times.shape != levels.shape or times.size < 2:
        raise ValueError("stage_phases needs two or more times and as many levels")
    if not (np.isfinite(times).all() and np.isfinite(levels).all()):
        raise ValueError("stage_phases needs finite times and levels")
    if not (np.diff(times) > 0.0).all():
        raise ValueError("stage_phases needs strictly increasing times")
    others = dict(other_boundaries or {})
    if boundary in others:
        raise ValueError(f"{boundary!r} is set by the series, not by other_boundaries")
    if atmospheres is not None and len(atmospheres) != times.size:
        raise ValueError("stage_phases needs one atmosphere per time")
    return [
        SimulationPhase(
            float(times[k + 1] - times[k]),
            sources,
            {**others, boundary: Stage(float(levels[k]), float(levels[k + 1]))},
            rain_m_per_s,
            None if atmospheres is None else atmospheres[k],
            None if atmospheres is None else atmospheres[k + 1],
        )
        for k in range(times.size - 1)
    ]


def _as_1d_float32(name: str, values: object, n_expected: int) -> NDArray[np.float32]:
    """Convert an input vector to finite float32 and validate expected length."""
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if arr.size != n_expected:
        raise ValueError(f"{name}: expected {n_expected} values, got {arr.size}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name}: contains non-finite values")
    return arr


def _load_initial_state(
    source: dict[str, object] | str | os.PathLike[str] | Path | None,
    n_cells: int,
    zb_local: NDArray[np.float32],
    *,
    order: str,
    id_col: str,
    perm: NDArray[np.int32],
    dry_tol: float,
) -> (
    tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32] | None]
    | None
):
    """Load optional per-cell initial state (h, hu, hv, optional n_mann)."""
    if source is None:
        return None

    if isinstance(source, dict):
        state: dict[str, NDArray[Any]] = {k: np.asarray(v) for k, v in source.items()}
    else:
        path = Path(os.fspath(source))
        if not path.exists():
            raise FileNotFoundError(f"Initial state file not found: {path}")

        suffix = path.suffix.lower()
        if suffix == ".npz":
            with np.load(path) as npz:
                state = {k: npz[k] for k in npz.files}
        elif suffix == ".npy":
            arr = np.load(path)
            if arr.ndim != MIN_NDIM_NPY_INPUT or arr.shape[1] not in (
                NPY_COLS_HUV,
                NPY_COLS_WITH_MANNING,
            ):
                raise ValueError(
                    "For .npy input, expected shape (N,3)=[h,hu,hv] or (N,4)=[h,hu,hv,n_mann]"
                )
            state = {
                "h": arr[:, 0],
                "hu": arr[:, 1],
                "hv": arr[:, 2],
            }
            if arr.shape[1] == NPY_COLS_WITH_MANNING:
                state["n_mann"] = arr[:, 3]
        elif suffix in (".csv", ".parquet"):
            try:
                import pandas as pd
            except ImportError as exc:
                raise RuntimeError(
                    "pandas is required to load .csv/.parquet initial state files"
                ) from exc

            if suffix == ".csv":
                df: Any = pd.read_csv(path)
            else:
                _pd: Any = pd
                df = _pd.read_parquet(path)
            state: dict[str, NDArray[Any]] = {c: df[c].to_numpy() for c in df.columns}
        else:
            raise ValueError(
                f"Unsupported initial state format: {suffix}. Use .npz, .npy, .csv, or .parquet"
            )

    # Keep only recognized per-cell state fields; ignore metadata entries.
    valid_state_keys = {"h", "wse", "hu", "hv", "u", "v", "n_mann", id_col}
    state = {k: v for k, v in state.items() if k not in INITIAL_STATE_METADATA_KEYS}
    invalid_state_keys = sorted(k for k in state if k not in valid_state_keys)
    if invalid_state_keys:
        raise ValueError(
            "initial state contains unsupported fields: "
            f"{invalid_state_keys}. "
            f"Supported fields: {sorted(valid_state_keys)}"
        )

    # Optional explicit row->cell mapping via integer cell_id.
    if id_col in state:
        raw_cell_id = np.asarray(state[id_col]).reshape(-1)
        try:
            cell_id_f = raw_cell_id.astype(np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{id_col}: values must be numeric integers") from exc

        if not np.isfinite(cell_id_f).all():
            raise ValueError(f"{id_col}: values must be finite numeric integers")
        if not np.equal(cell_id_f, np.floor(cell_id_f)).all():
            raise ValueError(f"{id_col}: values must be integers")

        cell_id = cell_id_f.astype(np.int64)
        if cell_id.size != n_cells:
            raise ValueError(f"{id_col}: expected {n_cells} rows, got {cell_id.size}")
        if np.unique(cell_id).size != n_cells:
            raise ValueError(f"{id_col}: values must be unique")
        if cell_id.min() < 0 or cell_id.max() >= n_cells:
            raise ValueError(f"{id_col}: values must be in [0, {n_cells - 1}]")

        aligned: dict[str, NDArray[np.float32]] = {}
        for key, values in state.items():
            if key == id_col:
                continue
            src = np.asarray(values).reshape(-1)
            if src.size != n_cells:
                raise ValueError(f"{key}: expected {n_cells} rows, got {src.size}")
            dst = np.empty(n_cells, dtype=src.dtype)
            dst[cell_id] = src
            aligned[key] = dst
        state = aligned

    if "h" in state:
        h = _as_1d_float32("h", state["h"], n_cells)
    elif "wse" in state:
        wse = _as_1d_float32("wse", state["wse"], n_cells)
        h = wse - zb_local.astype(np.float32)
    else:
        raise ValueError("Initial state must provide 'h' or 'wse'")

    if "hu" in state and "hv" in state:
        hu = _as_1d_float32("hu", state["hu"], n_cells)
        hv = _as_1d_float32("hv", state["hv"], n_cells)
    elif "u" in state and "v" in state:
        u = _as_1d_float32("u", state["u"], n_cells)
        v = _as_1d_float32("v", state["v"], n_cells)
        hu = h * u
        hv = h * v
    else:
        raise ValueError("Initial state must provide (hu,hv) or (u,v)")

    n_mann = _as_1d_float32("n_mann", state["n_mann"], n_cells) if "n_mann" in state else None

    if order not in ("solver", "original"):
        raise ValueError("initial_state_order must be 'solver' or 'original'")

    if order == "original":
        h = h[perm]
        hu = hu[perm]
        hv = hv[perm]
        if n_mann is not None:
            n_mann = n_mann[perm]

    h = np.maximum(h, 0.0).astype(np.float32)
    wet = h > np.float32(dry_tol)
    hu = np.where(wet, hu, 0.0).astype(np.float32)
    hv = np.where(wet, hv, 0.0).astype(np.float32)

    if n_mann is not None:
        n_mann = np.maximum(n_mann.astype(np.float32), np.float32(1e-4))

    return h, hu, hv, n_mann


def _build_phase_source_rate(
    geom: MeshGeometry,
    phase: SimulationPhase,
    valid_cell: NDArray[np.bool_],
    rain_area: NDArray[np.float64] | None = None,
) -> NDArray[np.float32]:
    """Build per-cell source array [m^3/s] for one phase.

    Rain falls on ``rain_area`` [m^2] per cell (solver order) when given, a roof's rain
    moved to the ground beside it, else on each cell's own area.
    """
    src = np.zeros(geom.N, dtype=np.float32)
    origin_x, origin_y = geom.origin.tolist()
    for source in phase.sources:
        if isinstance(source, PolygonSource):
            mask = select_cells_in_rings(
                geom.centroid,
                [[(x - origin_x, y - origin_y) for x, y in ring] for ring in source.rings],
                valid_mask=valid_cell,
            )
        else:
            center_x, center_y = source.center_xy
            mask = select_cells_within_radius(
                geom.centroid,
                (center_x - origin_x, center_y - origin_y),
                source.radius_m,
                valid_mask=valid_cell,
                cell_vertices=geom.cell_vertices,
                cell_vertex_ptr=geom.cell_vertex_ptr,
                cell_bbox=geom.cell_bbox,
            )
        if not mask.any():
            continue
        cell_area = geom.area[mask]
        area_sum = float(cell_area.sum())
        if area_sum <= 0.0:
            continue
        src[mask] += np.float32(source.discharge_m3s) * (cell_area / area_sum)
    if phase.rain_m_per_s > 0.0:
        area = geom.area if rain_area is None else rain_area
        src += (area * valid_cell * phase.rain_m_per_s).astype(np.float32)
    return src


def _compile_solver_shaders(flux: str = "hllc", eddy_alpha: float = 0.0) -> dict[str, bytes]:
    """Compile all required shader programs, including source kernel."""
    spv = compile_all(flux, eddy_alpha)
    spv["source"] = compile_glsl(SOURCE_GLSL, "source_kernel")
    return spv


class SWEWorkflow:
    """Reusable workflow facade for integration into existing applications.

    Typical usage:
    1) Create instance once at application startup.
    2) Call prepare() to load mesh, compile shaders, allocate GPU resources.
    3) Call run(phases) per simulation request.
    """

    def __init__(self, config: WorkflowConfig) -> None:
        self.config = config
        self.geom: MeshGeometry | None = None
        self.perm: NDArray[np.int32] | None = None
        self.verts: NDArray[np.float64] | None = None
        self._open_stretches: list[NDArray[np.int64]] = []
        self._manning: NDArray[np.float32] = np.empty(0, dtype=np.float32)
        # The links this run moves water through; none until prepare() reads a file.
        self.links: LinkTable = empty_links()
        # Loss rate per cell [m/s], solver order; None when no cell has one.
        self.infiltration_rate: NDArray[np.float32] | None = None
        # A decaying rate: the final rate [m/s] and the depth scale [m], zero where the
        # rate is constant. None when no cell decays.
        self.infiltration_final: NDArray[np.float32] | None = None
        self.infiltration_scale_m: NDArray[np.float32] | None = None
        self.link_report: LinkReport | None = None
        # The drainage network; empty until prepare() reads its files.
        self.network: NetworkTable = empty_network()
        self.network_report: NetworkReport | None = None
        # True once a phase has set a network inflow the solver may still hold.
        self._network_inflow_held = False
        # With route_roof_rain, the area [m^2] each cell rains over in solver order, and
        # the catchment it came from (file order); None when rain falls on every cell.
        self.rain_area: NDArray[np.float64] | None = None
        self.roof_catchment: RoofCatchment | None = None
        self.faces_flat: NDArray[np.int32] | None = None
        self.face_offsets: NDArray[np.int32] | None = None
        self.zb_from_file: NDArray[np.float32] | None = None
        # Depth the run starts from [m], solver order; None until prepare().
        self.initial_depth: NDArray[np.float32] | None = None
        self.solver: (
            SWESolverBaseline | SWESolverFixedDtBatchBarrier | SWESolverGpuResidentBatch | None
        ) = None

    def _links_path(self) -> Path | None:
        """The links file this run reads, if any."""
        if not self.config.use_links:
            return None
        if self.config.links_source is not None:
            path = Path(os.fspath(self.config.links_source))
            if not path.is_file():
                raise FileNotFoundError(f"links file not found: {path}")
            return path
        if self.config.mesh_source is None:
            return None
        sidecar = links_sidecar(self.config.mesh_source)
        return sidecar if sidecar.is_file() else None

    def _network_paths(self) -> tuple[Path, Path] | None:
        """The nodes and conduits files this run reads, if any."""
        if not self.config.use_network:
            return None
        if self.config.network_source is not None:
            nodes = Path(os.fspath(self.config.network_source))
            if not nodes.name.endswith(NODES_SUFFIX):
                raise ValueError(f"network_source must name a {NODES_SUFFIX} file, got {nodes}")
            conduits = nodes.with_name(nodes.name[: -len(NODES_SUFFIX)] + CONDUITS_SUFFIX)
            for path in (nodes, conduits):
                if not path.is_file():
                    raise FileNotFoundError(f"network file not found: {path}")
            return nodes, conduits
        if self.config.mesh_source is None:
            return None
        nodes, conduits = network_sidecars(self.config.mesh_source)
        if nodes.is_file() != conduits.is_file():
            missing = conduits if nodes.is_file() else nodes
            raise FileNotFoundError(f"network file not found: {missing} (its pair is there)")
        return (nodes, conduits) if nodes.is_file() else None

    def prepare(self) -> None:
        """Prepare geometry, compile shaders, and allocate solver resources."""
        progress = self.config.progress

        def _log(msg: str) -> None:
            if progress:
                sys.stdout.write(f"[prepare] {msg}\n")
                sys.stdout.flush()

        geom: MeshGeometry | None = None
        perm: NDArray[np.int32] | None = None
        mesh_source = self.config.mesh_source
        cache_source = self.config.geometry_cache_source
        links_path = self._links_path()
        network_paths = self._network_paths()

        if cache_source is not None:
            # Explicit artifact: the geometry travels on its own, so this path
            # never opens the mesh file (mesh_source may even be None).
            geom, perm, cache_meta = load_geometry_cache_artifact(
                cache_source, allow_unverified_mesh=self.config.allow_unverified_mesh
            )
            if cache_meta.use_hilbert_reorder != self.config.use_hilbert_reorder:
                # The artifact's build-time order is what the solver would use,
                # so a mismatch would silently change cell ordering versus the
                # configured intent. Fail like the version check does.
                raise ValueError(
                    f"geometry cache artifact {cache_source} was built with "
                    f"use_hilbert_reorder={cache_meta.use_hilbert_reorder}, but "
                    f"WorkflowConfig.use_hilbert_reorder is "
                    f"{self.config.use_hilbert_reorder} — rebuild the artifact or "
                    f"match the config"
                )
            _log(
                f"geometry cache artifact loaded ({cache_source}; built from "
                f"{cache_meta.mesh_source}, hilbert={cache_meta.use_hilbert_reorder})"
            )

        verts: NDArray[np.float64] | None = None
        faces_flat: NDArray[np.int32] | None = None
        face_offsets: NDArray[np.int32] | None = None
        zb_from_file: NDArray[np.float32] | None = None
        manning_n_from_file: NDArray[np.float32] | None = None

        if geom is None:
            if mesh_source is None:
                # Unreachable: WorkflowConfig.__post_init__ rejects a missing
                # mesh_source unless geometry_cache_source is set.
                raise RuntimeError("mesh_source is None without a geometry cache source")

            cache_dir = self.config.geometry_cache_dir
            cache_key = ""
            if cache_dir is not None:
                cache_key = geometry_cache_key(
                    mesh_source,
                    use_hilbert_reorder=self.config.use_hilbert_reorder,
                    links_path=links_path,
                )
                cached = load_geometry_cache(cache_dir, cache_key)
                if cached is not None:
                    # The cache skips load_mesh_file, so its verdict check is made here.
                    check_mesh_verdict(
                        mesh_source,
                        read_mesh_verdict(mesh_source),
                        allow_unverified=self.config.allow_unverified_mesh,
                    )
                    geom, perm = cached
                    _log(f"geometry cache hit ({cache_dir}/geometry_{cache_key}.npz)")
                else:
                    _log(f"geometry cache miss ({cache_dir}, key={cache_key[:12]}...) — building")

            if geom is None:
                # Cache miss (or caching disabled) — the only path that needs
                # the mesh file itself.
                _t_stage = time.perf_counter()
                (
                    verts,
                    faces_flat,
                    face_offsets,
                    loaded_zb,
                    manning_n_from_file,
                ) = load_mesh_file(mesh_source, allow_unverified=self.config.allow_unverified_mesh)
                zb_from_file = loaded_zb
                _log(f"mesh file loaded in {time.perf_counter() - _t_stage:.1f}s ({mesh_source})")
                geom = build_geometry(
                    verts,
                    faces_flat,
                    face_offsets=face_offsets,
                    zb_from_file=loaded_zb,
                    manning_n_from_file=manning_n_from_file,
                    progress=progress,
                )

                perm = np.arange(geom.N, dtype=np.int32)
                if self.config.use_hilbert_reorder:
                    geom, perm = hilbert_reorder(geom, verbose=progress)

                if cache_dir is not None:
                    _t_stage = time.perf_counter()
                    cache_path = save_geometry_cache(cache_dir, cache_key, geom, perm)
                    _log(
                        f"geometry cache saved in {time.perf_counter() - _t_stage:.1f}s "
                        f"({cache_path})"
                    )

        if perm is None:
            raise RuntimeError("perm was not set alongside geom — internal prepare() bug")

        # The mesh's own cells, when its per-cell columns are read beside a cache (checked
        # to be the cache's cells first) or roof rain needs the polygons.
        mesh_cells: tuple[NDArray[Any], NDArray[np.bool_] | None] | None = None
        if mesh_source is not None and (cache_source is not None or self.config.route_roof_rain):
            mesh_cells = load_mesh_cells(mesh_source)
            if cache_source is not None:
                check_mesh_matches_cache(mesh_source, mesh_cells[0], geom, perm)
                _log(f"mesh file {mesh_source} matches the cache, read for its cell columns")

        rain_area: NDArray[np.float64] | None = None
        catchment: RoofCatchment | None = None
        if self.config.route_roof_rain:
            if mesh_cells is None:
                raise RuntimeError("route_roof_rain without mesh cells — internal prepare() bug")
            polygons, building = mesh_cells
            if building is None:
                _log("roof rain: the mesh has no building_id, rain falls on every cell")
            else:
                catchment = roof_catchment(polygons, building)
                if catchment.area_m2.size != geom.N:
                    raise ValueError(
                        f"roof rain: {catchment.area_m2.size} cells in {mesh_source} for "
                        f"{geom.N} in the geometry"
                    )
                rain_area = catchment.area_m2[perm]
                _log(catchment.summary())

        links, link_report = empty_links(), None
        if links_path is not None:
            if mesh_source is None:
                raise ValueError(
                    "links name cells by the mesh file's id column, so they need mesh_source "
                    "as well as geometry_cache_source"
                )
            links, link_report = read_links(
                links_path,
                load_mesh_ids(mesh_source),
                perm,
                geom,
                run_low_cover=self.config.links_run_low_cover,
            )
            _log(link_report.summary())
            if links.n and self.config.solver_impl not in LINK_BACKENDS:
                raise ValueError(
                    f"links are not supported by solver_impl {self.config.solver_impl!r}; "
                    f"use one of {sorted(LINK_BACKENDS)}, or set use_links=False"
                )

        network, network_report = empty_network(), None
        if network_paths is not None:
            if mesh_source is None:
                raise ValueError(
                    "a network names cells by the mesh file's id column, so it needs "
                    "mesh_source as well as geometry_cache_source"
                )
            network, network_report = read_network(
                *network_paths, functools.partial(load_mesh_ids, mesh_source), perm, geom
            )
            _log(network_report.summary())
            step = self.config.network_lengthen_step_s
            if not np.isfinite(step) or step < 0.0:
                raise ValueError("network_lengthen_step_s must be finite and not negative")
            longer = lengthened(network, step, g=self.config.gravity)
            short = longer.length > network.length
            if short.any():
                _log(
                    f"network: {np.count_nonzero(short)} conduits, the shortest "
                    f"{network.length[short].min():.2f} m, run as longer ones so that none "
                    f"limits the step to under {step} s"
                )
            network = longer
            if network.n_conduits and self.config.solver_impl not in NETWORK_BACKENDS:
                raise ValueError(
                    f"a network is not supported by solver_impl {self.config.solver_impl!r}; "
                    f"use one of {sorted(NETWORK_BACKENDS)}, or set use_network=False"
                )

        infiltration_rate: NDArray[np.float32] | None = None
        infiltration_final: NDArray[np.float32] | None = None
        infiltration_scale_m: NDArray[np.float32] | None = None
        if self.config.use_infiltration:
            if mesh_source is None:
                _log("infiltration: none, a geometry cache artifact carries no mesh column")
            else:
                loaded_rates = load_mesh_infiltration(mesh_source)
                if loaded_rates is not None and (loaded_rates[0] > 0.0).any():
                    rates_mm_h, building_cells = loaded_rates
                    if rates_mm_h.size != geom.N:
                        raise ValueError(
                            f"{INFILTRATION_COLUMN}: {rates_mm_h.size} values for {geom.N} cells"
                        )
                    in_solver_order = rates_mm_h[perm]
                    takes = in_solver_order > 0.0
                    _log(
                        f"infiltration: {int(takes.sum())} of {geom.N} cells take water, "
                        f"{float(geom.area[takes].astype(np.float64).sum()) / 1e4:.2f} ha, "
                        f"{in_solver_order[takes].min():g} to {in_solver_order[takes].max():g} mm/h; "
                        f"{building_cells} building cell{'' if building_cells == 1 else 's'} "
                        "set to zero"
                    )
                    if self.config.solver_impl not in INFILTRATION_BACKENDS:
                        raise ValueError(
                            f"infiltration is not supported by solver_impl "
                            f"{self.config.solver_impl!r}; use one of "
                            f"{sorted(INFILTRATION_BACKENDS)}, or set use_infiltration=False"
                        )
                    infiltration_rate = (in_solver_order * MM_PER_HOUR).astype(np.float32)
                    decay = load_mesh_infiltration_decay(mesh_source, rates_mm_h)
                    if decay is not None:
                        final_mm_h, scale_mm = decay[0][perm], decay[1][perm]
                        decays = final_mm_h < in_solver_order
                        _log(
                            f"infiltration: {int(decays.sum())} decay, to "
                            f"{final_mm_h[decays].min():g} to {final_mm_h[decays].max():g} mm/h "
                            f"over {scale_mm[decays].min():g} to {scale_mm[decays].max():g} mm"
                        )
                        infiltration_final = (final_mm_h * MM_PER_HOUR).astype(np.float32)
                        infiltration_scale_m = (scale_mm * 1e-3).astype(np.float32)

        spv = _compile_solver_shaders(self.config.flux, self.config.eddy_alpha)

        h0 = np.zeros(geom.N, dtype=np.float32)
        hu0 = np.zeros(geom.N, dtype=np.float32)
        hv0 = np.zeros(geom.N, dtype=np.float32)
        n0 = (
            geom.manning_n
            if geom.manning_n is not None
            else np.full(geom.N, self.config.manning_n, dtype=np.float32)
        )

        loaded_state = _load_initial_state(
            self.config.initial_state_source,
            geom.N,
            geom.zb,
            order=self.config.initial_state_order,
            id_col=self.config.initial_state_id_col,
            perm=perm,
            dry_tol=self.config.dry_tol,
        )
        if loaded_state is not None:
            h0, hu0, hv0, n_loaded = loaded_state
            if n_loaded is not None:
                n0 = n_loaded

        from .vulkan.baseline import SWESolverBaseline
        from .vulkan.fixed_dt_batch_barrier import SWESolverFixedDtBatchBarrier
        from .vulkan.gpu_resident_batch import SWESolverGpuResidentBatch

        solver_cls_by_impl = {
            "baseline": SWESolverBaseline,
            "fixed_dt_batch_barrier": SWESolverFixedDtBatchBarrier,
            "gpu_resident_batch": SWESolverGpuResidentBatch,
        }
        solver_cls = solver_cls_by_impl[self.config.solver_impl]
        self._open_stretches = _open_stretch_edges(geom, self.config.open_boundaries)
        self._manning = n0
        # WorkflowConfig accepts open boundaries on OPEN_BOUNDARY_BACKENDS only.
        open_args: dict[str, Any] = (
            {"open_edges": self._open_stretches} if self._open_stretches else {}
        )
        if self.config.scheme != "fv1_heun":
            open_args.update(scheme_solver_args(self.config.scheme))
        if self.config.atmosphere:
            open_args["atmosphere"] = True
        solver = solver_cls(
            geom,
            spv,
            h0,
            hu0,
            hv0,
            n0,
            g=self.config.gravity,
            dry_tol=self.config.dry_tol,
            cfl=self.config.cfl,
            workgroup_size=self.config.workgroup_size,
            **open_args,
        )

        self.geom = geom
        self.perm = perm
        self.verts = verts
        self.faces_flat = faces_flat
        self.face_offsets = face_offsets
        self.zb_from_file = zb_from_file
        self.initial_depth = h0
        self.solver = solver
        self.links = links
        self.link_report = link_report
        if links.n:
            cast("Any", solver).set_links(links)
        self.network = network
        self.network_report = network_report
        self._network_inflow_held = False
        if network.n_conduits:
            cast("Any", solver).set_network(network)
        self.infiltration_rate = infiltration_rate
        self.rain_area = rain_area
        self.roof_catchment = catchment
        self.infiltration_final = infiltration_final
        self.infiltration_scale_m = infiltration_scale_m
        if infiltration_rate is not None:
            if infiltration_final is None:
                cast("Any", solver).set_infiltration(infiltration_rate)
            else:
                cast("Any", solver).set_infiltration(
                    infiltration_rate, final=infiltration_final, scale_m=infiltration_scale_m
                )
        if self.config.track_clamp_mass and hasattr(solver, "track_clamp"):
            solver.track_clamp = True
        # Only the GPU-resident strategy records multi-step graphs.
        if self.config.steps_per_graph is not None and isinstance(
            solver, SWESolverGpuResidentBatch
        ):
            solver.steps_per_graph = self.config.steps_per_graph
        if self.config.deterministic is not None and isinstance(solver, SWESolverGpuResidentBatch):
            solver.deterministic = self.config.deterministic
        if self.config.compensated is not None and isinstance(solver, SWESolverGpuResidentBatch):
            solver.compensated = self.config.compensated

    def _network_inflows(
        self, phases: Sequence[SimulationPhase]
    ) -> list[NDArray[np.float32]] | None:
        """Each phase's network inflow per node in the network's order; None when no phase
        sets one and the solver holds none."""
        if not any(phase.network_inflow_m3s for phase in phases):
            if not self._network_inflow_held:
                return None
        elif not self.network.n_conduits:
            raise ValueError("a phase has a network inflow, but no network runs")
        index = {int(node): k for k, node in enumerate(self.network.node)}
        inflows: list[NDArray[np.float32]] = []
        for phase_index, phase in enumerate(phases):
            inflow = np.zeros(self.network.n_nodes, dtype=np.float32)
            for node, flow in phase.network_inflow_m3s.items():
                if node not in index:
                    raise ValueError(
                        f"phase {phase_index}: network inflow into node {node}, "
                        "which the network does not have"
                    )
                inflow[index[node]] = flow
            inflows.append(inflow)
        return inflows

    def run(self, phases: Sequence[SimulationPhase]) -> WorkflowResult:
        """Execute one or more discharge phases and return simulation outputs."""
        if self.geom is None:
            raise RuntimeError("Workflow not prepared. Call prepare() first.")
        if self.solver is None:
            raise RuntimeError("Workflow not prepared. Call prepare() first.")

        if not phases:
            raise ValueError("At least one phase is required.")

        area = self.geom.area
        valid_cell = area > self.config.area_tol
        network_inflows = self._network_inflows(phases)

        snapshots: list[NDArray[np.float32]] = []
        snap_times: list[float] = []
        hu_snapshots: list[NDArray[np.float32]] | None = (
            [] if self.config.capture_momentum_snapshots else None
        )
        t_current = 0.0
        hv_snapshots: list[NDArray[np.float32]] | None = (
            [] if self.config.capture_momentum_snapshots else None
        )

        t_wall_start = time.perf_counter()

        for phase_index, phase in enumerate(phases):
            if phase.duration_s <= 0.0:
                raise ValueError(f"Phase {phase_index} has non-positive duration.")

            t_end = t_current + phase.duration_s
            src = _build_phase_source_rate(self.geom, phase, valid_cell, self.rain_area)
            if network_inflows is not None:
                inflow = network_inflows[phase_index]
                # Only a run that sets an inflow, or follows one, touches the solver's.
                if inflow.any() or self._network_inflow_held:
                    cast("Any", self.solver).set_network_inflow(inflow)
                    self._network_inflow_held = bool(inflow.any())
            if self._open_stretches:
                self.solver.set_open_conditions(
                    *_build_phase_open_conditions(
                        self.geom,
                        self._manning,
                        self.config.open_boundaries,
                        self._open_stretches,
                        phase,
                    )
                )

            if self.config.atmosphere:
                self.solver.set_atmosphere(*_build_phase_atmosphere(self.geom.N, phase))
            elif phase.atmosphere is not None:
                raise ValueError(
                    f"phase {phase_index} has an atmosphere, but WorkflowConfig.atmosphere is off"
                )

            # Backend-specific extra: the barrier backend switches snapshot
            # cadence to step-count based.
            output_every_steps: int | None = None
            if self.config.solver_impl == "fixed_dt_batch_barrier":
                # __post_init__ guarantees a positive int when set.
                output_every_steps = self.config.output_every_steps

            phase_result = self.solver.run(
                t_end=t_end,
                output_interval_s=self.config.output_interval_s,
                dt_max=self.config.dt_max,
                dt_init=self.config.dt_init,
                progress=self.config.progress,
                source_rate=src,
                resume=phase_index > 0,
                t_start=t_current,
                cfl_interval=self.config.cfl_interval,
                output_every_steps=output_every_steps,
                capture_momentum_snapshots=self.config.capture_momentum_snapshots,
            )
            if len(phase_result) == 4:
                phase_snapshots, phase_times, phase_hu, phase_hv = phase_result
                if hu_snapshots is not None and hv_snapshots is not None:
                    if not len(phase_hu) == len(phase_hv) == len(phase_snapshots):
                        raise RuntimeError(
                            f"solver_impl {self.config.solver_impl!r} returned "
                            f"{len(phase_hu)} hu and {len(phase_hv)} hv snapshots for "
                            f"{len(phase_snapshots)} depth snapshots"
                        )
                    hu_snapshots.extend(phase_hu)
                    hv_snapshots.extend(phase_hv)
            elif hu_snapshots is not None:
                raise RuntimeError(
                    f"solver_impl {self.config.solver_impl!r} returned no momentum "
                    "snapshots although capture_momentum_snapshots is set"
                )
            else:
                phase_snapshots, phase_times = phase_result

            snapshots.extend(phase_snapshots)
            snap_times.extend(phase_times)
            t_current = t_end

        wall_seconds = time.perf_counter() - t_wall_start
        h_final = self.solver.download_h()
        # Volume in float64, from the compensated depth where the backend keeps one.
        download_precise = getattr(self.solver, "download_h_precise", None)
        h_precise = (
            cast("NDArray[np.float64]", download_precise())
            if callable(download_precise)
            else h_final.astype(np.float64)
        )
        volume_final_m3 = float((h_precise * area.astype(np.float64)).sum())
        rain_area = area.astype(np.float64) if self.rain_area is None else self.rain_area
        rained_area_m2 = float(rain_area[valid_cell].sum())
        volume_injected_m3 = float(
            sum(
                phase.duration_s
                * (
                    sum(source.discharge_m3s for source in phase.sources)
                    + phase.rain_m_per_s * rained_area_m2
                )
                for phase in phases
            )
        )

        # Solver strategies may expose momentum downloads independently.
        download_hu = getattr(self.solver, "download_hu", None)
        download_hv = getattr(self.solver, "download_hv", None)
        hu_final: NDArray[np.float32] | None = (
            cast("NDArray[np.float32]", download_hu()) if callable(download_hu) else None
        )
        hv_final: NDArray[np.float32] | None = (
            cast("NDArray[np.float32]", download_hv()) if callable(download_hv) else None
        )

        download_clamp = getattr(self.solver, "download_clamp_mass", None)
        clamp_mass_m3: float | None = None
        if self.config.track_clamp_mass and callable(download_clamp):
            clamp_mass_m3 = float(
                np.asarray(cast("NDArray[np.float32]", download_clamp()), dtype=np.float64).sum()
            )

        boundary_volumes_m3: dict[str, NDArray[np.float64]] = {}
        if self._open_stretches:
            volumes = np.stack(self.solver.open_volume_snapshots)
            boundary_volumes_m3 = {
                boundary.name: volumes[:, k]
                for k, boundary in enumerate(self.config.open_boundaries)
            }

        link_fields: dict[str, Any] = {}
        if self.links.n:
            link_solver = cast("Any", self.solver)
            _, peaks, limited = link_solver.download_link_tally()
            link_fields = {
                "link_ids": self.links.link.copy(),
                "link_volumes_m3": np.stack(link_solver.link_volume_snapshots),
                "link_peak_m3s": peaks,
                "link_limited_steps": limited,
            }

        network_fields: dict[str, Any] = {}
        if self.network.n_conduits:
            network_solver = cast("Any", self.solver)
            readout = network_solver.download_network()
            network_fields = {
                "network_node_ids": self.network.node.copy(),
                "network_conduit_ids": self.network.conduit.copy(),
                "network_volumes_m3": np.stack(network_solver.network_volume_snapshots),
                "network_peak_depth_m": readout.peak_depth,
                "network_taken_m3": readout.taken,
                "network_returned_m3": readout.returned,
                "network_outfall_m3": readout.outfall,
                "network_flooding_s": readout.flooding_s,
                "network_first_flooded_s": readout.first_flooded_s,
                "network_peak_m3s": readout.peak_flow,
                "network_peak_fill": readout.peak_fill,
            }

        infiltration_fields: dict[str, Any] = {}
        if self.infiltration_rate is not None:
            loss_solver = cast("Any", self.solver)
            depth = loss_solver.download_infiltrated()
            infiltration_fields = {
                "infiltrated_m3": float((depth * area.astype(np.float64)).sum()),
                "infiltrated_snapshots_m3": np.asarray(
                    loss_solver.infiltration_volume_snapshots, dtype=np.float64
                ),
                "infiltrated_depth_m": depth,
            }

        return WorkflowResult(
            **link_fields,
            **network_fields,
            **infiltration_fields,
            snapshots=snapshots,
            snap_times=snap_times,
            h_final=h_final,
            volume_final_m3=volume_final_m3,
            volume_injected_m3=volume_injected_m3,
            wall_seconds=wall_seconds,
            steps_total=int(getattr(self.solver, "steps_total", 0)),
            hu_final=hu_final,
            hv_final=hv_final,
            hu_snapshots=hu_snapshots,
            hv_snapshots=hv_snapshots,
            clamp_mass_m3=clamp_mass_m3,
            boundary_volumes_m3=boundary_volumes_m3,
        )


def build_example_phases() -> list[SimulationPhase]:
    """Return a ready-to-run phase schedule equivalent to the notebook sample."""
    return [
        SimulationPhase(
            duration_s=10000.0,
            sources=[
                PointSource(5.0, (349304.72, 266737.27), 1.0),
                PointSource(5.0, (350264.247, 266736.603), 1.0),
            ],
        ),
        SimulationPhase(
            duration_s=5400.0,
            sources=[
                PointSource(100.0, (349304.72, 266737.27), 1.0),
                PointSource(20.0, (350264.247, 266736.603), 1.0),
            ],
        ),
        SimulationPhase(
            duration_s=5400.0,
            sources=[
                PointSource(250.0, (349304.72, 266737.27), 1.0),
                PointSource(20.0, (350264.247, 266736.603), 1.0),
            ],
        ),
    ]


def run_example(mesh_source: str) -> WorkflowResult:
    """Small convenience entrypoint for smoke-testing integration."""
    config = WorkflowConfig(
        mesh_source=mesh_source,
        manning_n=0.035,
        output_interval_s=300.0,
        dt_max=0.05,
        cfl_interval=1,
    )
    workflow = SWEWorkflow(config)
    workflow.prepare()
    phases = build_example_phases()
    return workflow.run(phases)


if __name__ == "__main__":
    # Example CLI-style invocation:
    #   python workflow.py ../../mesh/mesh_triangles_z2.shp
    import sys

    if len(sys.argv) != REQUIRED_CLI_ARGS:
        raise SystemExit("Usage: python workflow.py <mesh_source>")

    result = run_example(sys.argv[1])
