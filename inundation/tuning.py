"""Cross-module numerical + structural tuning constants and small helpers.

Pure-data module: imports only stdlib at runtime. Shared constants prevent
drift between geometry, workflow, Vulkan solver, and benchmarks.
"""

from __future__ import annotations

import json
import math
import os
import struct
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

# ── Geometry (swe_geometry.py) ────────────────────────────────────────────────
POLYGON_AREA_EPSILON = 1e-30
POLYGON_CENTROID_EPSILON = 1e-20
EDGE_LENGTH_EPSILON = 1e-30
FACE_NDIM = 2

# ── Mesh geometry ─────────────────────────────────────────────────────────────
MIN_POLYGON_VERTICES = 3

# ── Physical and numerical solver defaults ────────────────────────────────────
GRAVITY_G = 9.81
DRY_TOL_DEFAULT = 1e-4
# dt_i = CFL * A_i / sum_j(max|S_j| * len_j) over the cell's edges, with the
# wave speeds the flux assumed. In this form the HLL positivity limit is 1.0;
# the five gate suites pass at 0.45, 0.6, 0.8 and 1.0 with flat accuracy
# metrics (docs/implementation/24-solver-accuracy-fixes/results.md). 0.8 keeps
# a margin below the limit on terrain the sweep did not cover.
CFL_DEFAULT = 0.8
# Backends that reuse one dt for cfl_interval steps: the bound goes stale between
# recomputes, so they keep the margin they were validated with.
CFL_HOST_DRIVEN = 0.45
# Below this many dry_tol the velocity is desingularised and film momentum decays
# at a rate, so a cell barely above dry_tol cannot reach an absurd speed.
FILM_DEPTHS = 4.0
REGIME_DRY = 2

# ── Vulkan solver ─────────────────────────────────────────────────────────────
CFL_EPSILON_MIN = 1e-10
CFL_SANITY_MAX = 1e10
SIMULATION_TIME_EPSILON = 1e-12

# GPU-resident simulated clock: a uint64 count of 2^-20 s ticks. Every step's dt
# is a whole number of ticks no larger than 2^24, so float(ticks) * 2^-20 is
# exact in float32 and the clock advances by exactly the dt the physics used.
SIM_TICKS_PER_SECOND = 1 << 20
SIM_DT_MAX_TICKS = 1 << 24

# Active-set block: this many consecutive (Hilbert-ordered) cells, one cell
# workgroup. The resident kernels hard-code it as local_size_x and ``>> 8``.
ACTIVE_BLOCK_CELLS = 256

# Cells with more edges than this do not walk their row in the update kernel: a pass
# before it, one thread per row entry, lays their contributions out for it
# (docs/implementation/45-long-cell-gather/plan.md). A building is one cell with up to
# hundreds of edges; 8 measured best of 8, 16 and 32.
LONG_CELL_EDGES = 8

# Edges whose flux words the fused kernel keeps in shared memory per block
# (FUSED_RESIDENT_GLSL); a block with more keeps the rest in global memory. 24 bytes
# each: 682 is 16 KiB, so four 256-invocation workgroups share a 64 KiB multiprocessor,
# and stays under the 32 KiB that Vulkan guarantees.
FUSED_SHARED_EDGES = 682
# fused_edge_records (mesh/blocks.py) packs an edge's two cells into one word below this many cells.
FUSED_ONE_WORD_CELLS = 1 << 23

# Backends whose run() returns hu and hv snapshots. The others accept the flag
# for interface compatibility but return depth only, so the workflow refuses it.
MOMENTUM_SNAPSHOT_BACKENDS = frozenset({"baseline", "gpu_resident_batch"})
# Backends whose run() records the volume through each open stretch.
OPEN_BOUNDARY_BACKENDS = frozenset({"baseline", "gpu_resident_batch"})

# WorkflowConfig.scheme values: first-order states with Heun's two stages, MUSCL
# with Heun's two stages, and MUSCL with one MUSCL-Hancock stage.
SCHEMES = ("fv1_heun", "muscl_heun", "muscl_hancock")


# WorkflowConfig.flux values: the Riemann solver at every face.
FLUXES = ("hllc", "hll", "rusanov")


def scheme_solver_args(scheme: str) -> dict[str, bool]:
    """The ``SWESolverGpuResidentBatch`` keyword arguments for a scheme."""
    if scheme not in SCHEMES:
        raise ValueError(f"unsupported scheme: {scheme}")
    return {"muscl": scheme != "fv1_heun", "hancock": scheme == "muscl_hancock"}


# Open boundary condition of an edge; the ``OPEN_*`` constants in the shaders.
OPEN_WALL = 0
OPEN_FREE = 1
OPEN_NORMAL = 2
OPEN_STAGE = 3
OPEN_INFLOW = 4


# Culvert links (links.py); see docs/implementation/35-culvert-links/plan.md.
# A row with less cover than this crosses no embankment: the terrain already has the
# open path, so the link would double it. Skipped unless the run asks for them.
LINK_MIN_COVER_M = 0.3
# What a row leaves empty: a concrete pipe behind a square-edged headwall.
LINK_MANNING_N_DEFAULT = 0.013
LINK_KE_DEFAULT = 0.5
# Inlet control, square-edged entrance: critical flow at the entrance times C_b, and a
# drowned orifice C_h A sqrt(2g(H - C_h D)).
LINK_WEIR_CB = 0.9
LINK_ORIFICE_CH = 0.6
# A step takes at most this share of the water a cell holds above a link's crest, so
# float32 rounding cannot take the depth below zero.
LINK_HELD_FRACTION = 0.9999
# A step moves at most this share of the volume that would level a link's two cells.
LINK_LEVEL_FRACTION = 0.5
# The links file gives each end's point to a millimetre.
LINK_POINT_TOLERANCE_M = 1e-3
# Backends with the link kernels.
LINK_BACKENDS = frozenset({"gpu_resident_batch"})

# Drainage network (network.py); see docs/implementation/49-drainage-network/plan.md.
# Plan area of a node's shaft when its row leaves it empty: SWMM's default minimum node
# surface area, 12.566 ft^2.
NETWORK_NODE_AREA_M2 = 1.167
# A conduit row that leaves its roughness empty: a concrete pipe, as for links.
NETWORK_MANNING_N_DEFAULT = 0.013
# Preissmann slot above a full conduit's crown, as a share of its width: SWMM's slot
# at high surcharge, kept constant so a node's volume rises steadily with its depth.
NETWORK_SLOT_FRACTION = 0.01
# A step takes at most this share of the water a node holds, so rounding cannot take
# its volume below zero.
NETWORK_HELD_FRACTION = 0.9999
# Courant number of the network's time step bound, L / (|v| + c) per conduit.
NETWORK_CFL = 0.9
# A conduit end shallower than this carries no flow, and a conduit whose two ends are
# both this shallow is dry.
NETWORK_DRY_DEPTH_M = 1e-5
# Inertial damping (SWMM's PARTIAL): full inertia below this Froude number at the
# conduit's middle, none at 1, linear between.
NETWORK_DAMPING_FROUDE = 0.5
# A street inlet: a weir over its perimeter, C_w P H sqrt(2 g dH), which is (2/3) C_d
# P sqrt(2 g) H^1.5 for a sharp crest falling free (C_d 0.6), and a drowned orifice
# through its open area, C_o A sqrt(2 g dH). The smaller passes; H is the street's water
# over the rim, dH its level over the node's head or the rim, whichever is higher.
NETWORK_INLET_WEIR = 0.4
NETWORK_INLET_ORIFICE = 0.6
# The workflow lengthens a conduit whose own bound, running full, is under this [s]
# (network.lengthened), so a few short pipes do not slow the whole mesh. Above the mean
# step of a city mesh (0.13 s on Klodzko).
NETWORK_LENGTHEN_STEP_S = 0.2
# A manhole counts as flooding while it gives its street more than this [m^3/s].
NETWORK_FLOODING_M3S = 1e-4
# Backends with the network kernels.
NETWORK_BACKENDS = frozenset({"gpu_resident_batch"})

# Infiltration (docs/implementation/36-infiltration/plan.md). The mesh column that
# holds each cell's loss rate, and millimetres per hour as metres per second.
INFILTRATION_COLUMN = "infiltration_mm_h"
# A decaying rate (docs/implementation/37-decaying-infiltration/plan.md): the rate above
# is the initial one, and it falls toward the final rate as the cell takes water, over
# a depth scale. Both optional; without them the rate is constant.
INFILTRATION_FINAL_COLUMN = "infiltration_final_mm_h"
INFILTRATION_SCALE_COLUMN = "infiltration_scale_mm"
MM_PER_HOUR = 1.0 / 3.6e6
# Backends with the infiltration kernel.
INFILTRATION_BACKENDS = frozenset({"gpu_resident_batch"})

# Wind and air pressure (docs/implementation/46-atmospheric-forcing/plan.md). The
# forcing buffer: a header word that switches it on, then per cell the kinematic wind
# stress x and y, the pressure head, and their rates (ATMOSPHERE_GLSL).
ATMOSPHERE_HEAD_WORDS = 4
ATMOSPHERE_CELL_WORDS = 6
# Densities [kg/m^3]: sea water, as a surge brings it, and air near the surface.
RHO_WATER = 1025.0
RHO_AIR = 1.15
# The pressure the heads are measured from [Pa]: a standard atmosphere, so the
# head is near zero away from a storm and float32 keeps its low bits.
PRESSURE_REFERENCE_PA = 101325.0
# Drag coefficient of the sea surface, Garratt (1977): (0.75 + 0.067 W) 1e-3 with W
# the wind speed 10 m up [m/s], capped where it levels off in hurricane winds
# (Powell, Vickery and Reinhold 2003).
DRAG_GARRATT_A = 0.75e-3
DRAG_GARRATT_B = 0.067e-3
DRAG_COEFFICIENT_MAX = 2.5e-3
# Depth [m] from which water takes the whole wind stress; shallower water takes it in
# proportion to its depth, so a film near the dry tolerance gains no runaway speed.
WIND_STRESS_FULL_DEPTH_M = 0.1
# Backends whose run() keeps the clock the forcing ramps on.
ATMOSPHERE_BACKENDS = frozenset({"baseline", "gpu_resident_batch"})

# Roof rain (docs/implementation/47-roof-rain-beside-cache/plan.md): with route_roof_rain
# the rain on a building cell falls on the ground cells whose centroid lies within this
# reach of the roof, shared by their area; a roof with none drains to its nearest ground
# centroid.
ROOF_DRAIN_REACH_M = 2.0
# A mesh file read beside a geometry cache must put every cell's centroid within this
# distance [m] of the cache's centroid for the same cell (the cache keeps float32
# centroids relative to the origin).
MESH_CACHE_CENTROID_TOL_M = 0.01

# Mesh quality gate: pavé writes its verdict on a mesh into the GeoParquet file's
# key-value metadata under this key, as JSON {"verdict": "OK" | "BAD", "breaks": [rule
# text, ...], "cells": N, "pave": version}. The solver refuses a mesh without an OK
# verdict unless the run allows unverified meshes, or this environment variable is "1".
MESH_VERDICT_KEY = "pave:verdict"
MESH_VERDICT_OK = "OK"
ALLOW_UNVERIFIED_MESH_ENV = "INUNDATION_ALLOW_UNVERIFIED_MESH"


# ── Workflow (workflow.py) ────────────────────────────────────────────────────
MIN_NDIM_NPY_INPUT = 2
NPY_COLS_HUV = 3
NPY_COLS_WITH_MANNING = 4
REQUIRED_CLI_ARGS = 2

# ── Benchmark validation ──────────────────────────────────────────────────────
MIN_VALID_CELLS = 2
MIN_SNAPSHOTS = 10
FINAL_TIME_TOLERANCE_S = 5.0
MIN_DEPTH_THRESHOLD_M = 0.05
WET_CELL_THRESHOLD = 1e-6
MIN_WET_CELLS = 100
MIN_VOLUME_RATIO = 0.01
MIN_REPEATS_FOR_DETERMINISM = 2


# Cells below this area are rejected by build_geometry. The CFL kernels skip
# cells at or below it (``area[i] > 1e-10`` in the GLSL) so a sliver cannot
# pin dt to zero; a wet sliver that slipped through would instead divide by
# its area and blow the state up.
MIN_CELL_AREA = 1e-10


# ── Helpers ───────────────────────────────────────────────────────────────────


def uint_as_float_bits(n: int) -> float:
    """A 32-bit count as the float whose bit pattern it is.

    Kompute takes push constants as a list of floats. Passing a count as a
    float value is exact only up to 2^24 (16.7 M edges or cells); above that
    it rounds and the kernels silently skip the tail. The shaders declare
    counts as ``uint`` and read these bits directly.
    """
    if not 0 <= n < 2**32:
        raise ValueError(f"count must fit in 32 bits, got {n}")
    return float(struct.unpack("<f", struct.pack("<I", n))[0])


def compute_workgroups(
    n: int, e: int, work_group_size: int
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return (edge_workgroup, cell_workgroup) for Vulkan dispatch."""
    return (
        (math.ceil(e / work_group_size), 1, 1),
        (math.ceil(n / work_group_size), 1, 1),
    )


def seconds_to_ticks(seconds: float) -> int:
    """Simulated time in seconds -> nearest whole tick."""
    if not math.isfinite(seconds) or seconds < 0.0:
        raise ValueError(f"simulated time must be finite and non-negative, got {seconds}")
    return round(seconds * SIM_TICKS_PER_SECOND)


def ticks_to_seconds(ticks: int) -> float:
    """Whole ticks -> simulated time in seconds (float64)."""
    return ticks / SIM_TICKS_PER_SECOND


def dt_to_ticks(dt: float) -> int:
    """Timestep in seconds -> whole ticks, rounded down so a bound is never exceeded."""
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt must be finite and positive, got {dt}")
    ticks = math.floor(dt * SIM_TICKS_PER_SECOND)
    if ticks < 1 or ticks > SIM_DT_MAX_TICKS:
        raise ValueError(
            f"dt must be between one tick and {SIM_DT_MAX_TICKS / SIM_TICKS_PER_SECOND} s, got {dt}"
        )
    return ticks


def output_window_stops(start_ticks: int, end_ticks: int, interval_ticks: int) -> Iterator[int]:
    """Stop tick of each output window: every interval after the start, then the end."""
    if interval_ticks <= 0:
        raise ValueError(f"output interval must be positive, got {interval_ticks} ticks")
    stop = start_ticks
    while stop < end_ticks:
        stop = min(stop + interval_ticks, end_ticks)
        yield stop


def compute_eta_seconds(wall_elapsed: float, t_sim: float, t_offset: float, t_end: float) -> float:
    """ETA at current progress; returns inf when t_sim hasn't advanced past t_offset."""
    if t_sim - t_offset <= SIMULATION_TIME_EPSILON:
        return float("inf")
    return (wall_elapsed / max(t_sim - t_offset, SIMULATION_TIME_EPSILON)) * max(t_end - t_sim, 0.0)


# ── Device stall (docs/implementation/66-gpu-device-stall/) ───────────────────
# A runner that wants to know of a stall without reading the log names a file here; the
# solver writes it where it raises DeviceStalledError.
DEVICE_STALL_ENV = "INUNDATION_DEVICE_STALL_FILE"


class DeviceStalledError(RuntimeError):
    """The device no longer runs submitted work: the run is lost, the code is not at fault."""


def note_device_stall(message: str) -> None:
    """Leave the stall marker in the file ``DEVICE_STALL_ENV`` names, if it names one."""
    path = os.environ.get(DEVICE_STALL_ENV)
    if not path:
        return
    try:
        with open(path, "w", encoding="utf-8") as marker:
            json.dump({"message": message, "unix_time": time.time(), "pid": os.getpid()}, marker)
    except OSError:
        # The marker is a courtesy to the runner; the error itself is raised either way.
        return
