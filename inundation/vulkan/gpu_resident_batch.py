"""Option #5 SWE solver: GPU-resident steps with an integer clock.

Each ``run()`` records one command sequence of ``steps_per_graph`` steps and
re-submits it until every output window is done. Every step picks its own dt on
device: the corrector flux accumulates the CFL bound, the corrector update
reduces it, and ``step_control`` turns it into whole 2^-20 s ticks capped by
``dt_max`` and by the window's stop time. Simulated time is a uint64 tick count,
so the clock advances by exactly the dt the physics used and every output lands
exactly on its time. Steps submitted after a window's stop have dt = 0 and
return immediately. See ``shaders/resident.py`` for the device side.

Active set: flux and update skip every 256-cell block that is more than two
block rings from a wet block (``docs/implementation/22-active-set/plan.md``).
Results are the same as with skipping off (``active_set = False``).

Pass timing (debug): with ``INUNDATION_GPU_TIMESTAMPS=1`` in the environment the step
graph latches a GPU timestamp after every recorded operation, and each run prints
the GPU time per pass and per barrier, averaged over the full graphs after the
first ``TIMING_WARMUP_GRAPHS``. A timed graph holds at most ``TIMING_MAX_STAMPS``
timestamps, so it can hold fewer steps than ``steps_per_graph``: the state is the same,
the wall time per step is of the shorter graphs, and the report says so. Unset (the
default), no query pool is created and the recorded graph is the same as without this
code.

Deterministic accumulation (``deterministic``, on by default): fluxes and CFL
terms are written per edge and summed per cell in a fixed order instead of by
float ``atomicAdd``, so repeated runs are bit-identical on one device and
driver (``docs/implementation/23-deterministic-accumulation/plan.md``).
"""
# pyright: reportMissingImports=false,reportPrivateUsage=false,reportUnknownArgumentType=false,reportUnknownMemberType=false,reportUnknownVariableType=false,reportUnusedExpression=false

from __future__ import annotations

import dataclasses
import enum
import math
import os
import sys
import time as _time
from typing import TYPE_CHECKING, Any

import kp
import numpy as np

from ..links import link_ends, link_words
from ..mesh.blocks import (
    block_adjacency,
    block_two_ring,
    cell_row_neighbours,
    cell_row_steps,
    edge_order_by_block,
    edge_workgroup_block_ranges,
    fused_block_tables,
    fused_edge_records,
    gradient_rows,
    long_cell_rows,
    num_blocks,
    remap_cell_edges,
    source_cap,
)
from ..mesh.reconstruction import cell_bed_gradient, edge_midpoint_offsets
from ..network import (
    NOT_FLOODED,
    NP_WORDS,
    NQ_WORDS,
    NT_WORDS,
    NV_WORDS,
    NX_WORDS,
    NetworkState,
    Street,
    initial_state,
    network_dt_bound,
    network_words,
    state_words,
)
from ..tuning import (
    ACTIVE_BLOCK_CELLS,
    CFL_DEFAULT,
    FUSED_ONE_WORD_CELLS,
    FUSED_SHARED_EDGES,
    LINK_HELD_FRACTION,
    LINK_LEVEL_FRACTION,
    LONG_CELL_EDGES,
    NETWORK_CFL,
    NETWORK_DAMPING_FROUDE,
    NETWORK_DRY_DEPTH_M,
    NETWORK_FLOODING_M3S,
    NETWORK_HELD_FRACTION,
    OPEN_INFLOW,
    OPEN_STAGE,
    DeviceStalledError,
    compute_workgroups,
    dt_to_ticks,
    note_device_stall,
    output_window_stops,
    seconds_to_ticks,
    ticks_to_seconds,
    uint_as_float_bits,
)
from .shaders.resident import TALLY_WORKGROUP
from .solver import SWESolver, _pc_cfl_accum, _pc_cfl_reduce, _pc_flux, _pc_update

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from ..links import LinkTable
    from ..mesh.geometry import MeshGeometry
    from ..network import NetworkTable

# Host mirror of the CTRL block in STEP_CONTROL_GLSL (std430, 56 bytes).
RESIDENT_CTRL_DTYPE = np.dtype(
    [
        ("now_ticks", "<u8"),
        ("stop_ticks", "<u8"),
        ("steps", "<u8"),
        ("dt_ticks", "<u4"),
        ("dt_max_ticks", "<u4"),
        ("dry_dt_ticks", "<u4"),
        ("last_raw", "<f4"),
        ("cfl_safety", "<f4"),
        ("last_network", "<f4"),
        ("origin_ticks", "<u8"),
    ]
)

STEPS_PER_GRAPH_DEFAULT = 200
# Times one run() computes its CFL bound again after a graph made no progress.
STALL_RETRIES = 3
# Written over the bound before a retry; no CFL bound is negative.
STALL_MARKER = -1.0
_GRAD_WORDS = 8
_DT_BINDING = 17
# Debug pass timing; see the module docstring.
TIMESTAMPS_ENV = "INUNDATION_GPU_TIMESTAMPS"
TIMING_WARMUP_GRAPHS = 5
# Timestamps per sequence: MoltenVK returns a zero span above 4096 (a Metal sample-buffer
# limit), so a timed graph holds fewer steps than steps_per_graph when its ops would exceed it.
TIMING_MAX_STAMPS = 4000


class _NoRecord:
    """Stands in for a sequence while counting a step's operations."""

    def __init__(self) -> None:
        self.count = 0

    def record(self, op: Any) -> None:
        self.count += 1


@dataclasses.dataclass
class _PassTiming:
    """GPU ticks per labelled operation, summed over full step graphs."""

    labels: list[str]  # one per operation of a step, in recording order
    run_steps_per_graph: int = 0  # steps a graph holds with timing off; 0 = not known
    graphs_seen: int = 0
    wrapped: int = 0  # graphs dropped because the timestamp counter ran backwards
    graphs: int = 0
    steps: int = 0
    wall_s: float = 0.0
    ticks: dict[str, int] = dataclasses.field(default_factory=dict[str, int])
    span_ticks: int = 0

    def add(self, stamps: list[int], steps: int, steps_per_graph: int, wall_s: float) -> None:
        """One eval of the step graph: stamps[0] is its start, then one after each op."""
        self.graphs_seen += 1
        if self.graphs_seen <= TIMING_WARMUP_GRAPHS or steps != steps_per_graph:
            return  # warm-up, or a graph that ran into a window's stop (dt = 0 steps)
        per_step = len(self.labels)
        if len(stamps) != 3 + per_step * steps_per_graph:
            raise RuntimeError(
                f"pass timing: {len(stamps)} timestamps for {steps_per_graph} steps of {per_step} "
                "labelled operations; an operation was recorded without a label"
            )
        ticks = np.asarray(stamps, dtype=np.uint64)
        if (ticks[1:] < ticks[:-1]).any():
            # A counter of fewer than 64 valid bits wrapped inside this graph.
            self.wrapped += 1
            return
        deltas = (ticks[1:] - ticks[:-1]).astype(np.int64)
        # deltas[0] is the ctrl upload, the last the ctrl download; the steps lie between.
        body = deltas[1 : 1 + per_step * steps_per_graph].reshape(steps_per_graph, per_step)
        for label, total in zip(self.labels, body.sum(axis=0).tolist(), strict=True):
            self.ticks[label] = self.ticks.get(label, 0) + int(total)
        self.span_ticks += int(ticks[-1] - ticks[0])
        self.graphs += 1
        self.steps += steps
        self.wall_s += wall_s

    def report(self) -> str:
        if not self.steps or not self.span_ticks:
            return (
                f"[solver][timing] no usable step graph after warm-up ({self.graphs_seen} seen, "
                f"{self.graphs} full, {self.wrapped} with a wrapped counter, span "
                f"{self.span_ticks} ticks)\n"
            )
        # ns per tick from the graphs' wall time: Kompute does not expose the device's
        # timestampPeriod. The wall time holds the host's submit and wait as well, so the
        # ms figures are upper bounds; the shares and the tick counts do not depend on it.
        ns_per_tick = self.wall_s * 1e9 / self.span_ticks
        lines = [
            f"[solver][timing] {self.steps} steps in {self.graphs} graphs of {self.steps // self.graphs} after "
            f"{TIMING_WARMUP_GRAPHS} warm-up graphs; wall {self.wall_s / self.steps * 1e3:.3f} "
            f"ms/step, GPU span {self.span_ticks / self.steps:.0f} ticks/step, "
            f"{ns_per_tick:.4g} ns/tick (calibrated from wall)"
        ]
        timed = self.steps // self.graphs
        if self.run_steps_per_graph and timed != self.run_steps_per_graph:
            lines.append(
                f"[solver][timing] note: a timed graph holds {timed} steps, a run without timing "
                f"{self.run_steps_per_graph} (at most {TIMING_MAX_STAMPS} timestamps per graph); "
                "wall ms/step is of the timed graphs"
            )
        if self.wrapped:
            lines.append(
                f"[solver][timing] note: {self.wrapped} graphs left out, their timestamp "
                "counter wrapped"
            )
        step_ticks = sum(self.ticks.values())
        for label in dict.fromkeys(self.labels):
            t = self.ticks[label] / self.steps
            lines.append(
                f"[solver][timing]   {label:<28} {t * ns_per_tick / 1e6:8.4f} ms/step "
                f"{t:10.0f} ticks  {self.ticks[label] / step_ticks:6.1%}"
            )
        return "\n".join(lines) + "\n"


class StepControlMode(enum.Enum):
    """What ``step_control`` does; the shader branches on the float value."""

    START = 0.0  # plan the first step from the prologue CFL reduction
    STEP = 1.0  # advance the clock past the step just taken, plan the next
    RETARGET = 2.0  # a new window's stop was set: re-plan without advancing


def _pc_step_control(mode: StepControlMode) -> list[float]:
    return [float(mode.value)]


# Counts travel as the float whose bits they are (uint in the shaders).


def _pc_source_resident(
    num_sources: int, dry_tol: float, compensate: bool, g: float, cfl: float, skip_active: bool
) -> list[float]:
    return [
        uint_as_float_bits(num_sources),
        dry_tol,
        1.0 if compensate else 0.0,
        g,
        cfl,
        1.0 if skip_active else 0.0,
    ]


def _pc_infiltration(num_cells: int, dry_tol: float, compensate: bool) -> list[float]:
    return [uint_as_float_bits(num_cells), dry_tol, 1.0 if compensate else 0.0]


def _pc_links(
    n_links: int, n_ends: int, dry_tol: float, compensate: bool, g: float, cfl: float
) -> list[float]:
    return [
        uint_as_float_bits(n_links),
        uint_as_float_bits(n_ends),
        dry_tol,
        1.0 if compensate else 0.0,
        g,
        cfl,
        LINK_HELD_FRACTION,
        LINK_LEVEL_FRACTION,
    ]


def _pc_network(
    counts: tuple[int, int, int],
    offsets: tuple[int, ...],
    g: float,
    dry_tol: float,
    compensate: bool,
    surface_cfl: float,
    start_s: float = 0.0,
) -> list[float]:
    """Conduits, nodes and shared cells; the offsets of ``NetworkWords.packed``. The last
    word is the time the run starts at."""
    return [
        *(uint_as_float_bits(n) for n in counts),
        *(uint_as_float_bits(o) for o in offsets),
        g,
        NETWORK_DRY_DEPTH_M,
        NETWORK_HELD_FRACTION,
        NETWORK_CFL,
        NETWORK_DAMPING_FROUDE,
        dry_tol,
        1.0 if compensate else 0.0,
        surface_cfl,
        NETWORK_FLOODING_M3S,
        start_s,
    ]


# The network kernels in the order a step runs them (NETWORK_*_GLSL), with what each
# runs one thread for: conduits, nodes, conduits then cells, or cells then conduits
# then nodes.
_NETWORK_KERNELS = ("conduit", "scale", "node", "settle", "bound")
_NETWORK_THREADS = {
    "conduit": "conduits",
    "scale": "nodes",
    "node": "nodes",
    "settle": "all",
    "bound": "both",
}


@dataclasses.dataclass(frozen=True)
class NetworkReadout:
    """The drainage network as the kernels hold it, in float64.

    Per node: volume and depth; per conduit: flow, middle area, free-fall depth. Since
    the start, per node [m^3]: lateral inflow, taken from its street and returned onto
    it (net per step: flooding, or a cell outfall's water), out of the model through an
    outfall. Also since the start: per node the largest depth, the seconds it flooded and
    when it first did (NaN: never); per conduit the largest flow and the largest fill, its
    middle depth as a share of its rise.
    """

    volume: NDArray[np.float64]
    depth: NDArray[np.float64]
    flow: NDArray[np.float64]
    area_mid: NDArray[np.float64]
    fall: NDArray[np.float64]
    inflow: NDArray[np.float64]
    taken: NDArray[np.float64]
    returned: NDArray[np.float64]
    outfall: NDArray[np.float64]
    peak_depth: NDArray[np.float64]
    flooding_s: NDArray[np.float64]
    first_flooded_s: NDArray[np.float64]
    peak_flow: NDArray[np.float64]
    peak_fill: NDArray[np.float64]

    def totals(self) -> NDArray[np.float64]:
        """``NETWORK_VOLUME_COLUMNS`` [m^3], summed over the nodes."""
        return np.array(
            [
                self.volume.sum(),
                self.inflow.sum(),
                self.taken.sum(),
                self.returned.sum(),
                self.outfall.sum(),
            ]
        )


def _pc_block_mark(nc: int, n_blocks: int, dry_tol: float, all_active: bool) -> list[float]:
    return [
        uint_as_float_bits(nc),
        uint_as_float_bits(n_blocks),
        dry_tol,
        1.0 if all_active else 0.0,
    ]


def _pc_block_dilate(n_blocks: int, force: bool) -> list[float]:
    return [uint_as_float_bits(n_blocks), 1.0 if force else 0.0]


def _pc_cfl_edge_gather(ne: int, g: float, dry_tol: float) -> list[float]:
    return [uint_as_float_bits(ne), g, dry_tol]


def _pc_cfl_gather(nc: int, cfl: float) -> list[float]:
    return [uint_as_float_bits(nc), cfl]


def _pc_long_gather(n_entries: int, dry_tol: float, stage: int) -> list[float]:
    return [uint_as_float_bits(n_entries), dry_tol, float(stage)]


# Threshold the update kernels get when no cell is long: no edge count exceeds it.
_NO_LONG_CELLS = 3.0e38
# Words per row entry of the long cells' layout: mass, momentum x and y, CFL term.
_LONG_WORDS = 4


# Flag words per block in the active-set buffer: wet, active, forced.
_BLOCK_FLAG_WORDS = 3
_BLOCK_FORCED = 2
# Words per stretch of the tally: out (hi, lo), in (hi, lo).
_TALLY_WORDS = 4
_DILATE_WORKGROUP = 64
# Per-edge words of the gather path's edge buffer (EF_WORDS in the shaders).
_EDGE_FLUX_WORDS = 6
# Per-link words of a step's volume and of the tally (LQ_WORDS, LT_WORDS).
_LINK_FLOW_WORDS = 3
_LINK_TALLY_WORDS = 8


def dt_reduce_barriers(device_name: str) -> bool:
    """Whether the fused kernel takes the dt minimum per workgroup, behind two barriers.

    Measured on the Szczecin 0.81 M rain run: on NVIDIA cards one atomicMin per cell on
    one word was the slower form, and on the Apple M1 Max the barriers were (corrector
    1.12 ms with them, 0.91 ms without). Both give the same dt.
    """
    return not device_name.startswith("Apple")


def _f32_bits(words: NDArray[np.uint32]) -> NDArray[np.float32]:
    """uint32 words as a float32 array, for Kompute's float tensors."""
    return np.ascontiguousarray(words, dtype=np.uint32).view(np.float32)


class SWESolverGpuResidentBatch(SWESolver):
    """Record once, submit many steps; dt and time stay on the GPU."""

    default_cfl: float = CFL_DEFAULT
    steps_per_graph: int = STEPS_PER_GRAPH_DEFAULT
    # Times any run() had to compute its CFL bound again after a graph that made no
    # progress. Nonzero means a bound was misread; see STALL_RETRIES.
    stall_retries: int = 0
    # Skip blocks far from water. Off only to check that skipping is exact.
    active_set: bool = True
    # Fixed-order sums instead of float atomics: bit-identical repeat runs.
    deterministic: bool = True
    # Depth as a compensated float32 pair (h, h_lo), updated through two-sum:
    # increments below half an ulp of h are kept, not rounded
    # away. Read when a run is recorded; the low words persist across resumed
    # runs and are cleared by reset().
    compensated: bool = True
    # One kernel per stage (FUSED_RESIDENT_GLSL) instead of the flux, long-cell and
    # update passes, with the same results. Read when a run is recorded; deterministic
    # runs only.
    fused: bool = True
    # Factor on every CFL bound. The host-driven backends reuse one dt for
    # cfl_interval steps and keep 0.8 for that; this backend recomputes the
    # bound every step from the wave speeds the flux assumed, so the CFL
    # number is the only knob.
    cfl_safety: float = 1.0

    def __init__(
        self,
        *args: Any,
        muscl: bool = False,
        hancock: bool = False,
        long_cell_edges: int = LONG_CELL_EDGES,
        **kwargs: Any,
    ) -> None:
        """``muscl`` adds linear reconstruction; the first-order kernels are not touched.

        ``hancock`` (with ``muscl``) takes one MUSCL-Hancock stage per step instead of
        Heun's two: a half-step predictor from the gradients, then one flux stage.

        Cells with more than ``long_cell_edges`` edges take their fluxes through the
        long-cell pass (``LONG_GATHER_GLSL``); zero turns it off. Results are the same
        either way.
        """
        if hancock and not muscl:
            raise ValueError("hancock needs muscl")
        self.muscl = muscl
        self.hancock = hancock
        self._long_cell_edges = long_cell_edges
        # Culvert links; none until set_links().
        self._n_links = 0
        self._n_link_ends = 0
        # (links, 2) volume inlet to outlet and back at every snapshot of a run.
        self.link_volume_snapshots: list[NDArray[np.float64]] = []
        # Per snapshot, NetworkReadout.totals().
        self.network_volume_snapshots: list[NDArray[np.float64]] = []
        # Drainage network; none until set_network(). With it, the node depths a fresh run
        # starts from, the layout of its static words and the time the run starts at.
        self._n_conduits = 0
        self._n_nodes = 0
        self._network: NetworkTable | None = None
        self._network_depth0: NDArray[np.float64] | None = None
        self._network_layout: tuple[tuple[int, int, int], tuple[int, ...]] = ((0, 0, 0), ())
        self._network_start_s = 0.0
        # Infiltration; no cell loses water until set_infiltration().
        self._n_loss = 0
        self._loss_cells = np.zeros(0, dtype=np.int64)
        # Volume [m^3] infiltrated since the start, at every snapshot of a run.
        self.infiltration_volume_snapshots: list[float] = []
        # The open edges' (kinds, values, rates) and, under forcing, the pressure head
        # at their cells and its rate: what _force_open_blocks reads.
        self._open_state: (
            tuple[NDArray[np.uint32], NDArray[np.float32], NDArray[np.float32]] | None
        ) = None
        self._open_heads: tuple[NDArray[np.float32], NDArray[np.float32]] | None = None
        # Debug pass timing (TIMESTAMPS_ENV); labels collect only while a step is recorded.
        self._time_passes = os.environ.get(TIMESTAMPS_ENV, "") == "1"
        self._labels: list[str] | None = None
        self.pass_timing: _PassTiming | None = None
        self._timed_steps = 0
        super().__init__(*args, **kwargs)

    def _build_tensors(
        self,
        geom: MeshGeometry,
        h0: NDArray[np.float32],
        hu0: NDArray[np.float32],
        hv0: NDArray[np.float32],
        n0: NDArray[np.float32],
    ) -> None:
        if self._work_group_size != ACTIVE_BLOCK_CELLS:
            raise ValueError(
                f"gpu_resident_batch needs workgroup_size={ACTIVE_BLOCK_CELLS}, "
                f"got {self._work_group_size}"
            )
        # Edges sorted by the block of their left cell, so each edge workgroup
        # touches few blocks. Only the solver's copy is reordered.
        order = edge_order_by_block(geom.edge_cellL, ACTIVE_BLOCK_CELLS)
        sorted_cell_r = geom.edge_cellR[order]
        # The base class marks open edges in the solver's (sorted) edge order.
        edge_position = np.empty(geom.E, dtype=np.int64)
        edge_position[order] = np.arange(geom.E)
        self._open_stretches = [edge_position[edges] for edges in self._open_stretches]
        open_edges = np.concatenate([np.empty(0, dtype=np.int64), *self._open_stretches])
        sorted_geom = dataclasses.replace(
            geom,
            edge_len=geom.edge_len[order],
            edge_nx=geom.edge_nx[order],
            edge_ny=geom.edge_ny[order],
            edge_dzL=geom.edge_dzL[order],
            edge_dzR=geom.edge_dzR[order],
            edge_cellL=geom.edge_cellL[order],
            edge_cellR=sorted_cell_r,
        )
        super()._build_tensors(sorted_geom, h0, hu0, hv0, n0)
        # dt slot 0: this step's dt; slot 1: next step's CFL bound (atomicMin); slot 2:
        # the run's clock; slot 3: the drainage network's bound (atomicMin).
        if self._all_tensors[_DT_BINDING] is not self.t_dtbuf:
            raise RuntimeError("base tensor layout changed: dt is no longer binding 17")
        dt_words = np.array([0, self._SENTINEL_UINT, 0, self._SENTINEL_UINT], dtype=np.uint32)
        self.t_dtbuf = self._mgr.tensor(dt_words.view(np.float32))
        self._all_tensors[_DT_BINDING] = self.t_dtbuf
        self._update_tensors = [*self._all_tensors, self.t_clamp_mass]

        self._ctrl = np.zeros(1, dtype=RESIDENT_CTRL_DTYPE)
        self.t_ctrl = self._mgr.tensor(self._ctrl.view(np.float32).copy())
        self._ctrl_tensors = [*self._all_tensors, self.t_ctrl]

        self.n_blocks = num_blocks(self.N, ACTIVE_BLOCK_CELLS)
        ranges = edge_workgroup_block_ranges(
            sorted_geom.edge_cellL, self._work_group_size, ACTIVE_BLOCK_CELLS
        )
        bptr, bidx = block_two_ring(
            *block_adjacency(sorted_geom.edge_cellL, sorted_cell_r, self.N, ACTIVE_BLOCK_CELLS)
        )
        self.t_blocks = self._mgr.tensor(
            _f32_bits(np.zeros(_BLOCK_FLAG_WORDS * self.n_blocks, dtype=np.uint32))
        )
        self.t_edge_ranges = self._mgr.tensor(_f32_bits(ranges.ravel()))
        self.t_block_ptr = self._mgr.tensor(_f32_bits(bptr))
        # Kompute rejects empty tensors: pad a mesh with one block.
        self.t_block_idx = self._mgr.tensor(
            _f32_bits(bidx if bidx.size else np.zeros(1, dtype=np.uint32))
        )
        self._active_extra = [self.t_blocks, self.t_edge_ranges, self.t_block_ptr, self.t_block_idx]

        # Gather path: per-edge results, per-cell CSR in the sorted edge order,
        # and the per-cell marks of live edges.
        self.t_edge_flux = self._mgr.tensor(np.zeros(_EDGE_FLUX_WORDS * self.E, dtype=np.float32))
        self.t_cell_edge_ptr = self._mgr.tensor(_f32_bits(geom.cell_edge_ptr.astype(np.uint32)))
        cell_edges = remap_cell_edges(geom.cell_edge_idx_signed, order)
        self.t_cell_edge_idx = self._mgr.tensor(_f32_bits(cell_edges))
        # Per entry of that CSR: the cell across the edge, with the base class's codes for
        # a wall and an open edge. The update's dry-cell test reads it instead of going
        # through the edge. The source's dt bound reads one record per entry: the
        # neighbour, the edge's length and the entry's bed steps (its own cell's, then
        # the neighbour's).
        marked_cell_r = sorted_cell_r.copy()
        marked_cell_r[open_edges] = -2 - np.arange(open_edges.size, dtype=marked_cell_r.dtype)
        row_nbr = cell_row_neighbours(cell_edges, sorted_geom.edge_cellL, marked_cell_r)
        self.t_cell_nbr = self._mgr.tensor(row_nbr.view(np.float32))
        row_len = np.ascontiguousarray(sorted_geom.edge_len[cell_edges >> 1], dtype=np.float32)
        row_dz = cell_row_steps(cell_edges, sorted_geom.edge_dzL, sorted_geom.edge_dzR)
        self.t_cell_row = self._mgr.tensor(
            np.column_stack([row_nbr.view(np.float32), row_len, row_dz]).ravel()
        )
        # Per cell for the source's skip test (SOURCE_RESIDENT_GLSL): the row's total
        # edge length, and how far its lowest own step lies below the cell's bed.
        ptr = geom.cell_edge_ptr.astype(np.int64)
        self.t_source_cap = self._mgr.tensor(source_cap(ptr, row_len, row_dz[:, 0]).ravel())
        self.t_touched = self._mgr.tensor(_f32_bits(np.zeros(self.N, dtype=np.uint32)))
        self._gather_extra = [
            self.t_edge_flux,
            self.t_cell_edge_ptr,
            self.t_cell_edge_idx,
            self.t_touched,
        ]
        # Compensated depth: low words of the committed and predictor depths.
        self.t_h_lo = self._mgr.tensor(np.zeros(self.N, dtype=np.float32))
        self.t_h1_lo = self._mgr.tensor(np.zeros(self.N, dtype=np.float32))
        self._comp_extra = [self.t_h_lo, self.t_h1_lo]
        # Long cells: their row entries laid end to end, each cell's first entry there,
        # and what the update adds per entry. The values hold at least one cell's worth of
        # entries from position zero, where every other cell's first entry points: a
        # compiler may run the update's long branch for a cell that does not take it, and
        # on Metal a read past a buffer's end loses the whole command buffer (seen as "no
        # time progress" on meshes with no long cell, 45-long-cell-gather/results.md).
        long_entries, long_start = long_cell_rows(geom.cell_edge_ptr, self._long_cell_edges)
        self._n_long = int(long_entries.shape[0])
        max_edges = int(np.diff(geom.cell_edge_ptr).max())
        self.t_long_start = self._mgr.tensor(_f32_bits(long_start))
        self.t_long_flux = self._mgr.tensor(
            np.zeros(_LONG_WORDS * max(self._n_long, max_edges), dtype=np.float32)
        )
        self.t_long_list = self._mgr.tensor(
            _f32_bits(long_entries.ravel() if self._n_long else np.zeros(2, dtype=np.uint32))
        )
        self._long_extra = [self.t_long_start, self.t_long_flux, self.t_long_list]
        own, xptr, xidx, slot, self._block_edges_max = fused_block_tables(
            sorted_geom.edge_cellL,
            sorted_cell_r,
            cell_edges,
            geom.cell_edge_ptr,
            ACTIVE_BLOCK_CELLS,
        )
        self._fused_extra = [
            self._mgr.tensor(_f32_bits(words if words.size else np.zeros(1, np.uint32)))
            for words in (own, xptr, xidx, slot)
        ]
        # Each cell's source rate [m/s], for the fused corrector; _set_sources fills it.
        self.t_source_rate = self._mgr.tensor(np.zeros(self.N, dtype=np.float32))
        dz_l, dz_r = sorted_geom.edge_dzL, sorted_geom.edge_dzR
        if np.any(np.minimum(dz_l, dz_r) != 0.0) or np.any(np.signbit(dz_l) | np.signbit(dz_r)):
            raise ValueError("the fused kernel needs one of an edge's two bed steps to be +0")
        geo = fused_edge_records(
            own,
            xptr,
            xidx,
            sorted_geom.edge_cellL,
            np.asarray(self.t_ecR.data()).view(np.int32),
            np.column_stack(
                [sorted_geom.edge_nx, sorted_geom.edge_ny, sorted_geom.edge_len, dz_l - dz_r]
            ).astype(np.float32),
            FUSED_ONE_WORD_CELLS,
        )
        self._geo_words = geo.shape[1]
        self._dt_reduce_barriers = dt_reduce_barriers(
            str(self._mgr.get_device_properties()["device_name"])
        )
        self.t_edge_geo = self._mgr.tensor(geo.ravel())
        # Bindings 0-18, clamp mass at 19, active set at 20-23, gather at
        # 24-27, compensated depth at 28-29, the per-entry neighbour at 30, long
        # cells at 31-33, wind and air pressure at 34.
        self._active_tensors = [
            *self._update_tensors,
            *self._active_extra,
            *self._gather_extra,
            *self._comp_extra,
            self.t_cell_nbr,
            *self._long_extra,
            self.t_atmosphere,
        ]
        # Open edges: the base class's (condition, value, rate) words, read where the
        # update kernels read the clamp mass, and each stretch's edges and tally.
        # Kompute rejects empty tensors: pad a mesh with no open edges.
        sizes = [edges.size for edges in self._open_stretches]
        self.t_open_edge = self._mgr.tensor(
            _f32_bits(open_edges.astype(np.uint32) if self.n_open else np.zeros(1, np.uint32))
        )
        # Running totals per open edge; download_open_volumes sums them per stretch.
        self.t_tally = self._mgr.tensor(
            np.zeros(_TALLY_WORDS * max(self.n_open, 1), dtype=np.float32)
        )
        self._open_ptr = np.r_[0, np.cumsum(sizes, dtype=np.int64)]
        self._open_extra = [self.t_open, self.t_open_edge, self.t_tally]
        self._flux_tensors = [
            *self._all_tensors,
            self.t_open,
            *self._active_extra,
            *self._gather_extra,
            *self._comp_extra,
            self.t_atmosphere,
        ]
        self._muscl_tensors: list[Any] = []
        if self.muscl:
            offsets = edge_midpoint_offsets(geom)[order]
            self.t_grad = self._mgr.tensor(np.zeros(_GRAD_WORDS * self.N, dtype=np.float32))
            self.t_eoff = self._mgr.tensor(offsets.ravel().astype(np.float32))
            self.t_gbed = self._mgr.tensor(cell_bed_gradient(geom).ravel().astype(np.float32))
            rows = gradient_rows(
                cell_edges,
                row_nbr,
                row_len,
                row_dz,
                sorted_geom.edge_nx,
                sorted_geom.edge_ny,
                offsets.astype(np.float32),
            )
            self.t_grad_rows = self._mgr.tensor(rows.ravel())
            self._muscl_tensors = [*self._flux_tensors, self.t_grad, self.t_eoff, self.t_gbed]
            self._mgr.sequence().record(
                kp.OpTensorSyncDevice([self.t_grad, self.t_eoff, self.t_gbed, self.t_grad_rows])
            ).eval()
            self._barrier_grad = kp.OpComputeBarrier([self.t_grad])
        self._mgr.sequence().record(
            kp.OpTensorSyncDevice(
                [
                    self.t_dtbuf,
                    self.t_ctrl,
                    *self._active_extra,
                    *self._gather_extra,
                    *self._comp_extra,
                    *self._open_extra,
                    self.t_cell_nbr,
                    self.t_cell_row,
                    self.t_source_cap,
                    *self._long_extra,
                    *self._fused_extra,
                    self.t_edge_geo,
                ]
            )
        ).eval()

    def _build_algorithms(self, spv: dict[str, bytes]) -> None:
        N, E = self.N, self.E
        wg_e, wg_c = compute_workgroups(N, E, self._work_group_size)
        g, dry_tol = self._g, self._dry_tol

        # Keyed by ``deterministic``: gather kernels (True) or atomics (False).
        self._algo_flux_stage = {
            gather: [
                self._mgr.algorithm(
                    self._flux_tensors,
                    spv["flux_resident_gather" if gather else "flux_resident"],
                    workgroup=wg_e,
                    spec_consts=[],
                    push_consts=_pc_flux(E, 0.0, g, dry_tol, self._cfl, stage),
                )
                for stage in (0, 1)
            ]
            for gather in (False, True)
        }
        if self.muscl:
            if not self.deterministic:
                raise ValueError("muscl needs deterministic accumulation")
            self._algo_flux_stage[True] = [
                self._mgr.algorithm(
                    self._muscl_tensors,
                    spv["flux_resident_muscl"],
                    workgroup=wg_e,
                    spec_consts=[],
                    push_consts=_pc_flux(E, 0.0, g, dry_tol, self._cfl, stage),
                )
                for stage in (0, 1)
            ]
            self._algo_gradient = [
                self._mgr.algorithm(
                    [*self._muscl_tensors, self.t_grad_rows],
                    spv["gradient_resident"],
                    workgroup=wg_c,
                    spec_consts=[],
                    push_consts=_pc_flux(N, 0.0, g, dry_tol, self._cfl, stage),
                )
                for stage in (0, 1)
            ]
            self._algo_gradient_hancock = self._mgr.algorithm(
                [*self._muscl_tensors, self.t_grad_rows],
                spv["gradient_hancock"],
                workgroup=wg_c,
                spec_consts=[],
                push_consts=_pc_flux(N, 0.0, g, dry_tol, self._cfl, 0),
            )
        # Keyed by (deterministic, compensated).
        self._update_spv = {
            (False, False): spv["update_resident"],
            (True, False): spv["update_resident_gather"],
            (False, True): spv["update_resident_comp"],
            (True, True): spv["update_resident_gather_comp"],
        }
        # Keyed by (compensated, muscl).
        self._fused_spv = {
            (False, False): spv["fused_resident"],
            (True, False): spv["fused_resident_comp"],
            (False, True): spv["fused_muscl"],
            (True, True): spv["fused_muscl_comp"],
        }
        self._wg_c = wg_c
        self._build_update_algos()
        self._algo_long_gather = [
            self._mgr.algorithm(
                self._active_tensors,
                spv["long_gather"],
                workgroup=(max(1, math.ceil(self._n_long / self._work_group_size)), 1, 1),
                spec_consts=[],
                push_consts=_pc_long_gather(self._n_long, dry_tol, stage),
            )
            for stage in (0, 1)
        ]
        self._barrier_long = kp.OpComputeBarrier([self.t_long_flux])
        self._build_cfl_algos(spv, N, E, wg_e, wg_c, g, dry_tol)
        self._algo_cfl_edge_gather = self._mgr.algorithm(
            self._flux_tensors,
            spv["cfl_edge_gather"],
            workgroup=wg_e,
            spec_consts=[],
            push_consts=_pc_cfl_edge_gather(E, g, dry_tol),
        )
        self._algo_cfl_gather = self._mgr.algorithm(
            self._active_tensors,
            spv["cfl_gather"],
            workgroup=wg_c,
            spec_consts=[],
            push_consts=_pc_cfl_gather(N, self._cfl),
        )
        self._algo_dt_reset = self._mgr.algorithm(
            self._all_tensors,
            spv["dt_reset"],
            workgroup=(1, 1, 1),
            spec_consts=[],
            push_consts=[self._SENTINEL_F, 0.0, 0.0, 0.0],
        )
        self._algo_step_control = {
            mode: self._mgr.algorithm(
                self._ctrl_tensors,
                spv["step_control"],
                workgroup=(1, 1, 1),
                spec_consts=[],
                push_consts=_pc_step_control(mode),
            )
            for mode in StepControlMode
        }

        n_blk = self.n_blocks
        wg_b = (math.ceil(n_blk / _DILATE_WORKGROUP), 1, 1)
        self._algo_block_mark = self._mgr.algorithm(
            self._active_tensors,
            spv["block_mark"],
            workgroup=wg_b,
            spec_consts=[],
            push_consts=_pc_block_mark(N, n_blk, dry_tol, all_active=False),
        )
        self._algo_block_dilate = self._mgr.algorithm(
            self._active_tensors,
            spv["block_dilate"],
            workgroup=wg_b,
            spec_consts=[],
            push_consts=_pc_block_dilate(n_blk, force=False),
        )
        self._barrier_blocks = kp.OpComputeBarrier([self.t_blocks])

        self._algo_tally = self._mgr.algorithm(
            [
                self.t_dtbuf,
                self.t_edge_flux,
                self.t_ecL,
                self.t_blocks,
                self.t_open_edge,
                self.t_tally,
            ],
            spv["tally_resident"],
            workgroup=(max(math.ceil(self.n_open / TALLY_WORKGROUP), 1), 1, 1),
            spec_consts=[],
            push_consts=[uint_as_float_bits(self.n_open), 1.0 if self.hancock else 0.5],
        )
        self._barrier_tally = kp.OpComputeBarrier([self.t_tally])

        self._barrier_dt = kp.OpComputeBarrier([self.t_dtbuf, self.t_ctrl])
        self._barrier_cfl = kp.OpComputeBarrier(
            [self.t_cfl_scratch, self.t_edge_flux, self.t_dtbuf]
        )
        self._barrier_flux = kp.OpComputeBarrier(
            [
                self.t_dh,
                self.t_dhu,
                self.t_dhv,
                self.t_cfl_scratch,
                self.t_edge_flux,
                self.t_touched,
            ]
        )
        self._barrier_state = kp.OpComputeBarrier(
            [
                self.t_h,
                self.t_hu,
                self.t_hv,
                self.t_h1,
                self.t_hu1,
                self.t_hv1,
                self.t_dh,
                self.t_dhu,
                self.t_dhv,
                self.t_cfl_scratch,
                self.t_edge_flux,
                self.t_touched,
                self.t_dtbuf,
                self.t_blocks,
                self.t_h_lo,
                self.t_h1_lo,
            ]
        )

        self._source_list_spv = spv["source_resident"]
        self._source_bound_spv = spv["source_bound"]
        self._algo_source_bound: kp.Algorithm | None = None
        self._algo_source_list: kp.Algorithm | None = None
        self._source_count = 0
        self._infiltration_spv: bytes | None = spv.get("infiltration_resident")
        # Absent from a shader set built without them; set_links() then refuses.
        self._link_spv: dict[str, bytes] = {
            name: spv[f"link_{name}"]
            for name in ("flow", "gather", "bound")
            if f"link_{name}" in spv
        }
        self._network_spv: dict[str, bytes] = {
            name: spv[f"network_{name}"] for name in _NETWORK_KERNELS if f"network_{name}" in spv
        }

    def _build_update_algos(self) -> None:
        # Rebuilt when track_clamp changes: it is baked into the push constants.
        self._update_track_clamp = self.track_clamp
        # The source rates at binding 40, the edge geometry at 41, MUSCL's buffers at 42-44.
        fused_tensors = [
            *self._active_tensors,
            self.t_open,
            *self._fused_extra,
            self.t_source_rate,
            self.t_edge_geo,
        ]
        if self.muscl:
            fused_tensors += [self.t_grad, self.t_eoff, self.t_gbed]
        self._algo_fused_stage = {
            compensated: [
                self._mgr.algorithm(
                    fused_tensors,
                    spv,
                    workgroup=self._wg_c,
                    spec_consts=[
                        uint_as_float_bits(self._fused_shared_edges()),
                        uint_as_float_bits(self._geo_words),
                        uint_as_float_bits(int(self._dt_reduce_barriers)),
                    ],
                    push_consts=self._pc_fused(stage, use_source=False),
                )
                for stage in (0, 1)
            ]
            for (compensated, muscl), spv in self._fused_spv.items()
            if muscl == self.muscl
        }
        self._algo_update_stage = {
            key: [
                self._mgr.algorithm(
                    self._active_tensors,
                    spv,
                    workgroup=self._wg_c,
                    spec_consts=[],
                    # The second word is the long-cell threshold in the resident kernels.
                    push_consts=_pc_update(
                        self.N,
                        float(self._long_cell_edges) if self._n_long else _NO_LONG_CELLS,
                        stage,
                        self._g,
                        self._dry_tol,
                        self._cfl,
                        self.track_clamp,
                    ),
                )
                for stage in (0, 1)
            ]
            for key, spv in self._update_spv.items()
        }

    def reset(
        self, h0: NDArray[np.float32], hu0: NDArray[np.float32], hv0: NDArray[np.float32]
    ) -> None:
        """Re-upload initial conditions; the compensated low words start at zero."""
        super().reset(h0, hu0, hv0)
        zeros = np.zeros(self.N, dtype=np.float32)
        for tensor in self._comp_extra:
            self._set_tensor_host_data(tensor, zeros)
        self._set_tensor_host_data(self.t_tally, np.zeros(self.t_tally.size(), dtype=np.float32))
        self._mgr.sequence().record(kp.OpTensorSyncDevice([*self._comp_extra, self.t_tally])).eval()
        if self._n_links:
            self._upload(self.t_link_tally, np.zeros(self.t_link_tally.size(), dtype=np.float32))
        if self._n_loss:
            self._upload(self.t_loss_taken, np.zeros(self.t_loss_taken.size(), dtype=np.float32))
        self._restart_network(h0)

    def set_infiltration(
        self,
        rate: NDArray[np.float32],
        final: NDArray[np.float32] | None = None,
        scale_m: NDArray[np.float32] | None = None,
    ) -> None:
        """Loss rate of every cell [m/s of depth] from now on; call before a run.

        See ``docs/implementation/36-infiltration/plan.md``. With no rate above zero
        no infiltration kernel is recorded, so the run is the one without, bit for bit.

        With ``final`` [m/s] and ``scale_m`` [m] the rate decays as the cell takes
        water: ``final + (rate - final) * exp(-taken / scale_m)``, see
        ``docs/implementation/37-decaying-infiltration/plan.md``. A cell whose final
        rate equals its rate is constant, bit for bit.
        """
        rate = np.asarray(rate, dtype=np.float32).reshape(-1)
        if rate.size != self.N:
            raise ValueError(f"infiltration: expected {self.N} rates, got {rate.size}")
        if not np.isfinite(rate).all() or (rate < 0.0).any():
            raise ValueError("infiltration rates must be finite and not negative")
        if (final is None) != (scale_m is None):
            raise ValueError("a decaying infiltration rate needs both final and scale_m")
        final_rate = rate
        inv_scale = np.zeros(self.N, dtype=np.float32)
        if final is not None and scale_m is not None:
            final_rate = np.asarray(final, dtype=np.float32).reshape(-1)
            scale = np.asarray(scale_m, dtype=np.float64).reshape(-1)
            if final_rate.size != self.N or scale.size != self.N:
                raise ValueError(f"infiltration: expected {self.N} final rates and scales")
            if not np.isfinite(final_rate).all() or (final_rate < 0.0).any():
                raise ValueError("final infiltration rates must be finite and not negative")
            if (final_rate > rate).any():
                raise ValueError("a final infiltration rate must not be above its rate")
            decays = final_rate < rate
            if not np.isfinite(scale[decays]).all() or (scale[decays] <= 0.0).any():
                raise ValueError("the infiltration scale must be above zero where the rate decays")
            inv_scale[decays] = (1.0 / scale[decays]).astype(np.float32)
        cells = np.flatnonzero(rate > 0.0)
        self._n_loss = 0
        self._loss_cells = cells
        if not cells.size:
            return
        if self._infiltration_spv is None:
            raise RuntimeError("the infiltration kernel was not compiled (compile_all)")
        # Words per entry: cell, rate, final rate, one over the scale (float bits).
        packed = np.empty(4 * cells.size, dtype=np.uint32)
        packed[0::4] = cells
        packed[1::4] = rate[cells].view(np.uint32)
        packed[2::4] = np.ascontiguousarray(final_rate[cells]).view(np.uint32)
        packed[3::4] = inv_scale[cells].view(np.uint32)
        self.t_loss_list = self._mgr.tensor(_f32_bits(packed))
        self.t_loss_taken = self._mgr.tensor(np.zeros(2 * cells.size, dtype=np.float32))
        self._mgr.sequence().record(
            kp.OpTensorSyncDevice([self.t_loss_list, self.t_loss_taken])
        ).eval()
        # Bindings 0-18, the list at 19, the compensated low word at 20, the tally at 21.
        self._algo_infiltration = self._mgr.algorithm(
            [*self._all_tensors, self.t_loss_list, self.t_h_lo, self.t_loss_taken],
            self._infiltration_spv,
            workgroup=(max(1, math.ceil(cells.size / self._work_group_size)), 1, 1),
            spec_consts=[],
            push_consts=_pc_infiltration(cells.size, self._dry_tol, self.compensated),
        )
        self._barrier_infiltration = kp.OpComputeBarrier([self.t_loss_taken])
        self._n_loss = int(cells.size)

    def download_infiltrated(self) -> NDArray[np.float64] | None:
        """Depth [m] every cell has lost to the ground since the start of the run.

        ``None`` when no cell has a rate.
        """
        if not self._n_loss:
            return None
        pairs = self._download(self.t_loss_taken).astype(np.float64).reshape(self._n_loss, 2)
        depth = np.zeros(self.N, dtype=np.float64)
        depth[self._loss_cells] = pairs.sum(axis=1)
        return depth

    def _infiltrated_volume(self) -> float:
        depth = self.download_infiltrated()
        return 0.0 if depth is None else float((depth * self._area.astype(np.float64)).sum())

    def set_links(self, table: LinkTable) -> None:
        """Culvert links to run from now on, on this solver's cells; call before a run.

        See ``docs/implementation/35-culvert-links/plan.md``. A table with no links
        records no link kernel, so the run is the one without links, bit for bit.
        """
        self._n_links = 0
        if table.n == 0:
            return
        if len(self._link_spv) != 3:
            raise RuntimeError("the link kernels were not compiled (compile_all)")
        if int(max(table.cell_in.max(), table.cell_out.max())) >= self.N:
            raise ValueError("a link names a cell beyond the mesh")
        ends = link_ends(table)
        n_ends = int(ends.cells.size)
        self.t_links = self._mgr.tensor(_f32_bits(link_words(table, ends, g=self._g)))
        self.t_link_flow = self._mgr.tensor(np.zeros(_LINK_FLOW_WORDS * table.n, dtype=np.float32))
        self.t_link_ptr = self._mgr.tensor(_f32_bits(ends.ptr.astype(np.uint32)))
        self.t_link_entries = self._mgr.tensor(_f32_bits(ends.entries.astype(np.uint32)))
        self.t_link_cells = self._mgr.tensor(_f32_bits(ends.cells.astype(np.uint32)))
        self.t_link_gain = self._mgr.tensor(_f32_bits(np.zeros(n_ends, dtype=np.uint32)))
        self.t_link_tally = self._mgr.tensor(
            np.zeros(_LINK_TALLY_WORDS * table.n, dtype=np.float32)
        )
        link_extra = [
            self.t_link_flow,
            self.t_link_ptr,
            self.t_link_entries,
            self.t_link_cells,
            self.t_link_gain,
            self.t_link_tally,
        ]
        self._mgr.sequence().record(kp.OpTensorSyncDevice([self.t_links, *link_extra])).eval()
        # Bindings 0-18, the links at 19, active set at 20-23, the compensated low word
        # at 24, the per-cell edge CSR at 25-26, the link buffers at 27-32.
        tensors = [
            *self._all_tensors,
            self.t_links,
            *self._active_extra,
            self.t_h_lo,
            self.t_cell_edge_ptr,
            self.t_cell_edge_idx,
            *link_extra,
        ]
        push = _pc_links(table.n, n_ends, self._dry_tol, self.compensated, self._g, self._cfl)
        groups = {"flow": table.n, "gather": n_ends, "bound": n_ends}
        self._algo_link = {
            name: self._mgr.algorithm(
                tensors,
                self._link_spv[name],
                workgroup=(math.ceil(count / self._work_group_size), 1, 1),
                spec_consts=[],
                push_consts=push,
            )
            for name, count in groups.items()
        }
        self._barrier_link = kp.OpComputeBarrier(
            [self.t_link_flow, self.t_link_gain, self.t_link_tally]
        )
        self._n_links, self._n_link_ends = table.n, n_ends

    def set_network(
        self,
        table: NetworkTable,
        depth: NDArray[np.float64] | None = None,
        stage: NDArray[np.float64] | None = None,
    ) -> None:
        """A drainage network to run from now on, from still conduits over nodes at
        ``depth`` (default empty, at most the rim or the street over it); call before a run.
        ``stage`` [m] per node replaces the table's stages for the whole run; only stage
        outfalls read it.

        See ``docs/implementation/49-drainage-network/plan.md``. Nodes take no lateral
        inflow until ``set_network_inflow``. A table with no conduits records no network
        kernel, so the run is the one without a network, bit for bit.
        """
        self._n_conduits = self._n_nodes = 0
        self._network = None
        if table.n_conduits == 0:
            return
        if len(self._network_spv) != len(_NETWORK_KERNELS):
            raise RuntimeError("the network kernels were not compiled (compile_all)")
        if int(table.cell.max()) >= self.N:
            raise ValueError("a node names a cell beyond the mesh")
        if stage is not None:
            stages = np.asarray(stage, dtype=np.float64).reshape(-1)
            if stages.size != table.n_nodes:
                raise ValueError(
                    f"network stage: expected {table.n_nodes} nodes, got {stages.size}"
                )
            table = dataclasses.replace(table, stage=stages)
        words = network_words(table, g=self._g)
        packed, offsets = words.packed()
        n_cells = int(words.cells.size)
        nc, nn = table.n_conduits, table.n_nodes
        self.t_net_words = self._mgr.tensor(_f32_bits(packed))
        self.t_net_q = self._mgr.tensor(np.zeros(NQ_WORDS * nc, dtype=np.float32))
        self.t_net_v = self._mgr.tensor(np.zeros(NV_WORDS * nn, dtype=np.float32))
        self.t_net_scale = self._mgr.tensor(np.ones(nn, dtype=np.float32))
        self.t_net_lateral = self._mgr.tensor(np.zeros(nn, dtype=np.float32))
        self.t_net_tally = self._mgr.tensor(
            np.zeros(NT_WORDS * nn + NP_WORDS * nc, dtype=np.float32)
        )
        self.t_net_exchange = self._mgr.tensor(np.zeros(NX_WORDS * nn, dtype=np.float32))
        self.t_net_gain = self._mgr.tensor(_f32_bits(np.zeros(max(n_cells, 1), dtype=np.uint32)))
        dynamic = [
            self.t_net_q,
            self.t_net_v,
            self.t_net_scale,
            self.t_net_lateral,
            self.t_net_tally,
            self.t_net_exchange,
            self.t_net_gain,
        ]
        self._mgr.sequence().record(kp.OpTensorSyncDevice([self.t_net_words, *dynamic])).eval()
        # Bindings 0-18, the network's static words at 19, the active set at 20-23, the
        # compensated low word at 24, the per-cell edge CSR at 25-26, the network's
        # dynamic buffers at 27-33.
        tensors = [
            *self._all_tensors,
            self.t_net_words,
            *self._active_extra,
            self.t_h_lo,
            self.t_cell_edge_ptr,
            self.t_cell_edge_idx,
            *dynamic,
        ]
        self._network_layout = ((nc, nn, n_cells), offsets)
        push = self._pc_network_now()
        threads = {
            "conduits": nc,
            "nodes": nn,
            "both": nc + n_cells,
            "all": n_cells + nc + nn,
        }
        self._algo_network = {
            name: self._mgr.algorithm(
                tensors,
                self._network_spv[name],
                workgroup=(
                    max(math.ceil(threads[_NETWORK_THREADS[name]] / self._work_group_size), 1),
                    1,
                    1,
                ),
                spec_consts=[],
                push_consts=push,
            )
            for name in _NETWORK_KERNELS
        }
        self._barrier_network = kp.OpComputeBarrier(
            [
                self.t_net_q,
                self.t_net_v,
                self.t_net_scale,
                self.t_net_tally,
                self.t_net_exchange,
                self.t_net_gain,
                self.t_dtbuf,
                self.t_h,
                self.t_hu,
                self.t_hv,
                self.t_h_lo,
                *self._active_extra[:1],
            ]
        )
        self._n_conduits, self._n_nodes = nc, nn
        self._network, self._network_depth0 = table, depth
        self._restart_network(self._h0)

    def _pc_network_now(self) -> list[float]:
        """The network's push constants for the solver's settings now: ``compensated`` may
        be set after ``set_network``."""
        counts, offsets = self._network_layout
        return _pc_network(
            counts,
            offsets,
            self._g,
            self._dry_tol,
            self.compensated,
            self._cfl,
            self._network_start_s,
        )

    def _restart_network(self, h: NDArray[np.float32]) -> None:
        """The network's starting state again under a street at depths ``h``, and its
        tally at zero."""
        if self._network is None:
            return
        street = Street(
            np.asarray(h, dtype=np.float64), self._area.astype(np.float64), self._dry_tol
        )
        conduits, nodes = state_words(
            initial_state(self._network, self._network_depth0, street=street, g=self._g)
        )
        tally = np.zeros(self.t_net_tally.size(), dtype=np.float32)
        tally[NT_WORDS - 1 : NT_WORDS * self._n_nodes : NT_WORDS] = NOT_FLOODED
        self._set_tensor_host_data(self.t_net_q, conduits)
        self._set_tensor_host_data(self.t_net_v, nodes)
        self._set_tensor_host_data(self.t_net_tally, tally)
        self._mgr.sequence().record(
            kp.OpTensorSyncDevice([self.t_net_q, self.t_net_v, self.t_net_tally])
        ).eval()

    def _network_bound(self) -> float:
        """The longest step the network allows from its state now, before a run's first."""
        if self._network is None:
            return float(self._SENTINEL_F)
        now = self.download_network()
        state = NetworkState(now.volume, now.depth, now.flow, now.area_mid, now.fall)
        return network_dt_bound(self._network, state, g=self._g)

    def set_network_inflow(self, inflow: NDArray[np.float32]) -> None:
        """Lateral inflow [m^3/s] into every node from now on, until set again."""
        flows = np.asarray(inflow, dtype=np.float32).reshape(-1)
        if flows.size != self._n_nodes:
            raise ValueError(f"network inflow: expected {self._n_nodes} nodes, got {flows.size}")
        if not np.isfinite(flows).all() or (flows < 0.0).any():
            raise ValueError("network inflow must be finite and not negative")
        self._upload(self.t_net_lateral, flows)

    def download_network(self) -> NetworkReadout:
        """The network's state and tally as the kernels hold them."""
        if not self._n_conduits:
            raise RuntimeError("no network: call set_network() first")
        q = self._download(self.t_net_q).astype(np.float64).reshape(-1, NQ_WORDS)
        v = self._download(self.t_net_v).astype(np.float64).reshape(-1, NV_WORDS)
        words = self._download(self.t_net_tally).astype(np.float64)
        tally = words[: NT_WORDS * self._n_nodes].reshape(-1, NT_WORDS)
        peaks = words[NT_WORDS * self._n_nodes :].reshape(-1, NP_WORDS)
        return NetworkReadout(
            volume=v[:, 0] + v[:, 1],
            depth=v[:, 2].copy(),
            flow=q[:, 0].copy(),
            area_mid=q[:, 1].copy(),
            fall=q[:, 2].copy(),
            inflow=tally[:, 0] + tally[:, 1],
            taken=tally[:, 6] + tally[:, 7],
            returned=tally[:, 2] + tally[:, 3],
            outfall=tally[:, 4] + tally[:, 5],
            peak_depth=tally[:, 10].copy(),
            flooding_s=tally[:, 8] + tally[:, 9],
            first_flooded_s=np.where(tally[:, 11] < 0.0, np.nan, tally[:, 11]),
            peak_flow=peaks[:, 0].copy(),
            peak_fill=peaks[:, 1].copy(),
        )

    def download_link_tally(
        self,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]:
        """Per link since the start: volume [m^3] and largest flow [m^3/s] from inlet to
        outlet and back, both ``(links, 2)``, and the steps a limit held the link back.
        """
        if not self._n_links:
            none = np.zeros((0, 2), dtype=np.float64)
            return none, none.copy(), np.zeros(0, dtype=np.int64)
        words = self._download(self.t_link_tally).astype(np.float64)
        words = words.reshape(self._n_links, _LINK_TALLY_WORDS)
        volumes = np.column_stack([words[:, 0] + words[:, 1], words[:, 2] + words[:, 3]])
        return volumes, words[:, 4:6].copy(), words[:, 6].astype(np.int64)

    def set_open_conditions(
        self,
        kinds: NDArray[np.uint32],
        values: NDArray[np.float32],
        rates: NDArray[np.float32] | None = None,
    ) -> None:
        """Set every open edge's condition, in stretch order, before a run or a phase.

        A block with an edge that can bring water in from outside stays active
        for as long as these conditions hold (``_force_open_blocks``).
        """
        super().set_open_conditions(kinds, values, rates)
        self._open_state = (
            np.asarray(kinds, dtype=np.uint32).copy(),
            np.asarray(values, dtype=np.float32).copy(),
            np.zeros(kinds.size, np.float32) if rates is None else np.asarray(rates, np.float32),
        )
        self._force_open_blocks()

    def set_atmosphere(
        self,
        values: NDArray[np.float32] | None,
        rates: NDArray[np.float32] | None = None,
    ) -> None:
        """The base class's, then the open blocks a low can now wet or no longer wet."""
        super().set_atmosphere(values, rates)
        if values is None:
            self._open_heads = None
        else:
            cells = self._open_cells
            heads = np.asarray(values, dtype=np.float32)[cells, 2]
            moves = (
                np.zeros(cells.size, np.float32)
                if rates is None
                else np.asarray(rates, dtype=np.float32)[cells, 2]
            )
            self._open_heads = (heads, moves)
        if self._open_state is not None:
            self._force_open_blocks()

    def _force_open_blocks(self) -> None:
        """Mark the blocks of the open edges that can bring water in from outside.

        An inflow that flows, or a stage whose level beyond the edge stands above
        the bed or may rise to it: the level rises at the stage's rate and, under
        forcing, by a falling pressure head at the cell inside (``open_ghost``).
        """
        if self._open_state is None:
            return
        kinds, values, rates = self._open_state
        depth = values.astype(np.float64)
        rising = rates > 0.0
        if self._open_heads is not None:
            heads, moves = self._open_heads
            depth = depth - heads
            rising |= moves < 0.0
        stage_wets = (kinds == OPEN_STAGE) & ((depth > 0.0) | rising)
        brings_water = (kinds == OPEN_INFLOW) & (values > 0.0) | stage_wets
        flags = np.zeros(_BLOCK_FLAG_WORDS * self.n_blocks, dtype=np.uint32)
        forced = self._open_cells[brings_water] // ACTIVE_BLOCK_CELLS
        flags[_BLOCK_FLAG_WORDS * forced + _BLOCK_FORCED] = 1
        self._upload(self.t_blocks, _f32_bits(flags))

    def download_open_volumes(self) -> NDArray[np.float64]:
        """``(stretches, 2)`` volume [m^3] out of and into the mesh since the start."""
        self._mgr.sequence().record(kp.OpTensorSyncLocal([self.t_tally])).eval()
        words = np.asarray(self.t_tally.data(), dtype=np.float64)[: _TALLY_WORDS * self.n_open]
        pairs = words.reshape(-1, _TALLY_WORDS)
        per_edge = np.column_stack([pairs[:, 0] + pairs[:, 1], pairs[:, 2] + pairs[:, 3]])
        totals = np.zeros((len(self._open_stretches), 2), dtype=np.float64)
        for k in range(len(self._open_stretches)):
            totals[k] = per_edge[self._open_ptr[k] : self._open_ptr[k + 1]].sum(axis=0)
        return totals

    def download_h_residual(self) -> NDArray[np.float32]:
        """Low words of the compensated depth; zero unless ``compensated`` ran."""
        return self._download(self.t_h_lo)

    def download_h_precise(self) -> NDArray[np.float64]:
        """Depth as float64: the committed float32 word plus its low word."""
        return self.download_h().astype(np.float64) + self.download_h_residual().astype(np.float64)

    def download_block_flags(self) -> NDArray[np.uint32]:
        """``(n_blocks, 3)`` active-set flags: wet, active, forced."""
        self._mgr.sequence().record(kp.OpTensorSyncLocal([self.t_blocks])).eval()
        words = np.asarray(self.t_blocks.data()).view(np.uint32)
        return words.reshape(self.n_blocks, _BLOCK_FLAG_WORDS).copy()

    def _sync_ctrl_to_device(self) -> None:
        np.copyto(np.asarray(self.t_ctrl.data()), self._ctrl.view(np.float32))

    def _read_ctrl(self) -> None:
        self._ctrl[...] = np.asarray(self.t_ctrl.data()).view(RESIDENT_CTRL_DTYPE)

    def _rec(self, seq: Any, op: Any, label: str) -> None:
        seq.record(op)
        if self._labels is not None:
            self._labels.append(label)

    def _pc_fused(self, stage: int, use_source: bool) -> list[float]:
        push = _pc_update(self.N, 0.0, stage, self._g, self._dry_tol, self._cfl, self.track_clamp)
        return [*push, 1.0 if use_source else 0.0]

    def _fused_shared_edges(self) -> int:
        return max(1, min(self._block_edges_max, FUSED_SHARED_EDGES))

    def _uses_fused(self) -> bool:
        return self.fused and self.deterministic

    def _record_step(self, seq: kp.Sequence, use_source: bool) -> None:  # pyright: ignore[reportAttributeAccessIssue]
        flux = self._algo_flux_stage[self.deterministic]
        update = self._algo_update_stage[(self.deterministic, self.compensated)]
        rec = self._rec
        fused = self._algo_fused_stage[self.compensated] if self._uses_fused() else None
        for stage in (2,) if self.hancock else (0, 1):
            if stage == 2:
                if fused is None:
                    raise ValueError("hancock needs the fused kernel (fused=True, deterministic)")
                rec(seq, kp.OpAlgoDispatch(self._algo_gradient_hancock), "gradient hancock")
                rec(seq, self._barrier_grad, "  barrier gradient hancock")
                rec(seq, self._barrier_state, "  barrier predictor hancock")
                push = self._pc_fused(stage, use_source)
                rec(seq, kp.OpAlgoDispatch(fused[1], push), "fused hancock")
                rec(seq, self._barrier_state, "  barrier fused hancock")
                if self.n_open:
                    rec(seq, kp.OpAlgoDispatch(self._algo_tally), "open tally hancock")
                    rec(seq, self._barrier_tally, "  barrier tally hancock")
                continue
            if fused is not None:
                if self.muscl:
                    rec(seq, kp.OpAlgoDispatch(self._algo_gradient[stage]), f"gradient {stage}")
                    rec(seq, self._barrier_grad, f"  barrier gradient {stage}")
                push = self._pc_fused(stage, use_source)
                rec(seq, kp.OpAlgoDispatch(fused[stage], push), f"fused {stage}")
                rec(seq, self._barrier_state, f"  barrier fused {stage}")
                if self.n_open:
                    rec(seq, kp.OpAlgoDispatch(self._algo_tally), f"open tally {stage}")
                    rec(seq, self._barrier_tally, f"  barrier tally {stage}")
                continue
            if self.muscl:
                rec(seq, kp.OpAlgoDispatch(self._algo_gradient[stage]), f"gradient {stage}")
                rec(seq, self._barrier_grad, f"  barrier gradient {stage}")
            rec(seq, kp.OpAlgoDispatch(flux[stage]), f"flux {stage}")
            rec(seq, self._barrier_flux, f"  barrier flux {stage}")
            if self.n_open:
                rec(seq, kp.OpAlgoDispatch(self._algo_tally), f"open tally {stage}")
                rec(seq, self._barrier_tally, f"  barrier tally {stage}")
            if self._n_long and self.deterministic:
                rec(seq, kp.OpAlgoDispatch(self._algo_long_gather[stage]), f"long gather {stage}")
                rec(seq, self._barrier_long, f"  barrier long gather {stage}")
            rec(seq, kp.OpAlgoDispatch(update[stage]), f"update {stage}")
            rec(seq, self._barrier_state, f"  barrier update {stage}")
        if use_source:
            rec(
                seq,
                kp.OpAlgoDispatch(
                    self._require_source_list(),
                    _pc_source_resident(
                        self._source_count,
                        self._dry_tol,
                        self.compensated,
                        self._g,
                        self._cfl,
                        fused is not None,
                    ),
                ),
                "source",
            )
            rec(seq, self._barrier_state, "  barrier source")
            rec(
                seq,
                kp.OpAlgoDispatch(
                    self._require_source_bound(),
                    _pc_source_resident(
                        self._source_count,
                        self._dry_tol,
                        self.compensated,
                        self._g,
                        self._cfl,
                        fused is not None,
                    ),
                ),
                "source bound",
            )
            rec(seq, self._barrier_state, "  barrier source bound")
        if self._n_loss:
            rec(
                seq,
                kp.OpAlgoDispatch(
                    self._algo_infiltration,
                    _pc_infiltration(self._n_loss, self._dry_tol, self.compensated),
                ),
                "infiltration",
            )
            rec(seq, self._barrier_infiltration, "  barrier infiltration")
            rec(seq, self._barrier_state, "  barrier infiltration state")
        if self._n_links:
            push = _pc_links(
                self._n_links,
                self._n_link_ends,
                self._dry_tol,
                self.compensated,
                self._g,
                self._cfl,
            )
            for name in ("flow", "gather", "bound"):
                rec(seq, kp.OpAlgoDispatch(self._algo_link[name], push), f"link {name}")
                rec(seq, self._barrier_link, f"  barrier link {name}")
                rec(seq, self._barrier_state, f"  barrier link {name} state")
        if self._n_conduits:
            push = self._pc_network_now()
            for name in _NETWORK_KERNELS:
                rec(seq, kp.OpAlgoDispatch(self._algo_network[name], push), f"network {name}")
                # Covers the surface buffers the kernels write too (h, hu, hv, h_lo, blk).
                rec(seq, self._barrier_network, f"  barrier network {name}")
        if self.active_set:
            self._record_dilation(seq, force=False)
        rec(seq, kp.OpAlgoDispatch(self._algo_step_control[StepControlMode.STEP]), "step control")
        rec(seq, self._barrier_dt, "  barrier step control")

    def _record_dilation(self, seq: kp.Sequence, force: bool) -> None:  # pyright: ignore[reportAttributeAccessIssue]
        self._rec(
            seq,
            kp.OpAlgoDispatch(self._algo_block_dilate, _pc_block_dilate(self.n_blocks, force)),
            "block dilate",
        )
        self._rec(seq, self._barrier_blocks, "  barrier block dilate")

    def _record_block_setup(self, seq: kp.Sequence) -> None:  # pyright: ignore[reportAttributeAccessIssue]
        """Active-set flags for the current state (all blocks when skipping is off)."""
        mark = _pc_block_mark(self.N, self.n_blocks, self._dry_tol, all_active=not self.active_set)
        seq.record(kp.OpAlgoDispatch(self._algo_block_mark, mark))
        seq.record(self._barrier_blocks)
        if self.active_set:
            self._record_dilation(seq, force=True)

    def _set_sources(self, src_dh_per_sec: NDArray[np.float32]) -> None:
        """Upload the nonzero sources as (cell, dh/dt) pairs; rebuild if the count changed."""
        cells = np.flatnonzero(src_dh_per_sec).astype(np.uint32)
        packed = np.empty(2 * max(cells.size, 1), dtype=np.uint32)
        packed[:] = 0
        packed[0 : 2 * cells.size : 2] = cells
        packed[1 : 2 * cells.size : 2] = src_dh_per_sec[cells].astype(np.float32).view(np.uint32)
        # Each block's first entry in the list, which is in cell order: the source pass
        # runs one workgroup per block.
        block_ptr = np.searchsorted(
            cells, np.arange(self.n_blocks + 1, dtype=np.int64) * ACTIVE_BLOCK_CELLS
        ).astype(np.uint32)
        if self._algo_source_list is None or cells.size != self._source_count:
            self.t_source_list = self._mgr.tensor(_f32_bits(packed))
            self.t_source_ptr = self._mgr.tensor(_f32_bits(block_ptr))
            # Bindings 0-18, the source list at 19, active set at 20-23, the
            # compensated low word at 24, the per-cell row pointers at 25, each
            # entry's record (neighbour, edge length, bed steps) at 26, the per-cell
            # skip-test words at 27, each block's first entry at 28.
            tensors = [
                *self._all_tensors,
                self.t_source_list,
                *self._active_extra,
                self.t_h_lo,
                self.t_cell_edge_ptr,
                self.t_cell_row,
                self.t_source_cap,
                self.t_source_ptr,
            ]
            push = _pc_source_resident(
                cells.size, self._dry_tol, self.compensated, self._g, self._cfl, False
            )
            groups = (max(1, math.ceil(cells.size / self._work_group_size)), 1, 1)
            self._algo_source_list = self._mgr.algorithm(
                tensors,
                self._source_list_spv,
                workgroup=(self.n_blocks, 1, 1),
                spec_consts=[],
                push_consts=push,
            )
            self._algo_source_bound = self._mgr.algorithm(
                tensors, self._source_bound_spv, workgroup=groups, spec_consts=[], push_consts=push
            )
        else:
            np.copyto(np.asarray(self.t_source_list.data()), _f32_bits(packed))
            np.copyto(np.asarray(self.t_source_ptr.data()), _f32_bits(block_ptr))
        rate = np.zeros(self.N, dtype=np.float32)
        rate[cells] = src_dh_per_sec[cells]
        np.copyto(np.asarray(self.t_source_rate.data()), rate)
        self._mgr.sequence().record(
            kp.OpTensorSyncDevice([self.t_source_list, self.t_source_ptr, self.t_source_rate])
        ).eval()
        self._source_count = int(cells.size)

    def _require_source_list(self) -> kp.Algorithm:  # pyright: ignore[reportAttributeAccessIssue]
        if self._algo_source_list is None:
            raise RuntimeError("source list not built (call _set_sources first)")
        return self._algo_source_list

    def _require_source_bound(self) -> kp.Algorithm:  # pyright: ignore[reportAttributeAccessIssue]
        if self._algo_source_bound is None:
            raise RuntimeError("source list not built (call _set_sources first)")
        return self._algo_source_bound

    def _record_prologue(self, clock_s: float = 0.0) -> kp.Sequence:  # pyright: ignore[reportAttributeAccessIssue]
        """CFL bound of the current state, then plan the first step.

        ``clock_s`` is the time since the run's start the open ghosts and the
        forcing are read at: zero at the start, the time reached on a stall retry.
        """
        N, E, g, dry_tol = self.N, self.E, self._g, self._dry_tol
        seq = self._mgr.sequence()
        seq.record(kp.OpTensorSyncDevice([self.t_ctrl]))
        self._record_block_setup(seq)
        seq.record(kp.OpAlgoDispatch(self._algo_dt_reset, [self._SENTINEL_F, clock_s, 0.0, 0.0]))
        seq.record(self._barrier_dt)
        if self.deterministic:
            seq.record(kp.OpAlgoDispatch(self._algo_cfl_edge_gather))
            seq.record(self._barrier_cfl)
            seq.record(kp.OpAlgoDispatch(self._algo_cfl_gather))
        else:
            seq.record(
                kp.OpAlgoDispatch(self._algo_cfl_accum, _pc_cfl_accum(E, g, dry_tol, self._cfl))
            )
            seq.record(self._barrier_cfl)
            seq.record(
                kp.OpAlgoDispatch(self._algo_cfl_reduce, _pc_cfl_reduce(N, g, dry_tol, self._cfl))
            )
        seq.record(self._barrier_cfl)
        seq.record(kp.OpAlgoDispatch(self._algo_step_control[StepControlMode.START]))
        seq.record(self._barrier_dt)
        seq.record(kp.OpTensorSyncLocal([self.t_ctrl]))
        return seq

    def _record_retarget(self) -> kp.Sequence:  # pyright: ignore[reportAttributeAccessIssue]
        seq = self._mgr.sequence()
        seq.record(kp.OpTensorSyncDevice([self.t_ctrl]))
        seq.record(kp.OpAlgoDispatch(self._algo_step_control[StepControlMode.RETARGET]))
        seq.record(self._barrier_dt)
        seq.record(kp.OpTensorSyncLocal([self.t_ctrl]))
        return seq

    def _record_steps(self, n_steps: int, use_source: bool) -> kp.Sequence:  # pyright: ignore[reportAttributeAccessIssue]
        if self._time_passes:
            # Count and name one step's operations, then size the query pool: a stamp
            # at the start and one after every operation, the two ctrl syncs included.
            self._labels = []
            probe = _NoRecord()
            self._record_step(probe, use_source)  # pyright: ignore[reportArgumentType]
            if probe.count != len(self._labels):
                raise RuntimeError(
                    f"pass timing: a step records {probe.count} operations but {len(self._labels)} "
                    "are labelled; record every operation of a step through _rec"
                )
            self.pass_timing = _PassTiming(self._labels, run_steps_per_graph=n_steps)
            self._labels = None
            per_step = len(self.pass_timing.labels)
            n_steps = max(1, min(n_steps, (TIMING_MAX_STAMPS - 3) // per_step))
            self._timed_steps = n_steps
            ops = 2 + n_steps * per_step
            seq = self._mgr.sequence(0, ops + 1)
        else:
            seq = self._mgr.sequence()
        seq.record(kp.OpTensorSyncDevice([self.t_ctrl]))
        for _ in range(n_steps):
            self._record_step(seq, use_source)
        seq.record(kp.OpTensorSyncLocal([self.t_ctrl]))
        return seq

    def run(
        self,
        t_end: float,
        output_interval_s: float,
        dt_max: float,
        dt_init: float,
        cfl_interval: int,
        progress: bool = True,
        source_rate: NDArray[np.float32] | None = None,
        source_fn: Callable[[float], NDArray[np.float32]] | None = None,
        resume: bool = False,
        t_start: float = 0.0,
        capture_momentum_snapshots: bool = False,
        output_every_steps: int | None = None,
    ) -> (
        tuple[list[NDArray[np.float32]], list[float]]
        | tuple[
            list[NDArray[np.float32]],
            list[float],
            list[NDArray[np.float32]],
            list[NDArray[np.float32]],
        ]
    ):
        """Advance to ``t_end``; snapshot every ``output_interval_s`` from the run's start.

        ``cfl_interval`` is accepted for interface compatibility and ignored:
        the CFL bound is recomputed every step.

        With ``capture_momentum_snapshots``, also returns the ``hu`` and ``hv``
        of every snapshot. Each pair is read while the device is idle between
        graphs, so the flag adds no sync point inside a graph.
        """
        if source_fn is not None:
            raise ValueError(
                "gpu_resident_batch takes a constant source_rate per run, not source_fn"
            )
        if self.steps_per_graph < 1:
            raise ValueError(f"steps_per_graph must be positive, got {self.steps_per_graph}")

        dt_max_ticks = dt_to_ticks(dt_max)
        dry_dt_ticks = dt_to_ticks(min(dt_init, dt_max))
        start_ticks = seconds_to_ticks(t_start if resume else 0.0)
        end_ticks = seconds_to_ticks(t_end)
        interval_ticks = seconds_to_ticks(output_interval_s)

        if self.n_open and not self.deterministic:
            raise ValueError("open boundaries need deterministic accumulation")
        if not resume:
            self._reset_to_initial()
            self.open_volume_snapshots = []
            self.link_volume_snapshots = []
            self.network_volume_snapshots = []
            self.infiltration_volume_snapshots = []
        if self.compensated or self.n_open or self._n_links or self._n_loss or self._n_conduits:
            self._check_error_free_arithmetic()
        if self.track_clamp != self._update_track_clamp:
            self._build_update_algos()

        use_source = False
        if source_rate is not None:
            src_dh_per_sec = np.asarray(source_rate, dtype=np.float32) * (1.0 / self._area).astype(
                np.float32
            )
            self._set_sources(src_dh_per_sec)
            use_source = self._source_count > 0

        snapshots: list[NDArray[np.float32]] = [
            self.download_h().copy() if resume else self._h0.copy()
        ]
        snap_times: list[float] = [ticks_to_seconds(start_ticks)]
        hu_snapshots: list[NDArray[np.float32]] = []
        hv_snapshots: list[NDArray[np.float32]] = []

        def capture_with_snapshot() -> None:
            if capture_momentum_snapshots:
                hu_snapshots.append(self.download_hu())
                hv_snapshots.append(self.download_hv())
            if self.n_open:
                self.open_volume_snapshots.append(self.download_open_volumes())
            if self._n_links:
                self.link_volume_snapshots.append(self.download_link_tally()[0])
            if self._n_conduits:
                self.network_volume_snapshots.append(self.download_network().totals())
            if self._n_loss:
                self.infiltration_volume_snapshots.append(self._infiltrated_volume())

        capture_with_snapshot()

        ctrl = self._ctrl
        ctrl["now_ticks"] = start_ticks
        # The open ghosts' clock counts from here: a phase's rates start with it.
        ctrl["origin_ticks"] = start_ticks
        ctrl["steps"] = 0
        ctrl["dt_ticks"] = 0
        ctrl["dt_max_ticks"] = dt_max_ticks
        ctrl["dry_dt_ticks"] = dry_dt_ticks
        ctrl["cfl_safety"] = self.cfl_safety
        # The network bounds the first step too, a later phase's as well: its state goes on.
        ctrl["last_network"] = self._network_bound()
        self._network_start_s = ticks_to_seconds(start_ticks)

        steps_seq = self._record_steps(self.steps_per_graph, use_source)
        retarget_seq = self._record_retarget()
        planned = False

        wall_start = _time.monotonic()
        last_log_wall = wall_start
        log_interval = 10.0
        finite = True

        stalls_left = STALL_RETRIES
        for stop_ticks in output_window_stops(start_ticks, end_ticks, interval_ticks):
            ctrl["stop_ticks"] = stop_ticks
            self._sync_ctrl_to_device()
            if planned:
                retarget_seq.eval()
            else:
                self._record_prologue().eval()
                planned = True
            self._read_ctrl()

            while int(ctrl["now_ticks"][0]) < stop_ticks:
                before = int(ctrl["now_ticks"][0])
                if self.pass_timing is not None:
                    steps_before, wall_before = int(ctrl["steps"][0]), _time.perf_counter()
                    steps_seq.eval()
                    wall_eval = _time.perf_counter() - wall_before
                    self._read_ctrl()
                    self.pass_timing.add(
                        steps_seq.get_timestamps(),
                        int(ctrl["steps"][0]) - steps_before,
                        self._timed_steps,
                        wall_eval,
                    )
                else:
                    steps_seq.eval()
                    self._read_ctrl()
                now_ticks = int(ctrl["now_ticks"][0])
                if now_ticks == before:
                    # A bound that plans no step repeats itself, so the graph does
                    # nothing. Computing it again from the state tells a bound that
                    # was misread once from a state that really allows no step.
                    bound = float(ctrl["last_raw"][0])
                    block = {name: ctrl[name][0].item() for name in RESIDENT_CTRL_DTYPE.names or ()}
                    sys.stdout.write(
                        f"[solver] stalled with control block {block}, "
                        f"window {start_ticks}..{stop_ticks} of run ending {end_ticks}\n"
                    )
                    sys.stdout.flush()
                    if stalls_left > 0:
                        stalls_left -= 1
                        self.stall_retries += 1
                        sys.stdout.write(
                            f"[solver] no time progress at t={ticks_to_seconds(now_ticks):.6f}s "
                            f"with CFL bound {bound!r}; computing the bound again\n"
                        )
                        sys.stdout.flush()
                        # The prologue always writes the bound it found, so a marker
                        # that comes back means the device did not run it at all.
                        ctrl["last_raw"] = STALL_MARKER
                        self._sync_ctrl_to_device()
                        # The bound of the state now: the ghosts and the forcing at
                        # the time reached, not at the run's start.
                        since = now_ticks - int(ctrl["origin_ticks"][0])
                        self._record_prologue(ticks_to_seconds(since)).eval()
                        self._read_ctrl()
                        if float(ctrl["last_raw"][0]) == STALL_MARKER:
                            message = (
                                f"GPU-resident run made no time progress at "
                                f"t={ticks_to_seconds(now_ticks):.6f}s: the device no longer "
                                f"runs submitted work (the control block came back unchanged)"
                            )
                            note_device_stall(message)
                            raise DeviceStalledError(message)
                        continue
                    raise RuntimeError(
                        f"GPU-resident run made no time progress at "
                        f"t={ticks_to_seconds(now_ticks):.6f}s (CFL bound {bound!r} is "
                        f"below one tick)"
                    )
                now = _time.monotonic()
                if progress and now - last_log_wall >= log_interval:
                    self._log_progress(now - wall_start, now_ticks, start_ticks, end_ticks)
                    last_log_wall = now

            h_snap = self.download_h()
            if not np.isfinite(h_snap).all():
                snapshots.append(np.nan_to_num(h_snap, nan=0.0, posinf=0.0).copy())
                snap_times.append(ticks_to_seconds(stop_ticks))
                capture_with_snapshot()
                finite = False
                break
            # The final window may end short of a full interval: that is the end
            # state, appended below, not an output time.
            if (stop_ticks - start_ticks) % interval_ticks == 0:
                if progress:
                    sys.stdout.write(
                        f"[solver] snapshot {len(snapshots)} captured at "
                        f"t={ticks_to_seconds(stop_ticks):.2f}s "
                        f"(wall={_time.monotonic() - wall_start:.1f}s)\n"
                    )
                    sys.stdout.flush()
                snapshots.append(h_snap.copy())
                snap_times.append(ticks_to_seconds(stop_ticks))
                capture_with_snapshot()

        self.steps_total += int(ctrl["steps"][0])
        if self.pass_timing is not None:
            sys.stdout.write(self.pass_timing.report())
            sys.stdout.flush()

        if finite:
            h_final = self.download_h()
            # A network can go on draining under a surface that no longer changes.
            late = self._n_conduits > 0 and snap_times[-1] < ticks_to_seconds(end_ticks)
            if late or not np.allclose(snapshots[-1], h_final):
                snapshots.append(h_final.copy())
                snap_times.append(ticks_to_seconds(int(ctrl["now_ticks"][0])))
                capture_with_snapshot()

        if capture_momentum_snapshots:
            return snapshots, snap_times, hu_snapshots, hv_snapshots
        return snapshots, snap_times

    def _log_progress(
        self, wall_elapsed: float, now_ticks: int, start_ticks: int, end_ticks: int
    ) -> None:
        t_sim, t_end = ticks_to_seconds(now_ticks), ticks_to_seconds(end_ticks)
        done = now_ticks - start_ticks
        eta = wall_elapsed / done * (end_ticks - now_ticks) if done > 0 else float("inf")
        eta_str = f"{eta:.1f}s" if math.isfinite(eta) else "inf"
        pct = t_sim / t_end * 100.0 if t_end > 0 else 0.0
        sys.stdout.write(
            f"[solver][gpu-resident {int(self._ctrl['steps'][0])}] sim={t_sim:.2f}/{t_end:.2f}s "
            f"({pct:.1f}%) eta~{eta_str}\n"
        )
        sys.stdout.flush()


__all__ = ["RESIDENT_CTRL_DTYPE", "SWESolverGpuResidentBatch", "StepControlMode"]
