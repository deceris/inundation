"""Drainage network: manholes, conduits and outfalls under the mesh.

Our tools write the network as two files beside the mesh, ``<name>.nodes.csv`` and
``<name>.conduits.csv``. This module reads them onto solver cells and holds the
network's equations in float64: the reference the resident kernels are checked against.
See ``docs/implementation/49-drainage-network/plan.md``.

The equations are SWMM's dynamic wave in node-link form, one explicit step at a time:

- each conduit's flow from the heads of its two end nodes (momentum, with semi-implicit
  friction and local losses, partial inertial damping and SWMM's normal flow limit);
- each node's volume from the flows of its conduits and its lateral inflow (continuity);
- each node's depth from its volume, through the node's storage: its shaft plus half of
  every conduit it ends, with a Preissmann slot above a full conduit's crown;
- with the street (``Street``): a node with an inlet takes water from its cell's street
  through a weir or a drowned orifice, and water above a node's rim and the street over
  it floods back onto its cell, as does whatever a ``cell`` outfall passes on.

The node volume, not its depth, is what the step carries, so the network's volume closes
exactly: what is in the nodes, plus what went back onto the street and what left through
outfalls, is what was put in and what was taken from the street.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .links import SHAPE_BOX, SHAPE_CIRCULAR, CellLookup, read_link_rows, row_number, section
from .tuning import (
    DRY_TOL_DEFAULT,
    GRAVITY_G,
    NETWORK_CFL,
    NETWORK_DAMPING_FROUDE,
    NETWORK_DRY_DEPTH_M,
    NETWORK_HELD_FRACTION,
    NETWORK_INLET_ORIFICE,
    NETWORK_INLET_WEIR,
    NETWORK_MANNING_N_DEFAULT,
    NETWORK_NODE_AREA_M2,
    NETWORK_SLOT_FRACTION,
)

if TYPE_CHECKING:
    import os
    from collections.abc import Callable

    from numpy.typing import NDArray

    from .mesh.geometry import MeshGeometry

F64 = np.float64
NODES_SUFFIX = ".nodes.csv"
CONDUITS_SUFFIX = ".conduits.csv"
NODE_MANHOLE = 0
NODE_OUTFALL = 1
OUTFALL_FREE = 0
OUTFALL_CELL = 1
OUTFALL_STAGE = 2
_NODE_KINDS = {"manhole": NODE_MANHOLE, "outfall": NODE_OUTFALL}
_OUTFALL_KINDS = {"free": OUTFALL_FREE, "cell": OUTFALL_CELL, "stage": OUTFALL_STAGE}
# A circle's conveyance A R^(2/3) peaks at this share of its diameter.
_CIRCLE_PEAK_CONVEYANCE = 0.9381
# Critical and normal depths: found to this share of the conduit's rise, within at
# most this many halvings.
_DEPTH_RTOL = 1e-10
_BISECTIONS = 64
# Node depth from volume: met to this share of the node's volume at its rim, within
# this many Newton or bisection steps.
_VOLUME_RTOL = 1e-13
_DEPTH_ITERATIONS = 200
_TINY_AREA = 1e-12


@dataclass(frozen=True)
class NetworkTable:
    """A drainage network on solver cells, nodes and conduits in file order.

    Heights are absolute. A conduit's ``z_from`` and ``z_to`` are the inverts of its two
    ends: its node's invert plus the end's offset.
    """

    # Nodes.
    node: NDArray[np.int64]
    kind: NDArray[np.int64]
    cell: NDArray[np.int64]
    bed: NDArray[np.float64]
    invert: NDArray[np.float64]
    rim: NDArray[np.float64]
    area: NDArray[np.float64]
    inlet_perimeter: NDArray[np.float64]
    inlet_area: NDArray[np.float64]
    outfall: NDArray[np.int64]
    stage: NDArray[np.float64]
    # Conduits.
    conduit: NDArray[np.int64]
    node_from: NDArray[np.int64]
    node_to: NDArray[np.int64]
    length: NDArray[np.float64]
    shape: NDArray[np.int64]
    # Diameter of a circular conduit, height of a box.
    rise: NDArray[np.float64]
    # Width of a box; the diameter of a circular conduit.
    width: NDArray[np.float64]
    z_from: NDArray[np.float64]
    z_to: NDArray[np.float64]
    manning_n: NDArray[np.float64]
    ke_in: NDArray[np.float64]
    ke_out: NDArray[np.float64]
    flap: NDArray[np.bool_]

    @property
    def n_nodes(self) -> int:
        return int(self.node.size)

    @property
    def n_conduits(self) -> int:
        return int(self.conduit.size)

    @property
    def storage(self) -> NDArray[np.bool_]:
        """Nodes that hold water; an outfall's depth is set by its boundary instead."""
        return self.kind != NODE_OUTFALL

    @property
    def full_depth(self) -> NDArray[np.float64]:
        """Depth at which each node floods: its rim above its invert."""
        return self.rim - self.invert

    @property
    def open(self) -> NDArray[np.bool_]:
        """Manholes with a street inlet: they take water from their cell's street."""
        return self.storage & ((self.inlet_perimeter > 0.0) | (self.inlet_area > 0.0))

    @property
    def cell_outfall(self) -> NDArray[np.bool_]:
        """Outfalls that pass their water onto their cell, at its level."""
        return (self.kind == NODE_OUTFALL) & (self.outfall == OUTFALL_CELL)


@dataclass(frozen=True)
class NetworkReport:
    """What reading a network did, for the log."""

    nodes_path: str
    conduits_path: str
    nodes: int
    conduits: int
    outfalls: int
    open_nodes: int
    bed_rims: int
    raised_rims: int
    default_area: int
    default_manning_n: int

    def summary(self) -> str:
        return (
            f"network: {self.nodes} nodes ({self.outfalls} outfalls, {self.open_nodes} open "
            f"to the street) in {self.nodes_path}, {self.conduits} conduits in "
            f"{self.conduits_path}; of the rims {self.bed_rims} are the cell's bed for want "
            f"of a declared one and {self.raised_rims} were declared below it and raised to "
            f"it; area default {NETWORK_NODE_AREA_M2} m^2 in {self.default_area} nodes, "
            f"manning_n default {NETWORK_MANNING_N_DEFAULT} in {self.default_manning_n} "
            "conduits"
        )


def network_sidecars(mesh_path: str | os.PathLike[str]) -> tuple[Path, Path]:
    """Where our tools write a mesh's network: ``<name>.nodes.csv`` and
    ``<name>.conduits.csv`` beside it."""
    path = Path(mesh_path)
    return path.with_name(path.stem + NODES_SUFFIX), path.with_name(path.stem + CONDUITS_SUFFIX)


# ── Reading ───────────────────────────────────────────────────────────────────


def _whole(row: dict[str, str], column: str) -> int:
    value = row_number(row, column)
    if value is None or value != int(value):
        raise ValueError(f"{column} must be a whole number")
    return int(value)


def _word(row: dict[str, str], column: str, choices: dict[str, int], default: str) -> int:
    text = (row.get(column) or "").strip() or default
    if text not in choices:
        raise ValueError(f"{column} {text!r} is not one of {sorted(choices)}")
    return choices[text]


def read_network(
    nodes_path: str | os.PathLike[str],
    conduits_path: str | os.PathLike[str],
    cell_ids: NDArray[np.int64] | Callable[[], NDArray[np.int64]],
    perm: NDArray[np.int32],
    geom: MeshGeometry,
) -> tuple[NetworkTable, NetworkReport]:
    """Read a network's two files onto the solver's cells.

    ``cell_ids`` is the mesh file's ``id`` column in file row order and ``perm`` the
    file row of each solver cell. A node names its cell by ``cell_id``, by its point
    ``x``, ``y``, or by both, which must agree. ``cell_ids`` may be a function that loads
    the column: it is called only if a node gives a ``cell_id``. Raises ``ValueError`` naming the node or
    conduit for a row that cannot be run.
    """
    lookup = CellLookup(cell_ids, perm, geom, "the network")
    node_rows = read_link_rows(nodes_path)
    conduit_rows = read_link_rows(conduits_path)

    nodes: list[dict[str, float]] = []
    index_of: dict[int, int] = {}
    bed_rims = raised = default_area = 0
    for row in node_rows:
        try:
            node = _whole(row, "node")
            if node in index_of:
                raise ValueError("node repeats an earlier row's number")
            kind = _word(row, "kind", _NODE_KINDS, "manhole")
            cell = lookup.cell(
                row_number(row, "cell_id"), row_number(row, "x"), row_number(row, "y")
            )
            bed = float(geom.zb[cell])
            invert = row_number(row, "invert")
            if invert is None:
                raise ValueError("no invert")
            rim = row_number(row, "rim")
            bed_rims += rim is None
            raised += rim is not None and rim < bed
            rim = bed if rim is None else max(rim, bed)
            if kind == NODE_OUTFALL:
                # Nothing floods at an outfall: its pipe may end above its cell's bed.
                rim = max(rim, invert)
            elif invert >= rim:
                raise ValueError(f"invert {invert} is not below the rim {rim}")
            area = row_number(row, "area_m2")
            default_area += area is None
            area = NETWORK_NODE_AREA_M2 if area is None else area
            perimeter = row_number(row, "inlet_perimeter_m") or 0.0
            inlet_area = row_number(row, "inlet_area_m2") or 0.0
            if area <= 0.0 or perimeter < 0.0 or inlet_area < 0.0:
                raise ValueError("area_m2 must be positive and the inlet's sizes not negative")
            outfall, stage = OUTFALL_FREE, 0.0
            if kind == NODE_OUTFALL:
                outfall = _word(row, "outfall", _OUTFALL_KINDS, "free")
                if outfall == OUTFALL_STAGE:
                    declared = row_number(row, "stage_m")
                    if declared is None:
                        raise ValueError("a stage outfall needs stage_m")
                    stage = declared
            elif (row.get("outfall") or "").strip():
                raise ValueError("only an outfall takes an outfall column")
            if kind == NODE_OUTFALL and (perimeter > 0.0 or inlet_area > 0.0):
                raise ValueError("only a manhole takes a street inlet")
        except ValueError as exc:
            raise ValueError(f"{nodes_path}: node {row.get('node', '?')}: {exc}") from exc
        index_of[node] = len(nodes)
        nodes.append(
            {
                "node": node,
                "kind": kind,
                "cell": cell,
                "bed": bed,
                "invert": invert,
                "rim": rim,
                "area": area,
                "inlet_perimeter": perimeter,
                "inlet_area": inlet_area,
                "outfall": outfall,
                "stage": stage,
            }
        )

    conduits: list[dict[str, float]] = []
    seen: set[int] = set()
    default_n = 0
    for row in conduit_rows:
        try:
            conduit = _whole(row, "conduit")
            if conduit in seen:
                raise ValueError("conduit repeats an earlier row's number")
            seen.add(conduit)
            ends: list[int] = []
            for name in ("from_node", "to_node"):
                number = _whole(row, name)
                if number not in index_of:
                    raise ValueError(f"{name} {number} is not a node")
                ends.append(index_of[number])
            if ends[0] == ends[1]:
                raise ValueError("both ends are one node")
            length = row_number(row, "length_m")
            if length is None:
                raise ValueError("no length_m")
            shape_name = (row.get("shape") or "").strip()
            diameter = row_number(row, "diameter_m")
            width, height = row_number(row, "width_m"), row_number(row, "height_m")
            if shape_name not in ("", "circular", "box"):
                raise ValueError(f"shape {shape_name!r} is not 'circular' or 'box'")
            if shape_name != "box" and diameter is not None:
                shape, rise, span = SHAPE_CIRCULAR, diameter, diameter
            elif shape_name != "circular" and width is not None and height is not None:
                shape, rise, span = SHAPE_BOX, height, width
            else:
                raise ValueError(
                    "no size: a circular conduit needs diameter_m, a box width_m and height_m"
                )
            manning_n = row_number(row, "manning_n")
            default_n += manning_n is None
            manning_n = NETWORK_MANNING_N_DEFAULT if manning_n is None else manning_n
            ke_in = row_number(row, "ke_in") or 0.0
            ke_out = row_number(row, "ke_out") or 0.0
            offsets = [row_number(row, "offset_in") or 0.0, row_number(row, "offset_out") or 0.0]
            if min(rise, span, length, manning_n) <= 0.0:
                raise ValueError("sizes, length_m and manning_n must be positive")
            if min(ke_in, ke_out, *offsets) < 0.0:
                raise ValueError("ke_in, ke_out and the offsets must not be negative")
            z_ends: list[float] = []
            for end, offset in zip(ends, offsets, strict=True):
                z = nodes[end]["invert"] + offset
                if nodes[end]["kind"] == NODE_MANHOLE and z >= nodes[end]["rim"]:
                    raise ValueError(
                        f"its end at node {int(nodes[end]['node'])} is not below that node's rim"
                    )
                z_ends.append(z)
            flap = (row.get("flap") or "").strip()
            if flap not in ("", "0", "1"):
                raise ValueError(f"flap {flap!r} is not 0 or 1")
        except ValueError as exc:
            raise ValueError(f"{conduits_path}: conduit {row.get('conduit', '?')}: {exc}") from exc
        conduits.append(
            {
                "conduit": conduit,
                "node_from": ends[0],
                "node_to": ends[1],
                "length": length,
                "shape": shape,
                "rise": rise,
                "width": span,
                "z_from": z_ends[0],
                "z_to": z_ends[1],
                "manning_n": manning_n,
                "ke_in": ke_in,
                "ke_out": ke_out,
                "flap": float(flap == "1"),
            }
        )

    degree = np.bincount(
        [int(c["node_from"]) for c in conduits] + [int(c["node_to"]) for c in conduits],
        minlength=len(nodes),
    )
    for k, node_row in enumerate(nodes):
        if degree[k] == 0:
            raise ValueError(f"{nodes_path}: node {int(node_row['node'])}: no conduit ends there")
        if node_row["kind"] == NODE_OUTFALL and degree[k] != 1:
            raise ValueError(
                f"{nodes_path}: node {int(node_row['node'])}: an outfall ends one conduit, "
                f"not {int(degree[k])}"
            )
    # A cell outfall draws on its cell's water with no share of it agreed with an inlet
    # or another cell outfall there, so it has its cell to itself.
    drawing: dict[int, int] = {}
    for node_row in nodes:
        draws = (node_row["kind"] == NODE_OUTFALL and node_row["outfall"] == OUTFALL_CELL) or (
            node_row["inlet_perimeter"] > 0.0 or node_row["inlet_area"] > 0.0
        )
        if not draws:
            continue
        cell = int(node_row["cell"])
        if cell in drawing and (
            node_row["outfall"] == OUTFALL_CELL
            or nodes[index_of[drawing[cell]]]["outfall"] == OUTFALL_CELL
        ):
            raise ValueError(
                f"{nodes_path}: node {int(node_row['node'])}: a cell outfall shares its "
                f"cell with node {drawing[cell]}, which also draws water from it"
            )
        drawing.setdefault(cell, int(node_row["node"]))

    def nodes_i(key: str) -> NDArray[np.int64]:
        return np.array([r[key] for r in nodes], dtype=np.int64)

    def nodes_f(key: str) -> NDArray[np.float64]:
        return np.array([r[key] for r in nodes], dtype=F64)

    def conduits_i(key: str) -> NDArray[np.int64]:
        return np.array([r[key] for r in conduits], dtype=np.int64)

    def conduits_f(key: str) -> NDArray[np.float64]:
        return np.array([r[key] for r in conduits], dtype=F64)

    table = NetworkTable(
        node=nodes_i("node"),
        kind=nodes_i("kind"),
        cell=nodes_i("cell"),
        bed=nodes_f("bed"),
        invert=nodes_f("invert"),
        rim=nodes_f("rim"),
        area=nodes_f("area"),
        inlet_perimeter=nodes_f("inlet_perimeter"),
        inlet_area=nodes_f("inlet_area"),
        outfall=nodes_i("outfall"),
        stage=nodes_f("stage"),
        conduit=conduits_i("conduit"),
        node_from=conduits_i("node_from"),
        node_to=conduits_i("node_to"),
        length=conduits_f("length"),
        shape=conduits_i("shape"),
        rise=conduits_f("rise"),
        width=conduits_f("width"),
        z_from=conduits_f("z_from"),
        z_to=conduits_f("z_to"),
        manning_n=conduits_f("manning_n"),
        ke_in=conduits_f("ke_in"),
        ke_out=conduits_f("ke_out"),
        flap=conduits_f("flap") > 0.5,
    )
    report = NetworkReport(
        nodes_path=str(nodes_path),
        conduits_path=str(conduits_path),
        nodes=table.n_nodes,
        conduits=table.n_conduits,
        outfalls=int(np.count_nonzero(table.kind == NODE_OUTFALL)),
        open_nodes=int(np.count_nonzero((table.inlet_perimeter > 0) | (table.inlet_area > 0))),
        bed_rims=bed_rims,
        raised_rims=raised,
        default_area=default_area,
        default_manning_n=default_n,
    )
    return table, report


def lengthened(table: NetworkTable, step: float, *, g: float = GRAVITY_G) -> NetworkTable:
    """The network with every conduit long enough that, running full, its own bound
    (``network_dt_bound``) at rest is at least ``step`` seconds.

    As SWMM's lengthening does, but for the wave speed in the slot, which is what bounds
    a surcharged conduit here. Roughness drops with the square root of the stretch, so
    a conduit loses the same head to friction and carries the same normal flow as before.
    It holds more water, in proportion to its length.
    """
    area, _, _ = section(table.shape, table.rise, table.width, table.rise)
    wave = np.sqrt(g * area / (NETWORK_SLOT_FRACTION * table.width))
    length = np.maximum(table.length, step * wave / NETWORK_CFL)
    return replace(table, length=length, manning_n=table.manning_n * np.sqrt(table.length / length))


# ── Sections ──────────────────────────────────────────────────────────────────


def conduit_section(
    table: NetworkTable, depth: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Flow area, surface width and hydraulic radius of each conduit at a depth.

    Above the crown a slot ``NETWORK_SLOT_FRACTION`` of the width keeps a free surface:
    the area grows by the slot's width, the surface width is the slot's, the radius is
    the full conduit's.
    """
    y = np.maximum(depth, 0.0)
    area, top, radius = section(table.shape, table.rise, table.width, y)
    slot = NETWORK_SLOT_FRACTION * table.width
    over = np.maximum(y - table.rise, 0.0)
    return area + slot * over, np.where(over > 0.0, slot, top), radius


def _celerity(
    table: NetworkTable, area: NDArray[np.float64], top: NDArray[np.float64], g: float
) -> NDArray[np.float64]:
    """Gravity wave speed sqrt(g A / T); the slot's width bounds T from below."""
    width = np.maximum(top, NETWORK_SLOT_FRACTION * table.width)
    return np.sqrt(g * np.maximum(area, 0.0) / width)


def critical_depth(
    table: NetworkTable, flow: NDArray[np.float64], *, g: float = GRAVITY_G
) -> NDArray[np.float64]:
    """Depth at which each conduit carries ``|flow|`` at a Froude number of 1, at most
    its rise."""
    target = flow * flow / g
    lo = np.zeros_like(table.rise)
    hi = table.rise.copy()
    for _ in range(_BISECTIONS):
        if np.all(hi - lo <= _DEPTH_RTOL * table.rise):
            break
        mid = 0.5 * (lo + hi)
        area, top, _ = section(table.shape, table.rise, table.width, mid)
        # A**3 / T rises with the depth, to infinity at a circle's crown.
        above = area**3 >= target * top
        hi = np.where(above, mid, hi)
        lo = np.where(above, lo, mid)
    return np.where(np.abs(flow) > 0.0, hi, 0.0)


def _conveyance_depth_cap(table: NetworkTable) -> NDArray[np.float64]:
    """Depth up to which conveyance rises: a circle's peak, a box just under its top."""
    return np.where(
        table.shape == SHAPE_BOX, table.rise * (1.0 - 1e-12), _CIRCLE_PEAK_CONVEYANCE * table.rise
    )


def normal_depth(
    table: NetworkTable, flow: NDArray[np.float64], slope: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Depth at which each conduit carries ``|flow|`` in uniform flow down ``slope``;
    its rise where the flow is more than it can carry so or the slope is not downhill."""
    target = np.abs(flow) * table.manning_n / np.sqrt(np.maximum(slope, 1e-300))
    cap = _conveyance_depth_cap(table)
    area, _, radius = section(table.shape, table.rise, table.width, cap)
    beyond = (slope <= 0.0) | (area * radius ** (2.0 / 3.0) <= target)
    lo = np.zeros_like(table.rise)
    hi = cap.copy()
    for _ in range(_BISECTIONS):
        if np.all(hi - lo <= _DEPTH_RTOL * table.rise):
            break
        mid = 0.5 * (lo + hi)
        area, _, radius = section(table.shape, table.rise, table.width, mid)
        above = area * radius ** (2.0 / 3.0) >= target
        hi = np.where(above, mid, hi)
        lo = np.where(above, lo, mid)
    return np.where(beyond, table.rise, np.where(np.abs(flow) > 0.0, hi, 0.0))


# ── Storage ───────────────────────────────────────────────────────────────────


def _end_depths(
    table: NetworkTable, head: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    return (
        np.maximum(head[table.node_from] - table.z_from, 0.0),
        np.maximum(head[table.node_to] - table.z_to, 0.0),
    )


def node_volume(table: NetworkTable, depth: NDArray[np.float64]) -> NDArray[np.float64]:
    """Water each node holds at a depth: its shaft, and half of each conduit it ends
    filled to its head. Zero at an outfall."""
    head = table.invert + depth
    y_from, y_to = _end_depths(table, head)
    half_from = 0.5 * table.length * conduit_section(table, y_from)[0]
    half_to = 0.5 * table.length * conduit_section(table, y_to)[0]
    n = table.n_nodes
    volume = (
        table.area * depth
        + np.bincount(table.node_from, weights=half_from, minlength=n)
        + np.bincount(table.node_to, weights=half_to, minlength=n)
    )
    return np.where(table.storage, volume, 0.0)


def node_surface(table: NetworkTable, depth: NDArray[np.float64]) -> NDArray[np.float64]:
    """Each node's water surface at a depth, the rate its volume rises with it: the
    shaft, and half the surface width of each conduit end below the head."""
    head = table.invert + depth
    y_from, y_to = _end_depths(table, head)
    top_from = np.where(y_from > 0.0, conduit_section(table, y_from)[1], 0.0)
    top_to = np.where(y_to > 0.0, conduit_section(table, y_to)[1], 0.0)
    n = table.n_nodes
    return (
        table.area
        + np.bincount(table.node_from, weights=0.5 * table.length * top_from, minlength=n)
        + np.bincount(table.node_to, weights=0.5 * table.length * top_to, minlength=n)
    )


def node_depth(
    table: NetworkTable,
    volume: NDArray[np.float64],
    guess: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Each storage node's depth for a volume (inverse of ``node_volume``, which rises
    with the depth). Zero at an outfall. A node under a flooded street holds more than
    at its rim: above it the shaft goes on.

    Newton's method from ``guess`` (default empty) on the node's surface, kept inside a
    bracket that halves whenever a Newton step would leave it, until the volume is met
    to float64 rounding.
    """
    lo = np.zeros(table.n_nodes, dtype=F64)
    # The surface is never smaller than the shaft, so this is above the depth sought.
    above = np.maximum(volume - node_volume(table, table.full_depth), 0.0)
    hi = table.full_depth + above / table.area
    y = np.zeros_like(lo) if guess is None else np.clip(guess, lo, hi)
    tol = _VOLUME_RTOL * np.maximum(volume, table.area * table.full_depth)
    for _ in range(_DEPTH_ITERATIONS):
        miss = node_volume(table, y) - volume
        done = np.abs(miss) <= tol
        if np.all(done | ~table.storage):
            break
        hi = np.where(miss > 0.0, y, hi)
        lo = np.where(miss < 0.0, y, lo)
        surface = node_surface(table, y)
        newton = y - miss / surface
        inside = (newton > lo) & (newton < hi)
        y = np.where(done, y, np.where(inside, newton, 0.5 * (lo + hi)))
    return np.where(table.storage, y, 0.0)


# ── The step ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class NetworkState:
    """What the network carries from one step to the next.

    ``volume`` and ``depth`` per node (an outfall's depth is its boundary's, its volume
    zero); ``flow`` per conduit, from its ``from`` node positive; ``area_mid`` each
    conduit's flow area at its middle, for the next step's inertia; ``fall`` each
    conduit's ``fall_depth`` at that flow.
    """

    volume: NDArray[np.float64]
    depth: NDArray[np.float64]
    flow: NDArray[np.float64]
    area_mid: NDArray[np.float64]
    fall: NDArray[np.float64]


@dataclass(frozen=True)
class StepVolumes:
    """Volumes [m^3] one step moved across the network's bounds, per node."""

    inflow: NDArray[np.float64]
    # Out of each manhole over its rim, net of what its inlet took this step.
    flooded: NDArray[np.float64]
    # Through each outfall out of the model; negative where a stage pushed water in. A
    # cell outfall's water goes onto the street instead, with a street.
    outfall: NDArray[np.float64]
    # With a street: what each node took from it and gave back, net over the step (a
    # node does one or the other), and the street's depths after the step, per cell.
    taken: NDArray[np.float64]
    returned: NDArray[np.float64]
    street_depth: NDArray[np.float64] | None = None


@dataclass(frozen=True)
class Street:
    """The surface a step exchanges with: water depth [m] and plan area [m^2] of every
    mesh cell, and the depth below which a cell is dry."""

    depth: NDArray[np.float64]
    area: NDArray[np.float64]
    dry_tol: float = DRY_TOL_DEFAULT


def street_inflow(
    table: NetworkTable,
    state: NetworkState,
    street: Street,
    dt: float,
    *,
    g: float = GRAVITY_G,
) -> NDArray[np.float64]:
    """Volume [m^3] each node's inlet takes from its cell's street in a step of ``dt``.

    A weir over the inlet's perimeter, ``C_w P H sqrt(2 g dH)``, and a drowned orifice
    through its area, ``C_o A sqrt(2 g dH)``: the smaller passes, or the one the inlet
    has. ``H`` is the street's water over the rim and ``dH`` its level over the node's
    head or the rim, whichever is higher. A node takes at most ``NETWORK_HELD_FRACTION`` of the water
    its cell holds over its rim; the nodes of one cell are scaled down alike when they
    ask for more than it holds over the lowest of their rims. ``street_exchange`` then
    takes no more than would bring the node level with the street.
    """
    cell = table.cell
    crest = table.rim - table.bed
    level = street.depth[cell]
    over = level - crest
    drop = level - np.maximum(table.invert - table.bed + state.depth, crest)
    takes = table.open & (over > street.dry_tol) & (drop > 0.0)
    rate = np.sqrt(2.0 * g * np.maximum(drop, 0.0))
    weir = NETWORK_INLET_WEIR * table.inlet_perimeter * np.maximum(over, 0.0) * rate
    orifice = NETWORK_INLET_ORIFICE * table.inlet_area * rate
    has_weir, has_orifice = table.inlet_perimeter > 0.0, table.inlet_area > 0.0
    q = np.where(
        has_weir & has_orifice, np.minimum(weir, orifice), np.where(has_weir, weir, orifice)
    )
    asked = np.where(takes, q * dt, 0.0)
    held = NETWORK_HELD_FRACTION * street.area[cell] * np.maximum(over, 0.0)
    cells = street.depth.size
    total = np.bincount(cell, weights=asked, minlength=cells)
    most = np.zeros(cells, dtype=F64)
    asking = asked > 0.0
    np.maximum.at(most, cell[asking], held[asking])
    over_asked = total > most
    scale = np.where(over_asked, most / np.where(over_asked, total, 1.0), 1.0)
    return np.minimum(asked * scale[cell], held)


def street_over(table: NetworkTable, street: Street | None) -> NDArray[np.float64]:
    """Depth [m] of street water over each manhole's rim; zero elsewhere."""
    if street is None:
        return np.zeros(table.n_nodes, dtype=F64)
    over = street.depth[table.cell] - (table.rim - table.bed)
    return np.where(table.storage, np.maximum(over, 0.0), 0.0)


def street_exchange(
    table: NetworkTable,
    volume: NDArray[np.float64],
    asked: NDArray[np.float64],
    street: Street | None,
) -> NDArray[np.float64]:
    """Net volume [m^3] each manhole gives its street this step, negative where it takes.

    ``volume`` is what the node holds before the exchange, ``asked`` what its inlet would
    take. A node floods above its rim or the street's level over it, whichever is higher,
    so under water its head reaches the street's and still water stays still. Water
    crossing between a node and a street over its rim moves both levels: the volume that
    makes them meet is the most that moves, either way, each of the cell's manholes
    counting on an equal share of the cell.
    """
    over = street_over(table, street)
    brim = table.full_depth + over
    surplus = volume - node_volume(table, brim)
    share = np.ones(table.n_nodes, dtype=F64)
    if street is not None:
        sharing = table.storage | table.cell_outfall
        count = np.bincount(table.cell[sharing], minlength=street.depth.size)
        area = street.area[table.cell] / np.maximum(count[table.cell], 1)
        meet = area / (area + node_surface(table, brim))
        share = np.where(over > 0.0, meet, 1.0)
    # Never less than the node needs to stay above empty.
    taken = np.minimum(asked, np.maximum(-surplus * share, -volume))
    onto = np.where(surplus >= 0.0, surplus * share, -taken)
    return np.where(table.storage, onto, 0.0)


def fall_depth(
    table: NetworkTable, flow: NDArray[np.float64], *, g: float = GRAVITY_G
) -> NDArray[np.float64]:
    """The depth each conduit's flow stands at where it falls freely out of its end:
    the lower of its critical depth and its normal depth down the conduit in the flow's
    direction (critical alone where that is not downhill)."""
    slope = (table.z_from - table.z_to) / table.length
    return np.minimum(
        critical_depth(table, flow, g=g),
        normal_depth(table, flow, np.where(flow >= 0.0, slope, -slope)),
    )


def outfall_depth(
    table: NetworkTable,
    flow: NDArray[np.float64],
    fall: NDArray[np.float64],
    stage: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Each outfall's depth above its invert from its conduit's flow; zero elsewhere.

    A free outfall sits at the conduit's ``fall_depth`` when the flow runs toward it. A
    stage or cell outfall sits at its stage when that is higher (``stage`` per node:
    the cell's water level for a cell outfall; ``None`` takes the table's stages).
    """
    if stage is None:
        # A cell outfall with no cell level given runs free.
        levels = np.where(table.outfall == OUTFALL_CELL, -np.inf, table.stage)
    else:
        levels = np.asarray(stage, F64)
    at_from = table.kind[table.node_from] == NODE_OUTFALL
    at_to = table.kind[table.node_to] == NODE_OUTFALL
    toward = np.where(at_to, flow, -flow)
    y = np.where(toward > 0.0, fall, 0.0)
    depth = np.zeros(table.n_nodes, dtype=F64)
    for at, z_end, node in (
        (at_to, table.z_to, table.node_to),
        (at_from, table.z_from, table.node_from),
    ):
        k = node[at]
        level = z_end[at] + y[at]
        staged = table.outfall[k] != OUTFALL_FREE
        level = np.where(staged, np.maximum(level, levels[k]), level)
        depth[k] = level - table.invert[k]
    return np.maximum(depth, 0.0)


def initial_state(
    table: NetworkTable,
    depth: NDArray[np.float64] | None = None,
    stage: NDArray[np.float64] | None = None,
    *,
    street: Street | None = None,
    g: float = GRAVITY_G,
) -> NetworkState:
    """Still conduits over nodes at ``depth`` (default empty), at most their rims or the
    ``street`` over them. With a street a cell outfall stands at its cell's level."""
    if street is not None:
        base = table.stage if stage is None else np.asarray(stage, F64)
        stage = np.where(table.cell_outfall, table.bed + street.depth[table.cell], base)
    flow = np.zeros(table.n_conduits, dtype=F64)
    start = np.zeros(table.n_nodes, dtype=F64) if depth is None else np.asarray(depth, F64)
    start = np.where(
        table.storage, np.minimum(start, table.full_depth + street_over(table, street)), 0.0
    )
    fall = fall_depth(table, flow, g=g)
    start = start + outfall_depth(table, flow, fall, stage)
    y_from, y_to = _end_depths(table, table.invert + start)
    area_mid = conduit_section(table, 0.5 * (y_from + y_to))[0]
    return NetworkState(node_volume(table, start), start, flow, area_mid, fall)


def conduit_flow(
    table: NetworkTable, state: NetworkState, dt: float, *, g: float = GRAVITY_G
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Each conduit's new flow from its end nodes' heads, and its middle flow area.

    SWMM's momentum equation: ``q = (q_old - dq2 + dq3 + dq4) / (1 + dq1 + dq5)`` with
    friction ``dq1``, the head gradient ``dq2``, the two inertial terms ``dq3`` and
    ``dq4`` (damped as the Froude number nears 1) and local losses ``dq5``. A head below
    a conduit end's invert counts as the invert, so a free fall pulls no harder than the
    conduit's slope. Flow from an end with no water is zero, a flap stops reverse flow,
    and a conduit flowing downhill that is shallower upstream than downstream, or
    supercritical upstream, carries at most its normal flow there. As the Froude number
    rises the area and radius move from the conduit's middle to the end the flow comes
    from, whichever end that is: SWMM weights the ``from`` end only, having turned every
    conduit to run downhill, and here no result depends on how a conduit was drawn.
    """
    head = table.invert + state.depth
    y1, y2 = _end_depths(table, head)
    h1 = np.maximum(head[table.node_from], table.z_from)
    h2 = np.maximum(head[table.node_to], table.z_to)
    # A free fall: the end the flow leaves by stands at the lower of the conduit's
    # critical and normal depths when its node's water is below that end's invert.
    q_old = state.flow
    y_fall = state.fall
    fall_to = (q_old > 0.0) & (y2 <= NETWORK_DRY_DEPTH_M)
    fall_from = (q_old < 0.0) & (y1 <= NETWORK_DRY_DEPTH_M)
    y2 = np.where(fall_to, y_fall, y2)
    h2 = np.where(fall_to, table.z_to + y_fall, h2)
    y1 = np.where(fall_from, y_fall, y1)
    h1 = np.where(fall_from, table.z_from + y_fall, h1)
    a1, t1, r1 = conduit_section(table, y1)
    a2, t2, r2 = conduit_section(table, y2)
    a_mid, t_mid, r_mid = conduit_section(table, 0.5 * (y1 + y2))
    wet_mid = a_mid > _TINY_AREA
    v = np.where(wet_mid, q_old / np.where(wet_mid, a_mid, 1.0), 0.0)
    full = (y1 >= table.rise) & (y2 >= table.rise)
    froude = np.abs(v) / np.maximum(_celerity(table, a_mid, t_mid, g), 1e-300)
    sigma = np.clip((1.0 - froude) / (1.0 - NETWORK_DAMPING_FROUDE), 0.0, 1.0)
    down_head = ((q_old > 0.0) & (h1 >= h2)) | ((q_old < 0.0) & (h2 >= h1))
    rho = np.where(~full & down_head, sigma, 1.0)
    a_up, r_up = np.where(q_old < 0.0, a2, a1), np.where(q_old < 0.0, r2, r1)
    a_wtd = a_up + (a_mid - a_up) * rho
    r_wtd = r_up + (r_mid - r_up) * rho
    length = table.length
    wet_r = r_wtd > 0.0
    dq1 = np.where(
        wet_r,
        dt * g * table.manning_n**2 * np.abs(v) / np.where(wet_r, r_wtd, 1.0) ** (4.0 / 3.0),
        0.0,
    )
    dq2 = dt * g * a_wtd * (h2 - h1) / length
    dq3 = 2.0 * v * (a_mid - state.area_mid) * sigma
    dq4 = dt * v * v * (a2 - a1) / length * sigma

    def speed(area: NDArray[np.float64]) -> NDArray[np.float64]:
        ok = area > _TINY_AREA
        return np.where(ok, np.abs(q_old) / np.where(ok, area, 1.0), 0.0)

    dq5 = dt / (2.0 * length) * (table.ke_in * speed(a1) + table.ke_out * speed(a2))
    q = (q_old - dq2 + dq3 + dq4) / (1.0 + dq1 + dq5)

    # No water at the end it would leave from.
    dry = NETWORK_DRY_DEPTH_M
    q = np.where(((q > 0.0) & (y1 <= dry)) | ((q < 0.0) & (y2 <= dry)), 0.0, q)
    q = np.where(table.flap & (q < 0.0), 0.0, q)

    # Normal flow limit, in whichever direction the conduit runs downhill.
    forward = q > 0.0
    up_y, dn_y = np.where(forward, y1, y2), np.where(forward, y2, y1)
    up_a, up_t, up_r = (
        np.where(forward, a1, a2),
        np.where(forward, t1, t2),
        np.where(forward, r1, r2),
    )
    drop = np.where(forward, table.z_from - table.z_to, table.z_to - table.z_from)
    ok_up = up_a > _TINY_AREA
    up_froude = np.where(
        ok_up,
        np.abs(q)
        / np.where(ok_up, up_a, 1.0)
        / np.maximum(_celerity(table, up_a, up_t, g), 1e-300),
        0.0,
    )
    check = (
        (drop > 0.0) & ~full & ((up_y < dn_y) | ((up_y > dry) & (dn_y > dry) & (up_froude >= 1.0)))
    )
    q_normal = (
        up_a * up_r ** (2.0 / 3.0) * np.sqrt(np.maximum(drop, 0.0) / length) / table.manning_n
    )
    q = np.where(check, np.sign(q) * np.minimum(np.abs(q), q_normal), q)
    return q, a_mid


def network_step(
    table: NetworkTable,
    state: NetworkState,
    dt: float,
    lateral: NDArray[np.float64] | None = None,
    stage: NDArray[np.float64] | None = None,
    *,
    street: Street | None = None,
    g: float = GRAVITY_G,
) -> tuple[NetworkState, StepVolumes]:
    """One step of ``dt`` seconds with ``lateral`` inflow [m^3/s] per node.

    Conduit flows come from the heads at the step's start; a storage node gives at most
    ``NETWORK_HELD_FRACTION`` of its water and this step's inflow, so a node whose
    conduits would take more has all of them scaled down alike. Water above a node's rim
    floods out of it. An outfall passes on whatever its conduit brings.

    With a ``street``, inlets take water from it (``street_inflow``), a node floods onto
    its cell above the street's level over it (``street_exchange``), and a cell outfall passes its water onto its
    cell and stands at the cell's level; it gives the network at most
    ``NETWORK_HELD_FRACTION`` of its cell's water above its invert. ``stage`` is then
    ignored for cell outfalls.
    """
    n = table.n_nodes
    inflow = np.zeros(n, dtype=F64) if lateral is None else np.asarray(lateral, F64)
    if np.any(inflow < 0.0):
        raise ValueError("lateral inflow must not be negative")
    taken_in = (
        np.zeros(n, dtype=F64) if street is None else street_inflow(table, state, street, dt, g=g)
    )
    q, a_mid = conduit_flow(table, state, dt, g=g)

    # Scale the outflows of a node that would give more than it holds.
    leaving_from = np.maximum(q, 0.0)
    leaving_to = np.maximum(-q, 0.0)
    leaving = np.bincount(table.node_from, weights=leaving_from, minlength=n) + np.bincount(
        table.node_to, weights=leaving_to, minlength=n
    )
    allowed = NETWORK_HELD_FRACTION * (state.volume / dt + inflow + taken_in / dt)
    if street is not None:
        cell = table.cell
        water = street.area[cell] * np.maximum(
            street.depth[cell] - np.maximum(table.invert - table.bed, 0.0), 0.0
        )
        allowed = np.where(table.cell_outfall, NETWORK_HELD_FRACTION * water / dt, allowed)
    limits = table.storage | (table.cell_outfall & (street is not None))
    over = limits & (leaving > allowed)
    scale = np.where(over, allowed / np.where(over, leaving, 1.0), 1.0)
    q = np.where(q > 0.0, q * scale[table.node_from], q * scale[table.node_to])

    net = (
        inflow
        + np.bincount(table.node_to, weights=q, minlength=n)
        - np.bincount(table.node_from, weights=q, minlength=n)
    )
    volume = np.where(table.storage, state.volume + dt * net, 0.0)
    exchanged = street_exchange(table, volume, taken_in, street)
    volume = volume - exchanged
    flooded = np.maximum(exchanged, 0.0)
    passed = np.where(table.storage, 0.0, dt * net)
    if street is None:
        surface = np.zeros(n, dtype=F64)
        outfall = passed
        street_depth = None
        levels = stage
    else:
        onto = table.cell_outfall
        surface = np.where(onto, passed, exchanged)
        outfall = np.where(onto, 0.0, passed)
        street_depth = street.depth + np.bincount(
            table.cell, weights=surface, minlength=street.depth.size
        ) / np.where(street.area > 0.0, street.area, 1.0)
        base = np.where(onto, -np.inf, table.stage) if stage is None else np.asarray(stage, F64)
        levels = np.where(onto, table.bed + street_depth[table.cell], base)
    fall = fall_depth(table, q, g=g)
    depth = node_depth(table, volume, state.depth) + outfall_depth(table, q, fall, levels)
    new = NetworkState(volume, depth, q, a_mid, fall)
    moved = StepVolumes(
        inflow * dt,
        flooded,
        outfall,
        np.maximum(-surface, 0.0),
        np.maximum(surface, 0.0) if street is not None else flooded,
        street_depth,
    )
    return new, moved


def network_dt_bound(table: NetworkTable, state: NetworkState, *, g: float = GRAVITY_G) -> float:
    """The longest step the network takes: ``NETWORK_CFL`` of the time a wave and the
    flow take to cross the shortest-lived conduit. Infinite with no conduits."""
    if table.n_conduits == 0:
        return float("inf")
    y1, y2 = _end_depths(table, table.invert + state.depth)
    area, top, _ = conduit_section(table, 0.5 * (y1 + y2))
    # An empty conduit still carries the first wave at the speed of a shallow film.
    film = conduit_section(table, np.full_like(y1, NETWORK_DRY_DEPTH_M))
    area = np.maximum(area, film[0])
    top = np.where(area > film[0], top, film[1])
    speed = np.abs(state.flow) / area + _celerity(table, area, top, g)
    return float(NETWORK_CFL * np.min(table.length / speed))


# ── Device words ──────────────────────────────────────────────────────────────

# Static words per conduit for the kernels (NC_WORDS in the shaders): its two nodes,
# flags, then floats. Heights are relative to the conduit's ``from`` node's invert.
NC_WORDS = 16
# Static words per node (NN_WORDS): flags, shaft area, full depth, the volume it holds
# at its rim, its stage above its invert (a cell outfall: its cell's bed above its
# invert), the index of the cell it shares water with in ``NetworkWords.cells`` (all
# ones for a free or stage outfall), its invert above its cell's bed, the inlet's
# perimeter and area, its mesh cell.
NN_WORDS = 10
# Per conduit: flow, middle flow area, free-fall depth, and this step's flow before the
# nodes scale it (NQ_WORDS).
NQ_WORDS = 4
# Per node: volume (hi, lo), depth (NV_WORDS).
NV_WORDS = 3
# Per node since the start: lateral inflow, returned onto the street, out through the
# outfall, taken from the street and seconds spent flooding, each a compensated pair,
# then the largest depth and when it first flooded (NT_WORDS; NOT_FLOODED before).
NT_WORDS = 12
NOT_FLOODED = -1.0
# After every node's words, each conduit's largest flow and fill (NP_WORDS).
NP_WORDS = 2
# Per node and step: what its inlet took from the street, and the net onto it (NX_WORDS).
NX_WORDS = 2
NC_BOX = 1
NC_FLAP = 2
NN_OUTFALL = 1
NN_STAGED = 2
NN_CELL = 4
NN_OPEN = 8
NO_CELL = 0xFFFFFFFF
# The columns of a run's network volumes per snapshot [m^3]: held in the network, put
# into it from outside the model, taken from the street, returned onto it, gone out of
# the model through outfalls.
NETWORK_VOLUME_COLUMNS = ("held", "inflow", "taken", "returned", "outfall")


@dataclass(frozen=True)
class NetworkWords:
    """A network laid out for the kernels.

    ``ptr``/``entries`` list each node's conduit ends in conduit order: entry
    ``2 * c + side``, ``side`` 0 where the node is the conduit's ``from`` node and 1 where
    it is its ``to`` node. ``cells`` are the mesh cells nodes share water with (every
    manhole's and cell outfall's), and ``cell_ptr``/``cell_entries`` each one's nodes in
    node order.
    """

    conduits: NDArray[np.uint32]
    nodes: NDArray[np.uint32]
    ptr: NDArray[np.uint32]
    entries: NDArray[np.uint32]
    cells: NDArray[np.uint32]
    cell_ptr: NDArray[np.uint32]
    cell_entries: NDArray[np.uint32]

    def packed(self) -> tuple[NDArray[np.uint32], tuple[int, ...]]:
        """Every section in one buffer, and the offsets of all but the first: nodes,
        ptr, entries, cells, cell_ptr, cell_entries."""
        parts = [
            self.conduits,
            self.nodes,
            self.ptr,
            self.entries,
            self.cells,
            self.cell_ptr,
            self.cell_entries,
        ]
        offsets = np.cumsum([part.size for part in parts])[:-1]
        return np.concatenate(parts).astype(np.uint32), tuple(int(o) for o in offsets)


def _f32_words(values: NDArray[np.float64]) -> NDArray[np.uint32]:
    return np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)


def network_words(table: NetworkTable, *, g: float = GRAVITY_G) -> NetworkWords:
    """The static words of a network, in float32 where they are floats."""
    nc, nn = table.n_conduits, table.n_nodes
    conduits = np.zeros((nc, NC_WORDS), dtype=np.uint32)
    conduits[:, 0] = table.node_from
    conduits[:, 1] = table.node_to
    conduits[:, 2] = np.where(table.shape == SHAPE_BOX, NC_BOX, 0) | np.where(
        table.flap, NC_FLAP, 0
    )
    inv_from = table.invert[table.node_from]
    inv_to = table.invert[table.node_to]
    floats = np.column_stack(
        [
            table.rise,
            table.width,
            table.length,
            g * table.manning_n**2,
            table.ke_in,
            table.ke_out,
            table.z_from - inv_from,
            table.z_to - inv_to,
            inv_to - inv_from,
            (table.z_from - table.z_to) / table.length,
            NETWORK_SLOT_FRACTION * table.width,
            table.manning_n,
            _conveyance_depth_cap(table),
        ]
    )
    conduits[:, 3:] = _f32_words(floats)

    nodes = np.zeros((nn, NN_WORDS), dtype=np.uint32)
    outfall = table.kind == NODE_OUTFALL
    staged = outfall & (table.outfall != OUTFALL_FREE)
    onto = table.cell_outfall
    nodes[:, 0] = (
        np.where(outfall, NN_OUTFALL, 0)
        | np.where(staged, NN_STAGED, 0)
        | np.where(onto, NN_CELL, 0)
        | np.where(table.open, NN_OPEN, 0)
    )
    brim = node_volume(table, table.full_depth)
    stage = np.where(table.outfall == OUTFALL_STAGE, table.stage - table.invert, 0.0)
    stage = np.where(onto, table.bed - table.invert, stage)
    nodes[:, 1:5] = _f32_words(np.column_stack([table.area, table.full_depth, brim, stage]))
    shares = table.storage | onto
    cells, where = np.unique(table.cell[shares], return_inverse=True)
    index = np.full(nn, NO_CELL, dtype=np.uint32)
    index[shares] = where.astype(np.uint32)
    nodes[:, 5] = index
    nodes[:, 6:9] = _f32_words(
        np.column_stack([table.invert - table.bed, table.inlet_perimeter, table.inlet_area])
    )
    nodes[:, 9] = table.cell.astype(np.uint32)
    sharing = np.flatnonzero(shares)
    # Stable: each cell's nodes stay in node order.
    by_cell = sharing[np.argsort(where, kind="stable")]
    cell_ptr = np.r_[0, np.cumsum(np.bincount(where, minlength=cells.size))]

    owner = np.r_[table.node_from, table.node_to]
    entry = np.r_[2 * np.arange(nc), 2 * np.arange(nc) + 1]
    order = np.lexsort((entry, owner))
    ptr = np.r_[0, np.cumsum(np.bincount(owner, minlength=nn))]
    return NetworkWords(
        conduits.ravel(),
        nodes.ravel(),
        ptr.astype(np.uint32),
        entry[order].astype(np.uint32),
        cells.astype(np.uint32),
        cell_ptr.astype(np.uint32),
        by_cell.astype(np.uint32),
    )


def state_words(state: NetworkState) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """A state as the kernels hold it: per conduit (flow, middle area, fall, flow), per node
    (volume hi, volume lo, depth)."""
    hi = state.volume.astype(np.float32)
    lo = (state.volume - hi.astype(np.float64)).astype(np.float32)
    conduits = np.column_stack([state.flow, state.area_mid, state.fall, state.flow])
    conduits = conduits.astype(np.float32)
    nodes = np.column_stack([hi, lo, state.depth.astype(np.float32)])
    return np.ascontiguousarray(conduits.ravel()), np.ascontiguousarray(nodes.ravel())


def empty_network() -> NetworkTable:
    none_i = np.empty(0, dtype=np.int64)
    none_f = np.empty(0, dtype=F64)
    return NetworkTable(
        node=none_i,
        kind=none_i,
        cell=none_i,
        bed=none_f,
        invert=none_f,
        rim=none_f,
        area=none_f,
        inlet_perimeter=none_f,
        inlet_area=none_f,
        outfall=none_i,
        stage=none_f,
        conduit=none_i,
        node_from=none_i,
        node_to=none_i,
        length=none_f,
        shape=none_i,
        rise=none_f,
        width=none_f,
        z_from=none_f,
        z_to=none_f,
        manning_n=none_f,
        ke_in=none_f,
        ke_out=none_f,
        flap=np.empty(0, dtype=bool),
    )


__all__ = [
    "CONDUITS_SUFFIX",
    "NC_WORDS",
    "NETWORK_VOLUME_COLUMNS",
    "NN_CELL",
    "NN_OPEN",
    "NN_WORDS",
    "NODES_SUFFIX",
    "NODE_MANHOLE",
    "NODE_OUTFALL",
    "NOT_FLOODED",
    "NO_CELL",
    "NP_WORDS",
    "NQ_WORDS",
    "NT_WORDS",
    "NV_WORDS",
    "NX_WORDS",
    "OUTFALL_CELL",
    "OUTFALL_FREE",
    "OUTFALL_STAGE",
    "NetworkReport",
    "NetworkState",
    "NetworkTable",
    "NetworkWords",
    "StepVolumes",
    "Street",
    "conduit_flow",
    "conduit_section",
    "critical_depth",
    "empty_network",
    "fall_depth",
    "initial_state",
    "lengthened",
    "network_dt_bound",
    "network_sidecars",
    "network_step",
    "network_words",
    "node_depth",
    "node_surface",
    "node_volume",
    "normal_depth",
    "outfall_depth",
    "read_network",
    "state_words",
    "street_exchange",
    "street_inflow",
    "street_over",
]
