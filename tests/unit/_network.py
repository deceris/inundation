# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportMissingImports=false, reportAttributeAccessIssue=false
"""Networks for the drainage-network tests, and the same networks run through SWMM.

A network here is built straight from its nodes and conduits, with no mesh: the cell
columns are placeholders. ``run_swmm`` writes the network as a SWMM input (EPA's
``epaswmm`` package, a test-only reference; tests that need it skip without it) and
returns SWMM's node depths and conduit flows at each report time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from inundation.links import SHAPE_BOX, SHAPE_CIRCULAR
from inundation.network import (
    NODE_MANHOLE,
    NODE_OUTFALL,
    OUTFALL_FREE,
    OUTFALL_STAGE,
    NetworkTable,
    initial_state,
    network_dt_bound,
    network_step,
)
from inundation.tuning import NETWORK_NODE_AREA_M2

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from numpy.typing import NDArray


@dataclass(frozen=True)
class Node:
    invert: float
    rim: float
    outfall: int | None = None
    stage: float = 0.0
    area: float = NETWORK_NODE_AREA_M2
    # A street inlet: weir perimeter [m] and orifice area [m^2].
    perimeter: float = 0.0
    opening: float = 0.0
    # The cell it sits on; None: a cell of its own, numbered as the node.
    cell: int | None = None


@dataclass(frozen=True)
class Pipe:
    start: int
    end: int
    length: float
    diameter: float = 0.5
    manning_n: float = 0.013
    offset_in: float = 0.0
    offset_out: float = 0.0
    ke_in: float = 0.0
    ke_out: float = 0.0
    flap: bool = False
    box_width: float | None = None


def network(nodes: list[Node], pipes: list[Pipe]) -> NetworkTable:
    def f(values: list[float]) -> NDArray[np.float64]:
        return np.array(values, dtype=np.float64)

    def i(values: list[int]) -> NDArray[np.int64]:
        return np.array(values, dtype=np.int64)

    n = len(nodes)
    invert = f([node.invert for node in nodes])
    box = [p.box_width is not None for p in pipes]
    return NetworkTable(
        node=i(list(range(1, n + 1))),
        kind=i([NODE_MANHOLE if node.outfall is None else NODE_OUTFALL for node in nodes]),
        cell=i([k if node.cell is None else node.cell for k, node in enumerate(nodes)]),
        bed=f([node.rim for node in nodes]),
        invert=invert,
        rim=f([node.rim for node in nodes]),
        area=f([node.area for node in nodes]),
        inlet_perimeter=f([node.perimeter for node in nodes]),
        inlet_area=f([node.opening for node in nodes]),
        outfall=i([OUTFALL_FREE if node.outfall is None else node.outfall for node in nodes]),
        stage=f([node.stage for node in nodes]),
        conduit=i(list(range(1, len(pipes) + 1))),
        node_from=i([p.start for p in pipes]),
        node_to=i([p.end for p in pipes]),
        length=f([p.length for p in pipes]),
        shape=i([SHAPE_BOX if b else SHAPE_CIRCULAR for b in box]),
        rise=f([p.diameter for p in pipes]),
        width=f([p.box_width if p.box_width is not None else p.diameter for p in pipes]),
        z_from=invert[[p.start for p in pipes]] + f([p.offset_in for p in pipes]),
        z_to=invert[[p.end for p in pipes]] + f([p.offset_out for p in pipes]),
        manning_n=f([p.manning_n for p in pipes]),
        ke_in=f([p.ke_in for p in pipes]),
        ke_out=f([p.ke_out for p in pipes]),
        flap=np.array([p.flap for p in pipes], dtype=bool),
    )


@dataclass(frozen=True)
class Run:
    """Node depths and conduit flows at each report time, and the run's volumes."""

    times: NDArray[np.float64]
    depth: NDArray[np.float64]
    flow: NDArray[np.float64]
    inflow: float = 0.0
    flooded: float = 0.0
    outfall: float = 0.0
    stored: float = 0.0
    stored0: float = 0.0


def run_reference(
    table: NetworkTable,
    inflow: Callable[[float], NDArray[np.float64]],
    t_end: float,
    report: float,
    *,
    dt_max: float = 1.0,
    depth0: NDArray[np.float64] | None = None,
) -> Run:
    """The float64 reference from ``depth0`` (default empty), stepping at its own bound (at most ``dt_max``)
    and landing on every report time. ``inflow(t)`` is the lateral inflow per node."""
    state = initial_state(table, depth0)
    stored0 = float(state.volume.sum())
    times, depth, flow = [0.0], [state.depth.copy()], [state.flow.copy()]
    t, total_in, total_flood, total_out = 0.0, 0.0, 0.0, 0.0
    next_report = report
    while next_report <= t_end + 1e-9:
        dt = min(dt_max, network_dt_bound(table, state), next_report - t)
        state, moved = network_step(table, state, dt, inflow(t + 0.5 * dt))
        total_in += float(moved.inflow.sum())
        total_flood += float(moved.flooded.sum())
        total_out += float(moved.outfall.sum())
        t += dt
        if t >= next_report - 1e-9:
            t = next_report
            times.append(t)
            depth.append(state.depth.copy())
            flow.append(state.flow.copy())
            next_report += report
    return Run(
        np.array(times),
        np.array(depth),
        np.array(flow),
        total_in,
        total_flood,
        total_out,
        float(state.volume.sum()),
        stored0,
    )


def _clock(seconds: float) -> str:
    s = round(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def swmm_input(
    table: NetworkTable,
    hydrographs: dict[int, list[tuple[float, float]]],
    t_end: float,
    report: float,
    *,
    routing_step: float = 0.5,
    surcharge: str = "SLOT",
    depth0: NDArray[np.float64] | None = None,
) -> str:
    """The network as a SWMM input in metres; ``hydrographs`` maps a node index to its
    lateral inflow as (seconds, m^3/s) points."""
    name = [f"N{k}" for k in range(table.n_nodes)]
    lines = [
        "[TITLE]",
        "drainage-network reference",
        "",
        "[OPTIONS]",
        "FLOW_UNITS CMS",
        "INFILTRATION HORTON",
        "FLOW_ROUTING DYNWAVE",
        "START_DATE 01/01/2026",
        "START_TIME 00:00:00",
        "REPORT_START_DATE 01/01/2026",
        "REPORT_START_TIME 00:00:00",
        "END_DATE 01/01/2026",
        f"END_TIME {_clock(t_end)}",
        f"REPORT_STEP {_clock(report)}",
        "WET_STEP 00:01:00",
        "DRY_STEP 00:01:00",
        f"ROUTING_STEP {routing_step}",
        "VARIABLE_STEP 0",
        "LENGTHENING_STEP 0",
        f"MIN_SURFAREA {NETWORK_NODE_AREA_M2}",
        "INERTIAL_DAMPING PARTIAL",
        "NORMAL_FLOW_LIMITED BOTH",
        "FORCE_MAIN_EQUATION H-W",
        f"SURCHARGE_METHOD {surcharge}",
        "ALLOW_PONDING NO",
        "SKIP_STEADY_STATE NO",
        "MAX_TRIALS 8",
        "HEAD_TOLERANCE 0.0015",
        "THREADS 1",
        "",
        "[JUNCTIONS]",
    ]
    for k in range(table.n_nodes):
        if table.kind[k] != NODE_OUTFALL:
            y0 = 0.0 if depth0 is None else float(depth0[k])
            lines.append(f"{name[k]} {table.invert[k]:.6f} {table.full_depth[k]:.6f} {y0:.6f} 0 0")
    lines += ["", "[OUTFALLS]"]
    for k in range(table.n_nodes):
        if table.kind[k] == NODE_OUTFALL:
            if table.outfall[k] == OUTFALL_STAGE:
                lines.append(f"{name[k]} {table.invert[k]:.6f} FIXED {table.stage[k]:.6f} NO")
            else:
                lines.append(f"{name[k]} {table.invert[k]:.6f} FREE NO")
    lines += ["", "[CONDUITS]"]
    for c in range(table.n_conduits):
        a, b = int(table.node_from[c]), int(table.node_to[c])
        lines.append(
            f"C{c} {name[a]} {name[b]} {table.length[c]:.6f} {table.manning_n[c]:.6f} "
            f"{table.z_from[c] - table.invert[a]:.6f} {table.z_to[c] - table.invert[b]:.6f} 0 0"
        )
    lines += ["", "[XSECTIONS]"]
    for c in range(table.n_conduits):
        if table.shape[c] == SHAPE_BOX:
            lines.append(f"C{c} RECT_CLOSED {table.rise[c]:.6f} {table.width[c]:.6f} 0 0 1")
        else:
            lines.append(f"C{c} CIRCULAR {table.rise[c]:.6f} 0 0 0 1")
    lines += ["", "[LOSSES]"]
    for c in range(table.n_conduits):
        flap = "YES" if table.flap[c] else "NO"
        lines.append(f"C{c} {table.ke_in[c]:.6f} {table.ke_out[c]:.6f} 0 {flap} 0")
    lines += ["", "[INFLOWS]"]
    for k in hydrographs:
        lines.append(f"{name[k]} FLOW TS{k} FLOW 1.0 1.0")
    lines += ["", "[TIMESERIES]"]
    for k, points in hydrographs.items():
        lines += [f"TS{k} {_clock(t)} {q:.9f}" for t, q in points]
    lines += [
        "",
        "[REPORT]",
        "SUBCATCHMENTS NONE",
        "NODES ALL",
        "LINKS ALL",
        "",
    ]
    return "\n".join(lines)


def hydrograph(
    points: list[tuple[float, float]], n_nodes: int, node: int
) -> Callable[[float], NDArray[np.float64]]:
    """Lateral inflow per node at a time, linear between ``points`` as SWMM's series are."""
    times = np.array([t for t, _ in points])
    flows = np.array([q for _, q in points])

    def at(t: float) -> NDArray[np.float64]:
        q = np.zeros(n_nodes)
        q[node] = float(np.interp(t, times, flows))
        return q

    return at


def run_swmm(table: NetworkTable, text: str, work: Path, report: float, t_end: float) -> Run:
    """Run a SWMM input and read node depths and conduit flows at each report time."""
    from epaswmm import solver as swmm

    work.mkdir(parents=True, exist_ok=True)
    inp = work / "network.inp"
    inp.write_text(text, encoding="utf-8")
    node_names = [f"N{k}" for k in range(table.n_nodes)]
    sim = swmm.Solver(str(inp), str(work / "network.rpt"), str(work / "network.out"))
    sim.stride_step = round(report)
    sim.initialize()
    node_index = [sim.get_object_index(swmm.SWMMObjects.NODE, name) for name in node_names]
    link_index = [
        sim.get_object_index(swmm.SWMMObjects.LINK, f"C{c}") for c in range(table.n_conduits)
    ]

    def node_depths() -> NDArray[np.float64]:
        prop = swmm.SWMMNodeProperties.DEPTH
        return np.array([sim.get_value(swmm.SWMMObjects.NODE, prop, k) for k in node_index])

    def link_flows() -> NDArray[np.float64]:
        prop = swmm.SWMMLinkProperties.FLOW
        return np.array([sim.get_value(swmm.SWMMObjects.LINK, prop, c) for c in link_index])

    times, depth, flow = [0.0], [node_depths()], [link_flows()]
    for k in range(1, round(t_end / report) + 1):
        sim.step()
        times.append(k * report)
        depth.append(node_depths())
        flow.append(link_flows())
    sim.finalize()
    return Run(np.array(times), np.array(depth), np.array(flow))
