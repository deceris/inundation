# pyright: reportPrivateUsage=false, reportAttributeAccessIssue=false
"""Cost of the drainage network kernels per step of the resident solver.

A probe, not a gate: see ``docs/implementation/49-drainage-network/``. Uniform rain on a
mesh for ``--t-end`` seconds, once without a network and once with a synthetic one of
about ``--nodes`` manholes. The network is a grid of manholes around the mesh's centre,
``--spacing`` metres apart, each on the cell nearest its point. Each row drains west
into a trunk along the westmost column, which drains south to one free outfall. Pipes
are sized for ``--design-inflow`` into every manhole, and inverts lie 2 m under the
bed, so some pipes run uphill and surcharge. Every manhole has a street inlet
(``--inlet-perimeter``, ``--inlet-area``), so the rain drains into the network and
floods back where it surcharges: the two runs move different water, and the cost to
compare is per step.

Run::

    just benchmark-network-cost --mesh ../klodzko-mesh.parquet \\
        --cache-dir .tmp/klodzko-lts-probe/geometry-cache
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..links import SHAPE_CIRCULAR
from ..network import NODE_MANHOLE, NODE_OUTFALL, OUTFALL_FREE, NetworkTable, empty_network
from ..tuning import NETWORK_MANNING_N_DEFAULT, NETWORK_NODE_AREA_M2
from ..workflow import SWEWorkflow, WorkflowConfig

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ..mesh.geometry import MeshGeometry

_MOLTENVK = Path("/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json")
if _MOLTENVK.exists():
    os.environ.setdefault("VK_ICD_FILENAMES", str(_MOLTENVK))

RAIN_MM_H = 50.0
DT_MAX = 2.0
DT_INIT = 0.1
COVER_M = 2.0
DESIGN_SLOPE = 0.005
DESIGN_MARGIN = 1.25
MIN_DIAMETER_M = 0.3
MAX_DIAMETER_M = 2.0


def _nearest_cells(geom: MeshGeometry, points: NDArray[np.float64]) -> NDArray[np.int64]:
    """The cell whose centroid is nearest each world point, among cells with area."""
    valid = np.flatnonzero(geom.area > 1e-6)
    centre = geom.centroid[valid].astype(np.float64) + geom.origin
    cells = np.empty(points.shape[0], dtype=np.int64)
    for start in range(0, points.shape[0], 16):
        chunk = points[start : start + 16]
        dx = centre[None, :, 0] - chunk[:, None, 0]
        dy = centre[None, :, 1] - chunk[:, None, 1]
        cells[start : start + 16] = valid[np.argmin(dx * dx + dy * dy, axis=1)]
    return cells


def synthetic_network(
    geom: MeshGeometry,
    nodes: int,
    spacing: float,
    design_inflow: float,
    inlet: tuple[float, float] = (0.0, 0.0),
) -> NetworkTable:
    """A grid tree of about ``nodes`` manholes and one outfall around the mesh's centre,
    every manhole with an ``inlet`` of (perimeter, area)."""
    side = max(round(math.sqrt(nodes)), 2)
    valid = geom.area > 1e-6
    centre = geom.centroid[valid].astype(np.float64) + geom.origin
    mid = 0.5 * (centre.min(axis=0) + centre.max(axis=0))
    offsets = (np.arange(side) - 0.5 * (side - 1)) * spacing
    # Rows run along y, columns along x.
    gx, gy = np.meshgrid(mid[0] + offsets, mid[1] + offsets)
    points = np.column_stack([gx.ravel(), gy.ravel()])
    outfall_point = np.array([[gx[0, 0], gy[0, 0] - spacing]])
    cells = _nearest_cells(geom, np.vstack([points, outfall_point]))
    n = side * side + 1
    outfall = n - 1

    def index(row: int, col: int) -> int:
        return row * side + col

    # Each row drains west to column 0; column 0 drains south to the outfall.
    pipes: list[tuple[int, int]] = []
    for row in range(side):
        for col in range(1, side):
            pipes.append((index(row, col), index(row, col - 1)))
    for row in range(1, side):
        pipes.append((index(row, 0), index(row - 1, 0)))
    pipes.append((index(0, 0), outfall))
    # Manholes draining through each node, itself included, counted from the far ends.
    count = np.ones(n, dtype=np.int64)
    count[outfall] = 0
    for row in range(side):
        for col in range(side - 1, 0, -1):
            count[index(row, col - 1)] += count[index(row, col)]
    for row in range(side - 1, 0, -1):
        count[index(row - 1, 0)] += count[index(row, 0)]

    bed = geom.zb[cells].astype(np.float64)
    where = np.vstack([points, outfall_point])
    length = np.array([float(np.hypot(*(where[a] - where[b]))) for a, b in pipes])
    design = DESIGN_MARGIN * design_inflow * count[[a for a, _ in pipes]].astype(np.float64)
    # Full-pipe Manning: Q = (1/n) (pi D^2 / 4) (D / 4)^(2/3) sqrt(S).
    diameter = (
        design
        * NETWORK_MANNING_N_DEFAULT
        * 4.0 ** (5.0 / 3.0)
        / (math.pi * math.sqrt(DESIGN_SLOPE))
    ) ** 0.375
    diameter = np.clip(diameter, MIN_DIAMETER_M, MAX_DIAMETER_M)
    largest_at = np.zeros(n)
    for (a, b), d in zip(pipes, diameter, strict=True):
        largest_at[a] = max(largest_at[a], d)
        largest_at[b] = max(largest_at[b], d)
    invert = bed - COVER_M - largest_at
    kind = np.full(n, NODE_MANHOLE, dtype=np.int64)
    kind[outfall] = NODE_OUTFALL
    start = np.array([a for a, _ in pipes], dtype=np.int64)
    end = np.array([b for _, b in pipes], dtype=np.int64)
    nc = len(pipes)
    return NetworkTable(
        node=np.arange(1, n + 1, dtype=np.int64),
        kind=kind,
        cell=cells,
        bed=bed,
        invert=invert,
        rim=bed,
        area=np.full(n, NETWORK_NODE_AREA_M2),
        inlet_perimeter=np.where(kind == NODE_MANHOLE, inlet[0], 0.0),
        inlet_area=np.where(kind == NODE_MANHOLE, inlet[1], 0.0),
        outfall=np.full(n, OUTFALL_FREE, dtype=np.int64),
        stage=np.zeros(n),
        conduit=np.arange(1, nc + 1, dtype=np.int64),
        node_from=start,
        node_to=end,
        length=length,
        shape=np.full(nc, SHAPE_CIRCULAR, dtype=np.int64),
        rise=diameter,
        width=diameter.copy(),
        z_from=invert[start],
        z_to=invert[end],
        manning_n=np.full(nc, NETWORK_MANNING_N_DEFAULT),
        ke_in=np.zeros(nc),
        ke_out=np.zeros(nc),
        flap=np.zeros(nc, dtype=bool),
    )


@dataclass
class Timing:
    label: str
    wall_s: float
    steps: int
    network_volume_m3: float = 0.0
    network_out_m3: float = 0.0
    network_taken_m3: float = 0.0
    network_returned_m3: float = 0.0

    @property
    def per_step_ms(self) -> float:
        return 1000.0 * self.wall_s / max(self.steps, 1)


def _run(wf: SWEWorkflow, t_end: float, rain: NDArray[np.float32], label: str) -> Timing:
    sv: Any = wf.solver
    before = int(sv.steps_total)
    t0 = time.perf_counter()
    sv.run(
        t_end=t_end,
        output_interval_s=60.0,
        dt_max=DT_MAX,
        dt_init=DT_INIT,
        cfl_interval=1,
        progress=False,
        source_rate=rain,
    )
    wall = time.perf_counter() - t0
    timing = Timing(label, wall, int(sv.steps_total) - before)
    if sv._n_conduits:
        readout = sv.download_network()
        timing.network_volume_m3 = float(readout.volume.sum())
        timing.network_out_m3 = float(readout.outfall.sum())
        timing.network_taken_m3 = float(readout.taken.sum())
        timing.network_returned_m3 = float(readout.returned.sum())
    return timing


def main() -> None:
    ap = argparse.ArgumentParser(description="Cost of the drainage network kernels.")
    ap.add_argument("--mesh", type=Path, required=True, help="mesh file")
    ap.add_argument("--cache-dir", type=Path, default=Path(".tmp/network-cost/geometry-cache"))
    ap.add_argument("--work", type=Path, default=Path(".tmp/network-cost"))
    ap.add_argument("--t-end", type=float, default=1800.0)
    ap.add_argument("--nodes", type=int, default=3000)
    ap.add_argument("--spacing", type=float, default=50.0)
    ap.add_argument("--design-inflow", type=float, default=0.005, help="m^3/s pipes are sized for")
    ap.add_argument("--node-inflow", type=float, default=0.0, help="m^3/s into every manhole")
    ap.add_argument("--inlet-perimeter", type=float, default=1.0, help="m, every manhole")
    ap.add_argument("--inlet-area", type=float, default=0.1, help="m^2, every manhole")
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args()

    work: Path = args.work
    work.mkdir(parents=True, exist_ok=True)
    wf = SWEWorkflow(
        WorkflowConfig(
            mesh_source=str(args.mesh),
            manning_n=0.035,
            output_interval_s=60.0,
            dt_max=DT_MAX,
            dt_init=DT_INIT,
            cfl_interval=1,
            progress=False,
            geometry_cache_dir=args.cache_dir,
            solver_impl="gpu_resident_batch",
        )
    )
    wf.prepare()
    geom = wf.geom
    if geom is None:
        raise RuntimeError("workflow not prepared")
    sv: Any = wf.solver
    rain_m_s = RAIN_MM_H / 1000.0 / 3600.0
    rain = np.where(geom.area > wf.config.area_tol, rain_m_s * geom.area, 0.0).astype(np.float32)
    table = synthetic_network(
        geom,
        args.nodes,
        args.spacing,
        args.design_inflow,
        (args.inlet_perimeter, args.inlet_area),
    )
    inflow = np.where(table.kind == NODE_MANHOLE, args.node_inflow, 0.0).astype(np.float32)
    print(
        f"cells {geom.N:,}  nodes {table.n_nodes:,}  conduits {table.n_conduits:,}  "
        f"diameters {table.rise.min():.2f}-{table.rise.max():.2f} m",
        flush=True,
    )

    results: list[Timing] = []
    _run(wf, 60.0, rain, "warm")
    for repeat in range(args.repeats):
        sv.set_network(empty_network())
        results.append(_run(wf, args.t_end, rain, f"baseline {repeat}"))
        sv.set_network(table)
        sv.set_network_inflow(inflow)
        results.append(_run(wf, args.t_end, rain, f"network {repeat}"))
    for t in results:
        print(
            f"{t.label:12s} wall {t.wall_s:7.2f} s  steps {t.steps:,}  "
            f"{t.per_step_ms:6.3f} ms/step  network held {t.network_volume_m3:8.0f} m3  "
            f"taken {t.network_taken_m3:8.0f} m3  returned {t.network_returned_m3:8.0f} m3  "
            f"out {t.network_out_m3:8.0f} m3",
            flush=True,
        )
    base = min(t.per_step_ms for t in results if t.label.startswith("baseline"))
    net = min(t.per_step_ms for t in results if t.label.startswith("network"))
    print(
        f"per step: baseline {base:.3f} ms, network {net:.3f} ms, {100 * (net / base - 1):+.1f} %"
    )
    (work / "results.json").write_text(
        json.dumps(
            {
                "cells": geom.N,
                "nodes": table.n_nodes,
                "conduits": table.n_conduits,
                "runs": [{**asdict(t), "per_step_ms": t.per_step_ms} for t in results],
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
