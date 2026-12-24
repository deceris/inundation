"""Water drawn in by a rising stage over a sill, with linear reconstruction (needs Vulkan).

A basin whose bed drops 1.4 m in the first 25 m inside its open edge fills from a
stage that rises 0.68 m in 1200 s. If the edge holds the stage's depth for
inflowing water, it gives that water its velocity head on top of the stage. Over
the sill, with MUSCL, nothing takes that energy out, and the inflow speeds up
without bound: past 10 m/s within 1200 s, with levels at the edge a metre off the
stage.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from inundation.bench.common import build_channel_mesh, write_mesh_parquet
from inundation.workflow import OpenBoundary, SimulationPhase, Stage, SWEWorkflow, WorkflowConfig

from ._fixtures import requires_vulkan

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

pytestmark = requires_vulkan

WIDTH_M = 400.0
LENGTH_M = 1000.0
DX_M = 5.0
LOW_M = 0.176
RATE_M_S = 5.7e-4
DURATION_S = 1200.0


def _sill(distance_m: NDArray[np.float64]) -> NDArray[np.float64]:
    """Bed [m] by distance from the open edge: -1.1 at it, -2.5 at 25 m, -4 at 1 km."""
    deep = -2.5 - 1.5 * np.minimum((distance_m - 25.0) / 975.0, 1.0)
    return np.where(distance_m < 25.0, -1.1 - 1.4 * distance_m / 25.0, deep)


def _basin(path: Path) -> NDArray[np.float32]:
    """Write the basin's mesh, triangles with alternating diagonals; return its bed."""
    nx, ny = int(WIDTH_M / DX_M), int(LENGTH_M / DX_M)
    verts, quads = build_channel_mesh(nx, ny, WIDTH_M, LENGTH_M)
    triangles: list[list[int]] = []
    for k, (a, b, c, d) in enumerate(quads.tolist()):
        if (k % nx + k // nx) % 2 == 0:
            triangles += [[a, b, c], [a, c, d]]
        else:
            triangles += [[a, b, d], [b, c, d]]
    faces = np.asarray(triangles, dtype=np.int32)
    bed = _sill(LENGTH_M - verts[faces].mean(axis=1)[:, 1].astype(np.float64)).astype(np.float32)
    write_mesh_parquet(path, verts, faces, bed)
    return bed


def test_a_rising_stage_draws_water_in_over_a_sill_and_stays_stable(tmp_path: Path) -> None:
    path = tmp_path / "basin.parquet"
    depth = (LOW_M - _basin(path)).astype(np.float32)
    zeros = np.zeros_like(depth)
    workflow = SWEWorkflow(
        WorkflowConfig(
            mesh_source=str(path),
            manning_n=0.025,
            reconstruction="muscl",
            output_interval_s=60.0,
            dt_max=5.0,
            cfl_interval=1,
            progress=False,
            capture_momentum_snapshots=True,
            initial_state_source={"h": depth, "hu": zeros, "hv": zeros},
            initial_state_order="original",
            open_boundaries=[OpenBoundary("sea", [(0.0, LENGTH_M), (WIDTH_M, LENGTH_M)], 1.25)],
        )
    )
    workflow.prepare()
    high = LOW_M + RATE_M_S * DURATION_S
    result = workflow.run([SimulationPhase(DURATION_S, [], {"sea": Stage(LOW_M, high)})])
    assert workflow.geom is not None and result.hu_snapshots is not None
    assert result.hv_snapshots is not None
    edge = workflow.geom.world_centroid[:, 1] > LENGTH_M - 3.0 * DX_M
    for h, hu, hv in zip(result.snapshots, result.hu_snapshots, result.hv_snapshots, strict=True):
        speed = np.hypot(hu, hv) / np.maximum(h, 0.01)
        # Filling the basin at this rate takes about 0.6 m/s at the sill.
        assert float(speed.max()) < 1.5
    levels = (result.h_final + workflow.geom.zb)[edge]
    # Inflowing water stands below the stage by its velocity head, a few cm here.
    assert float(np.abs(levels - high).max()) < 0.05
