# pyright: reportPrivateUsage=false, reportUnknownMemberType=false
# (pytest.approx's stub is partially unresolved; see test_bench_dambreak_analytical.py)
"""The source kernel's dt bound on a cell that lies below its faces (needs Vulkan).

The bound takes the wave speed from the depth above each face, as the flux does
(docs/implementation/48-source-dt-bound/plan.md): still water in a pit, below the rim,
cannot leave and must not hold the step down, while a point source that fills a pit
over its rim in one step is still bounded before the next one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from inundation.tuning import GRAVITY_G

from ._fixtures import requires_vulkan

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from inundation.mesh.geometry import MeshGeometry

pytestmark = requires_vulkan

GRID = 24
CELL_M = 1.0
N_CELLS = GRID * GRID
PIT_CELL = N_CELLS // 2 + GRID // 2


def _grid_with_a_pit(pit_depth: float) -> MeshGeometry:
    """A flat closed square whose one cell lies ``pit_depth`` below the rest."""
    from inundation.mesh.geometry import build_geometry

    xs, ys = np.meshgrid(np.arange(GRID + 1) * CELL_M, np.arange(GRID + 1) * CELL_M)
    verts = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float32)
    row = GRID + 1
    faces = np.array(
        [
            [j * row + i, j * row + i + 1, (j + 1) * row + i + 1, (j + 1) * row + i]
            for j in range(GRID)
            for i in range(GRID)
        ],
        dtype=np.int32,
    )
    zb = np.zeros(N_CELLS, dtype=np.float32)
    zb[PIT_CELL] = -pit_depth
    return build_geometry(verts, faces, zb_from_file=zb)


@pytest.fixture(scope="module")
def spv() -> dict[str, bytes]:
    from inundation.workflow import _compile_solver_shaders

    return _compile_solver_shaders()


@pytest.fixture
def make_solver(spv: dict[str, bytes]) -> Callable[..., Any]:
    from inundation.vulkan.gpu_resident_batch import SWESolverGpuResidentBatch

    def _make(grid: MeshGeometry, h0: NDArray[np.float32]) -> Any:
        zeros = np.zeros(N_CELLS, dtype=np.float32)
        solver = SWESolverGpuResidentBatch(
            grid, spv, h0, zeros, zeros, np.full(N_CELLS, 0.03, dtype=np.float32)
        )
        solver.compensated = True
        solver.track_clamp = True
        return solver

    return _make


def test_still_water_below_the_rim_of_a_pit_does_not_hold_the_step_down(
    make_solver: Callable[..., Any],
) -> None:
    # 1.5 m of still water in a 2 m pit, and rain too light to wet the ground in the
    # time: no face of the pit has water above it, so no flux bounds dt. The bound
    # from the pit's full depth would be cfl * A / (2 c P) with c = sqrt(g * 1.5).
    depth, t_end, rain = 1.5, 60.0, 1e-7
    grid = _grid_with_a_pit(2.0)
    h0 = np.zeros(N_CELLS, dtype=np.float32)
    h0[PIT_CELL] = depth
    solver = make_solver(grid, h0)
    solver.run(
        t_end=t_end,
        output_interval_s=t_end,
        dt_max=1.0,
        dt_init=0.01,
        cfl_interval=1,
        progress=False,
        source_rate=np.full(N_CELLS, rain, dtype=np.float32),
    )
    full_depth_dt = solver._cfl * CELL_M / (2.0 * float(np.sqrt(GRAVITY_G * depth)) * 4.0)
    assert solver.steps_total < 0.25 * t_end / full_depth_dt
    # The film beside the pit may run into it; nothing else moves and nothing is lost.
    h = solver.download_h_precise()
    assert h[PIT_CELL] == pytest.approx(depth, abs=1e-4)
    volume = float((h * grid.area.astype(np.float64)).sum())
    assert volume == pytest.approx((depth + rain * t_end * N_CELLS) * CELL_M * CELL_M, rel=1e-6)


def test_a_point_source_that_fills_a_pit_over_its_rim_creates_no_clamp_mass(
    make_solver: Callable[..., Any],
) -> None:
    # While the water is below the rim nothing bounds dt, so one step of up to dt_max
    # can put the pit metres over its rim: the bound from that state must hold the next
    # step, or the cell would give away more than it has.
    q, t_end = 2.0, 20.0
    grid = _grid_with_a_pit(0.5)
    solver = make_solver(grid, np.zeros(N_CELLS, dtype=np.float32))
    src = np.zeros(N_CELLS, dtype=np.float32)
    src[PIT_CELL] = q
    solver.run(
        t_end=t_end,
        output_interval_s=t_end,
        dt_max=1.0,
        dt_init=0.01,
        cfl_interval=1,
        progress=False,
        source_rate=src,
    )
    assert float(solver.download_clamp_mass().astype(np.float64).sum()) == 0.0
    volume = float((solver.download_h_precise() * grid.area.astype(np.float64)).sum())
    assert volume == pytest.approx(q * CELL_M * CELL_M * t_end, rel=1e-6)
