# pyright: reportPrivateUsage=false, reportUnknownMemberType=false
"""The long-cell pass of the GPU-resident solver (needs Vulkan).

A cell with more edges than ``LONG_CELL_EDGES`` takes its fluxes from a buffer that
``LONG_GATHER_GLSL`` fills, in the order the update kernel would have walked them. The
result must be the one the update gives when it walks the row itself, bit for bit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from inundation.tuning import LONG_CELL_EDGES

from ._fixtures import requires_vulkan
from ._valley import MANNING, run, state

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from inundation.mesh.geometry import MeshGeometry

pytestmark = requires_vulkan

SIDES = 24  # edges of the middle cell, a building's footprint
RINGS = 3  # rings of quadrilaterals around it
RING_M = 5.0
ROOF_M = 5.0


def courtyard(roof_m: float) -> MeshGeometry:
    """A ``SIDES``-sided cell, its bed ``roof_m`` up, inside ``RINGS`` rings of quads."""
    from inundation.mesh.geometry import build_geometry

    angle = 2.0 * np.pi * np.arange(SIDES) / SIDES
    radius = RING_M * np.arange(1, RINGS + 2)
    verts = np.concatenate(
        [np.column_stack([r * np.cos(angle), r * np.sin(angle)]) for r in radius]
    ).astype(np.float32)

    def vid(ring: int, i: int) -> int:
        return ring * SIDES + i % SIDES

    faces = [[vid(0, i) for i in range(SIDES)]]
    faces += [
        [vid(ring, i), vid(ring + 1, i), vid(ring + 1, i + 1), vid(ring, i + 1)]
        for ring in range(RINGS)
        for i in range(SIDES)
    ]
    offsets = np.cumsum([0, *(len(face) for face in faces)]).astype(np.int32)
    flat = np.concatenate([np.asarray(face, dtype=np.int32) for face in faces])
    zb = np.zeros(len(faces), dtype=np.float32)
    zb[0] = roof_m
    return build_geometry(verts, flat, face_offsets=offsets, zb_from_file=zb)


@pytest.fixture(scope="module")
def spv() -> dict[str, bytes]:
    from inundation.workflow import _compile_solver_shaders

    return _compile_solver_shaders()


def _solver(
    grid: MeshGeometry, spv: dict[str, bytes], h0: NDArray[np.float32], **kwargs: Any
) -> Any:
    from inundation.vulkan.gpu_resident_batch import SWESolverGpuResidentBatch

    zeros = np.zeros(grid.N, dtype=np.float32)
    solver = SWESolverGpuResidentBatch(
        grid, spv, h0, zeros, zeros, np.full(grid.N, MANNING, np.float32), **kwargs
    )
    # The fused kernel has no long-cell pass (test_gpu_fused.py covers it).
    solver.fused = False
    return solver


def _east_half(grid: MeshGeometry, depth: float) -> NDArray[np.float32]:
    """Water in the eastern half of the rings; the middle cell is cell 0."""
    h0 = np.where(grid.centroid[:, 0] > grid.centroid[0, 0], depth, 0.0).astype(np.float32)
    h0[0] = 0.0
    return h0


def _pond_on_top(grid: MeshGeometry, depth: float) -> NDArray[np.float32]:
    h0 = np.zeros(grid.N, dtype=np.float32)
    h0[0] = depth
    return h0


# name -> (bed of the middle cell, initial depth, rain on every cell [m/s], seconds)
CASES: dict[str, tuple[float, Callable[[MeshGeometry], NDArray[np.float32]], float, float]] = {
    # A dry roof with wet and dry cells around it: the dry-cell test of every entry.
    "dry_roof": (ROOF_M, lambda g: _east_half(g, 0.5), 0.0, 30.0),
    # The same on flat ground: the long cell wets from one side and fills.
    "flat_wetting": (0.0, lambda g: _east_half(g, 0.5), 0.0, 30.0),
    # Water on the roof runs off through every edge at once.
    "roof_pond": (ROOF_M, lambda g: _pond_on_top(g, 0.3), 0.0, 20.0),
    # Rain on every cell, the roof included.
    "rain": (ROOF_M, lambda g: np.zeros(g.N, dtype=np.float32), 1e-3, 40.0),
}


def _bits(arrays: list[NDArray[np.float32]]) -> list[NDArray[np.uint32]]:
    return [np.ascontiguousarray(a).view(np.uint32) for a in arrays]


def test_the_middle_cell_is_the_only_long_one(spv: dict[str, bytes]) -> None:
    grid = courtyard(ROOF_M)
    assert SIDES > LONG_CELL_EDGES
    on = _solver(grid, spv, np.zeros(grid.N, dtype=np.float32))
    off = _solver(grid, spv, np.zeros(grid.N, dtype=np.float32), long_cell_edges=0)
    assert on._n_long == SIDES
    assert off._n_long == 0


@pytest.mark.parametrize("muscl", [False, True])
@pytest.mark.parametrize("case", list(CASES))
def test_long_cell_pass_changes_no_bit(case: str, muscl: bool, spv: dict[str, bytes]) -> None:
    roof_m, initial, rain, t_end = CASES[case]
    grid = courtyard(roof_m)
    h0 = initial(grid)
    source = np.full(grid.N, rain, dtype=np.float32) if rain else None

    on = _solver(grid, spv, h0, muscl=muscl)
    off = _solver(grid, spv, h0, muscl=muscl, long_cell_edges=0)
    snaps_on = run(on, t_end, source_rate=source)
    snaps_off = run(off, t_end, source_rate=source)

    assert on._n_long == SIDES and off._n_long == 0
    assert on.steps_total == off.steps_total
    assert on.steps_total > 20
    for x, y in zip(_bits([*snaps_on, *state(on)]), _bits([*snaps_off, *state(off)]), strict=True):
        np.testing.assert_array_equal(x, y)


def test_long_values_cover_one_cell_where_no_cell_is_long(spv: dict[str, bytes]) -> None:
    # Metal runs the update's long branch for cells that do not take it, and a read past
    # the buffer's end lost whole command buffers there ("no time progress"): with no
    # long cell the values must still hold one cell's entries from position zero.
    grid = courtyard(ROOF_M)
    off = _solver(grid, spv, np.zeros(grid.N, dtype=np.float32), long_cell_edges=0)
    assert off._n_long == 0
    assert off.t_long_flux.size() >= 4 * SIDES


def test_water_moves_through_the_long_cell(spv: dict[str, bytes]) -> None:
    # Guards the comparison above against a pass that leaves the long cell untouched
    # on both sides: on flat ground the middle cell must take water from the east.
    grid = courtyard(0.0)
    solver = _solver(grid, spv, _east_half(grid, 0.5))
    run(solver, 30.0)
    assert float(solver.download_h()[0]) > 0.05
