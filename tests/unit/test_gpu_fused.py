# pyright: reportPrivateUsage=false, reportUnknownMemberType=false
"""The block-fused flux and update of the GPU-resident solver (needs Vulkan).

``FUSED_RESIDENT_GLSL`` computes each block's fluxes into shared memory and updates the
block's cells from there. It must give the bits of the separate flux, long-cell and
update passes: on a mesh of many blocks (edges between blocks are computed twice), with
most of a block's words pushed out of shared memory, beside a long cell, and through
open edges, whose words the tally reads.
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from inundation.bench.open_boundary import Channel, _write_mesh
from inundation.workflow import (
    Inflow,
    NormalDepth,
    SimulationPhase,
    SWEWorkflow,
    WorkflowConfig,
)

from ._fixtures import requires_vulkan, slow_cases
from ._valley import MANNING, dam, point_source, run, sheet, state, valley_grid
from .test_gpu_long_cells import CASES as LONG_CASES
from .test_gpu_long_cells import courtyard

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from inundation.mesh.geometry import MeshGeometry

pytestmark = requires_vulkan


@pytest.fixture(scope="module")
def spv() -> dict[str, bytes]:
    from inundation.workflow import _compile_solver_shaders

    return _compile_solver_shaders()


def _solver(
    grid: MeshGeometry, spv: dict[str, bytes], h0: NDArray[np.float32], fused: bool, muscl: bool
) -> Any:
    from inundation.vulkan.gpu_resident_batch import SWESolverGpuResidentBatch

    zeros = np.zeros(grid.N, dtype=np.float32)
    solver = SWESolverGpuResidentBatch(
        grid, spv, h0, zeros, zeros, np.full(grid.N, MANNING, np.float32), muscl=muscl
    )
    solver.fused = fused
    assert solver._uses_fused() == fused
    return solver


def _assert_same_bits(
    on: Any, off: Any, snaps_on: list[NDArray[np.float32]], snaps_off: list[NDArray[np.float32]]
) -> None:
    assert on.steps_total == off.steps_total
    assert on.steps_total > 20
    for x, y in zip([*snaps_on, *state(on)], [*snaps_off, *state(off)], strict=True):
        np.testing.assert_array_equal(x.view(np.uint32), y.view(np.uint32))


def dry(grid: MeshGeometry) -> NDArray[np.float32]:
    return np.zeros(grid.N, dtype=np.float32)


VALLEY: dict[str, tuple[Any, float, float]] = {
    # name -> (initial depth, point source [m/s] at the valley head, seconds)
    "dam": (dam, 0.0, 30.0),
    "sheet_and_source": (sheet, 0.5, 60.0),
    # A source on a dry mesh: its block is inactive until the source wets it, so the
    # source pass, not the fused corrector, adds the first step's water.
    "source_on_dry": (dry, 0.5, 30.0),
}


MUSCL = pytest.mark.parametrize("muscl", [False, True], ids=["first_order", "muscl"])


@MUSCL
@pytest.mark.parametrize("shared_edges", [None, 16], ids=["shared", "mostly_global"])
@pytest.mark.parametrize("case", list(VALLEY))
def test_fused_kernel_changes_no_bit_on_many_blocks(
    case: str,
    shared_edges: int | None,
    muscl: bool,
    spv: dict[str, bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inundation.vulkan.gpu_resident_batch as resident

    if shared_edges is not None:
        monkeypatch.setattr(resident, "FUSED_SHARED_EDGES", shared_edges)
    initial, q, t_end = VALLEY[case]
    grid = valley_grid()
    h0 = initial(grid)
    source = point_source(grid, q, 20.0, 128.0) if q else None

    on = _solver(grid, spv, h0, fused=True, muscl=muscl)
    off = _solver(grid, spv, h0, fused=False, muscl=muscl)
    if shared_edges is not None:
        assert on._fused_shared_edges() == shared_edges < on._block_edges_max
    snaps_on = run(on, t_end, source_rate=source)
    snaps_off = run(off, t_end, source_rate=source)

    _assert_same_bits(on, off, snaps_on, snaps_off)


@MUSCL
@pytest.mark.parametrize("barriers", [True, False], ids=["workgroup_min", "cell_atomics"])
def test_fused_kernel_changes_no_bit_with_either_dt_reduction(
    barriers: bool, muscl: bool, spv: dict[str, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    import inundation.vulkan.gpu_resident_batch as resident

    def chosen(_name: str) -> bool:
        return barriers

    monkeypatch.setattr(resident, "dt_reduce_barriers", chosen)
    initial, q, t_end = VALLEY["sheet_and_source"]
    grid = valley_grid()
    h0 = initial(grid)
    source = point_source(grid, q, 20.0, 128.0)

    on = _solver(grid, spv, h0, fused=True, muscl=muscl)
    off = _solver(grid, spv, h0, fused=False, muscl=muscl)
    assert on._dt_reduce_barriers == barriers
    snaps_on = run(on, t_end, source_rate=source)
    snaps_off = run(off, t_end, source_rate=source)

    _assert_same_bits(on, off, snaps_on, snaps_off)


@MUSCL
def test_fused_kernel_changes_no_bit_with_two_cell_words_per_edge(
    muscl: bool, spv: dict[str, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    import inundation.vulkan.gpu_resident_batch as resident

    monkeypatch.setattr(resident, "FUSED_ONE_WORD_CELLS", 0)
    initial, q, t_end = VALLEY["sheet_and_source"]
    grid = valley_grid()
    h0 = initial(grid)
    source = point_source(grid, q, 20.0, 128.0)

    on = _solver(grid, spv, h0, fused=True, muscl=muscl)
    off = _solver(grid, spv, h0, fused=False, muscl=muscl)
    assert on._geo_words == 6
    snaps_on = run(on, t_end, source_rate=source)
    snaps_off = run(off, t_end, source_rate=source)

    _assert_same_bits(on, off, snaps_on, snaps_off)


def _order_id(value: object) -> str | None:
    """The id ``MUSCL`` gives the order; None leaves the case name as its own id."""
    return {False: "first_order", True: "muscl"}.get(value) if isinstance(value, bool) else None


# Every long-cell case at both orders, as @MUSCL over the cases would give; written as
# one list because only one combination is slow.
@pytest.mark.parametrize(
    ("case", "muscl"),
    slow_cases(itertools.product(LONG_CASES, [False, True]), ("dry_roof", True)),  # 2.2 s
    ids=_order_id,
)
def test_fused_kernel_changes_no_bit_beside_a_long_cell(
    case: str, muscl: bool, spv: dict[str, bytes]
) -> None:
    roof_m, initial, rain, t_end = LONG_CASES[case]
    grid = courtyard(roof_m)
    h0 = initial(grid)
    source = np.full(grid.N, rain, dtype=np.float32) if rain else None

    on = _solver(grid, spv, h0, fused=True, muscl=muscl)
    off = _solver(grid, spv, h0, fused=False, muscl=muscl)
    snaps_on = run(on, t_end, source_rate=source)
    snaps_off = run(off, t_end, source_rate=source)

    _assert_same_bits(on, off, snaps_on, snaps_off)


def _channel_run(tmp_path: Path, fused: bool, scheme: str) -> tuple[bytes, int]:
    channel = Channel(3000.0, 300, 200.0, lambda x: 10.0 - 1e-3 * x, across=20)
    path = tmp_path / "channel.parquet"
    if not path.exists():
        _write_mesh(channel, path)
    workflow = SWEWorkflow(
        WorkflowConfig(
            mesh_source=str(path),
            manning_n=0.03,
            output_interval_s=5.0,
            dt_max=1.0,
            cfl_interval=1,
            progress=False,
            open_boundaries=[channel.end(0.0, "up"), channel.end(3000.0, "down")],
            scheme=scheme,
        )
    )
    workflow.prepare()
    solver: Any = workflow.solver
    solver.fused = fused
    result = workflow.run(
        [SimulationPhase(60.0, [], {"up": Inflow(50.0, 1e-3), "down": NormalDepth(1e-3)})]
    )
    volumes = b"".join(v.tobytes() for v in result.boundary_volumes_m3.values())
    return result.h_final.tobytes() + volumes, int(solver.steps_total)


@pytest.mark.parametrize("scheme", ["fv1_heun", "muscl_heun"])
@pytest.mark.slow  # 3.6 to 4.1 s
def test_fused_kernel_changes_no_bit_through_open_edges(tmp_path: Path, scheme: str) -> None:
    bits_on, steps_on = _channel_run(tmp_path, fused=True, scheme=scheme)
    bits_off, steps_off = _channel_run(tmp_path, fused=False, scheme=scheme)
    assert steps_on == steps_off > 20
    assert bits_on == bits_off
