# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportOptionalMemberAccess=false, reportAttributeAccessIssue=false, reportArgumentType=false
"""Culvert links on the GPU-resident solver (needs Vulkan).

The kernels against the float64 reference step, the rating at a fixed head, volume,
determinism, and pavé's synthetic embankment draining through its culverts.
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from inundation.links import links_sidecar
from inundation.tuning import DRY_TOL_DEFAULT, GRAVITY_G, LINK_HELD_FRACTION, LINK_ORIFICE_CH
from inundation.workflow import (
    FreeOutflow,
    OpenBoundary,
    PointSource,
    SimulationPhase,
    SWEWorkflow,
    WorkflowConfig,
    WorkflowResult,
)

from ._cpu_step import State, heun_step, link_step
from ._fixtures import requires_vulkan, slow_cases
from ._links import Basin, depth_by_basin, first_row, link_row, write_links, write_mesh

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from ._links import Mesh

pytestmark = requires_vulkan

MANNING = 0.03
# A power of two: exact in ticks and in float32.
DT = 2.0**-10
STEPS = 8
ATOL_H = 2e-6
ATOL_Q = 2e-5
EMBANKMENT = Path(__file__).parent / "assets" / "embankment"

HIGH = Basin(0.0, 0.0, 4, 4, 2.0, 100.0)
LOW = Basin(40.0, 0.0, 4, 4, 2.0, 98.0)
LEVEL = Basin(40.0, 0.0, 4, 4, 2.0, 100.0)
THIRD = Basin(80.0, 0.0, 4, 4, 2.0, 99.0)
ONE_CELL = Basin(0.0, 0.0, 1, 1, 1.0, 100.0)
LOW_TOO = Basin(80.0, 0.0, 4, 4, 2.0, 98.0)


def _workflow(
    mesh: Mesh,
    depth: NDArray[np.float32],
    *,
    hu: NDArray[np.float32] | None = None,
    **fields: Any,
) -> SWEWorkflow:
    zeros = np.zeros(depth.size, dtype=np.float32)
    values: dict[str, Any] = {
        "mesh_source": str(mesh.path),
        "manning_n": MANNING,
        "output_interval_s": 10.0,
        "dt_max": 1.0,
        "cfl_interval": 1,
        "progress": False,
        "track_clamp_mass": True,
        "initial_state_source": {"h": depth, "hu": zeros if hu is None else hu, "hv": zeros},
        "initial_state_order": "original",
    }
    values.update(fields)
    workflow = SWEWorkflow(WorkflowConfig(**values))
    workflow.prepare()
    return workflow


def _steps(workflow: SWEWorkflow, steps: int) -> State:
    solver: Any = workflow.solver
    solver.run(
        t_end=steps * DT,
        output_interval_s=steps * DT,
        dt_max=DT,
        dt_init=DT,
        cfl_interval=1,
        progress=False,
    )
    assert solver.steps_total == steps
    return State(
        solver.download_h().astype(np.float64),
        solver.download_hu().astype(np.float64),
        solver.download_hv().astype(np.float64),
    )


def _reference(workflow: SWEWorkflow, steps: int) -> tuple[State, NDArray[np.float64]]:
    """The same steps in float64: a Heun step, then the links, and the links' volumes."""
    geom, solver = workflow.geom, workflow.solver
    assert geom is not None
    s = State(*(np.asarray(a, dtype=np.float64) for a in (solver._h0, solver._hu0, solver._hv0)))
    n = np.full(geom.N, MANNING, dtype=np.float64)
    total = np.zeros(workflow.links.n)
    for _ in range(steps):
        s = heun_step(geom, s, n, DT, g=GRAVITY_G, dry_tol=DRY_TOL_DEFAULT)
        s, moved = link_step(workflow.links, geom.area, s, DT, g=GRAVITY_G, dry_tol=DRY_TOL_DEFAULT)
        total += moved
    return s, total


def _volume(workflow: SWEWorkflow, h: NDArray[np.float64], basin: int, mesh: Mesh) -> float:
    """Water in one basin [m^3], from depths in solver order."""
    assert workflow.geom is not None
    assert workflow.perm is not None
    inside = mesh.basin[workflow.perm] == basin
    return float((h * workflow.geom.area.astype(np.float64))[inside].sum())


def _two_basins(tmp_path: Path) -> Mesh:
    mesh = write_mesh(tmp_path / "mesh.parquet", [HIGH, LOW])
    write_links(
        links_sidecar(mesh.path), [link_row(mesh, 0, first_row(mesh, 0, 5), first_row(mesh, 1, 6))]
    )
    return mesh


def _sloshing(tmp_path: Path) -> SWEWorkflow:
    """Water moving in the upper basin, so a cell that loses water has momentum."""
    mesh = _two_basins(tmp_path)
    depth = depth_by_basin(mesh, [1.0, 0.3])
    hu = np.where(mesh.basin == 0, 0.2 * np.sin(mesh.centre[:, 0]), 0.0).astype(np.float32)
    return _workflow(mesh, depth, hu=hu)


def _two_into_one(tmp_path: Path) -> SWEWorkflow:
    mesh = write_mesh(tmp_path / "mesh.parquet", [HIGH, LOW, THIRD])
    shared = first_row(mesh, 1, 9)
    rows = [
        link_row(mesh, 0, first_row(mesh, 0, 3), shared, diameter_m=0.8),
        link_row(
            mesh,
            1,
            first_row(mesh, 2, 12),
            shared,
            shape="box",
            diameter_m="",
            width_m=1.0,
            height_m=0.5,
            barrels=2,
        ),
        # And one that leaves the shared cell again, to another cell of the first basin.
        link_row(mesh, 2, shared, first_row(mesh, 0, 14), flap=0),
    ]
    write_links(links_sidecar(mesh.path), rows)
    return _workflow(mesh, depth_by_basin(mesh, [0.8, 0.0, 1.5]))


def _dry_inlet(tmp_path: Path) -> SWEWorkflow:
    """A one-cell basin under two culverts that together ask for more than it holds.

    Each alone asks for less than half the levelling volume, so only the cell's own
    scale holds them back, and it keeps their two-to-one ratio.
    """
    mesh = write_mesh(tmp_path / "mesh.parquet", [ONE_CELL, LOW, LOW_TOO])
    wide = {"shape": "box", "diameter_m": "", "width_m": 4.0, "height_m": 2.0}
    rows = [
        link_row(mesh, 0, 0, first_row(mesh, 1, 6), barrels=200, **wide),
        link_row(mesh, 1, 0, first_row(mesh, 2, 6), barrels=100, **wide),
    ]
    write_links(links_sidecar(mesh.path), rows)
    return _workflow(mesh, depth_by_basin(mesh, [1.0, 0.0, 0.0]))


def _backwards(tmp_path: Path, flap: int = 0) -> SWEWorkflow:
    """The outlet's basin stands higher than the inlet's bed."""
    mesh = write_mesh(tmp_path / "mesh.parquet", [HIGH, LOW])
    row = link_row(mesh, 0, first_row(mesh, 0, 5), first_row(mesh, 1, 6), flap=flap)
    write_links(links_sidecar(mesh.path), [row])
    return _workflow(mesh, depth_by_basin(mesh, [0.0, 3.0]))


def _raised_invert(tmp_path: Path) -> SWEWorkflow:
    """A moving one-cell basin under two links, the larger with its invert half way up.

    Scaled together the larger would still take the water below its own invert, so its
    own limit holds it; the cell keeps a quarter of its water and of its momentum.
    """
    mesh = write_mesh(tmp_path / "mesh.parquet", [ONE_CELL, LOW, LOW_TOO])
    wide = {"shape": "box", "diameter_m": "", "width_m": 4.0, "height_m": 2.0}
    rows = [
        link_row(mesh, 0, 0, first_row(mesh, 1, 6), barrels=50, **wide),
        link_row(mesh, 1, 0, first_row(mesh, 2, 6), barrels=425, invert_in=100.5, **wide),
    ]
    write_links(links_sidecar(mesh.path), rows)
    depth = depth_by_basin(mesh, [1.0, 0.0, 0.0])
    return _workflow(mesh, depth, hu=(0.4 * depth).astype(np.float32))


def _long_pipe(tmp_path: Path) -> SWEWorkflow:
    """Both ends drowned on a level bed, 200 m of pipe: the barrel sets the flow."""
    mesh = write_mesh(tmp_path / "mesh.parquet", [HIGH, LEVEL])
    row = link_row(
        mesh, 0, first_row(mesh, 0, 5), first_row(mesh, 1, 6), diameter_m=1.0, length_m=200.0
    )
    write_links(links_sidecar(mesh.path), [row])
    return _workflow(mesh, depth_by_basin(mesh, [3.0, 2.5]))


CASES: dict[str, Callable[[Path], SWEWorkflow]] = {
    "raised_invert": _raised_invert,
    "long_pipe": _long_pipe,
    "sloshing": _sloshing,
    "two_into_one": _two_into_one,
    "dry_inlet": _dry_inlet,
    "backwards": _backwards,
}


@pytest.mark.parametrize(
    "case",
    slow_cases(
        CASES,
        "raised_invert",  # 3.0 s
        "long_pipe",  # 2.1 s
        "two_into_one",  # 3.3 s
    ),
)
def test_steps_match_the_reference(case: str, tmp_path: Path) -> None:
    workflow = CASES[case](tmp_path)
    got = _steps(workflow, STEPS)
    want, volumes = _reference(workflow, STEPS)
    for name, a, b, atol in (
        ("h", got.h, want.h, ATOL_H),
        ("hu", got.hu, want.hu, ATOL_Q),
        ("hv", got.hv, want.hv, ATOL_Q),
    ):
        worst = float(np.abs(a - b).max())
        assert worst <= atol, f"{name}: max |gpu - reference| = {worst:.3e} > {atol:.1e}"
    assert (got.h >= 0.0).all()
    tally, _, _ = workflow.solver.download_link_tally()
    np.testing.assert_allclose(tally[:, 0] - tally[:, 1], volumes, rtol=2e-5, atol=1e-7)
    assert np.abs(volumes).max() > 0.0


def test_the_first_step_moves_what_the_rating_gives(tmp_path: Path) -> None:
    mesh = _two_basins(tmp_path)
    workflow = _workflow(mesh, depth_by_basin(mesh, [1.0, 0.0]))
    _steps(workflow, 1)
    volumes, peaks, limited = workflow.solver.download_link_tally()
    # 1 m of head on a 0.5 m pipe with a free fall behind it: the drowned entrance rules.
    diameter, head = 0.5, 1.0
    want = (
        LINK_ORIFICE_CH
        * math.pi
        * diameter**2
        / 4.0
        * math.sqrt(2.0 * GRAVITY_G * (head - LINK_ORIFICE_CH * diameter))
    )
    assert peaks[0, 0] == pytest.approx(want, rel=1e-5)
    assert volumes[0, 0] == pytest.approx(want * DT, rel=1e-5)
    assert (peaks[0, 1], volumes[0, 1], int(limited[0])) == (0.0, 0.0, 0)


@pytest.mark.slow  # 3.2 s
def test_levels_equalise_and_no_water_is_lost(tmp_path: Path) -> None:
    mesh = write_mesh(tmp_path / "mesh.parquet", [HIGH, LEVEL])
    row = link_row(
        mesh,
        0,
        first_row(mesh, 0, 5),
        first_row(mesh, 1, 6),
        shape="box",
        diameter_m="",
        width_m=1.0,
        height_m=1.0,
    )
    write_links(links_sidecar(mesh.path), [row])
    depth = depth_by_basin(mesh, [1.0, 0.2])
    workflow = _workflow(mesh, depth, output_interval_s=100.0)
    result = workflow.run([SimulationPhase(600.0, [])])

    area = workflow.geom.area.astype(np.float64)
    before = float((depth.astype(np.float64) * mesh.area).sum())
    assert result.volume_final_m3 == pytest.approx(before, rel=1e-7)
    assert result.clamp_mass_m3 == 0.0
    h = result.h_final.astype(np.float64)
    assert float(h.max() - h.min()) < 2e-3
    assert float((h * area).sum() / area.sum()) == pytest.approx(0.6, rel=1e-6)
    # What the upper basin lost went through the link, and none came back to stay.
    assert result.link_volumes_m3 is not None
    assert result.link_volumes_m3.shape == (len(result.snap_times), 1, 2)
    passed = result.link_volumes_m3[-1, 0, 0] - result.link_volumes_m3[-1, 0, 1]
    lost = 64.0 - _volume(workflow, h, 0, mesh)
    assert passed == pytest.approx(lost, rel=1e-5)
    assert passed == pytest.approx(0.4 * 64.0, rel=2e-3)
    assert (np.diff(result.link_volumes_m3[:, 0, 0]) >= 0.0).all()
    assert result.link_ids is not None
    assert result.link_ids.tolist() == [0]


def test_an_inlet_cell_that_runs_dry_in_a_step_stays_at_zero_or_above(tmp_path: Path) -> None:
    workflow = _dry_inlet(tmp_path)
    cell = int(workflow.links.cell_in[0])
    after = _steps(workflow, 1)
    # Both links ask for more than the cell holds; together they take all but the margin.
    assert after.h[cell] == pytest.approx(1.0 - LINK_HELD_FRACTION, rel=1e-2)
    assert (after.h >= 0.0).all()
    volumes, _, limited = workflow.solver.download_link_tally()
    assert limited.tolist() == [1, 1]
    assert volumes[0, 0] == pytest.approx(2.0 * volumes[1, 0], rel=1e-5)
    area = workflow.geom.area.astype(np.float64)
    assert float((after.h * area).sum()) == pytest.approx(1.0, rel=1e-6)
    assert float(volumes[:, 0].sum()) == pytest.approx(LINK_HELD_FRACTION, rel=1e-5)


def test_a_link_leaves_the_water_below_its_own_invert(tmp_path: Path) -> None:
    workflow = _raised_invert(tmp_path)
    cell = int(workflow.links.cell_in[0])
    after = _steps(workflow, 1)
    volumes, _, limited = workflow.solver.download_link_tally()
    assert volumes[1, 0] == pytest.approx(0.5 * LINK_HELD_FRACTION, rel=1e-5)
    assert limited.tolist() == [1, 1]
    assert after.h[cell] == pytest.approx(1.0 - float(volumes[:, 0].sum()), rel=1e-5)
    assert 0.2 < after.h[cell] < 0.3
    # The water that left took its momentum along: the velocity is what it was, less a
    # step of friction. Left behind, the momentum would make it four times that.
    assert after.hu[cell] / after.h[cell] == pytest.approx(0.4, rel=2e-2)


def test_a_long_drowned_pipe_runs_at_its_barrels_rate(tmp_path: Path) -> None:
    workflow = _long_pipe(tmp_path)
    _steps(workflow, 1)
    _, peaks, _ = workflow.solver.download_link_tally()
    loss = 1.0 + 0.5 + 2.0 * GRAVITY_G * 0.013**2 * 200.0 / 0.25 ** (4.0 / 3.0)
    want = (math.pi / 4.0) * math.sqrt(2.0 * GRAVITY_G * 0.5 / loss)
    assert peaks[0, 0] == pytest.approx(want, rel=1e-5)


@pytest.mark.slow  # 3.4 s
def test_a_flap_holds_back_what_would_run_backwards(tmp_path: Path) -> None:
    (tmp_path / "open").mkdir()
    open_link = _backwards(tmp_path / "open", flap=0)
    _steps(open_link, STEPS)
    volumes, peaks, _ = open_link.solver.download_link_tally()
    assert volumes[0, 0] == 0.0
    assert volumes[0, 1] > 0.0
    assert peaks[0, 1] > 0.0

    (tmp_path / "flap").mkdir()
    flapped = _backwards(tmp_path / "flap", flap=1)
    before = flapped.solver._h0.copy()
    _steps(flapped, STEPS)
    volumes, _, _ = flapped.solver.download_link_tally()
    assert not volumes.any()
    np.testing.assert_array_equal(flapped.solver.download_h(), before)


def _bits(result: WorkflowResult) -> list[NDArray[np.uint32]]:
    arrays = [*result.snapshots, result.h_final, result.hu_final, result.hv_final]
    return [np.ascontiguousarray(a).view(np.uint32) for a in arrays]


def _embankment(
    tmp_path: Path, name: str, links: str | None, **fields: Any
) -> tuple[SWEWorkflow, WorkflowResult]:
    """pavé's synthetic embankment: 2 m³/s north of it for 900 s, then 900 s of none."""
    folder = tmp_path / name
    folder.mkdir()
    mesh = folder / "embankment.parquet"
    shutil.copy(EMBANKMENT / "embankment.parquet", mesh)
    if links is not None:
        links_sidecar(mesh).write_text(links, encoding="utf-8")
    x0, y0 = 400_000.0, 299_760.0
    config = WorkflowConfig(
        mesh_source=str(mesh),
        manning_n=0.04,
        output_interval_s=300.0,
        dt_max=1.0,
        cfl_interval=1,
        progress=False,
        track_clamp_mass=True,
        open_boundaries=[OpenBoundary("south", [(x0, y0), (x0 + 240.0, y0)], 0.5)],
        **fields,
    )
    workflow = SWEWorkflow(config)
    workflow.prepare()
    inflow = PointSource(2.0, (x0 + 120.0, y0 + 200.0), 8.0)
    south = {"south": FreeOutflow()}
    result = workflow.run(
        [SimulationPhase(900.0, [inflow], south), SimulationPhase(900.0, [], south)]
    )
    return workflow, result


def _north_of_the_embankment(workflow: SWEWorkflow, result: WorkflowResult) -> float:
    geom = workflow.geom
    assert geom is not None
    north = geom.centroid[:, 1] + float(geom.origin[1]) > 299_760.0 + 120.0
    return float((result.h_final.astype(np.float64) * geom.area)[north].sum())


PAVE_LINKS = (EMBANKMENT / "embankment.links.csv").read_text(encoding="utf-8")


@pytest.mark.slow  # 6.4 s
def test_the_pond_behind_the_embankment_drains_with_its_links_and_stays_without(
    tmp_path: Path,
) -> None:
    closed, held = _embankment(tmp_path, "closed", None)
    assert closed.links.n == 0
    assert held.link_volumes_m3 is None
    assert _north_of_the_embankment(closed, held) == pytest.approx(1800.0, rel=1e-6)
    assert held.boundary_volumes_m3["south"][-1, 0] == 0.0

    piped, drained = _embankment(tmp_path, "piped", PAVE_LINKS)
    # The file's third row has no size and no cover: skipped, not refused.
    assert piped.links.link.tolist() == [0, 1]
    assert piped.link_report is not None
    assert piped.link_report.low_cover == 1
    left_north = _north_of_the_embankment(piped, drained)
    out = float(drained.boundary_volumes_m3["south"][-1, 0])
    assert left_north < 50.0
    assert out > 1500.0
    # Nothing crosses the embankment but the links, and the whole balance closes.
    assert drained.link_volumes_m3 is not None
    through = drained.link_volumes_m3[-1, :, 0] - drained.link_volumes_m3[-1, :, 1]
    assert float(through.sum()) == pytest.approx(1800.0 - left_north, rel=1e-5)
    assert (through > 0.0).all()
    assert drained.volume_final_m3 + out == pytest.approx(drained.volume_injected_m3, rel=1e-6)
    assert drained.clamp_mass_m3 == 0.0
    assert drained.link_peak_m3s is not None
    assert (drained.link_peak_m3s[:, 0] > 0.1).all()


@pytest.mark.slow  # 7.0 s
def test_an_empty_links_file_changes_no_bit(tmp_path: Path) -> None:
    header = PAVE_LINKS.splitlines()[0] + "\n"
    _, plain = _embankment(tmp_path, "plain", None)
    _, empty = _embankment(tmp_path, "empty", header)
    _, off = _embankment(tmp_path, "off", PAVE_LINKS, use_links=False)
    assert plain.steps_total == empty.steps_total == off.steps_total
    for a, b, c in zip(_bits(plain), _bits(empty), _bits(off), strict=True):
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, c)


@pytest.mark.slow  # 5.0 s
def test_repeat_runs_with_links_are_bit_identical(tmp_path: Path) -> None:
    _, first = _embankment(tmp_path, "first", PAVE_LINKS)
    _, second = _embankment(tmp_path, "second", PAVE_LINKS)
    assert first.steps_total == second.steps_total
    for a, b in zip(_bits(first), _bits(second), strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(first.link_volumes_m3, second.link_volumes_m3)
    np.testing.assert_array_equal(first.link_peak_m3s, second.link_peak_m3s)


def test_links_run_with_the_float_atomic_kernels_too(tmp_path: Path) -> None:
    mesh = _two_basins(tmp_path)
    workflow = _workflow(mesh, depth_by_basin(mesh, [1.0, 0.3]), deterministic=False)
    got = _steps(workflow, STEPS)
    want, _ = _reference(workflow, STEPS)
    assert float(np.abs(got.h - want.h).max()) <= ATOL_H
