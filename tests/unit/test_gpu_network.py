# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAttributeAccessIssue=false
"""Drainage network on the GPU-resident solver (needs Vulkan).

Each node sits on a walled cell of its own (or one it shares), 20 m square: still water
in it stays still, so the surface changes only by what the network takes and gives,
and the float64 reference with a ``Street`` follows the same run. Against it: the pipes
alone, inlets, flooding back onto the street, cell outfalls, nodes sharing a cell. Also
the network's dt bound, volume, determinism, and runs without a network.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from inundation.network import (
    NETWORK_VOLUME_COLUMNS,
    OUTFALL_CELL,
    OUTFALL_FREE,
    OUTFALL_STAGE,
    Street,
    empty_network,
    initial_state,
    network_dt_bound,
    network_step,
)
from inundation.tuning import SIM_TICKS_PER_SECOND
from inundation.workflow import SimulationPhase, SWEWorkflow, WorkflowConfig

from ._fixtures import requires_vulkan
from ._links import Basin, write_mesh
from ._network import Node, Pipe, network

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from numpy.typing import NDArray

    from inundation.network import NetworkState, NetworkTable
    from inundation.vulkan.gpu_resident_batch import NetworkReadout

pytestmark = requires_vulkan

# A power of two: exact in ticks and in float32.
DT = 0.5
SIDE = 20.0


def _workflow(mesh_path: Path, h: NDArray[np.float32], hu: NDArray[np.float32]) -> SWEWorkflow:
    zeros = np.zeros(h.size, dtype=np.float32)
    workflow = SWEWorkflow(
        WorkflowConfig(
            mesh_source=str(mesh_path),
            manning_n=0.03,
            output_interval_s=10.0,
            dt_max=1.0,
            cfl_interval=1,
            progress=False,
            initial_state_source={"h": h, "hu": hu, "hv": zeros},
            initial_state_order="original",
        )
    )
    workflow.prepare()
    return workflow


def _basin_solver(tmp_path: Path, depth: float) -> Any:
    """A resident solver on one walled basin of 16 cells, sloshing at ``depth``."""
    mesh = write_mesh(tmp_path / "mesh.parquet", [Basin(0.0, 0.0, 4, 4, 2.0, 100.0)])
    h = np.full(16, depth, dtype=np.float32)
    hu = (0.05 * np.sin(np.arange(16))).astype(np.float32)
    return _workflow(mesh.path, h, hu).solver


@dataclass
class Bench:
    """A solver with a network on cells of their own; arrays in the solver's order."""

    solver: Any
    table: NetworkTable
    area: NDArray[np.float64]
    street0: NDArray[np.float64]
    depth0: NDArray[np.float64] | None
    lateral: NDArray[np.float64]


def _bench(
    tmp_path: Path,
    table: NetworkTable,
    street: list[float] | None = None,
    lateral: list[float] | None = None,
    depth: list[float] | None = None,
) -> Bench:
    """One walled cell per cell index of ``table``, at the rim of its first node, with
    ``street`` [m] of still water (default dry), and the network set on the solver."""
    n_cells = int(table.cell.max()) + 1
    first = [int(np.flatnonzero(table.cell == c)[0]) for c in range(n_cells)]
    basins = [
        Basin(2.0 * SIDE * c, 0.0, 1, 1, SIDE, float(table.rim[k])) for c, k in enumerate(first)
    ]
    mesh = write_mesh(tmp_path / "mesh.parquet", basins)
    # File rows follow the basins, one cell each.
    h_file = np.zeros(n_cells, dtype=np.float32) if street is None else np.array(street, np.float32)
    workflow = _workflow(mesh.path, h_file, np.zeros(n_cells, dtype=np.float32))
    assert workflow.perm is not None
    assert workflow.geom is not None
    solver_of_row = np.argsort(workflow.perm)
    table = replace(table, cell=solver_of_row[table.cell], bed=mesh.bed[table.cell])
    lateral_m3s = np.zeros(table.n_nodes) if lateral is None else np.array(lateral)
    depth0 = None if depth is None else np.array(depth)
    solver: Any = workflow.solver
    solver.set_network(table, depth0)
    solver.set_network_inflow(lateral_m3s.astype(np.float32))
    return Bench(
        solver,
        table,
        workflow.geom.area.astype(np.float64),
        np.asarray(solver._h0, dtype=np.float64),
        depth0,
        lateral_m3s.astype(np.float32).astype(np.float64),
    )


def _run(solver: Any, seconds: float, *, dt_max: float = DT, dt_init: float = DT) -> None:
    solver.run(
        t_end=seconds,
        output_interval_s=seconds,
        dt_max=dt_max,
        dt_init=dt_init,
        cfl_interval=1,
        progress=False,
    )


@dataclass
class Reference:
    state: NetworkState
    street: NDArray[np.float64]
    inflow: float
    taken: float
    returned: float
    outfall: float


def _reference(bench: Bench, steps: int) -> Reference:
    """``steps`` float64 steps of ``DT`` with the street, from where the bench starts."""
    table = bench.table
    stage = np.where(table.cell_outfall, table.bed + bench.street0[table.cell], table.stage)
    state = initial_state(table, bench.depth0, stage)
    street = bench.street0.copy()
    totals = np.zeros(4)
    for _ in range(steps):
        state, moved = network_step(
            table,
            state,
            DT,
            bench.lateral,
            street=Street(street, bench.area, bench.solver._dry_tol),
        )
        assert moved.street_depth is not None
        street = moved.street_depth
        totals += [x.sum() for x in (moved.inflow, moved.taken, moved.returned, moved.outfall)]
    return Reference(state, street, *(float(x) for x in totals))


def _steps(bench: Bench, seconds: float) -> tuple[NetworkReadout, Reference]:
    """The GPU and the reference over the same fixed steps."""
    _run(bench.solver, seconds)
    steps = round(seconds / DT)
    assert bench.solver.steps_total == steps
    return bench.solver.download_network(), _reference(bench, steps)


def _matches(bench: Bench, got: NetworkReadout, want: Reference, flow_scale: float) -> None:
    np.testing.assert_allclose(got.depth, want.state.depth, atol=5e-5)
    np.testing.assert_allclose(got.flow, want.state.flow, atol=5e-5 * flow_scale)
    np.testing.assert_allclose(got.volume, want.state.volume, rtol=1e-4, atol=2e-4)
    street = bench.solver.download_h().astype(np.float64)
    np.testing.assert_allclose(street, want.street, atol=5e-5)
    assert got.taken.sum() == pytest.approx(want.taken, rel=1e-4, abs=1e-5)
    assert got.returned.sum() == pytest.approx(want.returned, rel=1e-4, abs=1e-5)
    assert got.outfall.sum() == pytest.approx(want.outfall, rel=1e-4, abs=1e-5)
    _closes(bench, got)


def _closes(bench: Bench, got: NetworkReadout) -> None:
    """The network's own tally closes, and so does the street with the network: what
    is on the street, in the nodes and gone through outfalls is what was there and put
    into the nodes."""
    stage = np.where(
        bench.table.cell_outfall, bench.table.bed + bench.street0[bench.table.cell], 0.0
    )
    start = float(initial_state(bench.table, bench.depth0, stage).volume.sum())
    held = got.volume.sum() + got.returned.sum() + got.outfall.sum()
    assert held == pytest.approx(start + got.inflow.sum() + got.taken.sum(), rel=1e-6, abs=1e-9)
    street = bench.solver.download_h().astype(np.float64)
    before = float((bench.street0 * bench.area).sum()) + start + got.inflow.sum()
    after = float((street * bench.area).sum()) + got.volume.sum() + got.outfall.sum()
    assert after == pytest.approx(before, rel=1e-6, abs=1e-6)


# ── Networks ──────────────────────────────────────────────────────────────────


def _chain(
    *,
    inlets: tuple[tuple[float, float], ...] = ((0.0, 0.0),) * 3,
    outfall: int = OUTFALL_FREE,
) -> NetworkTable:
    """Three manholes, each with an inlet of (perimeter, opening), and an outfall."""
    (p0, o0), (p1, o1), (p2, o2) = inlets
    nodes = [
        Node(10.0, 13.0, perimeter=p0, opening=o0),
        Node(9.5, 12.5, perimeter=p1, opening=o1),
        Node(9.0, 12.0, perimeter=p2, opening=o2),
        Node(8.5, 11.0, outfall=outfall),
    ]
    return network(nodes, [Pipe(0, 1, 100.0), Pipe(1, 2, 100.0), Pipe(2, 3, 100.0)])


def _surcharged(perimeter: float = 0.0, opening: float = 0.0) -> NetworkTable:
    nodes = [
        Node(10.0, 11.2, perimeter=perimeter, opening=opening),
        Node(9.8, 11.0),
        Node(9.6, 10.8),
        Node(9.4, 10.0, outfall=OUTFALL_FREE),
    ]
    return network(nodes, [Pipe(0, 1, 50.0, 0.4), Pipe(1, 2, 50.0, 0.4), Pipe(2, 3, 50.0, 0.4)])


def _tree() -> NetworkTable:
    nodes = [
        Node(12.0, 15.0),
        Node(11.8, 15.0),
        Node(11.0, 14.0),
        Node(10.5, 13.5),
        Node(10.0, 13.0),
        Node(9.8, 12.0, outfall=OUTFALL_FREE),
    ]
    pipes = [
        Pipe(0, 2, 80.0, 0.4, offset_out=0.6),
        Pipe(1, 2, 60.0, 0.3, offset_out=0.5),
        Pipe(2, 3, 70.0, 0.6, ke_in=0.5),
        Pipe(3, 4, 70.0, 0.8, box_width=1.0, ke_out=0.3),
        Pipe(4, 5, 40.0, 0.8, box_width=1.0, flap=True),
    ]
    return network(nodes, pipes)


# ── The pipes, with dry streets ───────────────────────────────────────────────


@pytest.mark.parametrize(
    ("make", "lateral", "seconds"),
    [
        (_chain, [0.15, 0.0, 0.0, 0.0], 600.0),
        (_surcharged, [0.35, 0.0, 0.0, 0.0], 300.0),
        (_tree, [0.12, 0.08, 0.0, 0.0, 0.0, 0.0], 600.0),
    ],
    ids=["chain", "surcharged", "tree"],
)
def test_the_kernels_step_as_the_float64_reference(
    tmp_path: Path, make: Any, lateral: list[float], seconds: float
) -> None:
    bench = _bench(tmp_path, make(), lateral=lateral)
    got, want = _steps(bench, seconds)
    _matches(bench, got, want, max(lateral))


def test_a_surcharged_network_floods_onto_its_cell(tmp_path: Path) -> None:
    bench = _bench(tmp_path, _surcharged(), lateral=[0.35, 0.0, 0.0, 0.0])
    got, _ = _steps(bench, 300.0)
    assert got.returned[0] > 10.0
    assert got.depth[0] == pytest.approx(1.2, abs=1e-5)
    assert got.peak_depth[0] == pytest.approx(1.2, abs=1e-5)
    cell = bench.table.cell[0]
    street = bench.solver.download_h().astype(np.float64)
    assert street[cell] * bench.area[cell] == pytest.approx(got.returned[0], rel=1e-5)
    _closes(bench, got)


def test_still_water_at_the_stage_stays_still(tmp_path: Path) -> None:
    nodes = [Node(10.0, 13.0), Node(9.8, 13.0), Node(9.6, 12.0, outfall=OUTFALL_STAGE, stage=10.7)]
    table = network(nodes, [Pipe(0, 1, 100.0), Pipe(1, 2, 100.0)])
    bench = _bench(tmp_path, table, depth=[0.7, 0.9, 0.0])
    got, _ = _steps(bench, 120.0)
    np.testing.assert_allclose(got.flow, 0.0, atol=1e-6)
    # Float32 heights relative to each invert settle within a few micrometres.
    np.testing.assert_allclose(got.depth[:2], [0.7, 0.9], atol=2e-5)
    _closes(bench, got)


# ── The street ────────────────────────────────────────────────────────────────


def test_inlets_take_street_water_as_the_reference(tmp_path: Path) -> None:
    """A grate with both a weir and an orifice, a weir alone and an orifice alone, on
    streets of different depths."""
    table = _chain(inlets=((1.5, 0.1), (1.0, 0.0), (0.0, 0.05)))
    bench = _bench(tmp_path, table, street=[0.05, 0.2, 0.5, 0.0])
    got, want = _steps(bench, 300.0)
    assert (got.taken[:3] > 1.0).all()
    _matches(bench, got, want, 0.2)


def test_a_full_node_floods_back_what_its_pipes_cannot_carry(tmp_path: Path) -> None:
    """A deep street over a large inlet: the node fills to its rim and the street loses
    only what the pipes carry away; the rest floods straight back."""
    bench = _bench(tmp_path, _surcharged(2.0, 0.3), street=[1.0, 0.0, 0.0, 0.0])
    got, want = _steps(bench, 300.0)
    assert got.depth[0] == pytest.approx(1.2, abs=1e-5)
    assert got.returned[0] == 0.0
    # Net per step: the node took what filled the network and left it.
    assert got.taken[0] == pytest.approx(
        got.volume.sum() + got.outfall.sum() + got.returned[1:].sum(), rel=1e-5
    )
    _matches(bench, got, want, 0.5)


def test_a_cell_outfall_puts_its_water_on_its_cell(tmp_path: Path) -> None:
    bench = _bench(tmp_path, _chain(outfall=OUTFALL_CELL), lateral=[0.15, 0.0, 0.0, 0.0])
    got, want = _steps(bench, 600.0)
    assert got.outfall.sum() == 0.0
    assert got.returned[3] > 10.0
    cell = bench.table.cell[3]
    street = bench.solver.download_h().astype(np.float64)
    assert street[cell] * bench.area[cell] == pytest.approx(got.returned[3], rel=1e-5)
    _matches(bench, got, want, 0.15)


def test_a_drowned_cell_outfall_backs_water_up_the_network(tmp_path: Path) -> None:
    """The outfall's cell stands 2.5 m over its rim: water runs up the pipes and out
    over the lower rims."""
    bench = _bench(tmp_path, _chain(outfall=OUTFALL_CELL), street=[0.0, 0.0, 0.0, 2.5])
    got, want = _steps(bench, 300.0)
    assert got.taken[3] > 50.0
    assert got.returned[2] > 1.0
    _matches(bench, got, want, 0.5)


def test_nodes_sharing_a_cell_share_its_water(tmp_path: Path) -> None:
    """Two large inlets on one shallow cell ask for more than it holds: both are scaled
    down alike, and the cell is never drawn below empty."""
    nodes = [
        Node(10.0, 13.0, perimeter=4.0, opening=0.5),
        Node(9.9, 13.0, perimeter=4.0, opening=0.5, cell=0),
        Node(9.0, 12.0, cell=1),
        Node(8.5, 11.0, outfall=OUTFALL_FREE, cell=2),
    ]
    pipes = [Pipe(0, 2, 50.0), Pipe(1, 2, 50.0), Pipe(2, 3, 100.0)]
    bench = _bench(tmp_path, network(nodes, pipes), street=[0.004, 0.0, 0.0])
    got, want = _steps(bench, 60.0)
    assert (bench.solver.download_h() >= 0.0).all()
    assert got.taken[0] == pytest.approx(got.taken[1], rel=0.05)
    _matches(bench, got, want, 0.1)


def test_repeat_runs_are_bit_identical(tmp_path: Path) -> None:
    table = _chain(inlets=((1.5, 0.1), (0.0, 0.0), (0.0, 0.0)), outfall=OUTFALL_CELL)
    bench = _bench(tmp_path, table, street=[0.3, 0.0, 0.0, 0.1], lateral=[0.05, 0.0, 0.0, 0.0])
    readouts, streets = [], []
    for _ in range(2):
        _run(bench.solver, 200.0)
        readouts.append(bench.solver.download_network())
        streets.append(bench.solver.download_h())
    first, second = readouts
    for name in ("volume", "depth", "flow", "taken", "returned", "outfall", "peak_flow"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
    np.testing.assert_array_equal(streets[0], streets[1])


# ── The step ──────────────────────────────────────────────────────────────────


def test_the_networks_bound_sets_the_step(tmp_path: Path) -> None:
    """On a dry mesh the surface falls back to dt_init (here 15 s); the network's bound
    shortens that, and the GPU takes the reference's steps. The first step comes before
    any bound, as on the surface."""
    nodes = [
        Node(10.0, 13.0),
        Node(9.9, 12.9),
        Node(9.8, 12.8),
        Node(9.7, 11.0, outfall=OUTFALL_FREE),
    ]
    table = network(nodes, [Pipe(0, 1, 20.0), Pipe(1, 2, 20.0), Pipe(2, 3, 20.0)])
    bench = _bench(tmp_path, table, lateral=[0.15, 0.0, 0.0, 0.0])
    _run(bench.solver, 300.0, dt_max=15.0, dt_init=15.0)

    state = initial_state(bench.table)
    t, steps, dt = 0.0, 0, 15.0
    while t < 300.0 - 1e-9:
        dt = min(dt, 300.0 - t)
        state, _ = network_step(bench.table, state, dt, bench.lateral)
        t += dt
        steps += 1
        bound = min(network_dt_bound(bench.table, state), 15.0)
        dt = math.floor(bound * SIM_TICKS_PER_SECOND) / SIM_TICKS_PER_SECOND
    assert steps > 10
    assert abs(bench.solver.steps_total - steps) <= 1
    np.testing.assert_allclose(bench.solver.download_network().depth, state.depth, atol=1e-4)


def test_an_empty_network_leaves_the_run_as_it_was(tmp_path: Path) -> None:
    solver = _basin_solver(tmp_path, depth=0.3)
    _run(solver, 2.0, dt_max=0.25, dt_init=0.25)
    before = solver.download_h(), solver.download_hu()
    solver.set_network(empty_network())
    _run(solver, 2.0, dt_max=0.25, dt_init=0.25)
    np.testing.assert_array_equal(solver.download_h(), before[0])
    np.testing.assert_array_equal(solver.download_hu(), before[1])
    with pytest.raises(RuntimeError, match="no network"):
        solver.download_network()


def test_a_network_that_neither_takes_nor_floods_leaves_the_surface_alone(
    tmp_path: Path,
) -> None:
    """No inlets and no flooding: the surface runs as without a network, bit for bit."""
    solver = _basin_solver(tmp_path, depth=0.3)
    _run(solver, 2.0, dt_max=0.25, dt_init=0.25)
    before = solver.download_h(), solver.download_hu()
    solver.set_network(_chain())
    solver.set_network_inflow(np.array([0.15, 0, 0, 0], dtype=np.float32))
    _run(solver, 2.0, dt_max=0.25, dt_init=0.25)
    np.testing.assert_array_equal(solver.download_h(), before[0])
    np.testing.assert_array_equal(solver.download_hu(), before[1])
    assert solver.download_network().volume.sum() > 0.0


@pytest.mark.parametrize(
    ("inflow", "message"),
    [
        (np.zeros(3, dtype=np.float32), "expected 4 nodes"),
        (np.array([-1.0, 0, 0, 0], dtype=np.float32), "not negative"),
        (np.array([np.nan, 0, 0, 0], dtype=np.float32), "finite"),
    ],
)
def test_bad_inflow_is_refused(tmp_path: Path, inflow: NDArray[np.float32], message: str) -> None:
    bench = _bench(tmp_path, _chain())
    with pytest.raises(ValueError, match=message):
        bench.solver.set_network_inflow(inflow)


# ── Through the workflow ──────────────────────────────────────────────────────


def _write_rows(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    columns = list(rows[0])
    lines = [",".join(columns)] + [",".join(str(row[c]) for c in columns) for row in rows]
    path.write_text("\n".join(lines) + "\n")


def test_a_run_reads_the_network_beside_its_mesh_and_balances(tmp_path: Path) -> None:
    """Rain on a street basin over a manhole with a grate, piped to a cell outfall in a
    lower basin: the run reads the sidecars, and the street, the network and the rain
    balance at every snapshot."""
    mesh = write_mesh(
        tmp_path / "town.parquet",
        [Basin(0.0, 0.0, 4, 4, 2.0, 100.0), Basin(40.0, 0.0, 1, 1, 10.0, 95.0)],
    )
    street = int(np.flatnonzero(mesh.basin == 0)[5])
    low = int(np.flatnonzero(mesh.basin == 1)[0])
    nodes = [
        {"node": 1, "kind": "manhole", "cell_id": int(mesh.ids[street]), "invert": 98.0,
         "inlet_perimeter_m": 1.0, "inlet_area_m2": 0.1, "outfall": ""},
        {"node": 2, "kind": "outfall", "cell_id": int(mesh.ids[low]), "invert": 94.5,
         "inlet_perimeter_m": "", "inlet_area_m2": "", "outfall": "cell"},
    ]  # fmt: skip
    conduits = [{"conduit": 7, "from_node": 1, "to_node": 2, "length_m": 60.0, "diameter_m": 0.3}]
    _write_rows(tmp_path / "town.nodes.csv", nodes)
    _write_rows(tmp_path / "town.conduits.csv", conduits)
    depth = np.where(mesh.basin == 0, 0.05, 0.0).astype(np.float32)
    workflow = _workflow(mesh.path, depth, np.zeros(depth.size, dtype=np.float32))
    assert workflow.network.n_conduits == 1
    assert workflow.network_report is not None
    rain = 50.0 / 1000.0 / 3600.0
    result = workflow.run([SimulationPhase(300.0, [], rain_m_per_s=rain)])

    assert result.network_volumes_m3 is not None
    volumes = result.network_volumes_m3
    assert volumes.shape == (len(result.snap_times), len(NETWORK_VOLUME_COLUMNS))
    held, lateral, taken, returned, out = volumes[-1]
    assert taken > 1.0
    assert returned > 0.5
    assert lateral == 0.0
    assert out == 0.0
    before = float((depth.astype(np.float64) * mesh.area).sum())
    assert result.volume_final_m3 + held == pytest.approx(
        before + result.volume_injected_m3, rel=1e-6
    )
    assert result.network_conduit_ids is not None
    assert result.network_conduit_ids.tolist() == [7]
    assert result.network_peak_m3s is not None
    assert result.network_peak_m3s[0] > 0.0
    assert (np.diff(volumes[:, 2]) >= 0.0).all()


def test_use_network_false_runs_without_it(tmp_path: Path) -> None:
    mesh = write_mesh(tmp_path / "town.parquet", [Basin(0.0, 0.0, 2, 1, 10.0, 100.0)])
    nodes = [
        {"node": 1, "cell_id": int(mesh.ids[0]), "invert": 98.0, "kind": "manhole"},
        {"node": 2, "cell_id": int(mesh.ids[1]), "invert": 97.0, "kind": "outfall"},
    ]
    _write_rows(tmp_path / "town.nodes.csv", nodes)
    _write_rows(
        tmp_path / "town.conduits.csv",
        [{"conduit": 1, "from_node": 1, "to_node": 2, "length_m": 10.0, "diameter_m": 0.3}],
    )
    zeros = np.zeros(2, dtype=np.float32)
    with_it = _workflow(mesh.path, zeros, zeros)
    assert with_it.network.n_conduits == 1
    workflow = SWEWorkflow(
        replace(with_it.config, use_network=False)  # the same run, told to leave it out
    )
    workflow.prepare()
    assert workflow.network.n_conduits == 0
    (tmp_path / "town.conduits.csv").unlink()
    with pytest.raises(FileNotFoundError, match="its pair is there"):
        _workflow(mesh.path, zeros, zeros)
