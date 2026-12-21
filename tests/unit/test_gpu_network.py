# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAttributeAccessIssue=false
"""Drainage network on the GPU-resident solver (needs Vulkan).

The kernels against the float64 reference step at a fixed dt, the network's dt bound,
volume, still water, determinism, and a run without a network.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from inundation.network import (
    OUTFALL_FREE,
    OUTFALL_STAGE,
    empty_network,
    initial_state,
    network_dt_bound,
    network_step,
)
from inundation.tuning import SIM_TICKS_PER_SECOND
from inundation.workflow import SWEWorkflow, WorkflowConfig

from ._fixtures import requires_vulkan
from ._links import Basin, write_mesh
from ._network import Node, Pipe, network

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from inundation.network import NetworkState, NetworkTable
    from inundation.vulkan.gpu_resident_batch import NetworkReadout

pytestmark = requires_vulkan

# A power of two: exact in ticks and in float32.
DT = 0.5


def _solver(tmp_path: Path, depth: float = 0.0) -> Any:
    """A resident solver on one walled basin of 16 cells, still at ``depth``."""
    mesh = write_mesh(tmp_path / "mesh.parquet", [Basin(0.0, 0.0, 4, 4, 2.0, 100.0)])
    h = np.full(16, depth, dtype=np.float32)
    zeros = np.zeros(16, dtype=np.float32)
    hu = (0.05 * np.sin(np.arange(16))).astype(np.float32) if depth > 0 else zeros
    workflow = SWEWorkflow(
        WorkflowConfig(
            mesh_source=str(mesh.path),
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
    return workflow.solver


def _run(solver: Any, seconds: float, *, dt_max: float = DT, dt_init: float = DT) -> None:
    solver.run(
        t_end=seconds,
        output_interval_s=seconds,
        dt_max=dt_max,
        dt_init=dt_init,
        cfl_interval=1,
        progress=False,
    )


def _reference(
    table: NetworkTable,
    lateral: NDArray[np.float64],
    steps: int,
    depth: NDArray[np.float64] | None = None,
) -> tuple[NetworkState, float, float, float]:
    """``steps`` float64 steps of ``DT``: the state, and the volumes in, flooded and out."""
    state = initial_state(table, depth)
    inflow = flooded = outfall = 0.0
    for _ in range(steps):
        state, moved = network_step(table, state, DT, lateral)
        inflow += float(moved.inflow.sum())
        flooded += float(moved.flooded.sum())
        outfall += float(moved.outfall.sum())
    return state, inflow, flooded, outfall


def _chain() -> NetworkTable:
    nodes = [
        Node(10.0, 13.0),
        Node(9.5, 12.5),
        Node(9.0, 12.0),
        Node(8.5, 11.0, outfall=OUTFALL_FREE),
    ]
    return network(nodes, [Pipe(0, 1, 100.0), Pipe(1, 2, 100.0), Pipe(2, 3, 100.0)])


def _surcharged() -> NetworkTable:
    nodes = [
        Node(10.0, 11.2),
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


def _gpu(
    tmp_path: Path,
    table: NetworkTable,
    lateral: NDArray[np.float64],
    seconds: float,
    depth: NDArray[np.float64] | None = None,
) -> NetworkReadout:
    solver = _solver(tmp_path)
    solver.set_network(table, depth)
    solver.set_network_inflow(lateral.astype(np.float32))
    _run(solver, seconds)
    assert solver.steps_total == round(seconds / DT)
    return solver.download_network()


def _closes(readout: NetworkReadout, start: float) -> None:
    """The GPU's own tally: what came in is what is held, flooded and passed on."""
    held = readout.volume.sum() + readout.flooded.sum() + readout.outfall.sum()
    assert held == pytest.approx(start + readout.inflow.sum(), rel=1e-6, abs=1e-9)


# ── Against the reference ─────────────────────────────────────────────────────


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
    table: NetworkTable = make()
    q_in = np.array(lateral)
    readout = _gpu(tmp_path, table, q_in, seconds)
    # The reference takes the inflow the GPU holds, float32.
    want, _, flooded, outfall = _reference(
        table, q_in.astype(np.float32).astype(np.float64), round(seconds / DT)
    )
    np.testing.assert_allclose(readout.depth, want.depth, atol=2e-5)
    np.testing.assert_allclose(readout.flow, want.flow, atol=2e-5 * max(lateral))
    np.testing.assert_allclose(readout.volume, want.volume, rtol=1e-4, atol=1e-4)
    assert readout.flooded.sum() == pytest.approx(flooded, rel=1e-4, abs=1e-6)
    assert readout.outfall.sum() == pytest.approx(outfall, rel=1e-4)
    _closes(readout, 0.0)


def test_a_surcharged_network_floods_and_still_closes(tmp_path: Path) -> None:
    readout = _gpu(tmp_path, _surcharged(), np.array([0.35, 0.0, 0.0, 0.0]), 300.0)
    assert readout.flooded[0] > 10.0
    assert readout.depth[0] == pytest.approx(1.2, abs=1e-5)
    _closes(readout, 0.0)


def test_still_water_at_the_stage_stays_still(tmp_path: Path) -> None:
    nodes = [Node(10.0, 13.0), Node(9.8, 13.0), Node(9.6, 12.0, outfall=OUTFALL_STAGE, stage=10.7)]
    table = network(nodes, [Pipe(0, 1, 100.0), Pipe(1, 2, 100.0)])
    level = np.array([0.7, 0.9, 0.0])
    start = initial_state(table, level)
    readout = _gpu(tmp_path, table, np.zeros(3), 120.0, level)
    np.testing.assert_allclose(readout.flow, 0.0, atol=1e-6)
    # Float32 heights relative to each invert settle within a few micrometres.
    np.testing.assert_allclose(readout.depth[:2], level[:2], atol=2e-5)
    _closes(readout, float(start.volume.sum()))


def test_repeat_runs_are_bit_identical(tmp_path: Path) -> None:
    solver = _solver(tmp_path)
    solver.set_network(_tree())
    solver.set_network_inflow(np.array([0.12, 0.08, 0, 0, 0, 0], dtype=np.float32))
    readouts = []
    for _ in range(2):
        _run(solver, 200.0)
        readouts.append(solver.download_network())
    first, second = readouts
    for name in ("volume", "depth", "flow", "inflow", "outfall"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))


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
    lateral = np.array([0.15, 0.0, 0.0, 0.0])
    solver = _solver(tmp_path)
    solver.set_network(table)
    solver.set_network_inflow(lateral.astype(np.float32))
    _run(solver, 300.0, dt_max=15.0, dt_init=15.0)

    state = initial_state(table)
    t, steps, dt = 0.0, 0, 15.0
    while t < 300.0 - 1e-9:
        dt = min(dt, 300.0 - t)
        state, _ = network_step(table, state, dt, lateral.astype(np.float32).astype(np.float64))
        t += dt
        steps += 1
        bound = min(network_dt_bound(table, state), 15.0)
        dt = math.floor(bound * SIM_TICKS_PER_SECOND) / SIM_TICKS_PER_SECOND
    assert steps > 10
    assert abs(solver.steps_total - steps) <= 1
    np.testing.assert_allclose(solver.download_network().depth, state.depth, atol=1e-4)


def test_an_empty_network_leaves_the_run_as_it_was(tmp_path: Path) -> None:
    solver = _solver(tmp_path, depth=0.3)
    _run(solver, 2.0, dt_max=0.25, dt_init=0.25)
    before = solver.download_h(), solver.download_hu()
    solver.set_network(empty_network())
    _run(solver, 2.0, dt_max=0.25, dt_init=0.25)
    np.testing.assert_array_equal(solver.download_h(), before[0])
    np.testing.assert_array_equal(solver.download_hu(), before[1])
    with pytest.raises(RuntimeError, match="no network"):
        solver.download_network()


def test_a_network_leaves_the_surface_alone(tmp_path: Path) -> None:
    """Until street inlets exist (phase 3) the network moves no surface water."""
    solver = _solver(tmp_path, depth=0.3)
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
    solver = _solver(tmp_path)
    solver.set_network(_chain())
    with pytest.raises(ValueError, match=message):
        solver.set_network_inflow(inflow)
