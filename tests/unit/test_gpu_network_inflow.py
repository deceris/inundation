# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
"""A phase's lateral inflow into the drainage network, through the workflow (needs Vulkan).

Two walled cells 10 m square: a manhole over a pipe to a free outfall. The phases feed
the manhole; the network's tally counts what came in, the run matches the solver driven
by hand, and a run with no inflow never touches the solver's inflow.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from inundation.workflow import SimulationPhase, SWEWorkflow, WorkflowConfig

from ._fixtures import requires_vulkan
from ._links import Basin, write_mesh

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

pytestmark = requires_vulkan


def _write_rows(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    columns = list(rows[0])
    lines = [",".join(columns)] + [",".join(str(row[c]) for c in columns) for row in rows]
    path.write_text("\n".join(lines) + "\n")


def _workflow(tmp_path: Path, *, network: bool = True) -> SWEWorkflow:
    tmp_path.mkdir(parents=True, exist_ok=True)
    mesh = write_mesh(tmp_path / "town.parquet", [Basin(0.0, 0.0, 2, 1, 10.0, 100.0)])
    if network:
        nodes = [
            {"node": 4, "cell_id": int(mesh.ids[0]), "invert": 98.0, "kind": "manhole"},
            {"node": 9, "cell_id": int(mesh.ids[1]), "invert": 97.0, "kind": "outfall"},
        ]
        _write_rows(tmp_path / "town.nodes.csv", nodes)
        _write_rows(
            tmp_path / "town.conduits.csv",
            [{"conduit": 1, "from_node": 4, "to_node": 9, "length_m": 40.0, "diameter_m": 0.5}],
        )
    workflow = SWEWorkflow(
        WorkflowConfig(
            mesh_source=str(mesh.path),
            manning_n=0.03,
            output_interval_s=10.0,
            dt_max=1.0,
            cfl_interval=1,
            progress=False,
        )
    )
    workflow.prepare()
    return workflow


def _phases() -> list[SimulationPhase]:
    return [
        SimulationPhase(20.0, []),
        SimulationPhase(30.0, [], network_inflow_m3s={4: 0.05}),
        SimulationPhase(20.0, [], network_inflow_m3s={4: 0.02}),
        SimulationPhase(30.0, []),
    ]


@pytest.mark.slow  # 4.5 s
def test_a_phase_feeds_its_node_and_the_tally_counts_it(tmp_path: Path) -> None:
    workflow = _workflow(tmp_path)
    result = workflow.run(_phases())
    assert result.network_volumes_m3 is not None
    held, lateral, taken, returned, out = result.network_volumes_m3[-1]
    assert lateral == pytest.approx(30.0 * 0.05 + 20.0 * 0.02, rel=1e-6)
    assert out > 0.0
    assert taken == returned == 0.0
    assert held + out == pytest.approx(lateral, rel=1e-6)
    # Nothing came in during the first phase, and nothing more after the third.
    times = np.asarray(result.snap_times)
    lateral_series = result.network_volumes_m3[:, 1]
    assert (lateral_series[times <= 20.0] == 0.0).all()
    assert lateral_series[times >= 70.0] == pytest.approx(lateral, rel=1e-6)
    # The network's inflow is not water put on the street.
    assert result.volume_injected_m3 == 0.0
    assert result.volume_final_m3 == 0.0


@pytest.mark.slow  # 9.2 s
def test_the_workflow_runs_as_the_solver_driven_by_hand(tmp_path: Path) -> None:
    by_phase = _workflow(tmp_path / "a")
    result = by_phase.run(_phases())
    by_hand = _workflow(tmp_path / "b")
    solver: Any = by_hand.solver
    t = 0.0
    for k, phase in enumerate(_phases()):
        solver.set_network_inflow(
            np.array([phase.network_inflow_m3s.get(4, 0.0), 0.0], dtype=np.float32)
        )
        solver.run(
            t_end=t + phase.duration_s,
            output_interval_s=10.0,
            dt_max=1.0,
            dt_init=by_hand.config.dt_init,
            progress=False,
            source_rate=np.zeros(2, dtype=np.float32),
            resume=k > 0,
            t_start=t,
            cfl_interval=1,
        )
        t += phase.duration_s
    want = solver.download_network()
    assert result.network_outfall_m3 is not None
    np.testing.assert_array_equal(result.network_outfall_m3, want.outfall)
    assert result.network_peak_m3s is not None
    np.testing.assert_array_equal(result.network_peak_m3s, want.peak_flow)


@pytest.mark.slow  # 7.6 s
def test_a_run_without_inflow_never_sets_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workflow = _workflow(tmp_path)
    calls: list[Any] = []
    solver: Any = workflow.solver
    original = solver.set_network_inflow

    def spy(inflow: Any) -> None:
        calls.append(np.array(inflow))
        original(inflow)

    monkeypatch.setattr(solver, "set_network_inflow", spy)
    workflow.run([SimulationPhase(20.0, []), SimulationPhase(20.0, [])])
    assert calls == []
    # A run with an inflow, then one without: the second clears it once and stops.
    workflow.run(_phases())
    assert len(calls) == 3  # set, changed, cleared
    np.testing.assert_array_equal(calls[-1], [0.0, 0.0])
    calls.clear()
    result = workflow.run([SimulationPhase(20.0, []), SimulationPhase(20.0, [])])
    assert calls == []
    assert result.network_volumes_m3 is not None
    assert result.network_volumes_m3[-1, 1] == 0.0


def test_an_unknown_node_or_a_missing_network_is_refused(tmp_path: Path) -> None:
    workflow = _workflow(tmp_path / "a")
    with pytest.raises(ValueError, match="node 5, which the network does not have"):
        workflow.run([SimulationPhase(10.0, [], network_inflow_m3s={5: 0.1})])
    plain = _workflow(tmp_path / "b", network=False)
    with pytest.raises(ValueError, match="no network runs"):
        plain.run([SimulationPhase(10.0, [], network_inflow_m3s={4: 0.1})])


@pytest.mark.parametrize("flow", [-0.1, float("nan"), float("inf")])
def test_a_bad_inflow_is_refused_when_the_phase_is_made(flow: float) -> None:
    with pytest.raises(ValueError, match="network inflow into node 4"):
        SimulationPhase(10.0, [], network_inflow_m3s={4: flow})
