# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false, reportUnknownArgumentType=false
"""A stage that ramps within a phase: a surge pushing water up a channel (needs Vulkan).

The channel slopes down to its ``down`` end, where a level rises from 8 m to 9 m,
as a storm surge does at a river mouth. The water at that end must follow the
level as it moves, restart its ramp with every phase, close the volume balance,
and come in smoother than the same rise made in steps.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest

from inundation.bench.open_boundary import Channel, _write_mesh
from inundation.workflow import (
    SimulationPhase,
    Stage,
    SWEWorkflow,
    Wall,
    WorkflowConfig,
    WorkflowResult,
    stage_phases,
)

from ._fixtures import requires_vulkan

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

pytestmark = requires_vulkan

LENGTH_M = 3000.0
WIDTH_M = 200.0
CELLS = 300
ACROSS = 4
SLOPE = 1e-3
MANNING = 0.03
LOW_M = 8.0
HIGH_M = 9.0
# Long next to the 1000 m the surge travels at ~3 m/s, so the water level
# near the boundary lags the stage by centimetres only.
RISE_S = 600.0
Backend = Literal["baseline", "gpu_resident_batch"]
# The baseline takes 5.4 to 9.5 s in each of the three tests below, the resident solver
# under 2 s.
BACKENDS = pytest.mark.parametrize(
    "backend", ["gpu_resident_batch", pytest.param("baseline", marks=pytest.mark.slow)]
)


def _bed(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return 10.0 - SLOPE * x


def _workflow(tmp_path: Path, backend: Backend, scheme: str = "fv1_heun") -> SWEWorkflow:
    channel = Channel(LENGTH_M, CELLS, WIDTH_M, _bed, across=ACROSS)
    path = tmp_path / "channel.parquet"
    if not path.exists():
        _write_mesh(channel, path)
    depth = np.maximum(LOW_M - _bed(channel.centres), 0.0).astype(np.float32)
    zeros = np.zeros(depth.size, dtype=np.float32)
    workflow = SWEWorkflow(
        WorkflowConfig(
            mesh_source=str(path),
            manning_n=MANNING,
            output_interval_s=50.0,
            dt_max=1.0,
            cfl_interval=1,
            progress=False,
            solver_impl=backend,
            scheme=scheme,
            capture_momentum_snapshots=True,
            initial_state_source={"h": depth, "hu": zeros, "hv": zeros},
            initial_state_order="original",
            open_boundaries=[channel.end(0.0, "up"), channel.end(LENGTH_M, "down")],
        )
    )
    workflow.prepare()
    return workflow


def _near_mouth(workflow: SWEWorkflow) -> NDArray[np.bool_]:
    assert workflow.geom is not None
    return workflow.geom.world_centroid[:, 0] > LENGTH_M - 50.0


def _level(workflow: SWEWorkflow, h: NDArray[np.float32], cells: NDArray[np.bool_]) -> float:
    assert workflow.geom is not None
    return float((h[cells] + workflow.geom.zb[cells]).mean())


def _at(result: WorkflowResult, t: float) -> int:
    """The last snapshot nearest t: baseline lands within a step of an output time."""
    times = np.asarray(result.snap_times)
    gap = np.abs(times - t)
    assert gap.min() < 2.0, f"no snapshot near {t} s"
    return int(np.flatnonzero(gap == gap.min())[-1])


def _initial_volume() -> float:
    x = (np.arange(CELLS) + 0.5) * LENGTH_M / CELLS
    depth = np.maximum(LOW_M - _bed(x), 0.0).astype(np.float32)
    return float(depth.astype(np.float64).sum() * (LENGTH_M / CELLS) * WIDTH_M)


@BACKENDS
def test_the_mouth_follows_a_rising_stage_across_phases(tmp_path: Path, backend: Backend) -> None:
    workflow = _workflow(tmp_path, backend)
    phases = stage_phases(
        [0.0, 0.5 * RISE_S, RISE_S, RISE_S + 300.0],
        [LOW_M, 0.5 * (LOW_M + HIGH_M), HIGH_M, HIGH_M],
        "down",
        {"up": Wall()},
    )
    result = workflow.run(phases)
    mouth = _near_mouth(workflow)
    # Each phase's ramp starts from its own start: a clock that ran on from the
    # run's start would overshoot by half the rise by the end of the second phase.
    for t, level in [(0.25 * RISE_S, 8.25), (0.5 * RISE_S, 8.5), (0.75 * RISE_S, 8.75)]:
        assert _level(workflow, result.snapshots[_at(result, t)], mouth) == pytest.approx(
            level, abs=0.04
        )
    assert _level(workflow, result.snapshots[_at(result, RISE_S)], mouth) == pytest.approx(
        HIGH_M, abs=0.04
    )
    assert _level(workflow, result.h_final, mouth) == pytest.approx(HIGH_M, abs=0.02)


@BACKENDS
def test_the_surge_flows_upstream_and_floods_dry_ground(tmp_path: Path, backend: Backend) -> None:
    workflow = _workflow(tmp_path, backend)
    result = workflow.run(
        [
            SimulationPhase(RISE_S, [], {"up": Wall(), "down": Stage(LOW_M, HIGH_M)}),
            SimulationPhase(RISE_S, [], {"up": Wall(), "down": Stage(HIGH_M)}),
        ]
    )
    assert workflow.geom is not None and result.hu_snapshots is not None
    x = workflow.geom.world_centroid[:, 0]
    # The bed upstream of 2000 m stands above 8 m: dry at the start.
    assert x[result.snapshots[0] > 0.01].min() > 2000.0
    assert x[result.h_final > 0.01].min() < 1800.0
    halfway = result.hu_snapshots[_at(result, 0.5 * RISE_S)]
    assert float(halfway[(x > 2000.0) & (x < 2900.0)].mean()) < -0.05


@BACKENDS
def test_the_balance_closes_while_the_stage_ramps(tmp_path: Path, backend: Backend) -> None:
    result = _workflow(tmp_path, backend).run(
        [SimulationPhase(RISE_S, [], {"up": Wall(), "down": Stage(LOW_M, HIGH_M)})]
    )
    went_in = result.boundary_volumes_m3["down"][-1, 1]
    went_out = result.boundary_volumes_m3["down"][-1, 0]
    initial = _initial_volume()
    assert went_in > 0.2 * initial
    balance = initial + went_in - went_out - result.volume_final_m3
    assert abs(balance) / initial < (1e-6 if backend == "gpu_resident_batch" else 1e-5)


def _steepest(workflow: SWEWorkflow, result: WorkflowResult) -> float:
    """Steepest water-surface slope along the wet reach over every snapshot: a bore's front."""
    assert workflow.geom is not None
    x = workflow.geom.world_centroid[:, 0]
    column = np.floor(x / (LENGTH_M / CELLS)).astype(np.int64)
    reach = np.arange(220, CELLS - 10)
    counts = np.bincount(column, minlength=CELLS)
    bed = np.bincount(column, workflow.geom.zb, minlength=CELLS) / counts
    slopes: list[float] = []
    for h in result.snapshots:
        level = bed + np.bincount(column, h, minlength=CELLS) / counts
        slopes.append(float(np.abs(np.diff(level[reach])).max()) / (LENGTH_M / CELLS))
    return max(slopes)


@pytest.mark.slow  # 2.6 s
def test_a_ramp_comes_in_smoother_than_steps(tmp_path: Path) -> None:
    steps = 4
    step_s = RISE_S / steps
    levels = np.linspace(LOW_M, HIGH_M, steps + 1)[1:]
    stepped: list[Any] = [
        SimulationPhase(step_s, [], {"up": Wall(), "down": Stage(float(level))}) for level in levels
    ]
    ramped = [SimulationPhase(RISE_S, [], {"up": Wall(), "down": Stage(LOW_M, HIGH_M)})]
    stepped_workflow = _workflow(tmp_path, "gpu_resident_batch")
    stepped_slope = _steepest(stepped_workflow, stepped_workflow.run(stepped))
    ramped_workflow = _workflow(tmp_path, "gpu_resident_batch")
    ramped_slope = _steepest(ramped_workflow, ramped_workflow.run(ramped))
    # The ramp's steepest slope is mostly friction (~1e-3 at 1 m/s over 1 m of
    # water); each step adds a bore some 3e-3 steep on top of it.
    assert ramped_slope < 0.5 * stepped_slope


@pytest.mark.slow  # 6.9 s
def test_both_backends_agree_on_a_ramp(tmp_path: Path) -> None:
    phases = [SimulationPhase(RISE_S, [], {"up": Wall(), "down": Stage(LOW_M, HIGH_M)})]
    resident = _workflow(tmp_path, "gpu_resident_batch").run(phases)
    baseline = _workflow(tmp_path, "baseline").run(phases)
    np.testing.assert_allclose(resident.h_final, baseline.h_final, atol=5e-3)


@pytest.mark.slow  # 2.4 s
def test_hancock_reads_the_ramp_at_mid_step(tmp_path: Path) -> None:
    def one_step(stage: Stage) -> WorkflowResult:
        workflow = _workflow(tmp_path, "gpu_resident_batch", "muscl_hancock")
        return workflow.run([SimulationPhase(0.25, [], {"up": Wall(), "down": stage})])

    ramped = one_step(Stage(LOW_M, HIGH_M))
    middle = one_step(Stage(0.5 * (LOW_M + HIGH_M)))
    assert ramped.steps_total == middle.steps_total == 1
    np.testing.assert_allclose(ramped.h_final, middle.h_final, atol=1e-6)
    assert np.abs(middle.h_final - one_step(Stage(HIGH_M)).h_final).max() > 1e-3
