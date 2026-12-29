# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportOptionalMemberAccess=false, reportAttributeAccessIssue=false, reportArgumentType=false
"""Infiltration on the GPU-resident solver (needs Vulkan).

A wet cell loses its rate times the time and never more than it holds; the kernel
against the float64 reference step; the balance with rain; no change without a rate.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pytest

from inundation.links import links_sidecar
from inundation.tuning import DRY_TOL_DEFAULT, GRAVITY_G
from inundation.workflow import SimulationPhase, SWEWorkflow, WorkflowConfig, WorkflowResult

from ._cpu_step import State, heun_step, infiltration_step, link_step
from ._fixtures import requires_vulkan
from ._links import Basin, depth_by_basin, first_row, link_row, write_links, write_mesh

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from ._links import Mesh

pytestmark = requires_vulkan

MANNING = 0.03
MM_H = 1.0 / 3.6e6
# A power of two: exact in ticks and in float32.
DT = 2.0**-10
ATOL_H = 2e-6
ATOL_Q = 2e-5

FLAT = Basin(0.0, 0.0, 4, 4, 2.0, 100.0)
HIGH = Basin(0.0, 0.0, 4, 4, 2.0, 100.0)
LOW = Basin(40.0, 0.0, 4, 4, 2.0, 98.0)
FILM = Basin(80.0, 0.0, 2, 2, 2.0, 99.0)


def _mesh(
    tmp_path: Path,
    basins: list[Basin],
    rates: NDArray[np.float64] | list[float] | None,
    **columns: Any,
) -> Mesh:
    if rates is not None:
        columns["infiltration_mm_h"] = pa.array(np.asarray(rates, dtype=np.float64))
    return write_mesh(tmp_path / "mesh.parquet", basins, columns=columns)


def _workflow(
    mesh: Mesh,
    depth: NDArray[np.float32] | None = None,
    *,
    hu: NDArray[np.float32] | None = None,
    **fields: Any,
) -> SWEWorkflow:
    values: dict[str, Any] = {
        "mesh_source": str(mesh.path),
        "manning_n": MANNING,
        "output_interval_s": 10.0,
        "dt_max": 1.0,
        "cfl_interval": 1,
        "progress": False,
        "track_clamp_mass": True,
    }
    if depth is not None:
        zeros = np.zeros(depth.size, dtype=np.float32)
        values["initial_state_source"] = {
            "h": depth,
            "hu": zeros if hu is None else hu,
            "hv": zeros,
        }
        values["initial_state_order"] = "original"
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
        solver.download_h_precise(),
        solver.download_hu().astype(np.float64),
        solver.download_hv().astype(np.float64),
    )


def _volume(workflow: SWEWorkflow, depth: NDArray[np.float64]) -> float:
    return float((depth * workflow.geom.area.astype(np.float64)).sum())


# ── Exactly the rate, and never below zero ───────────────────────────────────


@pytest.mark.slow  # 2.1 s
def test_a_flat_wet_basin_loses_its_rate_times_the_time(tmp_path: Path) -> None:
    # 3600 mm/h is 1 mm/s; every second cell has no rate.
    rates = np.where(np.arange(16) % 2 == 0, 3600.0, 0.0)
    mesh = _mesh(tmp_path, [FLAT], rates)
    workflow = _workflow(mesh, np.full(16, 0.25, dtype=np.float32))
    steps = 64
    # One step: nothing has moved yet, so each cell shows its own loss.
    after = _steps(workflow, 1)
    lost = np.where(rates[workflow.perm] > 0.0, 1e-3 * DT, 0.0)
    np.testing.assert_allclose(0.25 - after.h, lost, rtol=1e-6, atol=1e-12)
    # Many steps: the water levels out, and the basin as a whole has lost rate x time
    # on the eight cells that take water.
    workflow = _workflow(mesh, np.full(16, 0.25, dtype=np.float32))
    after = _steps(workflow, steps)
    solver: Any = workflow.solver
    taken = solver.download_infiltrated()
    assert taken.shape == (16,)
    expected = 8 * 4.0 * 1e-3 * steps * DT
    assert _volume(workflow, taken) == pytest.approx(expected, rel=1e-6)
    assert (taken[rates[workflow.perm] == 0.0] == 0.0).all()
    start = 16 * 4.0 * 0.25
    assert _volume(workflow, after.h) + _volume(workflow, taken) == pytest.approx(start, rel=2e-7)


def test_a_basin_run_dry_ends_at_zero_with_all_its_water_in_the_tally(tmp_path: Path) -> None:
    mesh = _mesh(tmp_path, [FLAT], [3.6e6 * 0.5] * 16)
    depth = np.full(16, 0.01, dtype=np.float32)
    depth[::3] = 0.0101
    workflow = _workflow(mesh, depth)
    result = workflow.run([SimulationPhase(0.25, [])])
    # 0.5 m/s takes 1 cm in 0.02 s; the run is twelve times as long.
    np.testing.assert_array_equal(result.h_final, np.zeros(16, dtype=np.float32))
    np.testing.assert_array_equal(result.hu_final, np.zeros(16, dtype=np.float32))
    assert result.volume_final_m3 == 0.0
    start = float((depth.astype(np.float64) * 4.0).sum())
    assert _lost(result)[0] == pytest.approx(start, rel=1e-6)
    assert all((h >= 0.0).all() for h in result.snapshots)
    assert result.clamp_mass_m3 == 0.0


def test_a_cell_that_holds_less_than_a_step_takes_is_emptied_not_overdrawn(
    tmp_path: Path,
) -> None:
    rates = np.zeros(16)
    rates[5] = 3.6e6 * 10.0  # 10 m/s: a step asks for 1 cm
    mesh = _mesh(tmp_path, [FLAT], rates)
    depth = np.zeros(16, dtype=np.float32)
    depth[5] = 0.004
    workflow = _workflow(mesh, depth)
    after = _steps(workflow, 1)
    solver: Any = workflow.solver
    cell = int(np.flatnonzero(workflow.perm == 5)[0])
    assert after.h[cell] == 0.0
    assert (after.h >= 0.0).all()
    taken = solver.download_infiltrated()
    # The step's fluxes ran first, so the cell held a little less than 4 mm.
    assert 0.0 < taken[cell] <= 0.004 + 1e-9
    assert _volume(workflow, after.h) + _volume(workflow, taken) == pytest.approx(
        0.004 * 4.0, rel=1e-6
    )


def _lost(result: WorkflowResult) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """A run's infiltrated volume, its series and the depth per cell, all present."""
    total, series, depth = (
        result.infiltrated_m3,
        result.infiltrated_snapshots_m3,
        result.infiltrated_depth_m,
    )
    assert total is not None
    assert series is not None
    assert depth is not None
    return total, series, depth


# ── With rain ────────────────────────────────────────────────────────────────


def _rained(tmp_path: Path, rain_mm_h: float, rate_mm_h: float) -> tuple[WorkflowResult, float]:
    mesh = _mesh(tmp_path, [FLAT], [rate_mm_h] * 16)
    workflow = _workflow(mesh, dt_max=0.25, output_interval_s=5.0)
    result = workflow.run([SimulationPhase(20.0, [], rain_m_per_s=rain_mm_h * MM_H)])
    return result, 16 * 4.0


def test_rain_below_the_rate_leaves_every_cell_dry(tmp_path: Path) -> None:
    result, _ = _rained(tmp_path, rain_mm_h=30.0, rate_mm_h=60.0)
    for h in result.snapshots:
        np.testing.assert_array_equal(h, np.zeros(16, dtype=np.float32))
    assert result.volume_final_m3 == 0.0
    assert _lost(result)[0] == pytest.approx(result.volume_injected_m3, rel=1e-6)
    assert result.volume_injected_m3 == pytest.approx(16 * 4.0 * 30.0 * MM_H * 20.0, rel=1e-6)


def test_rain_above_the_rate_leaves_the_difference(tmp_path: Path) -> None:
    result, area = _rained(tmp_path, rain_mm_h=9000.0, rate_mm_h=3600.0)
    total, series, depth = _lost(result)
    assert total == pytest.approx(area * 3600.0 * MM_H * 20.0, rel=1e-5)
    assert result.volume_final_m3 == pytest.approx(area * 5400.0 * MM_H * 20.0, rel=1e-5)
    gap = result.volume_injected_m3 - total - result.volume_final_m3
    assert abs(gap) < 1e-6 * result.volume_injected_m3
    # Cumulative, one entry per snapshot, starting at zero.
    assert series.shape == (len(result.snap_times),)
    assert series[0] == 0.0
    assert (np.diff(series) > 0.0).all()
    assert series[-1] == pytest.approx(total, rel=1e-12)
    np.testing.assert_allclose(depth, 3600.0 * MM_H * 20.0, rtol=1e-5)


def test_the_tally_carries_across_phases(tmp_path: Path) -> None:
    mesh = _mesh(tmp_path, [FLAT], [3600.0] * 16)
    workflow = _workflow(mesh, dt_max=0.25, output_interval_s=5.0)
    rain = 9000.0 * MM_H
    result = workflow.run([SimulationPhase(10.0, [], rain_m_per_s=rain), SimulationPhase(10.0, [])])
    area = 16 * 4.0
    total, series, _ = _lost(result)
    # 10 s of rain at 2.5 mm/s, 20 s of loss at 1 mm/s: 5 mm stay.
    assert total == pytest.approx(area * 0.020, rel=1e-5)
    assert result.volume_final_m3 == pytest.approx(area * 0.005, rel=1e-4)
    gap = result.volume_injected_m3 - total - result.volume_final_m3
    assert abs(gap) < 1e-6 * result.volume_injected_m3
    assert (np.diff(series) >= 0.0).all()


# ── Against the reference ────────────────────────────────────────────────────


def _surge(tmp_path: Path, *, link: bool = False) -> SWEWorkflow:
    """A step in the water, uneven rates, and a basin of film that one step empties."""
    rng = np.random.default_rng(3)
    rates = rng.uniform(0.0, 3.6e6 * 2.0, 36)
    rates[rng.random(36) < 0.3] = 0.0
    rates[32:] = 3.6e6 * 2.0  # 2 m/s: a step asks for 2 mm of the film's half millimetre
    mesh = _mesh(tmp_path, [HIGH, LOW, FILM], rates)
    if link:
        row = link_row(mesh, 0, first_row(mesh, 0, 5), first_row(mesh, 1, 6))
        write_links(links_sidecar(mesh.path), [row])
    depth = depth_by_basin(mesh, [1.0, 0.3, 0.0005])
    upper = mesh.basin == 0
    depth[upper & (mesh.centre[:, 0] > mesh.centre[upper, 0].mean())] = 0.4
    hu = np.where(upper, 0.2 * np.sin(mesh.centre[:, 0]), 0.0).astype(np.float32)
    return _workflow(mesh, depth, hu=hu)


def _reference(workflow: SWEWorkflow, steps: int) -> tuple[State, NDArray[np.float64]]:
    """The same steps in float64: a Heun step, the infiltration, then the links."""
    geom, solver = workflow.geom, workflow.solver
    s = State(*(np.asarray(a, dtype=np.float64) for a in (solver._h0, solver._hu0, solver._hv0)))
    n = np.full(geom.N, MANNING, dtype=np.float64)
    rate = workflow.infiltration_rate.astype(np.float64)
    final = inv_scale = None
    if workflow.infiltration_final is not None:
        final = workflow.infiltration_final.astype(np.float64)
        scale = workflow.infiltration_scale_m.astype(np.float64)
        inv_scale = np.divide(1.0, scale, out=np.zeros_like(scale), where=scale > 0.0)
    total = np.zeros(geom.N)
    for _ in range(steps):
        s = heun_step(geom, s, n, DT, g=GRAVITY_G, dry_tol=DRY_TOL_DEFAULT)
        s, taken = infiltration_step(
            rate, s, DT, dry_tol=DRY_TOL_DEFAULT, final=final, inv_scale=inv_scale, taken=total
        )
        total += taken
        if workflow.links.n:
            s, _ = link_step(workflow.links, geom.area, s, DT, g=GRAVITY_G, dry_tol=DRY_TOL_DEFAULT)
    return s, total


@pytest.mark.parametrize("link", [False, True], ids=["alone", "with-a-link"])
def test_steps_match_the_reference(link: bool, tmp_path: Path) -> None:
    steps = 8
    workflow = _surge(tmp_path, link=link)
    assert workflow.links.n == int(link)
    expected, taken = _reference(workflow, steps)
    got = _steps(workflow, steps)
    np.testing.assert_allclose(got.h, expected.h, atol=ATOL_H)
    np.testing.assert_allclose(got.hu, expected.hu, atol=ATOL_Q)
    np.testing.assert_allclose(got.hv, expected.hv, atol=ATOL_Q)
    solver: Any = workflow.solver
    np.testing.assert_allclose(solver.download_infiltrated(), taken, atol=ATOL_H)
    # The case has a cell that ran dry and cells that lost part of their water.
    assert (taken > 0.0).sum() > 10
    assert ((expected.h == 0.0) & (taken > 0.0)).any()
    assert (got.h >= 0.0).all()


def test_water_leaves_with_its_velocity(tmp_path: Path) -> None:
    mesh = _mesh(tmp_path, [FLAT], [3.6e6 * 4.0] * 16)
    depth = np.full(16, 0.5, dtype=np.float32)
    hu = np.full(16, 0.25, dtype=np.float32)
    plain = write_mesh(tmp_path / "plain.parquet", [FLAT])
    lossy = _steps(_workflow(mesh, depth, hu=hu), 1)
    kept = _steps(_workflow(plain, depth, hu=hu), 1)
    # One step takes 4 m/s x dt off every cell; the speed is what it is without the loss.
    np.testing.assert_allclose(kept.h - lossy.h, 4.0 * DT, rtol=1e-5)
    np.testing.assert_allclose(lossy.hu / lossy.h, kept.hu / kept.h, rtol=1e-5)


def test_a_cell_left_under_the_dry_tolerance_keeps_no_momentum(tmp_path: Path) -> None:
    # One step takes 3.95 mm of 4 mm: water stays, but too little to carry momentum.
    mesh = _mesh(tmp_path, [FLAT], [3.6e6 * 0.00395 / DT] * 16)
    depth = np.full(16, 0.004, dtype=np.float32)
    after = _steps(_workflow(mesh, depth, hu=np.full(16, 1e-3, dtype=np.float32)), 1)
    assert (after.h > 0.0).all()
    assert (after.h < DRY_TOL_DEFAULT).all()
    np.testing.assert_array_equal(after.hu, np.zeros(16))
    np.testing.assert_array_equal(after.hv, np.zeros(16))


# ── No change without a rate ─────────────────────────────────────────────────


def _bits(workflow: SWEWorkflow, steps: int = 16) -> tuple[bytes, bytes, bytes]:
    solver: Any = workflow.solver
    solver.run(
        t_end=steps * DT,
        output_interval_s=steps * DT,
        dt_max=DT,
        dt_init=DT,
        cfl_interval=1,
        progress=False,
    )
    return (
        solver.download_h().tobytes(),
        solver.download_hu().tobytes(),
        solver.download_hv().tobytes(),
    )


def _moving(mesh: Mesh, **fields: Any) -> SWEWorkflow:
    depth = depth_by_basin(mesh, [1.0, 0.3])
    depth[::5] = 0.6
    hu = (0.2 * np.sin(mesh.centre[:, 0])).astype(np.float32)
    return _workflow(mesh, depth, hu=hu, **fields)


@pytest.mark.slow  # 4.7 s
def test_a_mesh_without_a_rate_runs_bit_identical(tmp_path: Path) -> None:
    for name in ("plain", "zeros", "rates"):
        (tmp_path / name).mkdir()
    plain = write_mesh(tmp_path / "plain" / "mesh.parquet", [HIGH, LOW])
    zeros = _mesh(tmp_path / "zeros", [HIGH, LOW], [0.0] * 32)
    rates = _mesh(tmp_path / "rates", [HIGH, LOW], [3600.0] * 32)
    base = _bits(_moving(plain))
    assert _bits(_moving(zeros)) == base
    assert _bits(_moving(rates, use_infiltration=False)) == base
    # And the rate does change the run, so the comparison above is not empty.
    assert _bits(_moving(rates)) != base
    off: Any = _moving(zeros).solver
    assert off.download_infiltrated() is None


def test_building_cells_keep_their_water(tmp_path: Path) -> None:
    building: list[int | None] = [None] * 16
    building[6] = 9
    mesh = _mesh(tmp_path, [FLAT], [3.6e6] * 16, building_id=pa.array(building, pa.int64()))
    workflow = _workflow(mesh, np.full(16, 0.25, dtype=np.float32))
    _steps(workflow, 1)
    solver: Any = workflow.solver
    taken = solver.download_infiltrated()
    cell = int(np.flatnonzero(workflow.perm == 6)[0])
    assert taken[cell] == 0.0
    np.testing.assert_allclose(np.delete(taken, cell), DT, rtol=1e-6)


def test_repeat_runs_with_infiltration_are_bit_identical(tmp_path: Path) -> None:
    rates = np.linspace(0.0, 3.6e6, 32)
    mesh = _mesh(tmp_path, [HIGH, LOW], rates)
    first = _moving(mesh)
    bits = _bits(first, 32)
    tally = first.solver.download_infiltrated().tobytes()
    second = _moving(mesh)
    assert _bits(second, 32) == bits
    assert second.solver.download_infiltrated().tobytes() == tally
    # The same solver again: a run that does not resume starts its tally at zero.
    assert _bits(first, 32) == bits
    assert first.solver.download_infiltrated().tobytes() == tally


# ── A rate that decays (docs/implementation/37-decaying-infiltration/plan.md) ─


def _decay_mesh(
    tmp_path: Path,
    basins: list[Basin],
    rates: NDArray[np.float64] | list[float],
    final: NDArray[np.float64] | list[float],
    scale_mm: NDArray[np.float64] | list[float],
    name: str = "mesh.parquet",
) -> Mesh:
    columns = {
        "infiltration_mm_h": pa.array(np.asarray(rates, dtype=np.float64)),
        "infiltration_final_mm_h": pa.array(np.asarray(final, dtype=np.float64)),
        "infiltration_scale_mm": pa.array(np.asarray(scale_mm, dtype=np.float64)),
    }
    return write_mesh(tmp_path / name, basins, columns=columns)


def _closed_form(
    f0: NDArray[np.float64], fc: NDArray[np.float64], scale: NDArray[np.float64], t: float
) -> NDArray[np.float64]:
    """Depth taken by a cell kept wet for ``t``: rates in m/s, scale in m."""
    return scale * np.log((f0 * np.exp(fc * t / scale) - (f0 - fc)) / fc)


def _taken_from(
    start: float, f0: float, fc: float, scale: float, supply: float, seconds: float
) -> float:
    """Depth a dry cell takes under ``supply`` for ``seconds``, having taken ``start``."""
    taken, dt = start, 1e-4
    for _ in range(round(seconds / dt)):
        taken += min(supply, fc + (f0 - fc) * np.exp(-taken / scale)) * dt
    return taken - start


def test_a_basin_kept_wet_follows_the_closed_form(tmp_path: Path) -> None:
    # Rates near 0.2 m/s and scales near 0.2 m: the rate falls by a third in half a
    # second, and by a thousandth in one step.
    rng = np.random.default_rng(11)
    f0 = rng.uniform(0.15, 0.25, 16)
    fc = f0 * rng.uniform(0.1, 0.5, 16)
    scale = rng.uniform(0.15, 0.25, 16)
    mesh = _decay_mesh(tmp_path, [FLAT], f0 * 3.6e6, fc * 3.6e6, scale * 1e3)
    workflow = _workflow(mesh, np.full(16, 1.0, dtype=np.float32))
    steps = 512
    after = _steps(workflow, steps)
    solver: Any = workflow.solver
    taken = solver.download_infiltrated()
    perm = workflow.perm
    expected = _closed_form(f0[perm], fc[perm], scale[perm], steps * DT)
    np.testing.assert_allclose(taken, expected, rtol=2e-3)
    # It is not the constant rate, and not the final rate either.
    assert (taken < 0.97 * f0[perm] * steps * DT).all()
    assert (taken > 1.1 * fc[perm] * steps * DT).all()
    assert (after.h > 0.5).all()
    assert _volume(workflow, after.h) + _volume(workflow, taken) == pytest.approx(64.0, rel=1e-6)


@pytest.mark.slow  # 2.1 s
def test_a_cell_wetted_again_resumes_where_its_soil_stands(tmp_path: Path) -> None:
    # Rain that all infiltrates, a dry spell, then rain above the rate: the second
    # rain meets a soil that has already taken the first.
    f0, fc, scale = 3600.0 * MM_H, 360.0 * MM_H, 0.004
    mesh = _decay_mesh(tmp_path, [FLAT], [3600.0] * 16, [360.0] * 16, [4.0] * 16)
    workflow = _workflow(mesh, dt_max=0.05, output_interval_s=1.0)
    first, second = 300.0 * MM_H, 9000.0 * MM_H
    result = workflow.run(
        [
            SimulationPhase(20.0, [], rain_m_per_s=first),
            SimulationPhase(5.0, []),
            SimulationPhase(4.0, [], rain_m_per_s=second),
        ]
    )
    _, series, depth = _lost(result)
    area = 16 * 4.0
    times = np.asarray(result.snap_times)
    at_25 = series[np.argmin(np.abs(times - 25.0))] / area
    # The first rain is below the final rate, so the soil took all of it and is dry.
    assert at_25 == pytest.approx(first * 20.0, rel=1e-4)
    in_second = float(depth.mean()) - at_25
    resumed = _taken_from(first * 20.0, f0, fc, scale, second, 4.0)
    fresh = _taken_from(0.0, f0, fc, scale, second, 4.0)
    assert in_second == pytest.approx(resumed, rel=5e-3)
    assert fresh > 1.3 * resumed
    gap = result.volume_injected_m3 - series[-1] - result.volume_final_m3
    assert abs(gap) < 1e-6 * result.volume_injected_m3


def test_rain_below_the_final_rate_leaves_a_decaying_cell_dry(tmp_path: Path) -> None:
    mesh = _decay_mesh(tmp_path, [FLAT], [600.0] * 16, [60.0] * 16, [1.0] * 16)
    workflow = _workflow(mesh, dt_max=0.25, output_interval_s=5.0)
    result = workflow.run([SimulationPhase(20.0, [], rain_m_per_s=30.0 * MM_H)])
    for h in result.snapshots:
        np.testing.assert_array_equal(h, np.zeros(16, dtype=np.float32))
    assert _lost(result)[0] == pytest.approx(result.volume_injected_m3, rel=1e-6)


def _decaying_surge(tmp_path: Path) -> SWEWorkflow:
    """The surge of ``_surge`` with a final rate and a scale on every cell."""
    rng = np.random.default_rng(5)
    rates = rng.uniform(0.2, 2.0, 36) * 3.6e6
    rates[rng.random(36) < 0.3] = 0.0
    rates[32:] = 3.6e6 * 2.0
    final = rates * rng.uniform(0.0, 1.0, 36)
    final[::5] = rates[::5]  # some cells do not decay
    scale = rng.uniform(2.0, 40.0, 36)
    mesh = _decay_mesh(tmp_path, [HIGH, LOW, FILM], rates, final, scale)
    depth = depth_by_basin(mesh, [1.0, 0.3, 0.0005])
    upper = mesh.basin == 0
    depth[upper & (mesh.centre[:, 0] > mesh.centre[upper, 0].mean())] = 0.4
    hu = np.where(upper, 0.2 * np.sin(mesh.centre[:, 0]), 0.0).astype(np.float32)
    return _workflow(mesh, depth, hu=hu)


def test_decaying_steps_match_the_reference(tmp_path: Path) -> None:
    steps = 24
    workflow = _decaying_surge(tmp_path)
    assert workflow.infiltration_final is not None
    expected, taken = _reference(workflow, steps)
    got = _steps(workflow, steps)
    np.testing.assert_allclose(got.h, expected.h, atol=ATOL_H)
    np.testing.assert_allclose(got.hu, expected.hu, atol=ATOL_Q)
    np.testing.assert_allclose(got.hv, expected.hv, atol=ATOL_Q)
    solver: Any = workflow.solver
    np.testing.assert_allclose(solver.download_infiltrated(), taken, atol=ATOL_H)
    # The decay shows: the same steps at the constant rate take visibly more.
    rate = workflow.infiltration_rate.astype(np.float64)
    decays = workflow.infiltration_final.astype(np.float64) < 0.5 * rate
    wet = decays & (expected.h > 0.1)
    assert wet.sum() >= 4
    assert (taken[wet] < 0.97 * rate[wet] * steps * DT).all()
    assert ((expected.h == 0.0) & (taken > 0.0)).any()
    assert (got.h >= 0.0).all()


@pytest.mark.slow  # 2.9 s
def test_a_final_rate_equal_to_the_rate_runs_bit_identical(tmp_path: Path) -> None:
    rates = np.linspace(3.6e5, 3.6e6, 32)
    constant = _mesh(tmp_path, [HIGH, LOW], rates)
    same = _decay_mesh(tmp_path, [HIGH, LOW], rates, rates, [5.0] * 32, name="same.parquet")
    assert _bits(_moving(same)) == _bits(_moving(constant))
    decaying = _decay_mesh(
        tmp_path, [HIGH, LOW], rates, rates / 2.0, [5.0] * 32, name="decay.parquet"
    )
    assert _bits(_moving(decaying)) != _bits(_moving(constant))


def test_repeat_runs_with_a_decaying_rate_are_bit_identical(tmp_path: Path) -> None:
    rates = np.linspace(3.6e5, 3.6e6, 32)
    mesh = _decay_mesh(tmp_path, [HIGH, LOW], rates, rates / 4.0, [3.0] * 32)
    assert _bits(_moving(mesh)) == _bits(_moving(mesh))
