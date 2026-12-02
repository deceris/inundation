# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Infiltration on the host: reading the mesh column and handing it to the solver."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pytest

from inundation.mesh.cache import geometry_cache_key
from inundation.mesh.loader import load_mesh_infiltration, load_mesh_infiltration_decay
from inundation.workflow import SWEWorkflow, WorkflowConfig

from ._cpu_step import State, infiltration_step
from ._fixtures import CapturingSolver, stub_solver_backends
from ._links import Basin, write_mesh

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from ._links import Mesh

MM_H = 1.0 / 3.6e6
BASINS = [Basin(0.0, 0.0, 4, 4, 2.0, 100.0), Basin(40.0, 0.0, 4, 4, 2.0, 98.0)]
N = 32


def _rates() -> list[float | None]:
    """A different rate on every cell, with two empty and one zero."""
    values: list[float | None] = [float(3 + k) for k in range(N)]
    values[4] = None
    values[9] = float("nan")
    values[20] = 0.0
    return values


def _mesh(tmp_path: Path, rates: Sequence[float | None] | None = None, **columns: Any) -> Mesh:
    if rates is not None:
        columns["infiltration_mm_h"] = pa.array(rates, pa.float64(), from_pandas=False)
    return write_mesh(tmp_path / "mesh.parquet", BASINS, columns=columns)


def _prepared(monkeypatch: pytest.MonkeyPatch, mesh: Mesh, **fields: object) -> SWEWorkflow:
    stub_solver_backends(monkeypatch)
    values: dict[str, object] = {
        "mesh_source": str(mesh.path),
        "manning_n": 0.03,
        "output_interval_s": 1.0,
        "dt_max": 0.1,
        "cfl_interval": 1,
        "progress": False,
    }
    values.update(fields)
    workflow = SWEWorkflow(WorkflowConfig(**values))  # type: ignore[arg-type]
    workflow.prepare()
    return workflow


def test_the_column_is_read_in_file_order_with_empties_as_zero(tmp_path: Path) -> None:
    mesh = _mesh(tmp_path, _rates())
    loaded = load_mesh_infiltration(str(mesh.path))
    assert loaded is not None
    rates, buildings = loaded
    expected = np.array([0.0 if v is None or v != v else v for v in _rates()])
    np.testing.assert_array_equal(rates, expected)
    assert buildings == 0


def test_a_mesh_without_the_column_has_no_rates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesh = _mesh(tmp_path)
    assert load_mesh_infiltration(str(mesh.path)) is None
    workflow = _prepared(monkeypatch, mesh)
    assert workflow.infiltration_rate is None
    assert isinstance(workflow.solver, CapturingSolver)
    assert workflow.solver.infiltration is None


def test_the_rates_reach_the_solver_in_its_own_cell_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesh = _mesh(tmp_path, _rates())
    workflow = _prepared(monkeypatch, mesh)
    geom, perm = workflow.geom, workflow.perm
    assert geom is not None
    assert perm is not None
    assert isinstance(workflow.solver, CapturingSolver)
    handed = workflow.solver.infiltration
    assert handed is not None
    assert handed.dtype == np.float32
    in_file = np.array([0.0 if v is None or v != v else v for v in _rates()])
    np.testing.assert_allclose(handed, (in_file[perm] * MM_H).astype(np.float32), rtol=1e-7)
    # The cell the solver holds at i is the file's row perm[i]: check it by position.
    origin = np.asarray(geom.origin, dtype=np.float64)
    np.testing.assert_allclose(geom.centroid + origin, mesh.centre[perm], atol=1e-3)
    assert not np.array_equal(perm, np.arange(N))


@pytest.mark.parametrize(("bad", "word"), [(-1.0, "negative"), (float("inf"), "finite")])
def test_a_rate_that_cannot_be_is_refused_with_its_row(
    tmp_path: Path, bad: float, word: str
) -> None:
    rates = _rates()
    rates[13] = bad
    mesh = _mesh(tmp_path, rates)
    with pytest.raises(ValueError, match=rf"infiltration_mm_h.*{word}.*row 13"):
        load_mesh_infiltration(str(mesh.path))


def test_building_cells_never_infiltrate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    building: list[int | None] = [None] * N
    building[2], building[17] = 71, 72
    mesh = _mesh(tmp_path, [10.0] * N, building_id=pa.array(building, pa.int64()))
    loaded = load_mesh_infiltration(str(mesh.path))
    assert loaded is not None
    rates, buildings = loaded
    assert buildings == 2
    assert rates[2] == 0.0
    assert rates[17] == 0.0
    assert (np.delete(rates, [2, 17]) == 10.0).all()
    workflow = _prepared(monkeypatch, mesh)
    assert workflow.infiltration_rate is not None
    assert int((workflow.infiltration_rate == 0.0).sum()) == 2


def test_infiltration_can_be_switched_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mesh = _mesh(tmp_path, _rates())
    workflow = _prepared(monkeypatch, mesh, use_infiltration=False)
    assert workflow.infiltration_rate is None
    assert isinstance(workflow.solver, CapturingSolver)
    assert workflow.solver.infiltration is None


def test_a_column_of_zeros_hands_the_solver_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesh = _mesh(tmp_path, [0.0] * N)
    workflow = _prepared(monkeypatch, mesh)
    assert isinstance(workflow.solver, CapturingSolver)
    assert workflow.solver.infiltration is None


@pytest.mark.parametrize("backend", ["baseline", "fixed_dt_batch_barrier"])
def test_a_backend_without_the_kernel_refuses_a_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    mesh = _mesh(tmp_path, _rates())
    with pytest.raises(ValueError, match="infiltration is not supported by solver_impl"):
        _prepared(monkeypatch, mesh, solver_impl=backend)
    assert _prepared(monkeypatch, mesh, solver_impl=backend, use_infiltration=False)


def test_the_log_says_what_was_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    building: list[int | None] = [None] * N
    building[2] = 71
    mesh = _mesh(tmp_path, _rates(), building_id=pa.array(building, pa.int64()))
    _prepared(monkeypatch, mesh, progress=True)
    out = capsys.readouterr().out
    assert "[prepare] infiltration: 28 of 32 cells take water" in out
    assert "3 to 34 mm/h" in out
    assert "1 building cell set to zero" in out


def test_a_changed_column_changes_the_geometry_cache_key(tmp_path: Path) -> None:
    plain = geometry_cache_key(_mesh(tmp_path).path, use_hilbert_reorder=True)
    with_rates = geometry_cache_key(_mesh(tmp_path, _rates()).path, use_hilbert_reorder=True)
    other = _rates()
    other[0] = 99.0
    changed = geometry_cache_key(_mesh(tmp_path, other).path, use_hilbert_reorder=True)
    assert len({plain, with_rates, changed}) == 3


def test_the_reference_takes_the_rate_or_all_a_cell_holds() -> None:
    h = np.array([0.5, 1e-3, 0.0, 0.2, 5e-5])
    hu = np.array([1.0, 1e-3, 0.0, 0.4, 1e-5])
    rate = np.array([0.1, 0.1, 0.1, 0.0, 0.0])
    after, taken = infiltration_step(rate, State(h, hu, np.zeros(5)), 0.5, dry_tol=1e-4)
    np.testing.assert_allclose(taken, [0.05, 1e-3, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(after.h, [0.45, 0.0, 0.0, 0.2, 5e-5])
    # Velocity stays where water stays; an emptied cell keeps no momentum.
    np.testing.assert_allclose(after.hu, [0.9, 0.0, 0.0, 0.4, 1e-5])
    assert (after.h >= 0.0).all()


# ── A rate that decays (docs/implementation/37-decaying-infiltration/plan.md) ─


def _decaying(tmp_path: Path, **over: Any) -> Mesh:
    """Rates that differ per cell, a final rate of a third and a scale per cell."""
    rates = [float(30 + k) for k in range(N)]
    columns: dict[str, Any] = {
        "infiltration_final_mm_h": [r / 3.0 for r in rates],
        "infiltration_scale_mm": [float(8 + k) for k in range(N)],
    }
    columns.update(over)
    arrays = {
        name: pa.array(values, pa.float64(), from_pandas=False)
        for name, values in columns.items()
        if values is not None
    }
    return _mesh(tmp_path, rates, **arrays)


def test_a_mesh_with_only_the_rate_does_not_decay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesh = _mesh(tmp_path, _rates())
    loaded = load_mesh_infiltration(str(mesh.path))
    assert loaded is not None
    assert load_mesh_infiltration_decay(str(mesh.path), loaded[0]) is None
    workflow = _prepared(monkeypatch, mesh)
    assert isinstance(workflow.solver, CapturingSolver)
    assert workflow.solver.infiltration_final is None
    assert workflow.solver.infiltration_scale is None


def test_the_final_rate_and_the_scale_reach_the_solver_in_its_cell_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesh = _decaying(tmp_path)
    workflow = _prepared(monkeypatch, mesh)
    perm = workflow.perm
    assert perm is not None
    assert isinstance(workflow.solver, CapturingSolver)
    final, scale = workflow.solver.infiltration_final, workflow.solver.infiltration_scale
    assert final is not None
    assert scale is not None
    in_file = np.arange(N, dtype=np.float64)
    np.testing.assert_allclose(final, ((30.0 + in_file[perm]) / 3.0 * MM_H), rtol=1e-6)
    # millimetres in the file, metres in the solver
    np.testing.assert_allclose(scale, (8.0 + in_file[perm]) * 1e-3, rtol=1e-6)
    assert final.dtype == np.float32
    assert scale.dtype == np.float32


def test_an_empty_final_rate_is_the_initial_rate(tmp_path: Path) -> None:
    final: list[float | None] = [10.0] * N
    final[3] = None
    final[7] = float("nan")
    scale: list[float | None] = [5.0] * N
    scale[3] = None  # no scale is needed where the rate does not decay
    mesh = _decaying(tmp_path, infiltration_final_mm_h=final, infiltration_scale_mm=scale)
    rates = load_mesh_infiltration(str(mesh.path))
    assert rates is not None
    loaded = load_mesh_infiltration_decay(str(mesh.path), rates[0])
    assert loaded is not None
    assert loaded[0][3] == rates[0][3]
    assert loaded[0][7] == rates[0][7]
    assert loaded[0][5] == 10.0


def test_a_final_rate_equal_to_the_rate_everywhere_is_the_constant_form(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rates = [float(30 + k) for k in range(N)]
    mesh = _decaying(tmp_path, infiltration_final_mm_h=rates)
    workflow = _prepared(monkeypatch, mesh)
    assert isinstance(workflow.solver, CapturingSolver)
    assert workflow.solver.infiltration is not None
    assert workflow.solver.infiltration_final is None


@pytest.mark.parametrize(
    ("column", "bad", "word"),
    [
        ("infiltration_final_mm_h", 500.0, "above"),
        ("infiltration_final_mm_h", -1.0, "negative"),
        ("infiltration_final_mm_h", float("inf"), "finite"),
        ("infiltration_scale_mm", 0.0, "above zero"),
        ("infiltration_scale_mm", -3.0, "above zero"),
        ("infiltration_scale_mm", float("inf"), "finite"),
        ("infiltration_scale_mm", None, "above zero"),
    ],
)
def test_a_decay_that_cannot_be_is_refused_with_its_row(
    tmp_path: Path, column: str, bad: float | None, word: str
) -> None:
    values: list[float | None] = (
        [10.0] * N if column == "infiltration_final_mm_h" else [float(8 + k) for k in range(N)]
    )
    values[13] = bad
    mesh = _decaying(tmp_path, **{column: values})
    rates = load_mesh_infiltration(str(mesh.path))
    assert rates is not None
    with pytest.raises(ValueError, match=rf"{column}.*{word}.*row 13"):
        load_mesh_infiltration_decay(str(mesh.path), rates[0])


def test_a_final_rate_without_a_scale_column_is_refused(tmp_path: Path) -> None:
    mesh = _decaying(tmp_path, infiltration_scale_mm=None)
    rates = load_mesh_infiltration(str(mesh.path))
    assert rates is not None
    with pytest.raises(ValueError, match="infiltration_scale_mm"):
        load_mesh_infiltration_decay(str(mesh.path), rates[0])


def test_a_building_cell_has_no_final_rate_either(tmp_path: Path) -> None:
    building: list[int | None] = [None] * N
    building[2] = 71
    # a building on row 2, whose three values are all above zero in the file
    mesh = _mesh(
        tmp_path,
        [30.0] * N,
        infiltration_final_mm_h=pa.array([10.0] * N, pa.float64()),
        infiltration_scale_mm=pa.array([8.0] * N, pa.float64()),
        building_id=pa.array(building, pa.int64()),
    )
    rates = load_mesh_infiltration(str(mesh.path))
    assert rates is not None
    loaded = load_mesh_infiltration_decay(str(mesh.path), rates[0])
    assert loaded is not None
    assert rates[0][2] == 0.0
    assert loaded[0][2] == 0.0


def test_the_log_names_the_decay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _prepared(monkeypatch, _decaying(tmp_path), progress=True)
    out = capsys.readouterr().out
    assert "32 decay" in out
    assert "8 to 39 mm" in out


def test_the_reference_follows_the_closed_form() -> None:
    # A cell kept wet: F(t) = S ln((f0 exp(fc t / S) - (f0 - fc)) / fc).
    f0, fc, scale = 30.0 * MM_H, 6.0 * MM_H, 0.030
    rate, final = np.array([f0]), np.array([fc])
    inv = np.array([1.0 / scale])
    state = State(np.array([10.0]), np.zeros(1), np.zeros(1))
    total = np.zeros(1)
    dt = 1.0
    for _ in range(3600):
        state, took = infiltration_step(
            rate, state, dt, dry_tol=1e-3, final=final, inv_scale=inv, taken=total
        )
        total += took
    exact = scale * np.log((f0 * np.exp(fc * 3600.0 / scale) - (f0 - fc)) / fc)
    assert exact == pytest.approx(0.02236, rel=1e-3)  # 22.4 mm in the first hour
    assert total[0] == pytest.approx(exact, rel=1e-3)
    assert state.h[0] == pytest.approx(10.0 - total[0], rel=1e-12)
