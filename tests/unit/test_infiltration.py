# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Infiltration on the host: reading the mesh column and handing it to the solver."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pytest

from inundation.mesh.cache import geometry_cache_key
from inundation.mesh.loader import load_mesh_infiltration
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
