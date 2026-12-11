# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""A mesh file beside a geometry cache: geometry from the cache, per-cell columns from
the mesh (docs/implementation/47-roof-rain-beside-cache/plan.md)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pytest

from inundation.mesh.cache import build_geometry_cache
from inundation.workflow import SWEWorkflow, WorkflowConfig

from ._fixtures import CapturingSolver, forbid_mesh_reads, stub_solver_backends
from ._links import Basin, first_row, link_row, write_links, write_mesh

if TYPE_CHECKING:
    from pathlib import Path

    from ._links import Mesh

BASINS = [Basin(0.0, 0.0, 4, 4, 2.0, 100.0), Basin(40.0, 0.0, 4, 4, 2.0, 98.0)]
N = 32


def _config(mesh: str | None, cache: Path | None, **fields: object) -> WorkflowConfig:
    values: dict[str, object] = {
        "mesh_source": mesh,
        "geometry_cache_source": cache,
        "manning_n": 0.03,
        "output_interval_s": 1.0,
        "dt_max": 0.1,
        "cfl_interval": 1,
        "progress": False,
    }
    values.update(fields)
    return WorkflowConfig(**values)  # type: ignore[arg-type]


def _prepared(monkeypatch: pytest.MonkeyPatch, config: WorkflowConfig) -> SWEWorkflow:
    stub_solver_backends(monkeypatch)
    workflow = SWEWorkflow(config)
    workflow.prepare()
    return workflow


def _mesh(tmp_path: Path, name: str = "mesh.parquet", basins: list[Basin] = BASINS) -> Mesh:
    building: list[int | None] = [None] * N
    building[5] = 7
    return write_mesh(
        tmp_path / name,
        basins,
        columns={
            "infiltration_mm_h": pa.array([float(3 + k) for k in range(N)], pa.float64()),
            "building_id": pa.array(building, pa.int64()),
        },
    )


def test_links_infiltration_and_roofs_match_the_mesh_only_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Beside the cache, every per-cell column lands where the mesh-only path puts it."""
    mesh = _mesh(tmp_path)
    links = write_links(
        tmp_path / "pipes.csv",
        [link_row(mesh, 0, first_row(mesh, 0, 5), first_row(mesh, 1, 10))],
    )
    cache = build_geometry_cache(mesh.path, tmp_path / "mesh.geometry.npz")
    fields = {"links_source": links, "route_roof_rain": True}
    alone = _prepared(monkeypatch, _config(str(mesh.path), None, **fields))
    forbid_mesh_reads(monkeypatch)
    beside = _prepared(monkeypatch, _config(str(mesh.path), cache, **fields))

    assert beside.perm is not None
    assert alone.perm is not None
    np.testing.assert_array_equal(beside.perm, alone.perm)
    assert beside.links.n == alone.links.n == 1
    np.testing.assert_array_equal(beside.links.cell_in, alone.links.cell_in)
    np.testing.assert_array_equal(beside.links.cell_out, alone.links.cell_out)
    assert beside.infiltration_rate is not None
    assert alone.infiltration_rate is not None
    np.testing.assert_array_equal(beside.infiltration_rate, alone.infiltration_rate)
    assert int((beside.infiltration_rate == 0.0).sum()) == 1  # the building cell
    assert beside.rain_area is not None
    assert alone.rain_area is not None
    np.testing.assert_array_equal(beside.rain_area, alone.rain_area)
    solver = beside.solver
    assert isinstance(solver, CapturingSolver)
    assert solver.links is beside.links


def test_the_cache_alone_still_runs_without_the_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesh = _mesh(tmp_path)
    cache = build_geometry_cache(mesh.path, tmp_path / "mesh.geometry.npz")
    forbid_mesh_reads(monkeypatch)
    workflow = _prepared(monkeypatch, _config(None, cache))
    assert workflow.infiltration_rate is None
    assert workflow.links.n == 0
    assert workflow.rain_area is None


def test_a_mesh_with_other_cells_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same cell count, other places: the columns would land on the wrong cells."""
    mesh = _mesh(tmp_path)
    cache = build_geometry_cache(mesh.path, tmp_path / "mesh.geometry.npz")
    moved = [Basin(b.x + 2.0, b.y, b.nx, b.ny, b.dx, b.bed) for b in BASINS]
    other = _mesh(tmp_path, "other.parquet", moved)
    with pytest.raises(ValueError, match="not the geometry cache's mesh"):
        _prepared(monkeypatch, _config(str(other.path), cache))


def test_a_mesh_with_another_cell_count_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesh = _mesh(tmp_path)
    cache = build_geometry_cache(mesh.path, tmp_path / "mesh.geometry.npz")
    smaller = write_mesh(tmp_path / "small.parquet", BASINS[:1])
    with pytest.raises(ValueError, match="not the same mesh"):
        _prepared(monkeypatch, _config(str(smaller.path), cache))


def test_a_missing_mesh_beside_the_cache_is_refused(tmp_path: Path) -> None:
    mesh = _mesh(tmp_path)
    cache = build_geometry_cache(mesh.path, tmp_path / "mesh.geometry.npz")
    with pytest.raises(FileNotFoundError, match=r"absent\.parquet"):
        SWEWorkflow(_config(str(tmp_path / "absent.parquet"), cache)).prepare()
