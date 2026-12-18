"""The solver refuses a mesh without an OK pavé quality verdict, unless told to run it."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow.parquet as pq
import pytest

from inundation.bench.common import build_channel_mesh, write_mesh_parquet
from inundation.mesh.cache import build_geometry_cache, load_geometry_cache_artifact
from inundation.mesh.loader import load_mesh_file
from inundation.tuning import ALLOW_UNVERIFIED_MESH_ENV, MESH_VERDICT_KEY
from inundation.workflow import SWEWorkflow, WorkflowConfig

from ._fixtures import stub_solver_backends

if TYPE_CHECKING:
    from pathlib import Path

OK: dict[str, Any] = {"verdict": "OK", "breaks": [], "cells": 4, "pave": "test"}
BAD_BREAKS = ["min angle 12.0 deg under 20 deg", "area ratio 9.1 over 4"]
BAD: dict[str, Any] = {
    "verdict": "BAD",
    "breaks": BAD_BREAKS,
    "cells": 4,
    "pave": "test",
}


@pytest.fixture(autouse=True)
def gate_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ALLOW_UNVERIFIED_MESH_ENV, raising=False)


def _write_metadata(path: Path, extra: dict[str, str]) -> None:
    """Add ``extra`` to the parquet file's key-value metadata."""
    parquet: Any = pq
    table: Any = parquet.read_table(path)
    metadata: dict[bytes | str, bytes | str] = {**(table.schema.metadata or {}), **extra}
    parquet.write_table(table.replace_schema_metadata(metadata), path)


def _write_footer_only(path: Path, extra: dict[str, str]) -> None:
    """Add ``extra`` to the file footer only, as pavé does: not to the ARROW:schema."""
    parquet: Any = pq
    table: Any = parquet.read_table(path)
    with parquet.ParquetWriter(path, table.schema) as writer:
        writer.write_table(table)
        writer.add_key_value_metadata(extra)


def _mesh(tmp_path: Path, verdict: dict[str, Any] | None) -> str:
    """A 2x2 quad mesh as GeoParquet, with ``verdict`` as its pavé metadata."""
    path = tmp_path / "mesh.parquet"
    verts, quads = build_channel_mesh(2, 2, 2.0, 2.0)
    write_mesh_parquet(path, verts, quads, np.zeros(len(quads), dtype=np.float32))
    if verdict is not None:
        _write_metadata(path, {MESH_VERDICT_KEY: json.dumps(verdict)})
    return str(path)


def test_ok_verdict_loads(tmp_path: Path) -> None:
    _verts, _faces, offsets, _zb, _n = load_mesh_file(_mesh(tmp_path, OK))
    assert offsets.size == 5


def test_verdict_is_read_from_the_file_footer(tmp_path: Path) -> None:
    path = tmp_path / "mesh.parquet"
    _mesh(tmp_path, None)
    _write_footer_only(path, {MESH_VERDICT_KEY: json.dumps(OK)})
    parquet: Any = pq
    assert MESH_VERDICT_KEY.encode() not in (parquet.read_schema(path).metadata or {})
    load_mesh_file(str(path))


def test_mesh_without_verdict_is_refused(tmp_path: Path) -> None:
    path = _mesh(tmp_path, None)
    with pytest.raises(ValueError, match=f"{path} has no OK quality verdict") as err:
        load_mesh_file(path)
    assert MESH_VERDICT_KEY in str(err.value)


def test_bad_verdict_is_refused_with_its_breaks(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="BAD with 2 rule break") as err:
        load_mesh_file(_mesh(tmp_path, BAD))
    for rule in BAD_BREAKS:
        assert rule in str(err.value)


def test_unreadable_verdict_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "mesh.parquet"
    _mesh(tmp_path, None)
    _write_metadata(path, {MESH_VERDICT_KEY: "OK"})
    with pytest.raises(ValueError, match="unreadable"):
        load_mesh_file(str(path))


def test_obj_has_no_verdict_and_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "mesh.obj"
    path.write_text("v 0 0 1\nv 1 0 2\nv 0 1 3\nf 1 2 3\n")
    with pytest.raises(ValueError, match="no OK quality verdict"):
        load_mesh_file(str(path))


def test_override_runs_unverified_mesh_with_a_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _mesh(tmp_path, BAD)
    for _ in range(2):
        load_mesh_file(path, allow_unverified=True)
    assert capsys.readouterr().err.count(f"WARNING: running unverified mesh {path}") == 2


def test_environment_variable_runs_unverified_mesh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(ALLOW_UNVERIFIED_MESH_ENV, "1")
    load_mesh_file(_mesh(tmp_path, None))
    assert "WARNING: running unverified mesh" in capsys.readouterr().err


def test_geometry_cache_carries_the_verdict(tmp_path: Path) -> None:
    artifact = build_geometry_cache(_mesh(tmp_path, OK), tmp_path / "geometry.npz")
    _geom, _perm, meta = load_geometry_cache_artifact(artifact)
    assert meta.mesh_verdict is not None
    assert json.loads(meta.mesh_verdict) == OK


def test_geometry_cache_of_unverified_mesh_is_refused(tmp_path: Path) -> None:
    mesh = _mesh(tmp_path, BAD)
    with pytest.raises(ValueError, match="no OK quality verdict"):
        build_geometry_cache(mesh, tmp_path / "refused.npz")
    artifact = build_geometry_cache(mesh, tmp_path / "geometry.npz", allow_unverified_mesh=True)
    with pytest.raises(ValueError, match=r"geometry cache .* has no OK quality verdict"):
        load_geometry_cache_artifact(artifact)
    load_geometry_cache_artifact(artifact, allow_unverified_mesh=True)


def _workflow(mesh: str, **config: Any) -> SWEWorkflow:
    return SWEWorkflow(
        WorkflowConfig(
            mesh_source=mesh,
            manning_n=0.05,
            output_interval_s=1.0,
            dt_max=0.1,
            cfl_interval=1,
            progress=False,
            **config,
        )
    )


def test_workflow_refuses_unverified_mesh_unless_allowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub_solver_backends(monkeypatch)
    mesh = _mesh(tmp_path, BAD)
    with pytest.raises(ValueError, match="no OK quality verdict"):
        _workflow(mesh).prepare()
    _workflow(mesh, allow_unverified_mesh=True).prepare()
    _workflow(_mesh(tmp_path, OK)).prepare()


def test_workflow_checks_a_geometry_cache_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub_solver_backends(monkeypatch)
    mesh = _mesh(tmp_path, BAD)
    artifact = build_geometry_cache(mesh, tmp_path / "geometry.npz", allow_unverified_mesh=True)
    with pytest.raises(ValueError, match=r"geometry cache .* has no OK quality verdict"):
        _workflow(mesh, geometry_cache_source=artifact).prepare()
    _workflow(mesh, geometry_cache_source=artifact, allow_unverified_mesh=True).prepare()


def test_workflow_checks_the_mesh_on_a_directory_cache_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hit skips load_mesh_file, so the cache an allowed run left must not let it in."""
    stub_solver_backends(monkeypatch)
    mesh = _mesh(tmp_path, BAD)
    cache_dir = tmp_path / "cache"
    _workflow(mesh, geometry_cache_dir=cache_dir, allow_unverified_mesh=True).prepare()
    assert any(cache_dir.iterdir())
    with pytest.raises(ValueError, match="no OK quality verdict"):
        _workflow(mesh, geometry_cache_dir=cache_dir).prepare()
