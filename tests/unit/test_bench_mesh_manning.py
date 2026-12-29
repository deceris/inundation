"""write_mesh_parquet's per-cell Manning and id columns (bench/common.py), read back by the loader."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from inundation.bench.common import write_mesh_parquet
from inundation.mesh.loader import load_mesh_file

if TYPE_CHECKING:
    from pathlib import Path

VERTS = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]])
FACES = np.array([[0, 1, 4, 3], [1, 2, 5, 4]], dtype=np.int32)
BED = np.array([1.0, 2.0], dtype=np.float32)


def test_the_manning_column_is_written_and_read_back(tmp_path: Path) -> None:
    path = tmp_path / "mesh.parquet"
    write_mesh_parquet(path, VERTS, FACES, BED, manning_n=np.array([0.02, 0.05]))
    *_, manning_n = load_mesh_file(str(path))
    assert manning_n is not None
    np.testing.assert_array_equal(manning_n, np.array([0.02, 0.05], dtype=np.float32))


def test_without_it_the_mesh_has_no_column(tmp_path: Path) -> None:
    path = tmp_path / "mesh.parquet"
    write_mesh_parquet(path, VERTS, FACES, BED)
    *_, manning_n = load_mesh_file(str(path))
    assert manning_n is None


def test_a_column_of_the_wrong_length_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="manning_n has shape"):
        write_mesh_parquet(tmp_path / "m.parquet", VERTS, FACES, BED, manning_n=np.ones(3))


def test_the_id_column_is_written_for_links(tmp_path: Path) -> None:
    import importlib

    pq: Any = importlib.import_module("pyarrow.parquet")  # untyped
    path = tmp_path / "mesh.parquet"
    write_mesh_parquet(path, VERTS, FACES, BED, ids=np.array([7, 11]))
    table: Any = pq.read_table(path)
    assert table.column("id").to_pylist() == [7, 11]
    with pytest.raises(ValueError, match="ids has shape"):
        write_mesh_parquet(tmp_path / "m.parquet", VERTS, FACES, BED, ids=np.ones(3, np.int64))
