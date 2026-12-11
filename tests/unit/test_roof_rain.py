# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Roof rain routed to the ground (docs/implementation/47-roof-rain-beside-cache/plan.md)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pytest
import shapely

from inundation.mesh.roof_rain import roof_catchment
from inundation.workflow import (
    SimulationPhase,
    SWEWorkflow,
    WorkflowConfig,
    _build_phase_source_rate,
)

from ._fixtures import stub_solver_backends
from ._links import Basin, write_mesh

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray


def _grid(nx: int, ny: int, dx: float) -> NDArray[np.object_]:
    """Square cells, row by row from the lower left."""
    return np.array(
        [
            shapely.box(i * dx, j * dx, (i + 1) * dx, (j + 1) * dx)
            for j in range(ny)
            for i in range(nx)
        ]
    )


def test_a_roof_rains_on_the_ground_within_reach_by_area() -> None:
    """A 2 m roof in a 5 x 5 grid of 2 m cells: its 8 neighbours' centroids are within
    2 m of it (1 m and 1.41 m), the next ring's (3 m and more) is not."""
    cells = _grid(5, 5, 2.0)
    building = np.zeros(25, dtype=bool)
    building[12] = True
    catchment = roof_catchment(cells, building)
    area = catchment.area_m2.reshape(5, 5)
    assert area[2, 2] == 0.0
    np.testing.assert_allclose(area[1:4, 1:4][np.arange(9).reshape(3, 3) != 4], 4.0 + 0.5)
    ring = np.ones((5, 5), dtype=bool)
    ring[1:4, 1:4] = False
    np.testing.assert_allclose(area[ring], 4.0)
    assert catchment.area_m2.sum() == pytest.approx(100.0)
    assert (catchment.roof_cells, catchment.unreached_roofs) == (1, 0)


def test_the_share_follows_the_ground_cells_area() -> None:
    """A roof between a 1 m2 and a 3 m2 ground cell gives them a quarter and three."""
    cells = np.array(
        [shapely.box(0, 0, 1, 1), shapely.box(1, 0, 2, 1), shapely.box(2, 0, 5, 1)], dtype=object
    )
    catchment = roof_catchment(cells, np.array([False, True, False]), reach_m=2.0)
    np.testing.assert_allclose(catchment.area_m2, [1.0 + 0.25, 0.0, 3.0 + 0.75])


def test_a_roof_with_no_ground_in_reach_drains_to_the_nearest() -> None:
    """With a 0.1 m reach no ground centroid is near the roof: all of it goes to the one
    nearest the roof's outline, the first in file order on a tie."""
    cells = _grid(3, 1, 2.0)
    catchment = roof_catchment(cells, np.array([False, True, False]), reach_m=0.1)
    np.testing.assert_allclose(catchment.area_m2, [8.0, 0.0, 4.0])
    assert catchment.unreached_roofs == 1
    assert catchment.unreached_area_m2 == pytest.approx(4.0)


def test_a_mesh_of_roofs_only_is_refused() -> None:
    with pytest.raises(ValueError, match="every cell is a building"):
        roof_catchment(_grid(2, 1, 1.0), np.array([True, True]))


def test_the_phase_rains_over_the_catchment_area() -> None:
    from inundation.mesh.geometry import build_geometry

    verts = np.array([[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1]], dtype=np.float64)
    faces = np.array([[0, 1, 4, 3], [1, 2, 5, 4]], dtype=np.int32)
    geom = build_geometry(verts, faces, zb_from_file=np.zeros(2, dtype=np.float32), progress=False)
    phase = SimulationPhase(10.0, [], rain_m_per_s=1e-3)
    valid = np.array([True, True])
    plain = _build_phase_source_rate(geom, phase, valid)
    routed = _build_phase_source_rate(geom, phase, valid, np.array([2.0, 0.0]))
    np.testing.assert_allclose(plain, [1e-3, 1e-3])
    np.testing.assert_allclose(routed, [2e-3, 0.0])


def _config(mesh: str | None, **fields: object) -> WorkflowConfig:
    values: dict[str, object] = {
        "mesh_source": mesh,
        "manning_n": 0.03,
        "output_interval_s": 1.0,
        "dt_max": 0.1,
        "cfl_interval": 1,
        "progress": False,
    }
    values.update(fields)
    return WorkflowConfig(**values)  # type: ignore[arg-type]


def test_routing_needs_the_mesh_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"route_roof_rain .* needs mesh_source"):
        _config(None, geometry_cache_source=tmp_path / "cache.npz", route_roof_rain=True)


def test_the_workflow_routes_in_its_own_cell_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    building: list[int | None] = [None] * 16
    building[5] = 3
    mesh = write_mesh(
        tmp_path / "mesh.parquet",
        [Basin(0.0, 0.0, 4, 4, 2.0, 100.0)],
        columns={"building_id": pa.array(building, pa.int64())},
    )
    stub_solver_backends(monkeypatch)
    workflow = SWEWorkflow(_config(str(mesh.path), route_roof_rain=True))
    workflow.prepare()
    assert workflow.rain_area is not None
    assert workflow.roof_catchment is not None
    assert workflow.perm is not None
    np.testing.assert_array_equal(
        workflow.rain_area, workflow.roof_catchment.area_m2[workflow.perm]
    )
    roof = int(np.flatnonzero(workflow.perm == 5)[0])
    assert workflow.rain_area[roof] == 0.0
    assert workflow.rain_area.sum() == pytest.approx(64.0)


def test_a_mesh_without_buildings_rains_on_every_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesh = write_mesh(tmp_path / "mesh.parquet", [Basin(0.0, 0.0, 4, 4, 2.0, 100.0)])
    stub_solver_backends(monkeypatch)
    workflow = SWEWorkflow(_config(str(mesh.path), route_roof_rain=True))
    workflow.prepare()
    assert workflow.rain_area is None
