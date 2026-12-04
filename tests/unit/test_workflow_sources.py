"""Tests for the cells that point and polygon sources select."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from inundation.mesh.geometry import build_geometry
from inundation.workflow import (
    PointSource,
    PolygonSource,
    SimulationPhase,
    _build_phase_source_rate,
    _point_in_polygon,
    select_cells_in_rings,
    select_cells_within_radius,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

# Deliberate white-box test of workflow._build_phase_source_rate.
# pyright: reportPrivateUsage=false


def _two_cell_mesh() -> tuple[NDArray[np.float32], NDArray[np.int32]]:
    verts = np.asarray(
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]],
        dtype=np.float32,
    )
    faces = np.asarray([[0, 1, 4, 3], [1, 2, 5, 4]], dtype=np.int32)
    return verts, faces


def test_tiny_radius_selects_containing_cell() -> None:
    verts, faces = _two_cell_mesh()
    geom = build_geometry(verts, faces, zb_from_file=np.zeros(len(faces), dtype=np.float32))

    mask = select_cells_within_radius(
        geom.centroid,
        (0.1, 0.1),
        0.01,
        cell_vertices=geom.cell_vertices,
        cell_vertex_ptr=geom.cell_vertex_ptr,
        cell_bbox=geom.cell_bbox,
    )

    np.testing.assert_array_equal(mask, [True, False])


def test_tiny_radius_inside_cell_does_not_expand_selection() -> None:
    verts, faces = _two_cell_mesh()
    geom = build_geometry(verts, faces, zb_from_file=np.zeros(len(faces), dtype=np.float32))

    mask = select_cells_within_radius(
        geom.centroid,
        (0.99, 0.5),
        0.02,
        cell_vertices=geom.cell_vertices,
        cell_vertex_ptr=geom.cell_vertex_ptr,
        cell_bbox=geom.cell_bbox,
    )

    np.testing.assert_array_equal(mask, [True, False])


def test_tiny_radius_source_preserves_discharge() -> None:
    verts, faces = _two_cell_mesh()
    geom = build_geometry(verts, faces, zb_from_file=np.zeros(len(faces), dtype=np.float32))
    phase = SimulationPhase(
        duration_s=1.0,
        sources=[PointSource(12.0, (0.1, 0.1), 0.01)],
    )

    source_rate = _build_phase_source_rate(geom, phase, geom.area > 0.0)

    np.testing.assert_allclose(source_rate, [12.0, 0.0])
    assert float(source_rate.sum()) == 12.0


def test_rain_gives_every_cell_its_area_times_the_rate() -> None:
    verts = np.asarray(
        [[0.0, 0.0], [1.0, 0.0], [3.0, 0.0], [0.0, 1.0], [1.0, 1.0], [3.0, 1.0]],
        dtype=np.float32,
    )
    faces = np.asarray([[0, 1, 4, 3], [1, 2, 5, 4]], dtype=np.int32)
    geom = build_geometry(verts, faces, zb_from_file=np.zeros(len(faces), dtype=np.float32))
    phase = SimulationPhase(3600.0, [], rain_m_per_s=2.5e-5)

    rate = _build_phase_source_rate(geom, phase, np.ones(geom.N, dtype=bool))

    np.testing.assert_allclose(rate, [2.5e-5, 5.0e-5], rtol=1e-6)


def test_rain_adds_to_a_point_source_and_skips_invalid_cells() -> None:
    verts, faces = _two_cell_mesh()
    geom = build_geometry(verts, faces, zb_from_file=np.zeros(len(faces), dtype=np.float32))
    phase = SimulationPhase(60.0, [PointSource(2.0, (0.5, 0.5), 0.1)], rain_m_per_s=1e-3)

    rate = _build_phase_source_rate(geom, phase, np.array([True, False]))

    np.testing.assert_allclose(rate, [2.0 + 1e-3, 0.0], rtol=1e-6)


def test_negative_rain_is_refused() -> None:
    with pytest.raises(ValueError, match="rain_m_per_s"):
        SimulationPhase(60.0, [], rain_m_per_s=-1.0)


def _grid_centroids(n: int) -> NDArray[np.float32]:
    """Centres of an ``n`` by ``n`` grid of unit cells, in a scrambled order."""
    x, y = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5)
    points = np.column_stack([x.ravel(), y.ravel()]).astype(np.float32)
    return points[np.random.default_rng(3).permutation(len(points))]


def test_rings_select_by_even_odd_parity() -> None:
    centroid = _grid_centroids(10)
    outer = [(1.0, 1.0), (7.0, 1.0), (7.0, 7.0), (1.0, 7.0)]
    # A hole wound the same way as the outer ring, and closed by repeating its start.
    hole = [(3.0, 3.0), (5.0, 3.0), (5.0, 5.0), (3.0, 5.0), (3.0, 3.0)]
    apart = [(8.0, 8.0), (10.0, 8.0), (10.0, 10.0), (8.0, 10.0)]

    mask = select_cells_in_rings(centroid, [outer, hole, apart])

    x, y = centroid[:, 0], centroid[:, 1]
    in_outer = (x > 1) & (x < 7) & (y > 1) & (y < 7)
    in_hole = (x > 3) & (x < 5) & (y > 3) & (y < 5)
    in_apart = (x > 8) & (y > 8)
    np.testing.assert_array_equal(mask, (in_outer & ~in_hole) | in_apart)
    assert int(mask.sum()) == 36 - 4 + 4


def test_rings_agree_with_the_point_in_polygon_reference() -> None:
    rng = np.random.default_rng(11)
    centroid = rng.uniform(-1.0, 11.0, size=(4000, 2)).astype(np.float32)
    # Concave, with slanted and horizontal edges.
    ring = [(0.0, 0.0), (10.0, 0.5), (9.0, 9.5), (5.0, 3.0), (2.0, 10.0), (0.5, 6.0), (3.0, 6.0)]

    mask = select_cells_in_rings(centroid, [ring])

    polygon = np.asarray(ring, dtype=np.float64)
    expected = [_point_in_polygon(point.astype(np.float64), polygon) for point in centroid]
    np.testing.assert_array_equal(mask, expected)
    assert 0 < int(mask.sum()) < len(centroid)


def test_rings_skip_invalid_cells() -> None:
    centroid = _grid_centroids(4)
    valid = centroid[:, 0] > 2.0
    everything = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]

    np.testing.assert_array_equal(select_cells_in_rings(centroid, [everything], valid), valid)


def test_polygon_source_spreads_its_discharge_by_area() -> None:
    # Cells of area 1 and 2, on a mesh whose origin is far from zero.
    x0, y0 = 368_000.0, 5_673_000.0
    verts = np.asarray([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0], [0.0, 1.0], [1.0, 1.0], [3.0, 1.0]])
    verts += (x0, y0)
    faces = np.asarray([[0, 1, 4, 3], [1, 2, 5, 4]], dtype=np.int32)
    geom = build_geometry(verts, faces, zb_from_file=np.zeros(len(faces), dtype=np.float32))
    both = [(x0 - 1.0, y0 - 1.0), (x0 + 4.0, y0 - 1.0), (x0 + 4.0, y0 + 2.0), (x0 - 1.0, y0 + 2.0)]
    right = [(x0 + 1.0, y0 - 1.0), (x0 + 4.0, y0 - 1.0), (x0 + 4.0, y0 + 2.0), (x0 + 1.0, y0 + 2.0)]
    valid = np.ones(geom.N, dtype=bool)

    spread = _build_phase_source_rate(
        geom, SimulationPhase(1.0, [PolygonSource(9.0, [both])]), valid
    )
    one = _build_phase_source_rate(
        geom,
        SimulationPhase(1.0, [PolygonSource(9.0, [right]), PointSource(1.0, (x0, y0), 0.1)]),
        valid,
    )

    np.testing.assert_allclose(spread, [3.0, 6.0], rtol=1e-6)
    np.testing.assert_allclose(one, [1.0, 9.0], rtol=1e-6)


@pytest.mark.parametrize(
    "rings",
    [[], [[(0.0, 0.0), (1.0, 0.0)]], [[(0.0, 0.0), (1.0, 0.0), (float("nan"), 1.0)]]],
)
def test_polygon_source_refuses_bad_rings(rings: list[list[tuple[float, float]]]) -> None:
    with pytest.raises(ValueError, match="ring"):
        PolygonSource(1.0, rings)
