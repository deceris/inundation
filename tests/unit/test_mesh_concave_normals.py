"""An edge's normal leaves its left cell, whatever shape the cell has.

A building footprint is one concave cell. Its centroid can lie beyond one of its own
walls, so the line between two centroids points the wrong way across that wall, and a
normal turned by it makes the wall's pressure pull the street's water into the building.
"""

from __future__ import annotations

import numpy as np

from inundation.mesh.geometry import MeshGeometry, build_geometry, hilbert_reorder

# An L of two arms, and a thin triangle against the inner wall of its upright arm. The
# L's centroid is at x = 1.1, east of that wall at x = 1; the triangle's is at x = 1.02.
L_SHAPE = [0, 1, 2, 3, 4, 5]
TRIANGLE = [3, 6, 4]
VERTS = np.array(
    [[0.0, 0.0], [3.0, 0.0], [3.0, 1.0], [1.0, 1.0], [1.0, 3.0], [0.0, 3.0], [1.05, 2.0]],
    dtype=np.float64,
)
FACES = np.array(L_SHAPE + TRIANGLE, dtype=np.int32)
OFFSETS = np.array([0, len(L_SHAPE), len(L_SHAPE) + len(TRIANGLE)], dtype=np.int32)


def _shared_wall_normal_out_of_the_l(geom: MeshGeometry, l_cell: int) -> tuple[float, float]:
    shared = np.flatnonzero(geom.edge_cellR != -1)
    assert shared.size == 1
    edge = int(shared[0])
    sign = 1.0 if int(geom.edge_cellL[edge]) == l_cell else -1.0
    return sign * float(geom.edge_nx[edge]), sign * float(geom.edge_ny[edge])


def test_a_concave_cells_inner_wall_faces_away_from_it() -> None:
    geom = build_geometry(VERTS, FACES, OFFSETS, zb_from_file=np.zeros(2, dtype=np.float32))

    assert _shared_wall_normal_out_of_the_l(geom, l_cell=0) == (1.0, 0.0)


def test_the_wall_keeps_its_normal_through_the_hilbert_reorder() -> None:
    geom = build_geometry(VERTS, FACES, OFFSETS, zb_from_file=np.zeros(2, dtype=np.float32))

    reordered, perm = hilbert_reorder(geom, verbose=False)

    l_cell = int(np.flatnonzero(perm == 0)[0])
    assert _shared_wall_normal_out_of_the_l(reordered, l_cell) == (1.0, 0.0)
