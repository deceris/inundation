"""Block topology for the GPU-resident active set.

The device skips every block outside the two-ring of marked blocks. That is
exact only if every cell within two cell rings of a wet cell lies in that
block two-ring, and if each edge workgroup's block range covers its edges.
These tests check the host helpers that build that topology, and the halo
claim itself on a Hilbert-ordered mesh.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from inundation.mesh.blocks import (
    block_adjacency,
    block_two_ring,
    cell_row_neighbours,
    cell_row_steps,
    dilate_blocks,
    edge_order_by_block,
    edge_workgroup_block_ranges,
    fused_block_tables,
    fused_edge_records,
    long_cell_rows,
    num_blocks,
    remap_cell_edges,
    source_cap,
)
from inundation.mesh.geometry import MeshGeometry, build_geometry, hilbert_reorder
from inundation.tuning import ACTIVE_BLOCK_CELLS

if TYPE_CHECKING:
    from numpy.typing import NDArray


def _grid(nx: int, ny: int) -> MeshGeometry:
    xs, ys = np.meshgrid(np.arange(nx + 1, dtype=np.float32), np.arange(ny + 1, dtype=np.float32))
    verts = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float32)

    def vid(i: int, j: int) -> int:
        return j * (nx + 1) + i

    faces = np.array(
        [
            [vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)]
            for j in range(ny)
            for i in range(nx)
        ],
        dtype=np.int32,
    )
    geom = build_geometry(verts, faces, zb_from_file=np.zeros(nx * ny, dtype=np.float32))
    return hilbert_reorder(geom, verbose=False)[0]


@pytest.fixture(scope="module")
def grid() -> MeshGeometry:
    return _grid(64, 48)


def _cell_dilate(wet: NDArray[np.bool_], geom: MeshGeometry) -> NDArray[np.bool_]:
    """One ring of cell dilation through interior edges."""
    out = wet.copy()
    interior = geom.edge_cellR >= 0
    left, right = geom.edge_cellL[interior], geom.edge_cellR[interior]
    out[left] |= wet[right]
    out[right] |= wet[left]
    return out


class TestNumBlocks:
    @pytest.mark.parametrize(("cells", "expected"), [(0, 0), (1, 1), (256, 1), (257, 2), (512, 2)])
    def test_rounds_up(self, cells: int, expected: int) -> None:
        assert num_blocks(cells, 256) == expected

    def test_rejects_non_positive_block_size(self) -> None:
        with pytest.raises(ValueError, match="block_cells"):
            num_blocks(10, 0)


class TestEdgeOrder:
    def test_sorts_by_left_block_and_keeps_order_within_a_block(self) -> None:
        cell_l = np.array([5, 1, 9, 0, 6, 2], dtype=np.int32)
        order = edge_order_by_block(cell_l, 4)
        assert (cell_l[order] // 4).tolist() == [0, 0, 0, 1, 1, 2]
        # Stable: within block 0 the original order 1, 0, 2 is kept.
        assert cell_l[order][:3].tolist() == [1, 0, 2]

    def test_is_a_permutation(self, grid: MeshGeometry) -> None:
        order = edge_order_by_block(grid.edge_cellL, ACTIVE_BLOCK_CELLS)
        assert np.array_equal(np.sort(order), np.arange(grid.E))


class TestRemapCellEdges:
    def test_follows_the_permutation_and_keeps_the_side_bit(self) -> None:
        # Old edges 0, 1, 2 move to positions 2, 0, 1.
        order = np.array([1, 2, 0], dtype=np.int64)
        signed = np.array([0 << 1 | 1, 1 << 1, 2 << 1 | 1], dtype=np.int32)
        assert remap_cell_edges(signed, order).tolist() == [2 << 1 | 1, 0 << 1, 1 << 1 | 1]

    def test_every_entry_names_an_edge_of_its_cell_after_sorting(self, grid: MeshGeometry) -> None:
        order = edge_order_by_block(grid.edge_cellL, ACTIVE_BLOCK_CELLS)
        remapped = remap_cell_edges(grid.cell_edge_idx_signed, order).astype(np.int64)
        cell = np.repeat(np.arange(grid.N), np.diff(grid.cell_edge_ptr))
        edge, right = remapped >> 1, (remapped & 1).astype(bool)
        side = np.where(right, grid.edge_cellR[order][edge], grid.edge_cellL[order][edge])
        assert np.array_equal(side, cell)
        # Every interior edge appears twice (once per side), every wall once.
        expected = 2 * grid.E - int(np.count_nonzero(grid.edge_cellR < 0))
        assert remapped.size == expected
        assert np.unique(remapped).size == expected

    def test_keeps_each_cells_order(self, grid: MeshGeometry) -> None:
        order = edge_order_by_block(grid.edge_cellL, ACTIVE_BLOCK_CELLS)
        remapped = remap_cell_edges(grid.cell_edge_idx_signed, order).astype(np.int64)
        old = order[remapped >> 1]
        assert np.array_equal(old, grid.cell_edge_idx_signed.astype(np.int64) >> 1)


class TestEdgeWorkgroupRanges:
    def test_first_and_last_block_per_workgroup(self) -> None:
        sorted_l = np.array([0, 1, 4, 5, 5, 9, 12], dtype=np.int32)
        ranges = edge_workgroup_block_ranges(sorted_l, workgroup=3, block_cells=4)
        assert ranges.tolist() == [[0, 1], [1, 2], [3, 3]]

    def test_every_edge_block_is_inside_its_workgroup_range(self, grid: MeshGeometry) -> None:
        order = edge_order_by_block(grid.edge_cellL, ACTIVE_BLOCK_CELLS)
        sorted_l = grid.edge_cellL[order]
        ranges = edge_workgroup_block_ranges(sorted_l, 256, ACTIVE_BLOCK_CELLS)
        wg = np.arange(sorted_l.size) // 256
        blocks = sorted_l // ACTIVE_BLOCK_CELLS
        assert np.all(ranges[wg, 0] <= blocks)
        assert np.all(blocks <= ranges[wg, 1])

    def test_rejects_unsorted_edges(self) -> None:
        with pytest.raises(ValueError, match="sorted"):
            edge_workgroup_block_ranges(np.array([8, 0], dtype=np.int32), 2, 4)


class TestBlockAdjacency:
    def test_chain(self) -> None:
        # Cells 0..7 in a line, two cells per block: blocks 0-1-2-3.
        cell_l = np.array([0, 1, 2, 3, 4, 5, 6, 0], dtype=np.int32)
        cell_r = np.array([1, 2, 3, 4, 5, 6, 7, -1], dtype=np.int32)
        ptr, idx = block_adjacency(cell_l, cell_r, 8, 2)
        neighbours = [idx[ptr[b] : ptr[b + 1]].tolist() for b in range(4)]
        assert neighbours == [[1], [0, 2], [1, 3], [2]]

    def test_symmetric_unique_and_without_self(self, grid: MeshGeometry) -> None:
        ptr, idx = block_adjacency(grid.edge_cellL, grid.edge_cellR, grid.N, ACTIVE_BLOCK_CELLS)
        n_blk = num_blocks(grid.N, ACTIVE_BLOCK_CELLS)
        pairs = {(b, int(n)) for b in range(n_blk) for n in idx[ptr[b] : ptr[b + 1]]}
        assert len(pairs) == idx.size
        assert all((n, b) in pairs for b, n in pairs)
        assert all(b != n for b, n in pairs)

    def test_single_block_has_no_neighbours(self) -> None:
        ptr, idx = block_adjacency(
            np.array([0, 0], dtype=np.int32), np.array([1, -1], dtype=np.int32), 2, 256
        )
        assert ptr.tolist() == [0, 0]
        assert idx.size == 0


class TestTwoRing:
    def test_chain(self) -> None:
        ptr = np.array([0, 1, 3, 5, 6], dtype=np.uint32)
        idx = np.array([1, 0, 2, 1, 3, 2], dtype=np.uint32)
        p2, i2 = block_two_ring(ptr, idx)
        assert [i2[p2[b] : p2[b + 1]].tolist() for b in range(4)] == [
            [1, 2],
            [0, 2, 3],
            [0, 1, 3],
            [1, 2],
        ]

    def test_one_dilation_equals_two_on_a_mesh(self, grid: MeshGeometry) -> None:
        ptr, idx = block_adjacency(grid.edge_cellL, grid.edge_cellR, grid.N, ACTIVE_BLOCK_CELLS)
        p2, i2 = block_two_ring(ptr, idx)
        rng = np.random.default_rng(7)
        for _ in range(20):
            flags = rng.random(ptr.size - 1) < 0.05
            assert np.array_equal(
                dilate_blocks(flags, p2, i2),
                dilate_blocks(dilate_blocks(flags, ptr, idx), ptr, idx),
            )


class TestHalo:
    def test_two_cell_rings_stay_inside_the_block_two_ring(self, grid: MeshGeometry) -> None:
        ptr, idx = block_two_ring(
            *block_adjacency(grid.edge_cellL, grid.edge_cellR, grid.N, ACTIVE_BLOCK_CELLS)
        )
        cell_block = np.arange(grid.N) // ACTIVE_BLOCK_CELLS
        rng = np.random.default_rng(3)
        for frac in (0.0005, 0.005, 0.05):
            wet = rng.random(grid.N) < frac
            marked = np.zeros(ptr.size - 1, dtype=bool)
            marked[cell_block[wet]] = True
            active = dilate_blocks(marked, ptr, idx)
            reach = _cell_dilate(_cell_dilate(wet, grid), grid)
            assert active[cell_block[reach]].all()


def test_cell_row_neighbours_gives_the_cell_across_each_entry() -> None:
    # Edge 0 joins cells 0 and 1, edge 1 is a wall of cell 0, edge 2 is open edge 0 of cell 1.
    edge_cell_l = np.array([0, 0, 1], dtype=np.int32)
    edge_cell_r = np.array([1, -1, -2], dtype=np.int32)
    # Rows: cell 0 holds edges 1 and 0 from the left; cell 1 holds edge 0 from the right, then edge 2.
    cell_edges = np.array([1 << 1, 0 << 1, (0 << 1) | 1, 2 << 1], dtype=np.uint32)

    nbr = cell_row_neighbours(cell_edges, edge_cell_l, edge_cell_r)

    assert nbr.dtype == np.int32
    assert nbr.tolist() == [-1, 1, 0, -2]


def test_cell_row_steps_gives_each_entry_its_own_step_then_the_neighbours() -> None:
    # The edges and rows of the test above; edge 0 steps up 0.5 m from cell 0 to cell 1's bed.
    dz_l = np.array([0.5, 0.0, 0.0], dtype=np.float32)
    dz_r = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    cell_edges = np.array([1 << 1, 0 << 1, (0 << 1) | 1, 2 << 1], dtype=np.uint32)

    steps = cell_row_steps(cell_edges, dz_l, dz_r)

    assert steps.dtype == np.float32
    assert steps.tolist() == [[0.0, 0.0], [0.5, 0.0], [0.0, 0.5], [0.0, 0.0]]


def test_long_cell_rows_lays_the_long_cells_entries_end_to_end() -> None:
    # Edge counts 3, 5, 2, 4: with a threshold of 3 the cells 1 and 3 are long.
    ptr = np.array([0, 3, 8, 10, 14], dtype=np.int32)

    entries, start = long_cell_rows(ptr, 3)

    assert entries.dtype == np.uint32 and start.dtype == np.uint32
    assert entries[:, 0].tolist() == [3, 4, 5, 6, 7, 10, 11, 12, 13]
    assert entries[:, 1].tolist() == [1, 1, 1, 1, 1, 3, 3, 3, 3]
    assert start.tolist() == [0, 0, 0, 5]


@pytest.mark.parametrize("long_edges", [0, 5])
def test_long_cell_rows_is_empty_when_off_or_when_no_cell_is_long(long_edges: int) -> None:
    ptr = np.array([0, 3, 8, 10, 14], dtype=np.int32)

    entries, start = long_cell_rows(ptr, long_edges)

    assert entries.shape == (0, 2)
    assert start.tolist() == [0, 0, 0, 0]


def test_source_cap_sums_each_row_and_keeps_its_lowest_step_below_the_bed() -> None:
    ptr = np.array([0, 3, 7], dtype=np.int64)
    row_len = np.array([1.0, 2.0, 3.0, 1.0, 1.0, 1.0, 1.5], dtype=np.float32)
    row_dz = np.array([0.1, -0.2, 0.0, 0.0, 0.0, 0.3, 0.0], dtype=np.float32)
    cap = source_cap(ptr, row_len, row_dz)
    assert cap.dtype == np.float32
    assert cap.shape == (2, 2)
    np.testing.assert_allclose(cap[:, 0], [6.0, 4.5])
    np.testing.assert_allclose(cap[:, 1], [0.2, 0.0], rtol=1e-6)


def test_source_cap_never_rounds_below_the_float64_values() -> None:
    rng = np.random.default_rng(3)
    sizes = 3 + (rng.random(200) * 297).astype(np.int64)  # 3 to 299 faces per row
    ptr = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    row_len = rng.uniform(0.1, 9.0, size=int(ptr[-1])).astype(np.float32)
    row_dz = rng.uniform(-0.7, 0.4, size=int(ptr[-1])).astype(np.float32)
    cap = source_cap(ptr, row_len, row_dz)
    total = np.add.reduceat(row_len.astype(np.float64), ptr[:-1])
    below = np.maximum(0.0, -np.minimum.reduceat(row_dz.astype(np.float64), ptr[:-1]))
    assert (cap[:, 0].astype(np.float64) >= total).all()
    assert (cap[:, 1].astype(np.float64) >= below).all()


@pytest.mark.parametrize("block_cells", [64, ACTIVE_BLOCK_CELLS])
def test_fused_block_tables_slot_names_each_entrys_edge_in_its_block_list(
    grid: MeshGeometry, block_cells: int
) -> None:
    order = edge_order_by_block(grid.edge_cellL, block_cells)
    cell_l, cell_r = grid.edge_cellL[order], grid.edge_cellR[order]
    cell_edges = remap_cell_edges(grid.cell_edge_idx_signed, order)

    own, xptr, xidx, slot, max_edges = fused_block_tables(
        cell_l, cell_r, cell_edges, grid.cell_edge_ptr, block_cells
    )

    lists = [
        np.r_[np.arange(own[b], own[b + 1]), xidx[xptr[b] : xptr[b + 1]]]
        for b in range(num_blocks(grid.N, block_cells))
    ]
    for b, edges in enumerate(lists):
        in_block = (cell_l // block_cells == b) | ((cell_r // block_cells == b) & (cell_r >= 0))
        touching = np.flatnonzero(in_block)
        assert sorted(edges.tolist()) == touching.tolist()
    assert max_edges == max(edges.size for edges in lists)
    cell = np.repeat(np.arange(grid.N), np.diff(grid.cell_edge_ptr))
    for k in range(cell_edges.size):
        edges = lists[cell[k] // block_cells]
        assert edges[slot[k] >> 1] == cell_edges[k] >> 1
        assert slot[k] & 1 == cell_edges[k] & 1


@pytest.mark.parametrize("one_word_cells", [1 << 23, 0], ids=["one_word", "two_words"])
def test_fused_edge_records_decode_to_each_block_lists_edges(
    grid: MeshGeometry, one_word_cells: int
) -> None:
    order = edge_order_by_block(grid.edge_cellL, ACTIVE_BLOCK_CELLS)
    cell_l, cell_r = grid.edge_cellL[order], grid.edge_cellR[order].copy()
    walls = np.flatnonzero(cell_r < 0)
    cell_r[walls] = -2 - np.arange(walls.size, dtype=cell_r.dtype)
    cell_edges = remap_cell_edges(grid.cell_edge_idx_signed, order)
    own, xptr, xidx, _, _ = fused_block_tables(
        cell_l, cell_r, cell_edges, grid.cell_edge_ptr, ACTIVE_BLOCK_CELLS
    )
    values = np.arange(4 * cell_l.size, dtype=np.float32).reshape(-1, 4)

    records = fused_edge_records(own, xptr, xidx, cell_l, cell_r, values, one_word_cells)

    assert records.shape == (cell_l.size + xidx.size, 5 if one_word_cells else 6)
    words = records[:, 4:].copy().view(np.int32)
    for b in range(num_blocks(grid.N, ACTIVE_BLOCK_CELLS)):
        edges = np.r_[np.arange(own[b], own[b + 1]), xidx[xptr[b] : xptr[b + 1]]]
        first = int(own[b]) + int(xptr[b])
        mine = slice(first, first + edges.size)
        if one_word_cells:
            inside = ACTIVE_BLOCK_CELLS * b + (words[mine, 0].view(np.uint32) >> 24)
            other = (words[mine, 0] << 8) >> 8
            n_own = int(own[b + 1]) - int(own[b])
            is_own = np.arange(n_own + int(xptr[b + 1]) - int(xptr[b])) < n_own
            left, right = np.where(is_own, inside, other), np.where(is_own, other, inside)
        else:
            left, right = words[mine, 0], words[mine, 1]
        assert np.array_equal(left, cell_l[edges])
        assert np.array_equal(right, cell_r[edges])
        assert np.array_equal(records[mine, :4], values[edges])
