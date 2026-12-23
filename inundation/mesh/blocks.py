"""Cell blocks for the GPU-resident active set.

A block is ``block_cells`` consecutive cells. With Hilbert-ordered cells a block
is a compact patch of mesh, so skipping whole dry blocks skips most of the dry
mesh. These helpers build, on the host, the block topology the device kernels
read: which blocks share an edge, and which blocks each edge workgroup touches.
``remap_cell_edges`` carries the per-cell edge lists through the edge sort.
``dilate_blocks`` is the reference for the device dilation kernel.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


def num_blocks(n_cells: int, block_cells: int) -> int:
    """Number of blocks covering ``n_cells`` cells; the last may be partial."""
    if block_cells < 1:
        raise ValueError(f"block_cells must be positive, got {block_cells}")
    return -(-n_cells // block_cells)


def edge_order_by_block(edge_cell_l: NDArray[np.int32], block_cells: int) -> NDArray[np.int64]:
    """Stable permutation of edges sorted by the block of their left cell."""
    return np.argsort(edge_cell_l // block_cells, kind="stable")


def remap_cell_edges(
    cell_edge_idx_signed: NDArray[np.int32], order: NDArray[np.int64]
) -> NDArray[np.uint32]:
    """Per-cell CSR entries ``(edge << 1) | is_right`` after edges are permuted.

    ``order[new] = old`` (see ``edge_order_by_block``). The per-cell order of
    the entries is kept; only the edge ids change.
    """
    new_id = np.empty(order.size, dtype=np.int64)
    new_id[order] = np.arange(order.size, dtype=np.int64)
    signed = np.asarray(cell_edge_idx_signed, dtype=np.int64)
    return ((new_id[signed >> 1] << 1) | (signed & 1)).astype(np.uint32)


def cell_row_neighbours(
    cell_edges: NDArray[np.uint32],
    edge_cell_l: NDArray[np.int32],
    edge_cell_r: NDArray[np.int32],
) -> NDArray[np.int32]:
    """The cell across each entry of the per-cell CSR.

    ``cell_edges`` holds ``(edge << 1) | is_right`` (see ``remap_cell_edges``). An entry
    on an edge's right side faces the edge's left cell, and the other way round, so a
    boundary edge gives its ``edge_cell_r`` code (-1 a wall, -2 - k open edge k).
    """
    edge = (cell_edges >> 1).astype(np.int64)
    right = (cell_edges & 1) != 0
    return np.where(right, edge_cell_l[edge], edge_cell_r[edge]).astype(np.int32)


def cell_row_steps(
    cell_edges: NDArray[np.uint32],
    edge_dz_l: NDArray[np.float32],
    edge_dz_r: NDArray[np.float32],
) -> NDArray[np.float32]:
    """The bed steps of each entry of the per-cell CSR, as ``(own, neighbour)`` rows.

    A step is the face elevation minus a side's bed (``edge_bed_steps``): an entry on an
    edge's right side has the edge's right step as its own and the left step as its
    neighbour's, and the other way round.
    """
    edge = (cell_edges >> 1).astype(np.int64)
    right = (cell_edges & 1) != 0
    dz_l, dz_r = edge_dz_l[edge], edge_dz_r[edge]
    return np.column_stack([np.where(right, dz_r, dz_l), np.where(right, dz_l, dz_r)]).astype(
        np.float32
    )


def source_cap(
    ptr: NDArray[np.int64], row_len: NDArray[np.float32], row_dz_own: NDArray[np.float32]
) -> NDArray[np.float32]:
    """Per cell ``(total edge length, max(0, -lowest own step))``, float32, shape (N, 2).

    Every cell has at least one edge. The source kernel bounds its wave-speed sum with
    these from above; the total is rounded up so the float32 value is never below the
    float64 sum.
    """
    starts = ptr[:-1]
    total = np.add.reduceat(row_len.astype(np.float64), starts)
    lowest = np.minimum.reduceat(row_dz_own.astype(np.float64), starts)
    total32 = total.astype(np.float32)
    total32 = np.where(total32 < total, np.nextafter(total32, np.float32(np.inf)), total32)
    below = np.maximum(0.0, -lowest).astype(np.float32)
    below = np.where(
        below < np.maximum(0.0, -lowest), np.nextafter(below, np.float32(np.inf)), below
    )
    return np.column_stack([total32, below]).astype(np.float32)


def long_cell_rows(
    cell_edge_ptr: NDArray[np.int32], long_edges: int
) -> tuple[NDArray[np.uint32], NDArray[np.uint32]]:
    """The CSR entries of every cell with more than ``long_edges`` edges, laid end to end.

    Returns ``(entries, start)``: ``entries[j] = (row position, cell)`` for entry ``j`` of
    the layout, cell after cell in cell order and each cell's entries in row order, and
    ``start[cell]``, the layout position of a long cell's first entry (zero for the rest).
    ``long_edges <= 0`` means no cell is long.
    """
    ptr = np.asarray(cell_edge_ptr, dtype=np.int64)
    degree = np.diff(ptr)
    cells = np.flatnonzero(degree > long_edges) if long_edges > 0 else np.zeros(0, np.int64)
    counts = degree[cells]
    first = np.cumsum(counts) - counts
    start = np.zeros(degree.size, dtype=np.uint32)
    start[cells] = first
    cell_of = np.repeat(cells, counts)
    within = np.arange(int(counts.sum())) - np.repeat(first, counts)
    entries = np.column_stack([ptr[cell_of] + within, cell_of]).astype(np.uint32)
    return entries, start


def gradient_rows(
    cell_edges: NDArray[np.uint32],
    row_nbr: NDArray[np.int32],
    row_len: NDArray[np.float32],
    row_dz: NDArray[np.float32],
    edge_nx: NDArray[np.float32],
    edge_ny: NDArray[np.float32],
    edge_offsets: NDArray[np.float32],
) -> NDArray[np.float32]:
    """``(entries, 8)`` per row entry what the MUSCL gradient kernel reads for it.

    Words: the neighbour (int bits, ``cell_row_neighbours``), the signed half length
    (``+len / 2`` on the edge's left side, ``-len / 2`` on its right), the entry's own
    and the neighbour's bed step (``cell_row_steps``), the edge normal, and the offset
    from the entry's cell centroid to the edge midpoint (``edge_offsets``, as the
    ``(E, 4)`` rLx, rLy, rRx, rRy of ``edge_midpoint_offsets``). Every word is a float32
    the kernel used to compute or read itself, so its sums keep their bits.
    """
    edge = (cell_edges >> 1).astype(np.int64)
    right = (cell_edges & 1) != 0
    half = np.float32(0.5) * row_len.astype(np.float32)
    offsets = np.asarray(edge_offsets, dtype=np.float32).reshape(-1, 4)[edge]
    rows = np.empty((cell_edges.size, 8), dtype=np.float32)
    rows[:, 0] = row_nbr.astype(np.int32).view(np.float32)
    rows[:, 1] = np.where(right, -half, half)
    rows[:, 2:4] = row_dz
    rows[:, 4] = edge_nx[edge]
    rows[:, 5] = edge_ny[edge]
    rows[:, 6:8] = np.where(right[:, None], offsets[:, 2:4], offsets[:, 0:2])
    return rows


def fused_block_tables(
    edge_cell_l: NDArray[np.int32],
    edge_cell_r: NDArray[np.int32],
    cell_edges: NDArray[np.uint32],
    cell_edge_ptr: NDArray[np.int32],
    block_cells: int,
) -> tuple[NDArray[np.uint32], NDArray[np.uint32], NDArray[np.uint32], NDArray[np.uint32], int]:
    """What the block-fused kernel reads: each block's edges, and each row entry's slot.

    A block's list is its own edges (left cell inside), then its foreign ones (right
    cell inside, left cell in another block). Edges must be sorted by the block of their
    left cell (see ``edge_order_by_block``), so the own edges are a run. Returns
    ``(own, xptr, xidx, slot, max_edges)``: block ``b`` owns edges ``own[b]`` to
    ``own[b + 1]``; ``xidx[xptr[b]:xptr[b + 1]]`` are its foreign edges; ``slot[k]`` is
    ``(position of entry k's edge in its cell's block list << 1) | is_right`` for the
    entries ``cell_edges`` of the per-cell CSR; ``max_edges`` is the longest list.
    """
    ptr = np.asarray(cell_edge_ptr, dtype=np.int64)
    n_blocks = num_blocks(ptr.size - 1, block_cells)
    block_l = np.asarray(edge_cell_l, dtype=np.int64) // block_cells
    if block_l.size and np.any(np.diff(block_l) < 0):
        raise ValueError("edges must be sorted by the block of their left cell")
    own = np.searchsorted(block_l, np.arange(n_blocks + 1))
    cell_r = np.asarray(edge_cell_r, dtype=np.int64)
    block_r = np.where(cell_r >= 0, cell_r // block_cells, -1)
    foreign = np.flatnonzero((block_r >= 0) & (block_r != block_l))
    foreign = foreign[np.argsort(block_r[foreign], kind="stable")]
    n_foreign = np.bincount(block_r[foreign], minlength=n_blocks)
    xptr = np.r_[0, np.cumsum(n_foreign)]
    position = np.zeros(block_l.size, dtype=np.int64)
    position[foreign] = np.arange(foreign.size) - xptr[block_r[foreign]]
    edge = (cell_edges >> 1).astype(np.int64)
    right = (cell_edges & 1).astype(np.int64)
    block = np.repeat(np.arange(ptr.size - 1), np.diff(ptr)) // block_cells
    n_own = np.diff(own)
    slot = np.where(block_l[edge] == block, edge - own[block], n_own[block] + position[edge])
    return (
        own.astype(np.uint32),
        xptr.astype(np.uint32),
        foreign.astype(np.uint32),
        ((slot << 1) | right).astype(np.uint32),
        int((n_own + n_foreign).max(initial=0)),
    )


def fused_edge_records(
    own: NDArray[np.uint32],
    xptr: NDArray[np.uint32],
    xidx: NDArray[np.uint32],
    edge_cell_l: NDArray[np.int32],
    edge_cell_r: NDArray[np.int32],
    edge_values: NDArray[np.float32],
    one_word_cells: int,
) -> NDArray[np.float32]:
    """One record per entry of every block's edge list, in list order.

    ``own``, ``xptr`` and ``xidx`` are ``fused_block_tables``' lists for blocks of 256
    cells; block ``b``'s records start at ``own[b] + xptr[b]``. A record is the edge's
    row of ``edge_values`` and then its cells as float bits. ``edge_cell_r`` carries the
    codes of a wall and of an open edge, which are negative. Where every cell number and
    code is below ``one_word_cells`` in size (at most 2^23), the cells take one word:
    the cell inside the block as its offset in the block (top 8 bits) and the other
    cell as a signed 24-bit number. Otherwise they take two words, cL then cR.
    """
    cell_l = np.asarray(edge_cell_l, dtype=np.int64)
    cell_r = np.asarray(edge_cell_r, dtype=np.int64)
    foreign = xidx.astype(np.int64)
    n_own = cell_l.size
    edge = np.empty(n_own + foreign.size, dtype=np.int64)
    is_own = np.zeros(edge.size, dtype=np.bool_)
    own_at = np.arange(n_own) + xptr.astype(np.int64)[cell_l >> 8]
    edge[own_at] = np.arange(n_own)
    edge[own.astype(np.int64)[(cell_r[foreign] >> 8) + 1] + np.arange(foreign.size)] = foreign
    is_own[own_at] = True
    left, right = cell_l[edge], cell_r[edge]
    limit = min(one_word_cells, 1 << 23)
    one_word = not edge.size or (max(left.max(), right.max()) < limit and right.min() >= -limit)
    if one_word:
        inside, other = np.where(is_own, left, right), np.where(is_own, right, left)
        cells = (((inside & 255) << 24) | (other & 0xFFFFFF))[:, None]
    else:
        cells = np.column_stack([left, right]) & 0xFFFFFFFF
    records = np.empty((edge.size, edge_values.shape[1] + cells.shape[1]), dtype=np.float32)
    records[:, : edge_values.shape[1]] = edge_values[edge]
    records[:, edge_values.shape[1] :] = cells.astype(np.uint32).view(np.float32)
    return records


def edge_workgroup_block_ranges(
    sorted_cell_l: NDArray[np.int32], workgroup: int, block_cells: int
) -> NDArray[np.uint32]:
    """``(n_workgroups, 2)`` first and last left-cell block of each edge workgroup.

    ``sorted_cell_l`` must be ordered by block (see ``edge_order_by_block``), so
    every block between the two bounds holds a left cell of the workgroup.
    """
    blocks = np.asarray(sorted_cell_l, dtype=np.int64) // block_cells
    if blocks.size and np.any(np.diff(blocks) < 0):
        raise ValueError("edges must be sorted by the block of their left cell")
    starts = np.arange(0, blocks.size, workgroup)
    ends = np.minimum(starts + workgroup, blocks.size) - 1
    return np.column_stack([blocks[starts], blocks[ends]]).astype(np.uint32)


def block_adjacency(
    edge_cell_l: NDArray[np.int32],
    edge_cell_r: NDArray[np.int32],
    n_cells: int,
    block_cells: int,
) -> tuple[NDArray[np.uint32], NDArray[np.uint32]]:
    """CSR ``(ptr, idx)`` of the other blocks each block shares an edge with.

    Boundary edges (``edge_cell_r < 0``) and edges inside one block add nothing.
    Neighbours of each block are sorted and unique.
    """
    n_blk = num_blocks(n_cells, block_cells)
    interior = edge_cell_r >= 0
    bl = np.asarray(edge_cell_l[interior], dtype=np.int64) // block_cells
    br = np.asarray(edge_cell_r[interior], dtype=np.int64) // block_cells
    cross = bl != br
    pairs = np.unique(
        np.concatenate(
            [np.column_stack([bl[cross], br[cross]]), np.column_stack([br[cross], bl[cross]])]
        ),
        axis=0,
    )
    if pairs.size == 0:
        pairs = np.zeros((0, 2), dtype=np.int64)
    counts = np.bincount(pairs[:, 0], minlength=n_blk)
    ptr = np.zeros(n_blk + 1, dtype=np.uint32)
    np.cumsum(counts, out=ptr[1:])
    return ptr, pairs[:, 1].astype(np.uint32)


def block_two_ring(
    ptr: NDArray[np.uint32], idx: NDArray[np.uint32]
) -> tuple[NDArray[np.uint32], NDArray[np.uint32]]:
    """CSR of the blocks within two adjacency steps of each block, itself excluded.

    One dilation over this graph equals two dilations over ``(ptr, idx)``.
    """
    n_blk = ptr.size - 1
    deg = np.diff(ptr).astype(np.int64)
    src1 = np.repeat(np.arange(n_blk), deg)
    dst1 = idx.astype(np.int64)
    # Neighbours of neighbours: expand every (b, n) pair by n's neighbour list.
    deg_n = deg[dst1]
    src2 = np.repeat(src1, deg_n)
    starts = ptr[dst1].astype(np.int64)
    offsets = np.arange(int(deg_n.sum())) - np.repeat(np.cumsum(deg_n) - deg_n, deg_n)
    dst2 = idx[np.repeat(starts, deg_n) + offsets].astype(np.int64)
    src = np.concatenate([src1, src2])
    dst = np.concatenate([dst1, dst2])
    keep = src != dst
    pairs = np.unique(np.column_stack([src[keep], dst[keep]]), axis=0)
    if pairs.size == 0:
        pairs = np.zeros((0, 2), dtype=np.int64)
    out_ptr = np.zeros(n_blk + 1, dtype=np.uint32)
    np.cumsum(np.bincount(pairs[:, 0], minlength=n_blk), out=out_ptr[1:])
    return out_ptr, pairs[:, 1].astype(np.uint32)


def dilate_blocks(
    flags: NDArray[np.bool_], ptr: NDArray[np.uint32], idx: NDArray[np.uint32]
) -> NDArray[np.bool_]:
    """One ring of dilation: a block is set if it or any neighbour is set."""
    out = flags.copy()
    src = np.repeat(np.arange(flags.size), np.diff(ptr).astype(np.int64))
    np.logical_or.at(out, src, flags[idx])
    return out


__all__ = [
    "block_adjacency",
    "block_two_ring",
    "dilate_blocks",
    "edge_order_by_block",
    "edge_workgroup_block_ranges",
    "num_blocks",
    "remap_cell_edges",
]
