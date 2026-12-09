# pyright: reportUnknownMemberType=false
"""How a level-rise run splits its inflow between source groups (host only)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from inundation.level_rise import LevelRiseConfig, nearest_group, split_by_group

if TYPE_CHECKING:
    from numpy.typing import NDArray

NX, NY = 10, 3


def _grid_edges() -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """Edges of an NX x NY grid, cell = j * NX + i, plus a boundary edge per cell."""
    cell = np.arange(NX * NY).reshape(NY, NX)
    left = [cell[:, :-1].ravel(), cell[:-1, :].ravel(), cell.ravel()]
    right = [cell[:, 1:].ravel(), cell[1:, :].ravel(), np.full(NX * NY, -1)]
    return np.concatenate(left).astype(np.int32), np.concatenate(right).astype(np.int32)


def _columns(*columns: int) -> NDArray[np.bool_]:
    return np.isin(np.arange(NX * NY) % NX, columns)


def _groups(west: tuple[int, ...], east: tuple[int, ...]) -> NDArray[np.int64]:
    return np.where(_columns(*west), 1, np.where(_columns(*east), 2, 0)).astype(np.int64)


def test_wet_cells_go_to_the_nearest_group_through_wet_cells() -> None:
    left, right = _grid_edges()
    groups = _groups((0,), (9,))
    # Wet everywhere but column 4; column 7 is wet but reached only from the east.
    wet = ~_columns(4)

    owner = nearest_group(groups, wet, left, right)

    np.testing.assert_array_equal(owner[_columns(0, 1, 2, 3)], 1)
    np.testing.assert_array_equal(owner[_columns(5, 6, 7, 8, 9)], 2)
    assert (owner[_columns(4)] == 0).all()

    # All wet: the middle splits by distance, a tie going to the smaller id.
    owner = nearest_group(groups, np.ones(NX * NY, dtype=bool), left, right)
    np.testing.assert_array_equal(owner[_columns(0, 1, 2, 3, 4)], 1)
    np.testing.assert_array_equal(owner[_columns(5, 6, 7, 8, 9)], 2)

    # A dry source cell keeps its group but passes it on to no one.
    dry_east = wet & ~_columns(9)
    owner = nearest_group(groups, dry_east, left, right)
    np.testing.assert_array_equal(owner[_columns(9)], 2)
    np.testing.assert_array_equal(owner[_columns(5, 6, 7, 8)], 0)


def test_nearest_group_on_a_long_winding_path() -> None:
    # A snake through a 40 x 40 grid in scrambled numbering, a group at each end.
    n = 40
    cell = np.random.default_rng(1).permutation(n * n).reshape(n, n)
    left = np.concatenate([cell[:, :-1].ravel(), cell[:-1, :].ravel()])
    right = np.concatenate([cell[:, 1:].ravel(), cell[1:, :].ravel()])
    wet = np.zeros(n * n, dtype=bool)
    wet[cell[::2, :].ravel()] = True
    wet[cell[1::4, -1]] = True
    wet[cell[3::4, 0]] = True
    groups = np.zeros(n * n, dtype=np.int64)
    groups[cell[0, 0]] = 1
    groups[cell[-2, 0]] = 2

    owner = nearest_group(groups, wet, left, right)

    assert (owner[wet] > 0).all()
    assert (owner[~wet] == 0).all()
    # The path is 20 rows of 40 plus 19 links; each end takes half of it.
    assert int((owner == 1).sum()) == int((owner == 2).sum()) == int(wet.sum()) // 2


def _split(
    groups: NDArray[np.int64], depth: NDArray[np.float64], bed: NDArray[np.float64], target: float
) -> tuple[NDArray[np.float64], dict[int, float], bool]:
    left, right = _grid_edges()
    area = np.full(NX * NY, 100.0)
    split = split_by_group(groups, depth, bed, area, left, right, target, 0.01)
    return split.cell_shares, split.group_shares, split.joined


def test_apart_groups_get_the_volume_their_water_needs() -> None:
    groups = _groups((0,), (9,))
    # A dry wall at column 4. West water over columns 0-3 at 0.3 m, east over 5-9 at 0.2 m.
    bed = np.where(_columns(4), 5.0, 0.0)
    depth = np.where(_columns(0, 1, 2, 3), 0.3, np.where(_columns(5, 6, 7, 8, 9), 0.2, 0.0))

    shares, group_shares, joined = _split(groups, depth, bed, 0.4)

    assert not joined
    need_west = 4 * NY * 100.0 * 0.1 + 1.0
    need_east = 5 * NY * 100.0 * 0.2 + 1.0
    assert group_shares[1] == pytest.approx(need_west / (need_west + need_east))
    assert group_shares[2] == pytest.approx(need_east / (need_west + need_east))
    assert shares.sum() == pytest.approx(1.0)
    # Spread over each group's own source cells, equal areas getting equal shares.
    np.testing.assert_allclose(shares[groups == 1], group_shares[1] / NY)
    np.testing.assert_allclose(shares[groups == 2], group_shares[2] / NY)
    assert (shares[groups == 0] == 0.0).all()


def test_dry_ground_below_the_target_counts_up_to_a_crest() -> None:
    # West water over columns 0-3 at 0.3 m. East dry: ground at 0 m over columns 5-7,
    # a crest at 0.5 m on column 8, its river on column 9 at 0 m.
    groups = _groups((0,), (9,))
    bed = np.where(_columns(4), 5.0, np.where(_columns(8), 0.5, 0.0))
    depth = np.where(_columns(0, 1, 2, 3), 0.3, 0.0)

    _, group_shares, _ = _split(groups, depth, bed, 0.4)
    # The climb to 0.4 m covers only the east river: the crest stays above it.
    need_west = 4 * NY * 100.0 * 0.1 + 1.0
    need_east = NY * 100.0 * 0.4 + 1.0
    assert group_shares[2] == pytest.approx(need_east / (need_west + need_east))

    _, group_shares, _ = _split(groups, depth, bed, 0.6)
    # The climb to 0.6 m tops the crest and floods the ground behind it as well.
    need_west = 4 * NY * 100.0 * 0.3 + 1.0
    need_east = 3 * NY * 100.0 * 0.6 + NY * 100.0 * 0.1 + NY * 100.0 * 0.6 + 1.0
    assert group_shares[2] == pytest.approx(need_east / (need_west + need_east))


def test_groups_that_touch_still_split_by_need() -> None:
    # One pool, the west half lower: the west needs more and gets more.
    groups = _groups((0,), (9,))
    bed = np.zeros(NX * NY)
    depth = np.where(_columns(0, 1, 2, 3, 4), 0.1, 0.3)

    _, group_shares, joined = _split(groups, depth, bed, 0.4)

    assert joined
    need_west = 5 * NY * 100.0 * 0.3 + 1.0
    need_east = 5 * NY * 100.0 * 0.1 + 1.0
    assert group_shares[1] == pytest.approx(need_west / (need_west + need_east))


def test_water_far_below_the_river_does_not_count_within_a_band() -> None:
    # West: river column 0 at 0.3 m and a polder over columns 1-3 at 0.05 m, both wet.
    # East: river column 9 at 0.3 m over columns 5-9. A dry wall at column 4.
    groups = _groups((0,), (9,))
    bed = np.where(_columns(4), 5.0, 0.0)
    depth = np.where(_columns(0, 5, 6, 7, 8, 9), 0.3, np.where(_columns(1, 2, 3), 0.05, 0.0))
    left, right = _grid_edges()
    area = np.full(NX * NY, 100.0)

    plain = split_by_group(groups, depth, bed, area, left, right, 0.4, 0.01)
    banded = split_by_group(groups, depth, bed, area, left, right, 0.4, 0.01, band=0.15)

    # Without a band the polder's 0.35 m shortfall pulls the inflow west.
    need_west = NY * 100.0 * 0.1 + 3 * NY * 100.0 * 0.35 + 1.0
    need_east = 5 * NY * 100.0 * 0.1 + 1.0
    assert plain.group_shares[1] == pytest.approx(need_west / (need_west + need_east))
    # Within 0.15 m of the river level only the river itself counts.
    need_west = NY * 100.0 * 0.1 + 1.0
    assert banded.group_shares[1] == pytest.approx(need_west / (need_west + need_east))


def test_one_group_shares_by_area() -> None:
    groups = np.where(_columns(0, 1), 5, 0).astype(np.int64)
    depth = np.full(NX * NY, 0.2)

    shares, group_shares, joined = _split(groups, depth, np.zeros(NX * NY), 0.4)

    assert group_shares == {5: 1.0}
    assert not joined
    np.testing.assert_allclose(shares[groups > 0], 1.0 / (2 * NY))


def test_source_groups_go_alone() -> None:
    groups = np.ones(4, dtype=np.int64)
    LevelRiseConfig(output_dir="x", rise_rate_m_per_h=1.0, source_groups=groups)
    with pytest.raises(ValueError, match="source_groups go alone"):
        LevelRiseConfig(
            output_dir="x",
            rise_rate_m_per_h=1.0,
            source_groups=groups,
            source_cells=np.ones(4, dtype=bool),
        )
    with pytest.raises(ValueError, match="group_band_m needs source_groups"):
        LevelRiseConfig(
            output_dir="x", rise_rate_m_per_h=1.0, source_cells=np.ones(4, bool), group_band_m=0.1
        )
    with pytest.raises(ValueError, match="group_band_m must be positive"):
        LevelRiseConfig(
            output_dir="x", rise_rate_m_per_h=1.0, source_groups=groups, group_band_m=0.0
        )
    with pytest.raises(ValueError, match="sources, source_cells or source_groups"):
        LevelRiseConfig(output_dir="x", rise_rate_m_per_h=1.0)
