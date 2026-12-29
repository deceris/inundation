"""The depth animations: drawn once, then one array lookup per frame (no device)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from inundation.bench.common import (
    GIF_MAX_FRAMES,
    GIF_MAX_SIDE_PX,
    gif_dpi,
    rasterise_cells,
    save_depth_gif,
    save_raster_depth_gif,
    thin_frames,
    water_colormap,
    write_depth_gif,
)

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

pytest.importorskip("matplotlib")
pytest.importorskip("PIL")

# The shared colour table has 256 entries for the figure, the terrain and the water scale.
PALETTE_TOLERANCE = 12


def _quads(nx: int, ny: int, size: float) -> list[NDArray[np.float64]]:
    """nx x ny square cells of ``size``, row by row from the south-west corner."""
    return [
        np.array([[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]], np.float64) * size
        for j in range(ny)
        for i in range(nx)
    ]


def _frames(path: Path) -> list[NDArray[np.uint8]]:
    from PIL import Image, ImageSequence

    with Image.open(path) as image:
        return [np.asarray(f.convert("RGB"), np.uint8) for f in ImageSequence.Iterator(image)]


def _water_rgb(depth: float, vmax: float) -> NDArray[np.float64]:
    lut = np.asarray(water_colormap()(np.linspace(0.0, 1.0, 256)), np.float64)[:, :3] * 255.0
    return lut[int(np.clip(depth / vmax * 255.0, 0.0, 255.0))]


def test_thinning_keeps_the_ends_and_spreads_the_rest_evenly() -> None:
    frames, times = thin_frames(list(range(300)), [float(k) for k in range(300)])
    assert len(frames) == GIF_MAX_FRAMES and frames[0] == 0 and frames[-1] == 299
    assert times == [float(f) for f in frames]
    assert set(np.diff(frames).tolist()) <= {2, 3}
    assert thin_frames([1, 2, 3], [1.0, 2.0, 3.0]) == ([1, 2, 3], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="one time per frame"):
        thin_frames([1, 2], [1.0])


def test_the_resolution_keeps_the_longer_side_within_the_cap() -> None:
    assert gif_dpi((6.0, 5.0)) == 100.0
    assert gif_dpi((12.0, 6.0)) * 12.0 == GIF_MAX_SIDE_PX
    assert gif_dpi((6.5, 12.0)) * 12.0 == GIF_MAX_SIDE_PX


def test_each_pixel_is_given_the_cell_its_centre_lies_in() -> None:
    # 3 x 2 cells of 10 m on a 30 x 20 pixel image; rows run from the top (north).
    x = np.arange(30, dtype=np.float64) + 0.5
    y = 20.0 - (np.arange(20, dtype=np.float64) + 0.5)
    cells = rasterise_cells(_quads(3, 2, 10.0), x, y)
    assert cells.shape == (20, 30) and cells.dtype == np.int32
    # Away from the shared edges: row 15 is y = 4.5 (south row of cells), row 4 is y = 15.5.
    assert [int(cells[15, c]) for c in (4, 15, 25)] == [0, 1, 2]
    assert [int(cells[4, c]) for c in (4, 15, 25)] == [3, 4, 5]
    # A triangle leaves the pixels outside it without a cell.
    triangle = [np.array([[0.0, 0.0], [30.0, 0.0], [0.0, 20.0]])]
    outside = rasterise_cells(triangle, x, y)
    assert outside[15, 4] == 0 and outside[2, 27] == -1


def test_a_frame_shows_the_water_colour_in_a_wet_cell_and_the_terrain_in_a_dry_one(
    tmp_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt_any: Any = plt
    polygons = _quads(4, 3, 10.0)
    terrain = np.zeros((12, 3), np.uint8)
    terrain[:] = (20, 120, 40)
    vmax = 2.0
    # Cell 5 (second row, second column) fills in the second frame; cell 0 is deep in both.
    first = np.zeros(12, np.float32)
    first[0] = 2.0
    second = first.copy()
    second[5] = 1.0
    second[7] = np.nan
    fig, ax = plt_any.subplots(figsize=(4.0, 3.0), dpi=100)
    ax.set_xlim(0.0, 40.0)
    ax.set_ylim(0.0, 30.0)
    ax.set_aspect("equal")
    out = tmp_path / "depth.gif"

    write_depth_gif(
        fig,
        ax,
        lambda x, y: rasterise_cells(polygons, x, y),
        [first, second],
        ["t=1.00s", "t=2.00s"],
        out,
        vmax=vmax,
        element_rgb=terrain,
    )

    height = int(fig.canvas.get_width_height()[1])

    def pixel(x: float, y: float) -> tuple[int, int]:
        col, up = cast("tuple[float, float]", tuple(ax.transData.transform((x, y))))
        return int(height - up), int(col)

    plt_any.close(fig)
    frames = _frames(out)
    assert len(frames) == 2 and frames[0].shape == (300, 400, 3)

    def close(frame: NDArray[np.uint8], x: float, y: float, rgb: Any) -> bool:
        seen = frame[pixel(x, y)].astype(np.float64)
        return bool(np.abs(seen - np.asarray(rgb, np.float64)).max() <= PALETTE_TOLERANCE)

    deep, half = _water_rgb(2.0, vmax), _water_rgb(1.0, vmax)
    assert close(frames[0], 5.0, 5.0, deep) and close(frames[1], 5.0, 5.0, deep)
    # Cell 5 spans x 10..20, y 10..20: terrain while dry, then the colour of 1 m of 2 m.
    assert close(frames[0], 15.0, 15.0, (20, 120, 40))
    assert close(frames[1], 15.0, 15.0, half)
    assert not close(frames[1], 15.0, 15.0, deep)
    # A depth that is not a number is dry, and a dry cell beside the wet one stays terrain.
    assert close(frames[1], 35.0, 15.0, (20, 120, 40))
    assert close(frames[1], 25.0, 15.0, (20, 120, 40))
    # Outside the axes the figure is as drawn (white), and the titles differ.
    assert frames[0][2, 2].tolist() == frames[1][2, 2].tolist()
    title_rows = slice(0, pixel(0.0, 30.0)[0] - 1)
    assert (frames[0][title_rows] != frames[1][title_rows]).any()


def _workflow(nx: int, ny: int) -> Any:
    """What ``save_depth_gif`` reads of a prepared workflow, cells in file order."""
    polygons = _quads(nx, ny, 5.0)
    verts = np.concatenate(polygons)
    n = len(polygons)
    return SimpleNamespace(
        verts=verts,
        faces_flat=np.arange(4 * n, dtype=np.int32),
        face_offsets=np.arange(0, 4 * n + 1, 4, dtype=np.int32),
        perm=np.arange(n),
        geom=SimpleNamespace(area=np.full(n, 25.0), zb=np.linspace(0.0, 3.0, n, dtype=np.float32)),
    )


def test_the_mesh_animation_has_one_frame_per_snapshot_after_the_start_up_to_the_cap(
    tmp_path: Path,
) -> None:
    workflow = _workflow(8, 6)
    snapshots = [np.full(48, 0.01 * k, np.float32) for k in range(6)]
    out = tmp_path / "mesh.gif"

    save_depth_gif(workflow, snapshots, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], out, vmax=0.05)

    frames = _frames(out)
    # The snapshot at t = 0 is not drawn.
    assert len(frames) == 5 and frames[0].shape == (500, 600, 3)
    assert (frames[0] != frames[-1]).any()

    many = [np.full(48, 0.02, np.float32)] * (GIF_MAX_FRAMES + 30)
    save_depth_gif(workflow, many, [float(k + 1) for k in range(len(many))], out, vmax=0.05)
    from PIL import Image

    with Image.open(out) as image:
        assert image.info["duration"] == 80
    assert len(_frames(out)) == GIF_MAX_FRAMES
    with pytest.raises(RuntimeError, match="no usable snapshots"):
        save_depth_gif(workflow, snapshots[:1], [0.0], out, vmax=0.05)


def test_the_raster_animation_keeps_within_the_pixel_cap_and_shows_markers_over_water(
    tmp_path: Path,
) -> None:
    ny, nx = 20, 40
    bed = np.add.outer(np.arange(ny, dtype=np.float64), np.arange(nx, dtype=np.float64))
    dry = np.zeros((ny, nx))
    wet = np.full((ny, nx), 3.0)
    out = tmp_path / "raster.gif"
    extent = (0.0, 400.0, 0.0, 200.0)

    def decorate(ax: Any) -> None:
        ax.plot([200.0], [100.0], "s", color="red", markersize=12)

    save_raster_depth_gif(
        [dry, wet, wet], [10.0, 20.0, 30.0], bed, out, extent=extent, vmax=4.0, decorate=decorate
    )

    frames = _frames(out)
    assert len(frames) == 3
    height, width, _ = frames[0].shape
    assert max(height, width) == GIF_MAX_SIDE_PX and (width, height) == (900, 450)
    # Wet frames are blue where the dry one is the grey hillshade ...
    blue = (frames[1][..., 2].astype(int) - frames[1][..., 0].astype(int)) > 60
    was_grey = np.abs(frames[0][..., 2].astype(int) - frames[0][..., 0].astype(int)) < 12
    assert (blue & was_grey).sum() > 0.2 * height * width
    # ... and the red marker stays on top of the water.
    red = (frames[1][..., 0] > 180) & (frames[1][..., 1] < 90) & (frames[1][..., 2] < 90)
    assert red.sum() > 50
    with pytest.raises(ValueError, match="one time per frame"):
        save_raster_depth_gif([dry], [1.0, 2.0], bed, out, extent=extent, vmax=4.0)
