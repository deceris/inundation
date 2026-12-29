# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pytest.approx is loosely typed in pytest 9.0.2; see test_bench_gates.py.
"""Tests for the EA Test 7 harness: no GPU, no solver run.

The readers on files written here (sections, breaklines, shapefile, hydrograph, the
Excel cell records), the river geometry helpers, the cell raising and hole filling, the
open-boundary faces, the inflow phases, the rating and the controller that imposes it
(on a stand-in solver), the extent reading on a drawn panel, the scoring of a made-up
run, the committed bands, and the exit code without data. The run itself is
bench/river_floodplain.py; the test that needs the fetched data skips without it.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from inundation.bench import river_floodplain as rf
from inundation.bench.common import SERIES_QUANTITIES, checks_summary, load_bands
from inundation.bench.external_data import EXTERNAL_ROOT, MissingDataError, require
from inundation.bench.river_floodplain import BENCHMARK, run_checks
from inundation.tuning import OPEN_INFLOW, OPEN_STAGE

if TYPE_CHECKING:
    from numpy.typing import NDArray

requires_data = pytest.mark.skipif(
    not (EXTERNAL_ROOT / rf.DATASET / rf.INNER_ZIP).exists(),
    reason=f"run `just benchmark-data {rf.DATASET}` first",
)


def _grid(bed: NDArray[np.float64], dx: float = 10.0, x0: float = 0.0, y0: float = 0.0) -> rf.Grid:
    shape = bed.shape
    zeros = np.zeros(shape, np.bool_)
    return rf.Grid(
        x0,
        y0,
        dx,
        bed,
        zeros.copy(),
        zeros.copy(),
        zeros.copy(),
        zeros.copy(),
        np.zeros(shape, np.int8),
    )


# ── Readers ─────────────────────────────────────────────────────────────────


def test_sections_put_unlocated_points_on_the_line(tmp_path: Path) -> None:
    path = tmp_path / "xs.txt"
    path.write_text(
        "\n".join(
            [
                "header",
                "SECTION",
                "M001",
                "",
                "4",
                "0 12 0 0",
                "10 5 0 0 100 200",
                "20 4 0 0 110 200",
                "30 11 0 0 0 0",
            ]
        )
        + "\n"
    )
    sections = rf.read_sections(path)
    s = sections["M001"]
    assert s.located.tolist() == [False, True, True, False]
    np.testing.assert_allclose(s.x, [90.0, 100.0, 110.0, 120.0])
    np.testing.assert_allclose(s.y, [200.0] * 4)
    # The bank tops are the highest located points each side of the deepest.
    assert rf.bank_tops(s) == (1, 2)
    assert rf.section_middle(s) == (105.0, 200.0)


def test_breaklines_skip_the_header_and_split_on_names(tmp_path: Path) -> None:
    path = tmp_path / "bk.csv"
    path.write_text("Name,X,Y,Z\nline 1,,,\n,0,0,10\n,10,0,11\n\nline 2,,,\n,5,5,12\n")
    lines = rf.read_breaklines(path)
    # The header row starts a line with no points; only named lines with points count.
    named = {b.name: b.xyz for b in lines if b.xyz.size}
    assert set(named) == {"line 1", "line 2"}
    np.testing.assert_array_equal(named["line 1"], [[0, 0, 10], [10, 0, 11]])


def test_polylines_from_a_shapefile(tmp_path: Path) -> None:
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [5.0, 5.0], [6.0, 5.0]])
    record = struct.pack("<i4dii", 3, 0, 0, 6, 5, 2, 5) + struct.pack("<2i", 0, 3)
    record += xy.astype("<f8").tobytes()
    header = struct.pack(">i", 9994) + bytes(96)
    body = struct.pack(">ii", 1, len(record) // 2) + record
    path = tmp_path / "lines.shp"
    path.write_bytes(header + body)
    parts = rf.read_polylines(path)
    assert [p.shape for p in parts] == [(3, 2), (2, 2)]
    np.testing.assert_array_equal(parts[1], xy[3:])


def test_inflow_hours_become_seconds(tmp_path: Path) -> None:
    path = tmp_path / "q.csv"
    path.write_text("Time (hrs),Flow\n0,100\n0.5,150\n2,90\n")
    t, q = rf.read_inflow(path)
    np.testing.assert_array_equal(t, [0.0, 1800.0, 7200.0])
    np.testing.assert_array_equal(q, [100.0, 150.0, 90.0])


def test_rk_numbers() -> None:
    assert rf._rk_number((123 << 2) | 2) == 123.0  # pyright: ignore[reportPrivateUsage]
    assert rf._rk_number((12345 << 2) | 3) == pytest.approx(123.45)  # pyright: ignore[reportPrivateUsage]
    negative = ((-7 & 0x3FFFFFFF) << 2) | 2
    assert rf._rk_number(negative) == -7.0  # pyright: ignore[reportPrivateUsage]
    top = struct.unpack("<Q", struct.pack("<d", 2.5))[0] >> 32
    assert rf._rk_number(top & 0xFFFFFFFC) == 2.5  # pyright: ignore[reportPrivateUsage]


def test_shared_strings_in_both_widths() -> None:
    payload = struct.pack("<II", 2, 2)
    payload += struct.pack("<HB", 4, 0) + b"Pipe"
    payload += struct.pack("<HB", 2, 1) + "\u00e9a".encode("utf-16-le")
    assert rf._sst_strings(payload) == ["Pipe", "\u00e9a"]  # pyright: ignore[reportPrivateUsage]


def test_sheet_value_reads_the_row_below_the_label() -> None:
    cells: dict[tuple[int, int], float | str] = {
        (0, 0): "Diameter (m)",
        (2, 0): 5.0,
        (2, 1): 7.5,
        (3, 0): "Length",
        (4, 0): 10.0,
    }
    assert rf.sheet_value(cells, "diameter") == [5.0, 7.5]
    assert rf.sheet_value(cells, "length") == [10.0]


# ── Geometry ────────────────────────────────────────────────────────────────


def test_catmull_rom_passes_through_its_points() -> None:
    pts = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 10.0], [30.0, 10.0]])
    curve = rf.catmull_rom(pts, 1, np.array([0.0, 0.5, 1.0]))
    np.testing.assert_allclose(curve[0], pts[1])
    np.testing.assert_allclose(curve[-1], pts[2])
    assert 10.0 < curve[1, 0] < 20.0


def test_polygon_and_densify() -> None:
    square = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    inside = rf.inside_polygon(np.array([5.0, 15.0, 9.9]), np.array([5.0, 5.0, 0.1]), square)
    assert inside.tolist() == [True, False, True]
    line = rf.densify(np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 10.0]]), 3.0)
    assert np.diff(line[:, 0]).max() <= 3.0
    np.testing.assert_allclose(line[:, 2], line[:, 0])


def test_a_breakline_raises_the_cells_it_crosses() -> None:
    bed = np.full((3, 5), 5.0)
    bed[0, 0] = np.nan
    grid = _grid(bed)
    crest = np.zeros(bed.shape, np.bool_)
    line = np.array([[0.0, 15.0, 8.0], [50.0, 15.0, 8.0]])
    rf.raise_cells(bed, crest, grid, line)
    assert (bed[1] == 8.0).all()
    assert crest[1].all()
    assert not crest[[0, 2]].any()
    # Inactive cells stay out unless a fallback bed is given.
    bed2 = np.full((3, 5), 5.0)
    bed2[1, 2] = np.nan
    crest2 = np.zeros(bed2.shape, np.bool_)
    rf.raise_cells(bed2, crest2, _grid(bed2), line)
    assert np.isnan(bed2[1, 2])
    fallback = np.full(bed2.shape, 9.0)
    rf.raise_cells(bed2, crest2, _grid(bed2), line, fallback=fallback)
    assert bed2[1, 2] == 9.0


def test_a_breakline_over_deep_river_raises_the_floodplain_beside_it() -> None:
    bed = np.full((3, 3), 6.0)
    bed[1, 1] = 2.0
    river = np.zeros(bed.shape, np.bool_)
    river[1, 1] = True
    floodplain = ~river
    grid = _grid(bed)
    crest = np.zeros(bed.shape, np.bool_)
    rf.raise_cells(
        bed,
        crest,
        grid,
        np.array([[15.0, 14.0, 7.0], [15.0, 16.0, 7.0]]),
        keep=river,
        beside=floodplain,
    )
    assert bed[1, 1] == 2.0 and not crest[1, 1]
    for j, i in ((0, 1), (2, 1), (1, 0), (1, 2)):
        assert bed[j, i] == 7.0 and crest[j, i]


def test_fill_holes_takes_cells_between_two_wet_neighbours() -> None:
    bed = np.array([[1.0, np.nan, 1.0], [np.nan, np.nan, np.nan]])
    wet = np.isfinite(bed)
    holes = rf.fill_holes(bed, wet)
    assert holes.tolist() == [[False, True, False], [False, False, False]]


def test_boundary_faces_point_outwards() -> None:
    bed = np.ones((2, 3))
    bed[1, 2] = np.nan
    mx, my, nx, ny = rf.boundary_faces(_grid(bed, dx=1.0))
    # Five cells, perimeter of the L shape: 10 unit faces.
    assert mx.size == 10
    # Each face's midpoint plus half its normal lies outside the active cells.
    ox, oy = mx + 0.5 * nx, my + 0.5 * ny
    i, j = np.floor(ox).astype(int), np.floor(oy).astype(int)
    inside = (i >= 0) & (i < 3) & (j >= 0) & (j < 2)
    assert not np.isfinite(bed[j[inside], i[inside]]).any()


def test_distance_to_line() -> None:
    d = rf.distance_to_line(
        np.array([0.0, 5.0, 12.0]), np.array([3.0, -1.0, 0.0]), [(0.0, 0.0), (10.0, 0.0)]
    )
    np.testing.assert_allclose(d, [3.0, 1.0, 2.0])


def test_grid_mesh_quads_are_counter_clockwise() -> None:
    bed = np.array([[1.0, np.nan], [2.0, 3.0]])
    verts, quads, flat = rf.grid_mesh(_grid(bed, dx=2.0))
    assert flat.tolist() == [0, 2, 3]
    corners = verts[quads]
    x, y = corners[..., 0], corners[..., 1]
    area = 0.5 * (x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y).sum(axis=1)
    np.testing.assert_allclose(area, 4.0)


# ── Phases, rating, controller ──────────────────────────────────────────────


def test_phase_means_are_exact_for_the_linear_hydrograph() -> None:
    t = np.array([0.0, 100.0, 300.0])
    q = np.array([0.0, 100.0, 100.0])
    means = rf.phase_means(t, q, np.array([0.0, 200.0, 300.0]))
    # 0-200: triangle to 100 at 100 then flat: (5000 + 10000) / 200.
    np.testing.assert_allclose(means, [75.0, 100.0])


def test_rating_interpolates_and_extends() -> None:
    rating = (np.array([0.0, 100.0, 200.0]), np.array([2.0, 4.0, 5.0]))
    assert rf.rating_level(50.0, rating) == 3.0
    assert rf.rating_level(-5.0, rating) == 2.0
    assert rf.rating_level(300.0, rating) == 6.0


class _Solver:
    """Stands in for the batch solver: records the open conditions, lets out 100 m^3/s."""

    def __init__(self) -> None:
        self.conditions: list[tuple[NDArray[Any], NDArray[Any], NDArray[Any]]] = []
        self.out_m3 = 0.0
        self.extra = "solver attribute"

    def set_open_conditions(
        self, kinds: NDArray[Any], values: NDArray[Any], rates: NDArray[Any]
    ) -> None:
        self.conditions.append((kinds, values, rates))

    def download_open_volumes(self) -> NDArray[np.float64]:
        return np.array([[0.0, 1.0], [self.out_m3, 0.0]])

    def run(self, **kwargs: Any) -> tuple[list[Any], list[float], list[Any], list[Any]]:
        t0 = float(kwargs.get("t_start", 0.0))
        t1 = float(kwargs["t_end"])
        self.out_m3 += 100.0 * (t1 - t0)
        h = [np.full(3, 0.5, np.float32), np.full(3, 1.0, np.float32)]
        u = [np.zeros(3, np.float32), np.full(3, 0.5, np.float32)]
        return h, [t0, t1], u, [np.zeros(3, np.float32)] * 2


def test_controller_imposes_the_rating_of_the_measured_outflow() -> None:
    rating = (np.array([0.0, 100.0, 200.0]), np.array([2.0, 4.0, 6.0]))
    solver = _Solver()
    c = rf.Controller(solver, rating, outlet_index=1, cells=np.array([0, 2]), n=3, first_flow=200.0)
    kinds = np.array([OPEN_INFLOW, OPEN_STAGE, OPEN_STAGE], np.uint32)
    # The workflow's placeholder Stage(9.8) over beds 5 and 7.
    values = np.array([200.0, rf.INITIAL_LEVEL_M - 5.0, rf.INITIAL_LEVEL_M - 7.0], np.float32)
    c.set_open_conditions(kinds, values)
    c.run(t_end=300.0)
    _k, v, r = solver.conditions[-1]
    # Phase one ramps from the initial level to the rating level of the first inflow.
    np.testing.assert_allclose(
        v[1:], [rf.INITIAL_LEVEL_M - 5.0, rf.INITIAL_LEVEL_M - 7.0], rtol=1e-6
    )
    np.testing.assert_allclose(r[1:], (6.0 - rf.INITIAL_LEVEL_M) / 300.0, rtol=1e-6)
    assert v[0] == 200.0 and r[0] == 0.0
    c.set_open_conditions(kinds, values)
    c.run(t_start=300.0, t_end=600.0, resume=True)
    _k, v, r = solver.conditions[-1]
    # Phase two starts where phase one ended and ramps half way to the level of 100 m^3/s.
    np.testing.assert_allclose(v[1:], [1.0, -1.0], atol=1e-5)
    np.testing.assert_allclose(r[1:], rf.RATING_RELAXATION * (4.0 - 6.0) / 300.0, rtol=1e-6)
    assert [row[1] for row in c.rating_log][1] == pytest.approx(100.0)
    # The repeated phase-boundary snapshot is folded once; peaks are kept.
    assert c.times == [0.0, 300.0, 600.0]
    assert c.peak_h.tolist() == [1.0, 1.0, 1.0]
    assert c.peak_speed.tolist() == [0.5, 0.5, 0.5]
    assert c.h[0].shape == (2,)
    assert c.extra == "solver attribute"


def test_controller_needs_conditions_first() -> None:
    c = rf.Controller(
        _Solver(), (np.array([0.0, 1.0]), np.array([0.0, 1.0])), 1, np.array([0]), 1, 0.5
    )
    with pytest.raises(RuntimeError):
        c.run(t_end=1.0)


def test_rating_residual_compares_each_phase_with_the_next_measurement() -> None:
    rating = (np.array([0.0, 100.0]), np.array([0.0, 10.0]))
    # (start, flow of the phase before, stage at start, stage at end)
    log = np.array(
        [
            [0.0, np.nan, 5.0, 5.0],
            [300.0, 50.0, 5.0, 5.0],
            [600.0, 50.0, 5.0, 5.0],
            [900.0, 70.0, 5.0, 7.0],
        ]
    )
    res = rf.rating_residual({"rating_log": log}, rating)
    # Phase 1 held 5 while 50 left (level 5); phase 2 held 5 while 70 left (level 7).
    assert res["max_m"] == pytest.approx(2.0)
    assert res["rms_m"] == pytest.approx(np.sqrt(2.0))


def test_phases_need_a_whole_number() -> None:
    data: Any = type("D", (), {"inflow": (np.array([0.0, 3600.0]), np.array([100.0, 200.0]))})()
    phases = rf.build_phases(data, 3600.0, 900.0)
    assert len(phases) == 4
    first = phases[0].boundaries[rf.INFLOW]
    assert isinstance(first, rf.Inflow)
    assert first.discharge_m3s == pytest.approx(112.5)
    assert rf.prescribed_inflow_m3(phases) == pytest.approx(150.0 * 3600.0)
    with pytest.raises(ValueError):
        rf.build_phases(data, 3600.0, 700.0)


# ── Extent ──────────────────────────────────────────────────────────────────


def _panel(points: NDArray[np.float64], a: float, c: float, s: float) -> NDArray[np.uint8]:
    image = np.full((120, 100, 3), 200, np.uint8)
    for x, y in points:
        col, row = round(a + s * x), round(c - s * y)
        image[row - 2 : row + 3, col - 2 : col + 3] = 0
    return image


def test_marker_dots_and_registration_recover_the_transform() -> None:
    points = np.array([[10.0, 100.0], [40.0, 80.0], [20.0, 50.0], [70.0, 30.0], [55.0, 5.0]])
    image = _panel(points, a=5.0, c=110.0, s=1.0)
    dots = rf.marker_dots(image)
    assert dots.shape == (5, 2)
    a, c, s, matched, rms = rf.register_panel(dots, points)
    assert matched == 5
    assert (a, c, s) == pytest.approx((5.0, 110.0, 1.0), abs=1e-6)
    assert rms < 1e-6


def test_wet_cells_take_coloured_pixels_on_the_floodplains() -> None:
    bed = np.zeros((2, 2))
    grid = _grid(bed, dx=10.0)
    grid.zone[:] = 1
    grid.zone[1, 1] = 0
    image = np.full((20, 20, 3), 128, np.uint8)
    image[:, :10] = (0, 0, 255)  # west half blue
    wet = rf.wet_cells(image, (0.0, 20.0, 1.0), grid)
    # Pixel row r is y = 20 - r: the west column of cells is wet, zone 0 stays out.
    assert wet.tolist() == [[True, False], [True, False]]


def test_extent_values_and_csi() -> None:
    bed = np.zeros((2, 2))
    grid = _grid(bed, dx=1000.0)
    grid.zone[:] = [[1, 2], [3, 3]]
    wet = np.array([[True, False], [True, True]])
    majority = np.array([[True, True], [True, False]])
    values = rf.extent_values(grid, wet, majority)
    assert values[("FP1", "final_wet_area_km2")] == 1.0
    assert values[("FP2", "final_wet_area_km2")] == 0.0
    assert values[("FP3", "final_wet_area_km2")] == 2.0
    assert values[("FP1-3", "final_csi")] == pytest.approx(2.0 / 4.0)


def test_model_depths_on_the_comparison_grid() -> None:
    compare = _grid(np.zeros((1, 2)), dx=20.0)
    compare.zone[:] = 1
    model = _grid(np.zeros((2, 4)), dx=10.0)
    depth = np.array([[0.5, 0.5, 0.0, 0.0], [0.5, 0.0, 0.0, 0.2]])
    wet = rf.model_wet_on(compare, model, depth)
    # West: three of four wet; east: one of four.
    assert wet.tolist() == [[True, False]]


# ── Outputs, bands, driver ──────────────────────────────────────────────────


def test_ascii_raster_header_and_rows(tmp_path: Path) -> None:
    grid = _grid(np.zeros((2, 3)), dx=20.0, x0=100.0, y0=200.0)
    raster = np.array([[1.0, 2.0, np.nan], [4.0, 5.0, 6.0]])
    path = tmp_path / "r.asc"
    rf.write_ascii(path, grid, raster)
    lines = path.read_text().splitlines()
    assert lines[:6] == [
        "ncols 3",
        "nrows 2",
        "xllcorner 100.000",
        "yllcorner 200.000",
        "cellsize 20",
        "NODATA_value -9999",
    ]
    # North row first.
    assert lines[6].split() == ["4.000", "5.000", "6.000"]
    assert lines[7].split() == ["1.000", "2.000", "-9999.000"]


def test_the_committed_bands_cite_their_figures() -> None:
    bands = load_bands(rf.BANDS_PATH)
    extent = {"final_wet_area_km2", "final_csi"}
    assert {b.quantity for b in bands} <= set(SERIES_QUANTITIES) | extent
    for band in bands:
        assert band.low <= band.high
        assert band.figure and band.page.startswith("p. ")
    points = {b.point for b in bands}
    assert set(rf.OUTPUT_SECTIONS) <= points
    assert {"FP1", "FP2", "FP3", "FP1-3"} <= points
    # Every floodplain point's peak or final level counts only while it is wet.
    for band in bands:
        if band.point.startswith("P") and band.quantity in ("peak_level_m", "final_level_m"):
            assert band.wet_only == rf.WET_DEPTH_M


def test_missing_data_names_the_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    empty = tmp_path / "external"

    def require_empty(key: str, *relative: str) -> Path:
        return require(key, *relative, root=empty)

    monkeypatch.setattr(rf, "require", require_empty)
    with pytest.raises(MissingDataError, match=f"just benchmark-data {rf.DATASET}"):
        rf.dataset_folder()
    assert rf.main(["--output-dir", str(tmp_path / "out")]) == 2
    assert f"just benchmark-data {rf.DATASET}" in capsys.readouterr().err


@requires_data
def test_the_published_case() -> None:
    folder = rf.dataset_folder()
    data = rf.read_data(folder)
    assert len(data.locations) == 42
    assert data.locations[0][0] == "M013" and data.locations[-1][0] == "M054"
    assert set(rf.OUTPUT_SECTIONS) <= set(data.sections)
    assert len(data.points) == 18
    q, h = data.rating
    assert q[0] == 0.0 and h[-1] == pytest.approx(14.83, abs=0.01)
    assert data.structures.culvert_diameter_m == 5.0
    assert data.structures.bridge_invert_m == pytest.approx(11.4)
    t, flow = data.inflow
    assert t[-1] >= rf.T_END_S and flow.max() == 1000.0


def test_cells_off_the_comparison_grid_do_not_wrap() -> None:
    compare = _grid(np.zeros((2, 2)), dx=10.0)
    compare.zone[:] = 1
    # A model grid one cell further west: its first column lies off the comparison grid.
    model = _grid(np.zeros((2, 3)), dx=10.0, x0=-10.0)
    depth = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    assert not rf.model_wet_on(compare, model, depth).any()
    assert compare.contains(np.array([-1.0, 5.0, 25.0]), np.array([5.0, 5.0, 5.0])).tolist() == [
        False,
        True,
        False,
    ]


def test_run_specs_vary_one_factor_around_the_first() -> None:
    specs = rf.run_specs([20.0, 10.0], ["fv1_heun", "muscl_heun"], rf.PHASE_S)
    assert [s.label for s in specs] == ["dx20", "dx10", "dx20-muscl_heun"]
    assert rf.RunSpec(20.0, 600.0).label == "dx20-phase600"


def _box(name: str, floor: float) -> rf.Section:
    c = np.array([0.0, 1e-3, 10.0, 10.0 + 1e-3])
    z = floor + np.array([5.0, 0.0, 0.0, 5.0])
    return rf.Section(name, c, z, c.copy(), np.zeros(4), np.ones(4, np.bool_))


def test_section_props_of_a_box() -> None:
    area, conveyance = rf.section_props(_box("B", 0.0), 2.0, n=0.03)
    assert area == pytest.approx(20.0, rel=1e-3)
    assert conveyance == pytest.approx(20.0 * (20.0 / 14.0) ** (2.0 / 3.0) / 0.03, rel=1e-3)
    assert rf.section_props(_box("B", 0.0), -1.0) == (0.0, 0.0)


def test_standard_step_returns_normal_depth_in_a_uniform_reach() -> None:
    from types import SimpleNamespace

    slope, length, flow = 1e-3, 500.0, 30.0
    names = ["A", "B", "C"]
    sections = {n: _box(n, -slope * length * k) for k, n in enumerate(names)}
    # Normal depth in the 10 m box at n 0.028.
    depths = np.linspace(0.1, 5.0, 50001)
    q = 10.0 * depths * (10.0 * depths / (10.0 + 2.0 * depths)) ** (2.0 / 3.0) / rf.N_RIVER
    normal = float(np.interp(flow * 1.0, q * np.sqrt(slope), depths))
    floor_c = -slope * length * 2
    rating = (
        np.array([0.0, flow, 2 * flow]),
        np.array([floor_c, floor_c + normal, floor_c + 2 * normal]),
    )
    data: Any = SimpleNamespace(
        sections=sections,
        locations=[(n, 0.0, 0.0) for n in names],
        rating=rating,
        spacing={"A": length, "B": length, "C": 0.0},
    )
    levels = rf.standard_step(data, flow)
    for k, n in enumerate(names):
        assert levels[n] == pytest.approx(-slope * length * k + normal, abs=5e-3)


def test_gap_middle_takes_the_run_nearest_the_curve() -> None:
    offsets = np.arange(-50.0, 51.0, 1.0)
    missing = np.zeros(offsets.size, np.bool_)
    missing[(offsets >= -40) & (offsets <= -20)] = True  # 20 m run, middle -30
    missing[(offsets >= 5) & (offsets <= 35)] = True  # 30 m run, middle 20
    missing[(offsets >= 45) & (offsets <= 48)] = True  # too short
    assert rf.gap_middle(offsets, missing, 15.0) == 20.0
    # A run over the curve itself wins whatever its middle.
    missing[(offsets >= -5) & (offsets <= 2)] = True
    assert rf.gap_middle(offsets, missing, 5.0) == pytest.approx(-1.5)
    assert rf.gap_middle(offsets, np.zeros(offsets.size, np.bool_), 15.0) is None


def test_the_centreline_snaps_onto_the_dem_gap() -> None:
    # Two sections 400 m apart along x at y 0; the DEM leaves out a band at y 30 to 70.
    z = np.full((200, 600), 10.0, np.float32)
    z[130:170, :] = np.nan  # rows are y = -100 + j
    dem = rf.Raster(-100.0, -100.0, 1.0, z)
    c = np.array([0.0, 50.0, 100.0])
    sections = {
        "A": rf.Section(
            "A", c, np.array([8.0, 2.0, 8.0]), np.zeros(3), c - 50.0 + 50.0, np.ones(3, np.bool_)
        ),
        "B": rf.Section(
            "B",
            c,
            np.array([8.0, 2.0, 8.0]),
            np.full(3, 400.0),
            c - 50.0 + 50.0,
            np.ones(3, np.bool_),
        ),
    }
    locations = [("A", 0.0, 50.0), ("B", 400.0, 50.0)]
    plain = rf.centre_paths(sections, locations)[0]
    snapped = rf.centre_paths(sections, locations, dem)[0]
    np.testing.assert_allclose(plain[:, 1], 50.0)
    # The ends stay on the sections' middles; the inside follows the gap's middle (y 49.5).
    np.testing.assert_allclose(snapped[[0, -1]], plain[[0, -1]])
    np.testing.assert_allclose(snapped[1:-1, 1], 49.5, atol=0.6)
    halfway = rf.along_path(snapped, np.array([0.5]))
    assert halfway[0, 0] == pytest.approx(200.0, abs=1.0)


def test_sections_are_resampled_thalweg_to_the_middle() -> None:
    c = np.array([0.0, 10.0, 80.0, 100.0])
    s = rf.Section(
        "S", c, np.array([9.0, 1.0, 5.0, 9.0]), c.copy(), np.zeros(4), np.ones(4, np.bool_)
    )
    r, _phi, z = rf.section_offsets(s, (0.0, 0.0), 11)
    # The deepest point (chainage 10) is the middle sample.
    assert z[5] == 1.0 and r[5] == pytest.approx(10.0)
    assert r[0] == 0.0 and r[-1] == pytest.approx(100.0)


def test_the_thalweg_strip_keeps_points_near_the_deepest() -> None:
    c = np.linspace(0.0, 100.0, 11)
    z = np.abs(c - 30.0) / 10.0 + 1.0
    z[[0, -1]] = 20.0
    sections = {
        n: rf.Section(n, c, z, np.full(11, x), c.copy(), np.ones(11, np.bool_))
        for n, x in (("A", 0.0), ("B", 200.0))
    }
    locations = [("A", 0.0, 50.0), ("B", 200.0, 50.0)]
    _x, y, _z = rf.thalweg_strip(sections, locations, 50.0, 10.0, samples=101)
    assert y.min() >= 20.0 - 1e-6 and y.max() <= 40.0 + 1e-6


def test_gap_middle_ignores_gaps_too_long_or_too_far() -> None:
    offsets = np.arange(-100.0, 101.0, 1.0)
    missing = (offsets >= 40) & (offsets <= 80)  # middle 60, 40 m long
    assert rf.gap_middle(offsets, missing, 15.0) == 60.0
    assert rf.gap_middle(offsets, missing, 15.0, max_shift=50.0) is None
    assert rf.gap_middle(offsets, missing, 15.0, max_run=30.0) is None


# ── Checks on the recorded values ────────────────────────────────────────────

RECORDED = Path(__file__).parent / "assets" / "river_floodplain_recorded.json"
RIVER_LEVELS = [f"{m}/{q}" for q in ("peak_level_m", "level_m@144000s") for m in rf.OUTPUT_SECTIONS]
FLOODPLAIN_PEAKS = [f"P{k}/peak_level_m" for k in (2, 3, 4, 5, 6, 8, 9, 11, 12, 14, 17)]


def _recorded_block(
    label: str,
    change: dict[tuple[str, str], float] | None = None,
    *,
    without_maps: bool = False,
    repeats: int = 1,
) -> dict[str, Any]:
    run = json.loads(RECORDED.read_text(encoding="utf-8"))["runs"][label]
    bands = load_bands(rf.BANDS_PATH)
    assert [(b.point, b.quantity) for b in bands] == [(p, q) for p, q, _ in run["bands"]]
    changed = change or {}
    values: list[float | None] = []
    for point, quantity, value in run["bands"]:
        if without_maps and quantity in rf.EXTENT_QUANTITIES:
            values.append(None)
        else:
            values.append(changed.get((point, quantity), float(value)))
    items = run_checks(
        label,
        float(run["dx"]),
        run["correctness"],
        bands,
        values,
        repeats=repeats,
        repeats_identical=True if repeats > 1 else None,
    )
    return checks_summary(BENCHMARK, items)


def _failed(block: dict[str, Any]) -> dict[str, str]:
    return {row["id"]: row["state"] for row in block["checks"] if not row["passed"]}


def test_recorded_20m_fails_on_the_river_with_its_explanation() -> None:
    block = _recorded_block("dx20")
    failed = _failed(block)
    explained = {key for key, state in failed.items() if state == "explained"}
    assert explained == {f"dx20/{key}" for key in RIVER_LEVELS + FLOODPLAIN_PEAKS}
    # No cause is recorded for these: they fail without an explanation.
    assert {key for key, state in failed.items() if state == "unexplained"} == {
        "dx20/M045/peak_level_time_s",
        "dx20/P1/final_level_m",
        "dx20/P7/final_level_m",
        "dx20/P2/level_m@144000s",
        "dx20/P6/level_m@252000s",
        "dx20/P9/level_m@144000s",
        "dx20/P11/level_m@144000s",
        "dx20/P12/level_m@144000s",
        "dx20/P14/level_m@144000s",
        "dx20/P17/level_m@144000s",
    }
    # 3 health, the inflow volume, 41 of the 42 bands
    assert block["counts"] == {
        "checks": 45,
        "passed": 16,
        "failed": 29,
        "explained": 19,
        "moved": 0,
        "unexplained": 10,
        "stale": 0,
        "context": 1,
        "not_checked": 1,
    }
    by_id = {row["id"]: row for row in block["checks"]}
    river = by_id["dx20/M015/peak_level_m"]
    assert river["value"] == pytest.approx(18.960, abs=1e-3)
    assert (river["low"], river["high"]) == pytest.approx((14.45, 14.87))
    assert "staircase" in river["explanation"]["why"]
    assert river["explanation"]["documented_in"].startswith("docs/implementation/70-ea-test7/")
    assert all(row["basis"] for row in block["checks"])


def test_recorded_20m_passes_what_the_harness_can_show() -> None:
    by_id = {row["id"]: row for row in _recorded_block("dx20")["checks"]}
    # the end state of floodplain 3 and the final extent against the packages' maps
    for point in ("P12", "P13", "P14", "P15", "P16", "P17"):
        assert by_id[f"dx20/{point}/final_level_m"]["passed"]
    for name in ("FP1/final_wet_area_km2", "FP2/final_wet_area_km2", "FP3/final_wet_area_km2"):
        assert by_id[f"dx20/{name}"]["passed"]
    csi = by_id["dx20/FP1-3/final_csi"]
    assert csi["passed"] and csi["value"] == pytest.approx(0.814, abs=1e-3)
    # health decides too
    assert by_id["dx20/health/volume_balance"]["passed"]
    assert by_id["dx20/inflow_volume_m3"]["kind"] == "health"


def test_the_peak_known_from_one_package_is_context() -> None:
    block = _recorded_block("dx20")
    assert [row["id"] for row in block["context"]] == ["dx20/P1/peak_level_m"]
    assert "HEC-RAS alone" in block["context"][0]["reason"]


def test_recorded_second_order_at_20m_is_judged_with_the_december_values() -> None:
    block = _recorded_block("dx20-muscl_heun")
    failed = _failed(block)
    assert {key for key, state in failed.items() if state == "explained"} == {
        f"dx20-muscl_heun/{key}" for key in RIVER_LEVELS + FLOODPLAIN_PEAKS
    }
    assert block["counts"]["failed"] == 27
    assert block["counts"]["unexplained"] == 8
    assert (block["counts"]["moved"], block["counts"]["stale"]) == (0, 0)
    # floodplain 2 ends inside with the second-order scheme
    assert "dx20-muscl_heun/P7/final_level_m" not in failed


def test_a_run_on_another_grid_is_context_with_its_health_checked() -> None:
    block = _recorded_block("dx10", repeats=2)
    assert block["passed"] is True
    assert block["counts"]["checks"] == 5
    assert {row["kind"] for row in block["checks"]} == {"health"}
    assert len(block["context"]) == 42
    assert all("sensitivity run" in row["reason"] for row in block["context"])
    run = json.loads(RECORDED.read_text(encoding="utf-8"))["runs"]["dx10"]
    bad = dict(run["correctness"], volume_balance_rel=2e-5)
    items = run_checks("dx10", 10.0, bad, [], [], repeats=1, repeats_identical=None)
    assert _failed(checks_summary(BENCHMARK, items)) == {
        "dx10/health/volume_balance": "unexplained"
    }


def test_a_river_level_that_changed_has_moved_and_one_inside_is_stale() -> None:
    lower = _recorded_block("dx20", {("M025", "peak_level_m"): 14.5})
    assert _failed(lower)["dx20/M025/peak_level_m"] == "moved"
    inside = _recorded_block("dx20", {("M025", "peak_level_m"): 13.4})
    assert "dx20/M025/peak_level_m" not in _failed(inside)
    assert inside["counts"]["stale"] == 1
    # the overlap score below the worst package fails, and nothing explains it
    low = _recorded_block("dx20", {("FP1-3", "final_csi"): 0.75})
    assert _failed(low)["dx20/FP1-3/final_csi"] == "unexplained"


def test_without_the_packages_maps_the_extent_is_not_checked() -> None:
    block = _recorded_block("dx20", without_maps=True)
    assert block["counts"]["checks"] == 41
    missing = [row for row in block["not_checked"] if "final_" in row["id"]]
    assert [row["id"] for row in missing] == [
        "dx20/FP1/final_wet_area_km2",
        "dx20/FP2/final_wet_area_km2",
        "dx20/FP3/final_wet_area_km2",
        "dx20/FP1-3/final_csi",
    ]
    assert all("benchmark-data ea-test6a-lab" in row["reason"] for row in missing)


def test_every_written_value_belongs_to_a_band() -> None:
    bands = load_bands(rf.BANDS_PATH)
    keys = {(b.point, b.quantity, b.t_s if np.isfinite(b.t_s) else None) for b in bands}
    for label in (rf.FIRST_ORDER_20M, rf.SECOND_ORDER_20M):
        assert set(rf.RIVER_LEVELS[label]) <= keys
        assert {(p, "peak_level_m", None) for p in rf.FLOODPLAIN_PEAKS[label]} <= keys
    assert rf.RunSpec(20.0, scheme="muscl_heun").label == rf.SECOND_ORDER_20M
    assert rf.RunSpec(20.0).label == rf.FIRST_ORDER_20M
