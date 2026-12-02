# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Culvert links on the host: the rating, the reader, the cache key and the split."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from inundation.links import (
    SHAPE_BOX,
    SHAPE_CIRCULAR,
    LinkTable,
    link_ends,
    link_flow,
    links_sidecar,
    read_link_rows,
    section,
)
from inundation.mesh.cache import geometry_cache_key
from inundation.mesh.loader import load_mesh_ids
from inundation.tuning import (
    GRAVITY_G,
    LINK_KE_DEFAULT,
    LINK_MANNING_N_DEFAULT,
    LINK_ORIFICE_CH,
    LINK_WEIR_CB,
)
from inundation.workflow import SWEWorkflow, WorkflowConfig

from ._cpu_step import State, link_step
from ._fixtures import CapturingSolver, stub_solver_backends
from ._links import COLUMNS, X0, Basin, first_row, link_row, write_links, write_mesh

if TYPE_CHECKING:
    from pathlib import Path

    from ._links import Mesh

G = GRAVITY_G
DRY = 1e-4
TWO_BASINS = [Basin(0.0, 0.0, 4, 4, 2.0, 100.0), Basin(40.0, 0.0, 4, 4, 2.0, 98.0)]


def one_link(**fields: object) -> LinkTable:
    """A single link from a bed at 10 m to a bed at ``bed_out``, a 1 m pipe by default."""
    values: dict[str, object] = {
        "bed_in": 10.0,
        "bed_out": 4.0,
        "shape": SHAPE_CIRCULAR,
        "rise": 1.0,
        "width": 1.0,
        "barrels": 1.0,
        "length": 20.0,
        "manning_n": 0.013,
        "ke": 0.5,
        "flap": False,
    }
    values.update(fields)
    values.setdefault("invert_in", values["bed_in"])
    values.setdefault("invert_out", values["bed_out"])

    def column(name: str, dtype: type) -> Any:
        return np.array([values[name]], dtype=dtype)

    return LinkTable(
        link=np.array([0]),
        source_id=np.array([1]),
        cell_in=np.array([0]),
        cell_out=np.array([1]),
        bed_in=column("bed_in", np.float64),
        bed_out=column("bed_out", np.float64),
        invert_in=column("invert_in", np.float64),
        invert_out=column("invert_out", np.float64),
        shape=column("shape", np.int64),
        rise=column("rise", np.float64),
        width=column("width", np.float64),
        barrels=column("barrels", np.float64),
        length=column("length", np.float64),
        manning_n=column("manning_n", np.float64),
        ke=column("ke", np.float64),
        flap=column("flap", bool),
    )


def flow(table: LinkTable, depth_in: float, depth_out: float) -> float:
    return float(link_flow(table, np.array([depth_in]), np.array([depth_out]), g=G, dry_tol=DRY)[0])


# ── The rating ────────────────────────────────────────────────────────────────


def test_a_circle_and_a_box_have_their_textbook_sections() -> None:
    shape = np.array([SHAPE_CIRCULAR, SHAPE_CIRCULAR, SHAPE_BOX, SHAPE_BOX])
    rise = np.array([2.0, 2.0, 1.0, 1.0])
    width = np.array([2.0, 2.0, 3.0, 3.0])
    area, top, radius = section(shape, rise, width, np.array([1.0, 2.0, 0.5, 1.0]))
    np.testing.assert_allclose(area, [math.pi / 2, math.pi, 1.5, 3.0], rtol=1e-12)
    np.testing.assert_allclose(top, [2.0, 0.0, 3.0, 3.0], atol=1e-12)
    # Half a circle and a full one both have D/4; a full box is wet on all four sides.
    np.testing.assert_allclose(radius, [0.5, 0.5, 1.5 / 4.0, 3.0 / 8.0], rtol=1e-12)


def test_an_open_box_entrance_is_a_weir() -> None:
    table = one_link(shape=SHAPE_BOX, rise=1.0, width=1.5, barrels=2.0)
    head = 0.5
    want = 2.0 * LINK_WEIR_CB * (2.0 / 3.0) * 1.5 * head * math.sqrt((2.0 / 3.0) * G * head)
    assert flow(table, head, 0.0) == pytest.approx(want, rel=1e-12)


def test_a_drowned_pipe_entrance_is_an_orifice() -> None:
    table = one_link()
    head = 3.0
    want = LINK_ORIFICE_CH * (math.pi / 4.0) * math.sqrt(2.0 * G * (head - LINK_ORIFICE_CH))
    assert flow(table, head, 0.0) == pytest.approx(want, rel=1e-12)


def test_a_long_drowned_pipe_is_held_by_its_barrel() -> None:
    table = one_link(bed_out=10.0, length=200.0)
    loss = 1.0 + 0.5 + 2.0 * G * 0.013**2 * 200.0 / 0.25 ** (4.0 / 3.0)
    want = (math.pi / 4.0) * math.sqrt(2.0 * G * 0.5 / loss)
    assert flow(table, 3.0, 2.5) == pytest.approx(want, rel=1e-12)
    inlet = LINK_ORIFICE_CH * (math.pi / 4.0) * math.sqrt(2.0 * G * (3.0 - LINK_ORIFICE_CH))
    assert want < inlet


def test_the_rating_has_no_jump_where_the_entrance_drowns() -> None:
    for table in (one_link(), one_link(shape=SHAPE_BOX, width=2.0)):
        heads = np.linspace(0.02, 3.0, 1500)
        q = np.array([flow(table, float(head), 0.0) for head in heads])
        assert (np.diff(q) > 0.0).all()
        assert float(np.diff(q).max()) < 0.02


def test_water_runs_back_when_the_outlet_stands_higher() -> None:
    table = one_link(bed_out=9.0)
    back = flow(table, 0.0, 2.0)
    # The crest is the inlet's bed at 10 m: 1 m of head over it, from the outlet's side.
    weir = flow(one_link(bed_out=9.0), 1.0, 0.0)
    assert back < 0.0
    assert back == pytest.approx(-weir, rel=1e-12)


def test_a_flap_passes_water_one_way_only() -> None:
    table = one_link(bed_out=9.0, flap=True)
    assert flow(table, 0.0, 2.0) == 0.0
    assert flow(table, 1.0, 0.0) > 0.0


def test_no_water_passes_below_the_higher_invert() -> None:
    table = one_link(bed_out=9.0, invert_in=10.6)
    assert flow(table, 0.5, 0.0) == 0.0
    assert flow(table, 0.0, 1.5) == 0.0
    assert flow(table, 0.8, 0.0) > 0.0


def test_levels_one_link_apart_do_not_cross_in_a_step() -> None:
    table = one_link(bed_out=10.0, rise=2.0, width=2.0)
    area = np.array([4.0, 4.0], dtype=np.float32)
    zero = np.zeros(2)
    s = State(np.array([1.001, 1.0]), zero, zero)
    for _ in range(50):
        s, moved = link_step(table, area, s, 1.0, g=G, dry_tol=DRY)
        assert moved[0] > -1e-12
        # Halving the difference each step ends in float64 rounding, not in a crossing.
        assert s.h[0] - s.h[1] > -1e-12
    assert float(s.h.sum()) == pytest.approx(2.001, rel=1e-14)
    assert s.h[0] - s.h[1] < 1e-9


def test_two_links_out_of_one_cell_are_scaled_together() -> None:
    # Each link alone asks for less than half the levelling volume, both for more than
    # the cell holds.
    wide = one_link(shape=SHAPE_BOX, rise=2.0, width=0.5, barrels=2.0)
    two = LinkTable(
        **{
            name: np.r_[getattr(wide, name), getattr(wide, name)]
            for name in LinkTable.__dataclass_fields__
        }
    )
    two = replace(
        two, link=np.array([0, 1]), cell_out=np.array([1, 2]), barrels=np.array([2.0, 1.0])
    )
    area = np.array([1.0, 50.0, 50.0], dtype=np.float32)
    zero = np.zeros(3)
    s, moved = link_step(
        two, area, State(np.array([1.0, 0.0, 0.0]), zero, zero), 1.0, g=G, dry_tol=DRY
    )
    assert s.h[0] == pytest.approx(1e-4, rel=1e-6)
    assert (s.h >= 0.0).all()
    assert moved[0] == pytest.approx(2.0 * moved[1], rel=1e-12)
    assert float((s.h * area).sum()) == pytest.approx(1.0, rel=1e-14)


def test_each_end_cell_lists_its_links_in_order() -> None:
    table = one_link()
    three = LinkTable(
        **{name: np.repeat(getattr(table, name), 3) for name in LinkTable.__dataclass_fields__}
    )
    three = replace(
        three, link=np.array([0, 1, 2]), cell_in=np.array([9, 5, 9]), cell_out=np.array([7, 7, 5])
    )
    ends = link_ends(three)
    assert ends.cells.tolist() == [5, 7, 9]
    assert ends.ptr.tolist() == [0, 2, 4, 6]
    # Cell 5: inlet of link 1, outlet of link 2. Cell 7: outlet of 0 and 1. Cell 9: inlet of 0, 2.
    assert ends.entries.tolist() == [2, 5, 1, 3, 0, 4]
    assert ends.end_in.tolist() == [2, 0, 2]
    assert ends.end_out.tolist() == [1, 1, 0]


# ── Reading ───────────────────────────────────────────────────────────────────


def _config(mesh: Path, **fields: object) -> WorkflowConfig:
    values: dict[str, object] = {
        "mesh_source": str(mesh),
        "manning_n": 0.03,
        "output_interval_s": 1.0,
        "dt_max": 0.1,
        "cfl_interval": 1,
        "progress": False,
    }
    values.update(fields)
    return WorkflowConfig(**values)  # type: ignore[arg-type]


def _prepared(monkeypatch: pytest.MonkeyPatch, mesh: Path, **fields: object) -> SWEWorkflow:
    stub_solver_backends(monkeypatch)
    workflow = SWEWorkflow(_config(mesh, **fields))
    workflow.prepare()
    return workflow


def _mesh_and_ends(tmp_path: Path) -> tuple[Mesh, int, int]:
    mesh = write_mesh(tmp_path / "mesh.parquet", TWO_BASINS)
    return mesh, first_row(mesh, 0, 5), first_row(mesh, 1, 10)


def test_ids_are_read_in_file_row_order(tmp_path: Path) -> None:
    mesh, _, _ = _mesh_and_ends(tmp_path)
    np.testing.assert_array_equal(load_mesh_ids(str(mesh.path)), mesh.ids)
    assert not np.array_equal(mesh.ids, np.arange(mesh.ids.size))


def test_a_link_lands_on_the_cells_its_ids_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesh, inlet, outlet = _mesh_and_ends(tmp_path)
    write_links(links_sidecar(mesh.path), [link_row(mesh, 0, inlet, outlet)])
    workflow = _prepared(monkeypatch, mesh.path)
    table, geom = workflow.links, workflow.geom
    assert geom is not None
    assert table.n == 1
    origin = np.asarray(geom.origin, dtype=np.float64)
    for cell, row in ((int(table.cell_in[0]), inlet), (int(table.cell_out[0]), outlet)):
        np.testing.assert_allclose(geom.centroid[cell] + origin, mesh.centre[row], atol=1e-3)
    assert table.bed_in[0] == 100.0
    assert table.invert_out[0] == 98.0
    assert table.manning_n[0] == LINK_MANNING_N_DEFAULT
    assert table.ke[0] == LINK_KE_DEFAULT
    assert isinstance(workflow.solver, CapturingSolver)
    assert workflow.solver.links is table


def test_the_sidecar_is_found_and_an_explicit_file_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesh, inlet, outlet = _mesh_and_ends(tmp_path)
    write_links(links_sidecar(mesh.path), [link_row(mesh, 0, inlet, outlet)])
    other = write_links(
        tmp_path / "other.csv",
        [link_row(mesh, 0, inlet, outlet), link_row(mesh, 1, outlet, inlet + 1)],
    )
    assert _prepared(monkeypatch, mesh.path).links.n == 1
    assert _prepared(monkeypatch, mesh.path, links_source=str(other)).links.n == 2
    assert _prepared(monkeypatch, mesh.path, use_links=False).links.n == 0


def test_a_named_links_file_that_is_missing_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesh, _, _ = _mesh_and_ends(tmp_path)
    with pytest.raises(FileNotFoundError, match=r"nowhere\.csv"):
        _prepared(monkeypatch, mesh.path, links_source=str(tmp_path / "nowhere.csv"))


def test_columns_are_read_by_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mesh, inlet, outlet = _mesh_and_ends(tmp_path)
    row = link_row(mesh, 0, inlet, outlet, diameter_m=0.8, later_column="x")
    shuffled = [*reversed(COLUMNS), "later_column"]
    shuffled.remove("under_building")
    write_links(links_sidecar(mesh.path), [row], shuffled)
    table = _prepared(monkeypatch, mesh.path).links
    assert table.rise[0] == 0.8
    assert read_link_rows(links_sidecar(mesh.path))[0]["later_column"] == "x"


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"diameter_m": ""}, "no size"),
        ({"shape": "box", "diameter_m": 1.0, "width_m": 1.0}, "no size"),
        ({"inlet_x": f"{X0 + 30.0:.3f}"}, "outside cell id"),
        ({"inlet_id": 5}, "not in the mesh's id column"),
        ({"kind": "manhole"}, "kind 'manhole' is not supported"),
        ({"length_m": 0}, "must be positive"),
        ({"shape": "oval"}, "shape 'oval'"),
    ],
)
def test_a_row_that_cannot_run_is_refused_by_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fields: dict[str, object], message: str
) -> None:
    mesh, inlet, outlet = _mesh_and_ends(tmp_path)
    write_links(links_sidecar(mesh.path), [link_row(mesh, 0, inlet, outlet, **fields)])
    with pytest.raises(ValueError, match=message) as error:
        _prepared(monkeypatch, mesh.path)
    assert "link 0 (source_id 1)" in str(error.value)


def test_both_ends_in_one_cell_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mesh, inlet, _ = _mesh_and_ends(tmp_path)
    write_links(links_sidecar(mesh.path), [link_row(mesh, 0, inlet, inlet)])
    with pytest.raises(ValueError, match="both ends are in one cell"):
        _prepared(monkeypatch, mesh.path)


def test_a_point_a_millimetre_out_is_the_files_rounding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesh, inlet, outlet = _mesh_and_ends(tmp_path)
    edge = mesh.centre[inlet, 0] + 1.0
    write_links(
        links_sidecar(mesh.path), [link_row(mesh, 0, inlet, outlet, inlet_x=f"{edge + 0.0008:.4f}")]
    )
    assert _prepared(monkeypatch, mesh.path).links.n == 1
    write_links(
        links_sidecar(mesh.path), [link_row(mesh, 0, inlet, outlet, inlet_x=f"{edge + 0.01:.4f}")]
    )
    with pytest.raises(ValueError, match="outside cell id"):
        _prepared(monkeypatch, mesh.path)


def test_low_cover_is_skipped_and_counted_unless_asked_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesh, inlet, outlet = _mesh_and_ends(tmp_path)
    rows = [
        link_row(mesh, 0, inlet, outlet),
        link_row(mesh, 1, inlet + 1, outlet, cover_m=0.299),
        # Not run, so its missing size is no error.
        link_row(mesh, 2, inlet + 2, outlet, cover_m=0.0, diameter_m=""),
        link_row(mesh, 3, inlet + 3, outlet, cover_m=0.3, manning_n=0.02, invert_in=99.0),
    ]
    write_links(links_sidecar(mesh.path), rows)
    workflow = _prepared(monkeypatch, mesh.path)
    report = workflow.link_report
    assert report is not None
    assert workflow.links.link.tolist() == [0, 3]
    assert (report.rows, report.run, report.low_cover) == (4, 2, 2)
    assert (report.default_manning_n, report.default_ke) == (1, 2)
    assert (report.bed_inverts, report.raised_inverts) == (3, 1)
    assert workflow.links.invert_in[1] == 100.0
    assert "2 skipped with cover under 0.3 m" in report.summary()

    write_links(links_sidecar(mesh.path), rows[:2])
    asked = _prepared(monkeypatch, mesh.path, links_run_low_cover=True)
    assert asked.links.link.tolist() == [0, 1]
    with pytest.raises(ValueError, match="no size"):
        write_links(links_sidecar(mesh.path), rows)
        _prepared(monkeypatch, mesh.path, links_run_low_cover=True)


def test_the_log_says_what_the_reader_did(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mesh, inlet, outlet = _mesh_and_ends(tmp_path)
    write_links(links_sidecar(mesh.path), [link_row(mesh, 0, inlet, outlet)])
    _prepared(monkeypatch, mesh.path, progress=True)
    out = capsys.readouterr().out
    assert "[prepare] links: 1 rows in" in out
    assert "manning_n default 0.013 in 1, ke default 0.5 in 1" in out


def test_a_declared_invert_above_the_bed_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesh, inlet, outlet = _mesh_and_ends(tmp_path)
    write_links(
        links_sidecar(mesh.path),
        [link_row(mesh, 0, inlet, outlet, invert_in=100.4, invert_out=97.0)],
    )
    table = _prepared(monkeypatch, mesh.path).links
    assert table.invert_in[0] == pytest.approx(100.4)
    assert table.invert_out[0] == 98.0


def test_an_empty_links_file_is_no_links(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mesh, _, _ = _mesh_and_ends(tmp_path)
    write_links(links_sidecar(mesh.path), [])
    workflow = _prepared(monkeypatch, mesh.path)
    assert workflow.links.n == 0
    assert isinstance(workflow.solver, CapturingSolver)
    assert workflow.solver.links is None


@pytest.mark.parametrize("backend", ["baseline", "fixed_dt_batch_barrier"])
def test_a_backend_without_the_kernels_refuses_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    mesh, inlet, outlet = _mesh_and_ends(tmp_path)
    write_links(links_sidecar(mesh.path), [link_row(mesh, 0, inlet, outlet)])
    with pytest.raises(ValueError, match="links are not supported by solver_impl"):
        _prepared(monkeypatch, mesh.path, solver_impl=backend)
    # No link to run is no reason to refuse.
    write_links(links_sidecar(mesh.path), [])
    assert _prepared(monkeypatch, mesh.path, solver_impl=backend).links.n == 0


def test_the_links_file_is_in_the_geometry_cache_key(tmp_path: Path) -> None:
    mesh, inlet, outlet = _mesh_and_ends(tmp_path)
    links = write_links(links_sidecar(mesh.path), [link_row(mesh, 0, inlet, outlet)])
    plain = geometry_cache_key(mesh.path, use_hilbert_reorder=True)
    with_links = geometry_cache_key(mesh.path, use_hilbert_reorder=True, links_path=links)
    write_links(links, [link_row(mesh, 0, inlet, outlet, diameter_m=0.6)])
    changed = geometry_cache_key(mesh.path, use_hilbert_reorder=True, links_path=links)
    assert len({plain, with_links, changed}) == 3
    assert plain == geometry_cache_key(mesh.path, use_hilbert_reorder=True, links_path=None)


def test_links_resolve_the_same_from_a_cached_geometry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesh, inlet, outlet = _mesh_and_ends(tmp_path)
    write_links(links_sidecar(mesh.path), [link_row(mesh, 0, inlet, outlet)])
    cache = tmp_path / "cache"
    built = _prepared(monkeypatch, mesh.path, geometry_cache_dir=cache).links
    assert len(list(cache.glob("geometry_*.npz"))) == 1
    cached = _prepared(monkeypatch, mesh.path, geometry_cache_dir=cache).links
    assert len(list(cache.glob("geometry_*.npz"))) == 1
    assert (cached.cell_in, cached.cell_out) == (built.cell_in, built.cell_out)
