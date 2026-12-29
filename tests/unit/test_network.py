# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Drainage network on the host: the reader and the float64 reference.

The reference is checked here on its own (sections, storage, steady flow, volume) and,
where EPA's ``epaswmm`` is installed, against SWMM on the same networks.
"""

from __future__ import annotations

import importlib.util
import math
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest

from inundation.links import SHAPE_BOX
from inundation.mesh.geometry import build_geometry, hilbert_reorder
from inundation.network import (
    NODE_OUTFALL,
    OUTFALL_CELL,
    OUTFALL_FREE,
    OUTFALL_STAGE,
    Street,
    conduit_section,
    critical_depth,
    initial_state,
    lengthened,
    network_dt_bound,
    network_sidecars,
    network_step,
    node_depth,
    node_volume,
    normal_depth,
    read_network,
    street_inflow,
)
from inundation.tuning import (
    GRAVITY_G,
    NETWORK_HELD_FRACTION,
    NETWORK_INLET_ORIFICE,
    NETWORK_INLET_WEIR,
    NETWORK_MANNING_N_DEFAULT,
    NETWORK_NODE_AREA_M2,
    NETWORK_SLOT_FRACTION,
)

from ._network import Node, Pipe, Run, hydrograph, network, run_reference, run_swmm, swmm_input

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from inundation.mesh.geometry import MeshGeometry
    from inundation.network import NetworkReport, NetworkTable

G = GRAVITY_G

# ── A mesh to read onto ───────────────────────────────────────────────────────

ORIGIN = (512_345.5, 5_512_345.25)
NX, NY, DX = 6, 4, 2.0
NODE_COLUMNS = (
    "node,kind,cell_id,x,y,invert,rim,area_m2,inlet_perimeter_m,inlet_area_m2,outfall,stage_m"
)
CONDUIT_COLUMNS = (
    "conduit,from_node,to_node,length_m,shape,diameter_m,width_m,height_m,offset_in,"
    "offset_out,manning_n,ke_in,ke_out,flap"
)


class Grid:
    """``NX`` by ``NY`` square cells, beds falling 0.1 m per file row, ids shuffled."""

    def __init__(self) -> None:
        x, y = np.meshgrid(np.arange(NX + 1.0), np.arange(NY + 1.0))
        verts = DX * np.column_stack([x.ravel(), y.ravel()]) + ORIGIN
        a = (np.arange(NY)[:, None] * (NX + 1) + np.arange(NX)).ravel()
        faces = np.column_stack([a, a + 1, a + NX + 2, a + NX + 1]).astype(np.int32)
        self.bed = 20.0 - np.arange(NX * NY, dtype=np.float32) * 0.1
        geom, perm = hilbert_reorder(
            build_geometry(verts, faces, zb_from_file=self.bed), verbose=False
        )
        self.geom: MeshGeometry = geom
        self.perm = perm
        self.ids = np.random.default_rng(3).permutation(NX * NY).astype(np.int64) + 1000

    def centre(self, row: int) -> tuple[float, float]:
        return (ORIGIN[0] + DX * (row % NX + 0.5), ORIGIN[1] + DX * (row // NX + 0.5))

    def solver_cell(self, row: int) -> int:
        return int(np.flatnonzero(self.perm == row)[0])


def node_row(grid: Grid, node: int, row: int, invert: float, **fields: object) -> dict[str, object]:
    x, y = grid.centre(row)
    values: dict[str, object] = {
        "node": node,
        "kind": "manhole",
        "cell_id": int(grid.ids[row]),
        "x": f"{x:.3f}",
        "y": f"{y:.3f}",
        "invert": invert,
    }
    values.update(fields)
    return values


def conduit_row(conduit: int, start: int, end: int, **fields: object) -> dict[str, object]:
    values: dict[str, object] = {
        "conduit": conduit,
        "from_node": start,
        "to_node": end,
        "length_m": 30.0,
        "shape": "circular",
        "diameter_m": 0.5,
    }
    values.update(fields)
    return values


def write_csv(path: Path, columns: str, rows: list[dict[str, object]]) -> Path:
    names = columns.split(",")
    lines = [",".join(names)] + [",".join(str(row.get(n, "")) for n in names) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def three_nodes(grid: Grid) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Two manholes and a free outfall, joined by two conduits."""
    nodes = [
        node_row(grid, 10, 1, 17.0, rim=19.0, area_m2=2.0, inlet_perimeter_m=1.2),
        node_row(grid, 20, 8, 16.5, cell_id="", inlet_area_m2=0.1),
        node_row(grid, 30, 22, 16.0, kind="outfall", x="", y=""),
    ]
    conduits = [
        conduit_row(1, 10, 20, offset_out=0.2, ke_in=0.5),
        conduit_row(2, 20, 30, shape="box", diameter_m="", width_m=1.0, height_m=0.6, flap=1),
    ]
    return nodes, conduits


def read(
    tmp_path: Path,
    grid: Grid,
    nodes: list[dict[str, object]],
    conduits: list[dict[str, object]],
) -> tuple[NetworkTable, NetworkReport]:
    mesh = tmp_path / "city.parquet"
    nodes_path, conduits_path = network_sidecars(mesh)
    write_csv(nodes_path, NODE_COLUMNS, nodes)
    write_csv(conduits_path, CONDUIT_COLUMNS, conduits)
    return read_network(nodes_path, conduits_path, grid.ids, grid.perm, grid.geom)


# ── The reader ────────────────────────────────────────────────────────────────


def test_the_sidecars_sit_beside_the_mesh(tmp_path: Path) -> None:
    nodes, conduits = network_sidecars(tmp_path / "city.parquet")
    assert nodes == tmp_path / "city.nodes.csv"
    assert conduits == tmp_path / "city.conduits.csv"


def test_a_network_reads_onto_its_cells(tmp_path: Path) -> None:
    grid = Grid()
    table, report = read(tmp_path, grid, *three_nodes(grid))
    # By id and point, by point alone, by id alone.
    assert table.cell.tolist() == [grid.solver_cell(1), grid.solver_cell(8), grid.solver_cell(22)]
    np.testing.assert_allclose(table.bed, grid.bed[[1, 8, 22]])
    # A rim declared below the bed is raised to it; an empty one is the bed.
    np.testing.assert_allclose(table.rim, grid.bed[[1, 8, 22]])
    np.testing.assert_allclose(table.area, [2.0, NETWORK_NODE_AREA_M2, NETWORK_NODE_AREA_M2])
    assert table.kind.tolist() == [0, 0, NODE_OUTFALL]
    assert table.outfall[2] == OUTFALL_FREE
    assert table.node_from.tolist() == [0, 1]
    assert table.node_to.tolist() == [1, 2]
    np.testing.assert_allclose(table.z_from, [17.0, 16.5])
    np.testing.assert_allclose(table.z_to, [16.7, 16.0])
    assert table.shape[1] == SHAPE_BOX
    np.testing.assert_allclose(table.rise, [0.5, 0.6])
    np.testing.assert_allclose(table.width, [0.5, 1.0])
    np.testing.assert_allclose(table.manning_n, NETWORK_MANNING_N_DEFAULT)
    np.testing.assert_allclose(table.ke_in, [0.5, 0.0])
    assert table.flap.tolist() == [False, True]
    assert (report.nodes, report.conduits, report.outfalls, report.open_nodes) == (3, 2, 1, 2)
    assert (report.bed_rims, report.raised_rims, report.default_area) == (2, 1, 2)
    assert report.default_manning_n == 2
    assert "3 nodes (1 outfalls, 2 open to the street)" in report.summary()


def test_ids_are_loaded_only_for_a_node_that_gives_one(tmp_path: Path) -> None:
    """Nodes named by point alone read on a mesh with no id column."""
    grid = Grid()

    def no_ids() -> NDArray[np.int64]:
        raise ValueError("the mesh has no ids")

    nodes, conduits = three_nodes(grid)
    want, _ = read(tmp_path, grid, nodes, conduits)
    paths = network_sidecars(tmp_path / "city.parquet")
    with pytest.raises(ValueError, match=r"node 10: the mesh has no ids"):
        read_network(*paths, no_ids, grid.perm, grid.geom)
    by_point = [
        node_row(grid, 10, 1, 17.0, cell_id=""),
        node_row(grid, 20, 8, 16.5, cell_id=""),
        node_row(grid, 30, 22, 16.0, cell_id="", kind="outfall"),
    ]
    write_csv(paths[0], NODE_COLUMNS, by_point)
    table, _ = read_network(*paths, no_ids, grid.perm, grid.geom)
    np.testing.assert_array_equal(table.cell, want.cell)


def test_a_stage_outfall_keeps_its_stage(tmp_path: Path) -> None:
    grid = Grid()
    nodes, conduits = three_nodes(grid)
    nodes[2].update(outfall="stage", stage_m=16.4)
    table, _ = read(tmp_path, grid, nodes, conduits)
    assert table.outfall[2] == OUTFALL_STAGE
    assert table.stage[2] == 16.4


@pytest.mark.parametrize(
    ("table", "index", "fields", "message"),
    [
        ("nodes", 0, {"invert": 25.0}, r"node 10: invert 25.0 is not below the rim"),
        ("nodes", 1, {"node": 10}, r"node 10: node repeats"),
        ("nodes", 0, {"cell_id": 5}, r"node 10: id 5 is not in the mesh's id column"),
        ("nodes", 0, {"x": f"{ORIGIN[0] + 9.0:.3f}"}, r"node 10: point .* outside cell id"),
        ("nodes", 1, {"x": f"{ORIGIN[0] - 5.0:.3f}"}, r"node 20: point .* is in no cell"),
        ("nodes", 0, {"kind": "pump"}, r"node 10: kind 'pump'"),
        ("nodes", 2, {"outfall": "stage"}, r"node 30: a stage outfall needs stage_m"),
        ("nodes", 0, {"outfall": "free"}, r"node 10: only an outfall"),
        ("nodes", 2, {"inlet_area_m2": 0.1}, r"node 30: only a manhole takes a street inlet"),
        ("conduits", 0, {"to_node": 99}, r"conduit 1: to_node 99 is not a node"),
        ("conduits", 0, {"to_node": 10}, r"conduit 1: both ends are one node"),
        ("conduits", 0, {"diameter_m": ""}, r"conduit 1: no size"),
        ("conduits", 0, {"shape": "egg"}, r"conduit 1: shape 'egg'"),
        ("conduits", 0, {"length_m": 0}, r"conduit 1: .* must be positive"),
        ("conduits", 0, {"offset_in": -0.1}, r"conduit 1: .* must not be negative"),
        ("conduits", 0, {"offset_in": 3.0}, r"conduit 1: its end at node 10 is not below"),
        ("conduits", 1, {"flap": "yes"}, r"conduit 2: flap 'yes'"),
    ],
)
def test_a_row_that_cannot_run_is_refused_by_name(
    tmp_path: Path, table: str, index: int, fields: dict[str, object], message: str
) -> None:
    grid = Grid()
    nodes, conduits = three_nodes(grid)
    (nodes if table == "nodes" else conduits)[index].update(fields)
    with pytest.raises(ValueError, match=message):
        read(tmp_path, grid, nodes, conduits)


def test_an_outfalls_pipe_may_end_above_its_cells_bed(tmp_path: Path) -> None:
    """A pipe daylighting on a bank: only a manhole has to lie below its rim."""
    grid = Grid()
    nodes, conduits = three_nodes(grid)
    bed = float(grid.bed[22])
    nodes[2].update(outfall="cell", invert=bed)
    read(tmp_path, grid, nodes, conduits)
    nodes[2].update(invert=bed + 0.3)
    table, _ = read(tmp_path, grid, nodes, conduits)
    assert table.z_to[1] == pytest.approx(bed + 0.3)
    street = Street(np.zeros(grid.geom.N), grid.geom.area.astype(np.float64))
    state = initial_state(table, np.array([1.0, 1.0, 0.0]), street=street)
    for _ in range(20):
        state, moved = network_step(table, state, 0.1, street=street)
        assert moved.street_depth is not None
        street = replace(street, depth=moved.street_depth)
    assert np.isfinite(state.flow).all()


def test_an_outfall_ends_one_conduit(tmp_path: Path) -> None:
    grid = Grid()
    nodes, conduits = three_nodes(grid)
    conduits.append(conduit_row(3, 20, 30))
    with pytest.raises(ValueError, match=r"node 30: an outfall ends one conduit, not 2"):
        read(tmp_path, grid, nodes, conduits)


def test_a_cell_outfall_has_its_cell_to_itself(tmp_path: Path) -> None:
    """Node 20 has an inlet on file row 8; an outfall discharging onto that cell is
    refused, and so is a cell outfall beside it on a plain manhole's cell."""
    grid = Grid()
    nodes, conduits = three_nodes(grid)
    nodes[2].update(outfall="cell", cell_id=int(grid.ids[8]))
    with pytest.raises(ValueError, match=r"node 30: a cell outfall shares its cell with node 20"):
        read(tmp_path, grid, nodes, conduits)
    nodes[1].update(inlet_area_m2="")
    table, _ = read(tmp_path, grid, nodes, conduits)
    assert table.cell_outfall.tolist() == [False, False, True]


def test_a_node_no_conduit_ends_at_is_refused(tmp_path: Path) -> None:
    grid = Grid()
    nodes, conduits = three_nodes(grid)
    nodes.append(node_row(grid, 40, 5, 18.0))
    with pytest.raises(ValueError, match=r"node 40: no conduit ends there"):
        read(tmp_path, grid, nodes, conduits)


# ── Sections and storage ──────────────────────────────────────────────────────


def chain(area: float = NETWORK_NODE_AREA_M2) -> NetworkTable:
    """Three manholes and a free outfall down 0.5 % in 0.5 m pipes of 100 m."""
    nodes = [
        Node(10.0, 13.0, area=area),
        Node(9.5, 12.5, area=area),
        Node(9.0, 12.0, area=area),
        Node(8.5, 11.0, outfall=OUTFALL_FREE),
    ]
    return network(nodes, [Pipe(0, 1, 100.0), Pipe(1, 2, 100.0), Pipe(2, 3, 100.0)])


def test_a_full_conduit_keeps_a_slot_above_its_crown() -> None:
    table = chain()
    full, _, radius_full = conduit_section(table, table.rise)
    area, top, radius = conduit_section(table, table.rise + 2.0)
    slot = NETWORK_SLOT_FRACTION * table.width
    np.testing.assert_allclose(full, math.pi / 4 * 0.25, rtol=1e-12)
    np.testing.assert_allclose(area, full + 2.0 * slot, rtol=1e-12)
    np.testing.assert_allclose(top, slot)
    np.testing.assert_allclose(radius, radius_full)


def test_depth_from_volume_inverts_the_storage() -> None:
    table = chain(area=0.8)
    rng = np.random.default_rng(5)
    for _ in range(20):
        depth = rng.uniform(0.0, 1.0, table.n_nodes) * table.full_depth
        depth[3] = 0.0
        back = node_depth(table, node_volume(table, depth), rng.uniform(0.0, 3.0, 4))
        np.testing.assert_allclose(back, depth, atol=1e-9)


def test_storage_is_the_shaft_and_half_of_each_conduit() -> None:
    table = chain(area=0.8)
    # Node 1 at 0.25 m: its shaft, half of each half-full 0.5 m pipe beside it.
    depth = np.array([0.0, 0.25, 0.0, 0.0])
    half_full = math.pi / 8 * 0.25
    want = 0.8 * 0.25 + 2 * 0.5 * 100.0 * half_full
    assert node_volume(table, depth)[1] == pytest.approx(want, rel=1e-12)


def test_a_box_has_its_textbook_critical_and_normal_depths() -> None:
    nodes = [Node(10.0, 13.0), Node(9.0, 12.0, outfall=OUTFALL_FREE)]
    table = network(nodes, [Pipe(0, 1, 100.0, 1.5, box_width=2.0)])
    q = np.array([0.8])
    assert critical_depth(table, q)[0] == pytest.approx((0.8**2 / (G * 4.0)) ** (1 / 3), rel=1e-9)
    slope = np.array([0.01])
    y = normal_depth(table, q, slope)[0]
    area, radius = 2.0 * y, 2.0 * y / (2.0 + 2.0 * y)
    assert area * radius ** (2 / 3) * 0.1 / 0.013 == pytest.approx(0.8, rel=1e-8)


def test_lengthening_keeps_a_full_conduits_friction() -> None:
    table = chain()
    table = replace(table, length=np.array([1.0, 5.0, 100.0]))
    longer = lengthened(table, 0.5)
    assert (longer.length > table.length).tolist() == [True, True, False]
    # Full to the crown and still, the network steps at least as long as was asked.
    full = initial_state(longer, np.array([0.5, 0.5, 0.5, 0.0]))
    full = replace(full, depth=np.full(4, 1.0) + table.invert[0] - table.invert)
    assert network_dt_bound(longer, full) == pytest.approx(0.5, rel=0.03)
    assert network_dt_bound(table, full) < 0.06
    np.testing.assert_allclose(
        longer.manning_n**2 * longer.length, table.manning_n**2 * table.length
    )


# ── The step ──────────────────────────────────────────────────────────────────


def steady(table: NetworkTable, q_in: float, seconds: float) -> Run:
    return run_reference(
        table, lambda _t: np.array([q_in, 0.0, 0.0, 0.0]), seconds, seconds, dt_max=5.0
    )


def test_steady_inflow_leaves_at_the_outfall_at_normal_depth() -> None:
    table = chain()
    run = steady(table, 0.15, 1500.0)
    np.testing.assert_allclose(run.flow[-1], 0.15, rtol=1e-4)
    yn = normal_depth(table, np.full(3, 0.15), np.full(3, 0.005))
    np.testing.assert_allclose(run.depth[-1, :2], yn[:2], atol=1e-5)
    # The last manhole draws down a little toward the free outfall.
    assert run.depth[-1, 2] == pytest.approx(yn[2], abs=1e-3)
    # A free outfall stands at the lower of critical and normal depth.
    yc = critical_depth(table, np.full(3, 0.15))
    assert run.depth[-1, 3] == pytest.approx(min(yc[2], yn[2]), abs=1e-4)


def test_still_water_at_the_stage_stays_still() -> None:
    nodes = [Node(10.0, 13.0), Node(9.8, 13.0), Node(9.6, 12.0, outfall=OUTFALL_STAGE, stage=10.7)]
    table = network(nodes, [Pipe(0, 1, 100.0), Pipe(1, 2, 100.0)])
    level = np.array([0.7, 0.9, 0.0])
    state = initial_state(table, level)
    for _ in range(500):
        state, _ = network_step(table, state, 0.5)
    np.testing.assert_allclose(state.flow, 0.0, atol=1e-12)
    np.testing.assert_allclose(state.depth[:2], level[:2], atol=1e-12)


def test_the_networks_volume_closes_through_floods() -> None:
    nodes = [
        Node(10.0, 11.2),
        Node(9.8, 11.0),
        Node(9.6, 10.8),
        Node(9.4, 10.0, outfall=OUTFALL_FREE),
    ]
    table = network(nodes, [Pipe(0, 1, 50.0, 0.4), Pipe(1, 2, 50.0, 0.4), Pipe(2, 3, 50.0, 0.4)])
    pulse = hydrograph([(0, 0.0), (300, 0.35), (600, 0.35), (900, 0.0)], 4, 0)
    run = run_reference(table, pulse, 1500.0, 1500.0, dt_max=5.0)
    assert run.flooded > 10.0
    assert run.outfall > 10.0
    gap = run.stored0 + run.inflow - run.stored - run.flooded - run.outfall
    assert abs(gap) < 1e-11 * run.inflow


@pytest.mark.slow  # 2.5 s
def test_a_draining_node_never_goes_below_empty() -> None:
    table = chain()
    state = initial_state(table, np.array([0.3, 0.3, 0.3, 0.0]))
    start = state.volume.sum()
    for _ in range(1000):
        state, _ = network_step(table, state, 1.0)
        assert np.all(state.volume >= 0.0)
        assert np.all(state.depth >= 0.0)
    assert state.volume.sum() < 0.03 * start


def test_a_flap_keeps_a_high_stage_out() -> None:
    nodes = [Node(10.0, 13.0), Node(9.8, 13.0), Node(9.6, 12.0, outfall=OUTFALL_STAGE, stage=10.5)]
    table = network(nodes, [Pipe(0, 1, 100.0), Pipe(1, 2, 100.0, flap=True)])
    state = initial_state(table)
    for _ in range(600):
        state, moved = network_step(table, state, 0.5)
        assert state.flow[1] >= 0.0
        assert moved.outfall[2] >= 0.0
    np.testing.assert_allclose(state.volume, 0.0)


def test_negative_lateral_inflow_is_refused() -> None:
    table = chain()
    with pytest.raises(ValueError, match="must not be negative"):
        network_step(table, initial_state(table), 1.0, np.array([-1.0, 0.0, 0.0, 0.0]))


@pytest.mark.slow  # 7.6 s
def test_flow_does_not_depend_on_how_a_conduit_was_drawn() -> None:
    table = chain()
    turned = replace(
        table,
        node_from=table.node_to,
        node_to=table.node_from,
        z_from=table.z_to,
        z_to=table.z_from,
    )
    a, b = initial_state(table), initial_state(turned)
    for step in range(1500):
        lateral = np.array([0.15 * min(step / 240, 1.0) if step < 900 else 0.0, 0.0, 0.0, 0.0])
        a, _ = network_step(table, a, 0.5, lateral)
        b, _ = network_step(turned, b, 0.5, lateral)
        np.testing.assert_allclose(b.flow, -a.flow, atol=1e-9)
        np.testing.assert_allclose(b.depth, a.depth, atol=1e-9)


def test_the_step_bound_follows_wave_speed_and_length() -> None:
    table = chain()
    state = initial_state(table, np.array([0.3, 0.3, 0.3, 0.0]))
    bound = network_dt_bound(table, state)
    longer = network_dt_bound(replace(table, length=table.length * 2.0), state)
    assert 0.0 < bound < longer
    area, top, _ = conduit_section(table, np.full(3, 0.3))
    assert bound == pytest.approx(0.9 * 100.0 / np.sqrt(G * area[0] / top[0]), rel=1e-12)


# ── The street ────────────────────────────────────────────────────────────────


def _street(depth: list[float], side: float = 10.0) -> Street:
    return Street(np.array(depth), np.full(len(depth), side * side))


def test_an_inlet_takes_the_smaller_of_its_weir_and_orifice() -> None:
    """Empty nodes under 0.05 m and 0.5 m of street water: the weir passes at the first
    depth and the orifice at the second; each alone where the inlet has only one."""
    rate = 1.0
    for perimeter, opening in ((1.5, 0.1), (1.5, 0.0), (0.0, 0.1)):
        nodes = [
            Node(10.0, 13.0, perimeter=perimeter, opening=opening),
            Node(9.0, 12.0, outfall=OUTFALL_FREE),
        ]
        table = network(nodes, [Pipe(0, 1, 100.0)])
        for depth in (0.05, 0.5):
            taken = street_inflow(table, initial_state(table), _street([depth, 0.0]), rate)
            free = math.sqrt(2.0 * G * depth)
            weir = NETWORK_INLET_WEIR * perimeter * depth * free
            orifice = NETWORK_INLET_ORIFICE * opening * free
            want = min(weir, orifice) if perimeter and opening else weir + orifice
            assert taken[0] == pytest.approx(want, rel=1e-12)
            assert taken[1] == 0.0


def test_an_inlet_takes_nothing_from_a_dry_street_or_into_a_node_above_it() -> None:
    nodes = [Node(10.0, 13.0, perimeter=1.5, opening=0.1), Node(9.0, 12.0, outfall=OUTFALL_FREE)]
    table = network(nodes, [Pipe(0, 1, 100.0)])
    dry = street_inflow(table, initial_state(table), _street([5e-5, 0.0]), 1.0)
    assert dry[0] == 0.0
    # The node full to its rim: the street's water over the rim drives a free weir.
    full = initial_state(table, np.array([3.0, 0.0]))
    taken = street_inflow(table, full, _street([0.05, 0.0]), 1.0)
    weir = NETWORK_INLET_WEIR * 1.5 * 0.05 * math.sqrt(2.0 * G * 0.05)
    assert taken[0] == pytest.approx(weir, rel=1e-12)


def test_an_inlet_takes_at_most_what_its_cell_holds() -> None:
    nodes = [Node(10.0, 13.0, opening=1.0), Node(9.0, 12.0, outfall=OUTFALL_FREE)]
    table = network(nodes, [Pipe(0, 1, 100.0)])
    taken = street_inflow(table, initial_state(table), _street([0.01, 0.0]), 60.0)
    assert taken[0] == pytest.approx(NETWORK_HELD_FRACTION * 100.0 * 0.01, rel=1e-12)


def test_inlets_on_one_cell_are_scaled_down_alike() -> None:
    nodes = [
        Node(10.0, 13.0, opening=1.0),
        Node(10.0, 13.0, opening=0.5, cell=0),
        Node(9.0, 12.0, outfall=OUTFALL_FREE, cell=1),
    ]
    table = network(nodes, [Pipe(0, 2, 100.0), Pipe(1, 2, 100.0)])
    taken = street_inflow(table, initial_state(table), _street([0.01, 0.0]), 60.0)
    assert taken[:2].sum() == pytest.approx(NETWORK_HELD_FRACTION * 1.0, rel=1e-12)
    assert taken[0] == pytest.approx(2.0 * taken[1], rel=1e-12)


def _drowned(rims: tuple[float, float] = (13.0, 12.0)) -> NetworkTable:
    """Two grates of different rims joined by a pipe, and a flapped outfall under water."""
    nodes = [
        Node(10.0, rims[0], perimeter=2.0, opening=0.3),
        Node(9.5, rims[1], perimeter=2.0, opening=0.3),
        Node(9.0, 11.5, outfall=OUTFALL_STAGE, stage=14.0),
    ]
    return network(nodes, [Pipe(0, 1, 50.0), Pipe(1, 2, 50.0, flap=True)])


@pytest.mark.parametrize("side", [1.0, 5.0, 100.0])
def test_a_still_lake_over_the_manholes_stays_still(side: float) -> None:
    """Level water at 14 m over rims at 13 m and 12 m, also on cells no larger than a
    shaft: the nodes stand at the lake's level and nothing moves."""
    table = _drowned()
    street = _street([1.0, 2.0, 0.0], side)
    state = initial_state(table, np.array([9.0, 9.0, 0.0]), street=street)
    np.testing.assert_allclose(table.invert[:2] + state.depth[:2], 14.0)
    for _ in range(400):
        state, moved = network_step(table, state, 0.25, street=street)
        assert moved.street_depth is not None
        street = replace(street, depth=moved.street_depth)
        np.testing.assert_allclose(state.flow, 0.0, atol=1e-9)
        np.testing.assert_allclose(street.depth[:2], [1.0, 2.0], atol=1e-9)


@pytest.mark.slow  # 12.4 s
def test_empty_nodes_under_a_lake_fill_to_its_level_and_come_to_rest() -> None:
    table = _drowned()
    street = _street([1.0, 2.0, 0.0], 100.0)
    state = initial_state(table, street=street)
    for _ in range(4800):
        state, moved = network_step(table, state, 0.25, street=street)
        assert moved.street_depth is not None
        street = replace(street, depth=moved.street_depth)
    levels = table.invert[:2] + state.depth[:2]
    np.testing.assert_allclose(levels, table.bed[:2] + street.depth[:2], atol=1e-3)
    assert abs(levels[0] - levels[1]) < 5e-3
    assert abs(state.flow[0]) < 0.02


@pytest.mark.slow  # 5.7 s
def test_water_never_runs_from_a_lower_street_to_a_higher_one() -> None:
    table = _drowned()
    street = _street([0.1, 2.0, 0.0], 100.0)
    state = initial_state(table, street=street)
    given = 0.0
    for step in range(2400):
        state, moved = network_step(table, state, 0.25, street=street)
        assert moved.street_depth is not None
        street = replace(street, depth=moved.street_depth)
        if step >= 1200:
            assert state.flow[0] < 0.0
            given += moved.returned[0] - moved.taken[0]
    assert given > 10.0


def test_the_street_and_the_network_close_together() -> None:
    """Inlets draining a street into a network that surcharges, floods back and empties
    through a cell outfall onto another cell: nothing is made or lost."""
    nodes = [
        Node(10.0, 11.2, perimeter=2.0, opening=0.3),
        Node(9.8, 11.0, perimeter=1.0),
        Node(9.6, 10.8),
        Node(9.4, 10.0, outfall=OUTFALL_CELL),
    ]
    table = network(nodes, [Pipe(0, 1, 50.0, 0.4), Pipe(1, 2, 50.0, 0.4), Pipe(2, 3, 50.0, 0.4)])
    area = np.full(4, 400.0)
    street = np.array([1.0, 0.3, 0.0, 0.0])
    state = initial_state(table, None, np.where(table.cell_outfall, table.bed, table.stage))
    start = (street * area).sum() + state.volume.sum()
    taken = returned = 0.0
    for _ in range(600):
        state, moved = network_step(table, state, 0.5, street=Street(street, area))
        assert moved.street_depth is not None
        street = moved.street_depth
        assert np.all(street >= 0.0)
        assert np.all(moved.outfall == 0.0)
        taken += moved.taken.sum()
        returned += moved.returned.sum()
    assert taken > 50.0
    assert returned > 10.0
    assert (street * area).sum() + state.volume.sum() == pytest.approx(start, rel=1e-13)


# ── Against SWMM ──────────────────────────────────────────────────────────────

needs_swmm = pytest.mark.skipif(
    importlib.util.find_spec("epaswmm") is None, reason="needs EPA's epaswmm package"
)
T_END, REPORT = 3600.0, 60.0


def pulse(peak: float, rise: float = 0.0) -> list[tuple[float, float]]:
    return [(rise, 0.0), (rise + 600, peak), (rise + 1200, peak), (rise + 1800, 0.0), (T_END, 0.0)]


def compare(
    tmp_path: Path,
    table: NetworkTable,
    hydrographs: dict[int, list[tuple[float, float]]],
    depth0: NDArray[np.float64] | None = None,
) -> tuple[Run, Run]:
    def inflow(t: float) -> NDArray[np.float64]:
        q = np.zeros(table.n_nodes)
        for node, points in hydrographs.items():
            q += hydrograph(points, table.n_nodes, node)(t)
        return q

    ref = run_reference(table, inflow, T_END, REPORT, depth0=depth0)
    text = swmm_input(table, hydrographs, T_END, REPORT, depth0=depth0)
    swmm = run_swmm(table, text, tmp_path, REPORT, T_END)
    gap = ref.stored0 + ref.inflow - ref.stored - ref.flooded - ref.outfall
    assert abs(gap) < 1e-11 * ref.inflow
    return ref, swmm


def worst(ref: NDArray[np.float64], swmm: NDArray[np.float64]) -> float:
    """The largest difference over the run, as a share of SWMM's largest value."""
    return float(np.abs(ref - swmm).max() / np.abs(swmm).max())


def peaks(ref: NDArray[np.float64], swmm: NDArray[np.float64]) -> float:
    """The largest difference of each series' peak, as a share of SWMM's largest value."""
    return float(np.abs(ref.max(axis=0) - swmm.max(axis=0)).max() / np.abs(swmm).max())


@needs_swmm
def test_a_chain_routes_a_pulse_as_swmm_does(tmp_path: Path) -> None:
    ref, swmm = compare(tmp_path, chain(), {0: pulse(0.15)})
    assert worst(ref.flow, swmm.flow) < 0.03
    assert worst(ref.depth, swmm.depth) < 0.03
    assert peaks(ref.flow, swmm.flow) < 0.01


@needs_swmm
def test_a_surcharged_chain_floods_as_swmms_slot_does(tmp_path: Path) -> None:
    nodes = [
        Node(10.0, 11.2),
        Node(9.8, 11.0),
        Node(9.6, 10.8),
        Node(9.4, 10.0, outfall=OUTFALL_FREE),
    ]
    table = network(nodes, [Pipe(0, 1, 50.0, 0.4), Pipe(1, 2, 50.0, 0.4), Pipe(2, 3, 50.0, 0.4)])
    ref, swmm = compare(tmp_path, table, {0: pulse(0.35)})
    assert worst(ref.flow, swmm.flow) < 0.05
    assert worst(ref.depth, swmm.depth) < 0.05
    assert peaks(ref.flow, swmm.flow) < 0.02
    assert peaks(ref.depth, swmm.depth) < 0.02


@needs_swmm
def test_a_tree_with_drops_and_a_box_trunk_matches_swmm(tmp_path: Path) -> None:
    nodes = [
        Node(12.0, 15.0),
        Node(11.8, 15.0),
        Node(11.0, 14.0),
        Node(10.5, 13.5),
        Node(10.0, 13.0),
        Node(9.8, 12.0, outfall=OUTFALL_FREE),
    ]
    pipes = [
        Pipe(0, 2, 80.0, 0.4, offset_out=0.6),
        Pipe(1, 2, 60.0, 0.3, offset_out=0.5),
        Pipe(2, 3, 70.0, 0.6, ke_in=0.5),
        Pipe(3, 4, 70.0, 0.8, box_width=1.0, ke_out=0.3),
        Pipe(4, 5, 40.0, 0.8, box_width=1.0),
    ]
    ref, swmm = compare(tmp_path, network(nodes, pipes), {0: pulse(0.12), 1: pulse(0.08, 300)})
    assert worst(ref.flow, swmm.flow) < 0.08
    assert worst(ref.depth, swmm.depth) < 0.08
    assert peaks(ref.flow, swmm.flow) < 0.01
    assert peaks(ref.depth, swmm.depth) < 0.03


@needs_swmm
@pytest.mark.parametrize("flap", [False, True])
def test_a_high_stage_backs_water_up_as_in_swmm(tmp_path: Path, flap: bool) -> None:
    nodes = [Node(10.0, 13.0), Node(9.8, 13.0), Node(9.6, 12.0, outfall=OUTFALL_STAGE, stage=10.5)]
    table = network(nodes, [Pipe(0, 1, 100.0), Pipe(1, 2, 100.0, flap=flap)])
    ref, swmm = compare(tmp_path, table, {0: pulse(0.1)}, depth0=np.array([0.5, 0.7, 0.0]))
    # The pulse's first minutes, and the time after it, set the still water sloshing
    # by a centimetre or two in both, out of phase; in between they agree closely.
    settled = (ref.times > 300.0) & (ref.times <= 1800.0)
    np.testing.assert_allclose(ref.depth[settled], swmm.depth[settled], atol=0.008)
    np.testing.assert_allclose(ref.flow[settled], swmm.flow[settled], atol=0.002)
    np.testing.assert_allclose(ref.depth, swmm.depth, atol=0.05)
    np.testing.assert_allclose(ref.flow, swmm.flow, atol=0.01)
