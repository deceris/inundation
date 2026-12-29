"""A Coruña rain street with its sewer: the drainage network against measured inlets.

The street, rain and scoring are ``coruna.py``'s (same dataset, Zenodo 7941067, CC BY
4.0). Here the four kerb inlets are not holes but street inlets of the drainage network
(effort 49): a weir over the grating's open perimeter, or an orifice through its area,
with the solver's generic coefficients. They feed the dataset's own sewer: four manholes,
two pipe heads, six circular pipes and a free outfall, from the SWMM shapefiles in
``02_Geometries.zip``. Design, assumptions and the bands fixed before the first run:
``docs/implementation/61-coruna-network/plan.md``.

- Each inlet's 40 DEM cells become one cell, the 0.5 m by 0.2 m grating, so its node
  sees the whole inlet. The manhole node sits on it (the dataset connects each inlet
  "directly" to its manhole; gully pots and lead pipes are not given).
- Lateral inflow into each manhole, per 5 s phase: its roof's measured outlet flow
  (reconstructed after 230 s, see ``roof_inflow``) and the flow its cover's sink takes
  off the street.
- The grate stays ``coruna.py``'s overfall; the model's outfall is the network's plus the
  grate's.
- The workflow keeps network totals only; the harness wraps the solver's
  ``download_network``, which runs at every snapshot, to keep per-node volumes.

Checks (``run_checks``; the rule is docs/implementation/72-checks-and-explanations/plan.md).
Every check passes or fails and a failed one fails the benchmark; the written explanation
of a known failure stands beside its check in the code and does not change the verdict.

- Every run: depth finite and not negative, the network's tally at every snapshot, the
  balance of street and network within 1e-4 of the rain volume, and bit-identical repeat
  runs when more than one was made. The ``network`` runs fail the balance by the water
  the cover sinks did not get (explained).
- The ``network`` runs against the laboratory, with the limits effort 61 fixed before its
  first run: each inlet's time to half rise and half fall, its share of the inlet flow,
  the total inlet flow, the grate's flow, and the outfall's steady flow, volume and
  timing. Inlet 4's share, the outfall's timing and the grate fail (explained).

Shown as context, each with its reason in the code: the gauge depths, the weir
coefficient the measured flow would need, and every comparison of the ``balance`` runs
with the laboratory (that variant has no cover sinks; it is run for the balance).

Run::

    .venv/bin/python -m inundation.bench.coruna_network
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import sqlite3
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from inundation.bench import coruna
from inundation.bench.common import (
    CheckItem,
    Explanation,
    add_flux_argument,
    add_scheme_argument,
    check_near,
    check_true,
    checks_summary,
    context,
    format_checks,
    hash_array,
    health_checks,
    write_mesh_parquet,
)
from inundation.tuning import NETWORK_INLET_WEIR
from inundation.workflow import PolygonSource

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from inundation.vulkan.gpu_resident_batch import NetworkReadout
    from inundation.workflow import SimulationPhase, SWEWorkflow, WorkflowResult

DEFAULT_ASSET = coruna.DEFAULT_ASSET.with_name("coruna_network.npz")
TESTS = ("T01", "T02", "T03")
# The roof-only tests of the same hyetographs, for the roofs' shape after 230 s.
ROOF_TESTS = {
    "T01": "R01_exp_post_roofs_wet_H1",
    "T02": "R02_exp_post_roofs_wet_H2",
    "T03": "R03_exp_post_roofs_wet_H3",
}
VARIANTS = ("network", "balance")
N_ROOFS = 4
# Table 1 of 01_Physical_model_description.pdf: roof k drains to this manhole.
ROOF_MANHOLE = {1: "MH_1", 2: "MH_4", 3: "MH_3", 4: "MH_2"}
# Table 2: inlet k drains to manhole k.
INLET_MANHOLE = {k: f"MH_{k}" for k in range(1, 5)}
# The roof series are recorded until about 235 s; the roofs drain until the rain stops.
ROOF_CUT_S = 230.0
ROOF_PLATEAU_S = (180.0, 230.0)
# Shaft: the manhole cover's area in the surface geometry (0.2643 m², 0.58 m across).
MANHOLE_AREA_M2 = 0.2643
# The grating's sides open to the road (the fourth lies against the kerb), and its area.
INLET_PERIMETER_M = 0.9
INLET_AREA_M2 = 0.1
GRAVITY = 9.81
BENCHMARK = "coruna_network"
# The variant judged against the laboratory; ``balance`` is run for the volume balance.
JUDGED_VARIANT = "network"
# Health limits (plan.md).
TALLY_RTOL = 1e-6
TALLY_ATOL_M3 = 1e-9
BALANCE_RTOL = 1e-4
# Limits against the laboratory (plan.md); share and ratio add the measured closure error.
BAND_SHARE = coruna.GATE_SHARE_MARGIN
BAND_TIME_S = coruna.GATE_TIME_S
BAND_RATIO = 0.05


# --- assets -----------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _table(db: sqlite3.Connection, table: str) -> tuple[list[str], NDArray[np.float64]]:
    # The table names are this module's constants.
    cursor = db.execute(f'SELECT * FROM "{table}"')  # noqa: S608
    columns = [c[0] for c in cursor.description]
    rows = np.array(
        [[np.nan if v is None else v for v in r] for r in cursor.fetchall()], dtype=np.float64
    )
    return columns, rows


def build_assets(raw_dir: Path, out_path: Path) -> None:
    """The sewer from the SWMM shapefiles, and the outfall and roof series, into an npz."""
    import geopandas as gpd

    for name in ("02_Geometries.zip", "06_Hydraulic_tests_database.zip"):
        if _sha256(raw_dir / name) != coruna.RAW_SHA256[name]:
            raise ValueError(f"{name} does not match its SHA-256")
    shapes = raw_dir / "02_Geometries.zip"

    def frame(layer: str) -> Any:
        return gpd.read_file(f"zip://{shapes}!ud_network_SWMM_{layer}.shp")

    junctions, outfalls, pipes = frame("junctions"), frame("outfalls"), frame("conduits")
    names = [str(v) for v in junctions["Name"]] + [str(v) for v in outfalls["Name"]]
    xy = [(float(p.x), float(p.y)) for p in [*junctions.geometry, *outfalls.geometry]]
    invert = [float(v) for v in [*junctions["Elevation"], *outfalls["Elevation"]]]
    max_depth = [float(v) for v in junctions["MaxDepth"]] + [0.0] * len(outfalls)
    series: dict[str, NDArray[np.float64]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(raw_dir / "06_Hydraulic_tests_database.zip") as archive:
            archive.extract("experimental_database.db", tmp)
        db = sqlite3.connect(f"file:{Path(tmp) / 'experimental_database.db'}?mode=ro", uri=True)
        try:
            for name in TESTS:
                columns, rows = _table(db, coruna.TESTS[name].table)
                roofs = [f"Roof_{k}_mh[m3/s]" for k in range(1, N_ROOFS + 1)]
                # Flows are L/s in the database whatever their label says; stored in m³/s.
                series[f"{name}_time"] = rows[:, columns.index("Time[s]")]
                series[f"{name}_outfall"] = 1e-3 * rows[:, columns.index("Outfall[m3/s]")]
                series[f"{name}_roofs"] = 1e-3 * rows[:, [columns.index(r) for r in roofs]]
                columns, rows = _table(db, ROOF_TESTS[name])
                series[f"{name}_roof_test_time"] = rows[:, columns.index("Time[s]")]
                series[f"{name}_roof_test"] = 1e-3 * rows[:, [columns.index(r) for r in roofs]]
        finally:
            db.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        node_name=np.array(names),
        node_xy=np.array(xy),
        node_invert=np.array(invert),
        node_max_depth=np.array(max_depth),
        node_is_outfall=np.array([False] * len(junctions) + [True] * len(outfalls)),
        conduit_name=np.array([str(v) for v in pipes["Name"]]),
        conduit_from=np.array([names.index(str(v)) for v in pipes["FromNode"]]),
        conduit_to=np.array([names.index(str(v)) for v in pipes["ToNode"]]),
        conduit_length=np.asarray(pipes["Length"], dtype=np.float64),
        conduit_n=np.asarray(pipes["Roughness"], dtype=np.float64),
        conduit_diameter=np.asarray(pipes["Geom1"], dtype=np.float64),
        conduit_offset_in=np.asarray(pipes["InOffset"], dtype=np.float64),
        conduit_offset_out=np.asarray(pipes["OutOffset"], dtype=np.float64),
        **series,
    )


# --- case -------------------------------------------------------------------------------


def _inlet_span(mesh: coruna.Mesh, k: int) -> tuple[int, int, int, int]:
    """Rows r0..r1 and columns c0..c1 (end exclusive) of inlet k's cells."""
    ring = np.asarray(mesh.inlet_rings[k])
    c0, c1 = (round((v - mesh.x0) / mesh.cell) for v in (ring[:, 0].min(), ring[:, 0].max()))
    r0, r1 = (round((v - mesh.y0) / mesh.cell) for v in (ring[:, 1].min(), ring[:, 1].max()))
    return r0, r1, c0, c1


def network_mesh(
    mesh: coruna.Mesh,
) -> tuple[NDArray[np.float64], list[NDArray[np.int64]], NDArray[np.float32]]:
    """The DEM cells, with each inlet's cells merged into one: vertices, faces, beds.

    An inlet's cell keeps every grid vertex on its outline, so it meets its neighbours
    edge for edge; its bed is the mean of its pixels.
    """
    ny, nx = mesh.keep.shape
    xs = mesh.x0 + np.arange(nx + 1) * mesh.cell
    ys = mesh.y0 + np.arange(ny + 1) * mesh.cell
    xv, yv = np.meshgrid(xs, ys)
    verts = np.column_stack([xv.ravel(), yv.ravel()])

    def v(r: int, c: int) -> int:
        return r * (nx + 1) + c

    single = mesh.keep.copy()
    merged: list[NDArray[np.int64]] = []
    merged_bed: list[float] = []
    for k in range(len(mesh.inlet_rings)):
        r0, r1, c0, c1 = _inlet_span(mesh, k)
        if not bool(mesh.keep[r0:r1, c0:c1].all()):
            raise ValueError(f"inlet {k + 1} is not wholly on the street")
        single[r0:r1, c0:c1] = False
        outline = (
            [v(r0, c) for c in range(c0, c1)]
            + [v(r, c1) for r in range(r0, r1)]
            + [v(r1, c) for c in range(c1, c0, -1)]
            + [v(r, c0) for r in range(r1, r0, -1)]
        )
        merged.append(np.array(outline, dtype=np.int64))
        merged_bed.append(float(mesh.bed[r0:r1, c0:c1].mean()))
    rows, cols = np.nonzero(single)
    corner = rows * (nx + 1) + cols
    quads = np.column_stack([corner, corner + 1, corner + nx + 2, corner + nx + 1])
    faces = [*quads.astype(np.int64), *merged]
    beds = np.r_[mesh.bed[rows, cols], merged_bed].astype(np.float32)
    return verts, faces, beds


def _nearest_street_cell(mesh: coruna.Mesh, x: float, y: float) -> tuple[float, float]:
    """Centre of the street cell nearest (x, y), outside the inlets."""
    single = mesh.keep.copy()
    for k in range(len(mesh.inlet_rings)):
        r0, r1, c0, c1 = _inlet_span(mesh, k)
        single[r0:r1, c0:c1] = False
    cx, cy = mesh.centre()
    rows, cols = np.nonzero(single)
    j = int(np.argmin(np.hypot(cx[cols] - x, cy[rows] - y)))
    return float(cx[cols[j]]), float(cy[rows[j]])


def network_rows(
    net: coruna.Assets, mesh: coruna.Mesh
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The nodes and conduits files' rows (plan.md, Model)."""
    names = [str(n) for n in net["node_name"]]
    diameter_at = {
        int(net["conduit_from"][j]): float(net["conduit_diameter"][j])
        for j in range(net["conduit_name"].size)
    }
    nodes: list[dict[str, Any]] = []
    for i, name in enumerate(names):
        row: dict[str, Any] = {"node": i + 1, "invert": float(net["node_invert"][i])}
        inlet = next((k for k, mh in INLET_MANHOLE.items() if mh == name), None)
        if bool(net["node_is_outfall"][i]):
            x, y = _nearest_street_cell(mesh, *(float(v) for v in net["node_xy"][i]))
            row |= {"kind": "outfall", "x": x, "y": y, "outfall": "free"}
        elif inlet is not None:
            r0, r1, c0, c1 = _inlet_span(mesh, inlet - 1)
            row |= {
                "kind": "manhole",
                "x": mesh.x0 + 0.5 * (c0 + c1) * mesh.cell,
                "y": mesh.y0 + 0.5 * (r0 + r1) * mesh.cell,
                "area_m2": MANHOLE_AREA_M2,
                "inlet_perimeter_m": INLET_PERIMETER_M,
                "inlet_area_m2": INLET_AREA_M2,
            }
        else:
            # A pipe head: no inlet, a shaft of its pipe's cross-section.
            x, y = _nearest_street_cell(mesh, *(float(v) for v in net["node_xy"][i]))
            row |= {
                "kind": "manhole",
                "x": x,
                "y": y,
                "area_m2": 0.25 * np.pi * diameter_at[i] ** 2,
            }
        nodes.append(row)
    conduits = [
        {
            "conduit": j + 1,
            "from_node": int(net["conduit_from"][j]) + 1,
            "to_node": int(net["conduit_to"][j]) + 1,
            "length_m": float(net["conduit_length"][j]),
            "shape": "circular",
            "diameter_m": float(net["conduit_diameter"][j]),
            "offset_in": float(net["conduit_offset_in"][j]),
            "offset_out": float(net["conduit_offset_out"][j]),
            "manning_n": float(net["conduit_n"][j]),
        }
        for j in range(net["conduit_name"].size)
    ]
    return nodes, conduits


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def roof_inflow(net: coruna.Assets, test: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Each roof's outlet flow [m³/s] on the block test's times.

    The measured series up to ``ROOF_CUT_S``. After that each roof's ``ROOF_PLATEAU_S``
    mean times the same roof's flow in the roof-only test of the same rain, divided by
    that test's 300 to 350 s mean: the plateau through the rain, then that roof's fall.
    """
    times = net[f"{test}_time"].astype(np.float64)
    measured = np.clip(np.nan_to_num(net[f"{test}_roofs"].astype(np.float64)), 0.0, None)
    plateau = coruna.window_mean(times, measured, *ROOF_PLATEAU_S)
    shape_t = net[f"{test}_roof_test_time"].astype(np.float64)
    shape = np.clip(np.nan_to_num(net[f"{test}_roof_test"].astype(np.float64)), 0.0, None)
    shape = shape / coruna.window_mean(shape_t, shape, *coruna.STEADY_WINDOW_S)
    late = times >= ROOF_CUT_S
    out = measured.copy()
    for k in range(N_ROOFS):
        out[late, k] = plateau[k] * np.interp(times[late], shape_t, shape[:, k])
    return times, out


def _cover_index(assets: coruna.Assets, ring: Sequence[tuple[float, float]]) -> int:
    corner = np.asarray(ring[0], dtype=np.float64)
    for k, box in enumerate(assets["manhole_boxes"]):
        if np.allclose(corner, np.asarray(box[:2], dtype=np.float64)):
            return k
    raise ValueError("a sink that is not a manhole cover")


def schedule(
    assets: coruna.Assets, net: coruna.Assets, test: str, variant: str, node_names: Sequence[str]
) -> tuple[list[SimulationPhase], NDArray[np.float32]]:
    """``coruna.phases`` for the ``network`` variant (rain, cover sinks, the grate), and
    the lateral inflow of every phase into every node [m³/s], in ``node_names`` order.

    ``balance`` drops the cover sinks and their inflow.
    """
    base = coruna.phases(assets, coruna.TESTS[test], "network")
    roof_t, roofs = roof_inflow(net, test)
    lateral = np.zeros((len(base), len(node_names)), dtype=np.float64)
    out: list[SimulationPhase] = []
    for p, phase in enumerate(base):
        start = p * coruna.PHASE_S
        q_roof = coruna.window_mean(roof_t, roofs, start, start + coruna.PHASE_S)
        for k in range(N_ROOFS):
            lateral[p, node_names.index(ROOF_MANHOLE[k + 1])] += q_roof[k]
        if variant == "balance":
            out.append(dataclasses.replace(phase, sources=[]))
            continue
        for source in phase.sources:
            # The network variant's only sources are the cover sinks (coruna.phases).
            if not isinstance(source, PolygonSource):
                raise TypeError("a cover sink that is not a polygon source")
            cover = _cover_index(assets, source.rings[0])
            lateral[p, node_names.index(f"MH_{cover + 1}")] += -source.discharge_m3s
        out.append(phase)
    return out, lateral.astype(np.float32)


@dataclass
class Recorder:
    """The solver's network readout at every snapshot, and its lateral inflow per phase."""

    lateral: NDArray[np.float32]
    readouts: list[NetworkReadout] = dataclasses.field(default_factory=list["NetworkReadout"])
    workflow: SWEWorkflow | None = None
    result: WorkflowResult | None = None

    def prepared(self, workflow: SWEWorkflow) -> None:
        self.workflow = workflow
        solver = cast("Any", workflow.solver)
        download = solver.download_network
        run = solver.run

        def recording_download() -> NetworkReadout:
            readout = cast("NetworkReadout", download())
            self.readouts.append(readout)
            return readout

        def run_with_inflow(**kwargs: Any) -> Any:
            phase = round(float(kwargs["t_start"]) / coruna.PHASE_S)
            solver.set_network_inflow(self.lateral[phase])
            return run(**kwargs)

        solver.download_network = recording_download
        solver.run = run_with_inflow

    def finished(self, result: WorkflowResult) -> None:
        self.result = result


def snapshot_readouts(
    readouts: Sequence[NetworkReadout], totals: NDArray[np.float64]
) -> list[NetworkReadout]:
    """The readouts taken at the snapshots, in order.

    The solver also reads the network for its dt bound before each phase, and the
    workflow once at the end; those reads are skipped. A snapshot's readout is the next
    one whose totals are its row of ``totals`` (a read at the same state is the same).
    """
    out: list[NetworkReadout] = []
    it = iter(readouts)
    for row in totals:
        match = next((r for r in it if np.array_equal(r.totals(), row)), None)
        if match is None:
            raise RuntimeError("the recorded readouts do not hold the workflow's snapshots")
        out.append(match)
    return out


def run_case(
    assets: coruna.Assets,
    net: coruna.Assets,
    test: str,
    variant: str,
    work_dir: Path,
    *,
    cfl: float | None,
    scheme: str = "fv1_heun",
    flux: str = "hllc",
) -> dict[str, Any]:
    mesh = coruna.build_mesh(assets, "network")
    mesh_path = work_dir / "coruna-network.parquet"
    nodes_path = work_dir / "coruna-network.nodes.csv"
    if not mesh_path.exists():
        write_mesh_parquet(mesh_path, *network_mesh(mesh))
        nodes, conduits = network_rows(net, mesh)
        _write_csv(nodes_path, nodes)
        _write_csv(work_dir / "coruna-network.conduits.csv", conduits)
    names = [str(n) for n in net["node_name"]]
    phases, lateral = schedule(assets, net, test, variant, names)
    recorder = Recorder(lateral)
    run = coruna.run_case(
        assets,
        coruna.TESTS[test],
        "network",
        work_dir,
        manning_n=coruna.MANNING_N,
        cfl=cfl,
        scheme=scheme,
        flux=flux,
        hooks=coruna.RunHooks(
            mesh_path=mesh_path,
            config={"network_source": str(nodes_path), "network_lengthen_step_s": 0.0},
            schedule=phases,
            prepared=recorder.prepared,
            finished=recorder.finished,
        ),
    )
    result, workflow = recorder.result, recorder.workflow
    if result is None or workflow is None or workflow.geom is None:
        raise RuntimeError("the run left no result")
    table = workflow.network
    if [int(n) for n in table.node] != list(range(1, len(names) + 1)):
        raise RuntimeError("the network's nodes are not in file order")
    snap_t = np.asarray(result.snap_times, dtype=np.float64)
    if result.network_volumes_m3 is None:
        raise RuntimeError("the run kept no network volumes")
    readouts = snapshot_readouts(recorder.readouts, result.network_volumes_m3)
    totals = np.asarray(result.network_volumes_m3, dtype=np.float64)
    keep = np.flatnonzero(np.r_[np.diff(snap_t) > 0.0, True])
    times = snap_t[keep]
    taken = np.stack([readouts[int(k)].taken for k in keep])
    outfall = np.stack([readouts[int(k)].outfall for k in keep]).sum(axis=1)
    depth = np.stack([readouts[int(k)].depth for k in keep])
    dt = np.diff(times)
    flows = cast("dict[str, NDArray[np.float64]]", run["flows_m3s"])
    for k, name in INLET_MANHOLE.items():
        flows[f"inlet{k}"] = np.r_[0.0, np.diff(taken[:, names.index(name)]) / dt]
    flows["network_out"] = np.r_[0.0, np.diff(outfall) / dt]
    inlet_cells = [int(table.cell[names.index(INLET_MANHOLE[k])]) for k in INLET_MANHOLE]
    inlet_depth = np.stack([result.snapshots[int(k)][inlet_cells] for k in keep]).astype(np.float64)
    # Tally at every snapshot: held = lateral + taken - returned - out.
    held, moved = totals[:, 0], totals[:, 1] + totals[:, 2]
    tally_gap = np.abs(held - (totals[:, 1] + totals[:, 2] - totals[:, 3] - totals[:, 4]))
    tally_ok = bool((tally_gap <= np.maximum(TALLY_RTOL * moved, TALLY_ATOL_M3)).all())
    final = readouts[-1]
    open_out = sum(float(v[-1, 0]) for v in result.boundary_volumes_m3.values())
    open_in = sum(float(v[-1, 1]) for v in result.boundary_volumes_m3.values())
    clamp = float(result.clamp_mass_m3 or 0.0)
    residual = (
        result.volume_final_m3
        + float(final.volume.sum())
        + float(final.outfall.sum())
        + open_out
        - open_in
        - result.volume_injected_m3
        - float(final.inflow.sum())
        - clamp
    )
    run |= {
        "variant": variant,
        "node_names": names,
        "times_s": times,
        "node_depth_m": depth,
        "inlet_depth_m": inlet_depth,
        "lateral_m3s": lateral,
        "tally_gap_max_m3": float(tally_gap.max()),
        "tally_ok": tally_ok,
        "balance_residual_m3": residual,
        "rain_volume_m3": run["rain_on_street_m3s"] * (coruna.RAIN_OFF_S - coruna.RAIN_ON_S),
        "network_taken_m3": float(final.taken.sum()),
        "network_returned_m3": float(final.returned.sum()),
        "network_out_m3": float(final.outfall.sum()),
        "network_held_m3": float(final.volume.sum()),
        "network_lateral_m3": float(final.inflow.sum()),
        "peak_depth_m": final.peak_depth.tolist(),
        "peak_fill": final.peak_fill.tolist(),
        "network_hash": hash_array(np.r_[final.taken, final.outfall]),
    }
    return run


# --- scoring ----------------------------------------------------------------------------


def outfall_scores(net: coruna.Assets, run: Mapping[str, Any]) -> dict[str, Any]:
    """The model's outfall (network plus grate) against the measured one (plan.md)."""
    test = run["test"]
    measured = coruna.on_seconds(net[f"{test}_time"], net[f"{test}_outfall"][:, None])
    flows = run["flows_m3s"]
    model = coruna.on_seconds(run["times_s"], (flows["network_out"] + flows["grate"])[:, None])
    m, s = coruna.response(measured), coruna.response(model)
    return {
        "outfall_steady_measured_ls": 1e3 * float(m.rise[0]),
        "outfall_steady_model_ls": 1e3 * float(s.rise[0]),
        "outfall_steady_ratio": float(s.rise[0] / m.rise[0]),
        "outfall_volume_ratio": float(np.nansum(model - s.base) / np.nansum(measured - m.base)),
        "outfall_t_rise_measured_s": float(m.t_rise_s[0]),
        "outfall_t_rise_model_s": float(s.t_rise_s[0]),
        "outfall_t_fall_measured_s": float(m.t_fall_s[0]),
        "outfall_t_fall_model_s": float(s.t_fall_s[0]),
    }


def rating_scores(assets: coruna.Assets, run: Mapping[str, Any]) -> dict[str, Any]:
    """Per inlet at steady rain: the depth on its cell, the weir coefficient the model
    ran at, and the one that would pass the measured flow at that depth."""
    test = run["test"]
    t = run["times_s"]
    depth = coruna.window_mean(t, run["inlet_depth_m"], *coruna.STEADY_WINDOW_S)
    model_q = np.column_stack([run["flows_m3s"][f"inlet{k}"] for k in INLET_MANHOLE])
    q_model = coruna.window_mean(t, model_q, *coruna.STEADY_WINDOW_S)
    times = assets[f"{test}_time"]
    q_measured = coruna.window_mean(
        times, np.nan_to_num(assets[f"{test}_inlets"]), *coruna.STEADY_WINDOW_S
    )
    weir = INLET_PERIMETER_M * depth * np.sqrt(2.0 * GRAVITY * depth)
    total_model, total_measured = float(q_model.sum()), float(q_measured.sum())
    return {
        "inlet_depth_mm": (1e3 * depth).round(3).tolist(),
        "weir_coefficient_model": (q_model / weir).round(3).tolist(),
        "weir_coefficient_measured": (q_measured / weir).round(3).tolist(),
        "weir_coefficient_generic": NETWORK_INLET_WEIR,
        "inlet_total_model_ls": 1e3 * total_model,
        "inlet_total_measured_ls": 1e3 * total_measured,
        "inlet_total_ratio": total_model / total_measured,
    }


def evaluate(
    assets: coruna.Assets, net: coruna.Assets, run: dict[str, Any], repeats: int
) -> dict[str, Any]:
    """The run's numbers against the measurements. No verdict here; ``run_checks`` judges
    them."""
    row = coruna.evaluate(assets, run, gated=True)
    # coruna's verdict on its own gates is not this harness's.
    for key in ("fail_reasons", "passed", "gated"):
        row.pop(key)
    # coruna's residual counts the network's water as missing; balance_residual_m3 is it.
    row.pop("sink_shortfall_m3")
    row["case"] = run_label(run["test"], run["variant"])
    row |= outfall_scores(net, run)
    row |= rating_scores(assets, run)
    keys = (
        "tally_gap_max_m3",
        "balance_residual_m3",
        "rain_volume_m3",
        "network_taken_m3",
        "network_returned_m3",
        "network_out_m3",
        "network_held_m3",
        "network_lateral_m3",
        "peak_depth_m",
        "peak_fill",
        "node_names",
    )
    row |= {k: run[k] for k in keys}
    row |= {"balance_tolerance_m3": BALANCE_RTOL * run["rain_volume_m3"], "repeats": repeats}
    return row


# --- checks -----------------------------------------------------------------------------

_DOC_61 = "docs/implementation/61-coruna-network/results.md"
_WRITTEN = "2026-12-28"

BALANCE_VARIANT_REASON = (
    "the balance variant has no manhole-cover sinks and none of their inflow to the sewer, "
    "so that every volume in and out is known; the laboratory street had the covers, so "
    "the measured flows are not what this setup predicts (its inlets take the covers' "
    "water too). The network variant is judged"
)
RATING_REASON = (
    "a diagnostic, not a measurement: the weir coefficient that would pass the measured "
    "flow at the model's own depth on the inlet cell. A different coefficient would change "
    "that depth too. The inlet flows themselves are the checks"
)
TIMING_BASIS = "±15 s of the measured time; fixed in the plan of effort 61 before the first run"

# T01, 30 mm/h: inlet 3 answers the rain 19 s early. The value is the model's time to
# half rise [s]; the measured one is 199 s.
EXPLAINED_RISE = {
    ("T01", 3): Explanation(
        what="At 30 mm/h inlet 3 reaches half of its steady flow 19 s before the measured inlet.",
        why="The weir delays the rise by 1 to 5 s against a hole, which is not enough here. "
        "The rest of the early rise is the missing initial losses, and the gully pot's "
        "storage ahead of the measuring weir, which is not modelled.",
        documented_in=_DOC_61 + "#inlets",
        value_when_written=180.0,
        written_on=_WRITTEN,
        tolerance=1.0,  # the times are whole seconds
    )
}

# Inlet 4, the last before the grate, takes 7.7 to 13.5 points less of the inlet flow than
# measured, in all three tests. The values are the model's share.
LOW_SHARE = Explanation(
    what="Inlet 4 takes less of the total inlet flow than measured, by more than the "
    "closure error plus 5 points (13.5, 11.1 and 7.7 points at 30, 50 and 80 mm/h); "
    "inlets 2 and 3 take more.",
    why="A rating on the depth of the inlet's own cell has no capture efficiency: inlets 2 "
    "and 3 keep water the real inlets pass on, and inlet 4 sits in shallower water than "
    "the real one. The free inlets of coruna.py show the same pattern, so it comes from "
    "the missing efficiency, not from the weir. A capture rating is deferred to an owner "
    "in the review list (docs/implementation/55-benchmark-survey/decisions-for-review.md).",
    documented_in=_DOC_61 + "#what-the-generic-inlet-rating-gets-wrong",
    value_when_written=0.1924,
    written_on=_WRITTEN,
)
EXPLAINED_SHARE = {
    ("T01", 4): LOW_SHARE,
    ("T02", 4): LOW_SHARE.at(0.1794),
    ("T03", 4): LOW_SHARE.at(0.1832),
}

# The grate, downstream of inlet 4, takes 16 to 19 % more than measured. The values are
# the model's steady flow over the measured one.
GRATE_HIGH = Explanation(
    what="The end grate takes 16 to 19 % more than its measured steady flow; the band is "
    "the closure error plus 5 %.",
    why="The water inlet 4's weir lets past goes on to the grate: the same missing "
    "capture efficiency that makes inlet 4's share too small.",
    documented_in=_DOC_61 + "#what-the-generic-inlet-rating-gets-wrong",
    value_when_written=1.1862,
    written_on=_WRITTEN,
)
EXPLAINED_GRATE = {
    "T01": GRATE_HIGH,
    "T02": GRATE_HIGH.at(1.1610),
    "T03": GRATE_HIGH.at(1.1666),
}

# The model's outfall rises 15 to 27 s and falls 22 s ahead of the measured one. The
# values are the model's times to half rise and half fall [s].
EARLY_OUTFALL = Explanation(
    what="The outfall reaches half of its steady flow, and falls back to half of it, more "
    "than 15 s before the measured outfall (rise 27 and 19 s early at 30 and 50 mm/h; "
    "fall 22 s early in all three tests).",
    why="The model's inlets fall after the measured ones, so the missing delay lies "
    "downstream of the inlets' measuring weirs. Three candidates, none modelled and none "
    "with geometry in the dataset, so they cannot be told apart: the gully pots and lead "
    "pipes, the roofs' gutters and gully pots, and the outlet channel with its weir box. "
    "Gully storage is deferred to an owner in the review list.",
    cause_known=False,
    documented_in=_DOC_61 + "#outfall",
    value_when_written=202.0,
    written_on=_WRITTEN,
    tolerance=1.0,  # the times are whole seconds
)
EXPLAINED_OUTFALL = {
    ("T01", "rise_time_s"): EARLY_OUTFALL,
    ("T01", "fall_time_s"): EARLY_OUTFALL.at(411.0),
    ("T02", "rise_time_s"): EARLY_OUTFALL.at(187.0),
    ("T02", "fall_time_s"): EARLY_OUTFALL.at(401.0),
    ("T03", "fall_time_s"): EARLY_OUTFALL.at(396.0),
}

# The network runs' balance residual [m³]: the water the cover sinks asked for and did not
# get, the same as in coruna.py's free runs, whose explanation this is.
SINK_RESIDUAL_M3 = {"T01": 0.006638, "T02": 0.012895, "T03": 0.017253}


def run_label(test: str, variant: str) -> str:
    """The run's name in check ids: ``T01-network``."""
    return f"{test}-{variant}"


def _inlet_responses(
    assets: coruna.Assets, run: Mapping[str, Any]
) -> tuple[coruna.Response, coruna.Response]:
    """The measured and the modelled inlet flows' responses, as ``coruna.evaluate``."""
    test = run["test"]
    model_q = np.column_stack([run["flows_m3s"][f"inlet{k}"] for k in INLET_MANHOLE])
    measured = coruna.response(
        coruna.on_seconds(assets[f"{test}_time"], np.nan_to_num(assets[f"{test}_inlets"]))
    )
    return measured, coruna.response(coruna.on_seconds(run["times_s"], model_q))


def _grate_ratio(assets: coruna.Assets, run: Mapping[str, Any]) -> float:
    grate = coruna.window_mean(
        run["times_s"], run["flows_m3s"]["grate"][:, None], *coruna.STEADY_WINDOW_S
    )
    return float(grate[0]) / float(assets[f"{run['test']}_grate"][0])


def _laboratory_checks(
    assets: coruna.Assets, net: coruna.Assets, run: Mapping[str, Any], label: str
) -> list[CheckItem]:
    """The network run against the laboratory: inlets, grate and outfall (plan.md)."""
    test = str(run["test"])
    closure = coruna.measured_closure(assets, coruna.TESTS[test], run["rain_on_street_m3s"])
    share_basis = (
        f"the measured closure error of this test ({100 * closure:.1f} %) plus 5 points; "
        "fixed in the plan of effort 61 before the first run"
    )
    ratio_basis = (
        f"1 ± (the measured closure error of this test, {100 * closure:.1f} %, plus 5 %); "
        "fixed in the plan of effort 61 before the first run"
    )
    measured, model = _inlet_responses(assets, run)
    share_measured = measured.steady / measured.steady.sum()
    share_model = model.steady / model.steady.sum()
    items: list[CheckItem] = []
    for k in range(coruna.N_INLETS):
        inlet = k + 1
        items += [
            check_near(
                f"{label}/inlet{inlet}/rise_time_s",
                f"{test} inlet {inlet}: time to half of the steady rise",
                float(model.t_rise_s[k]),
                float(measured.t_rise_s[k]),
                BAND_TIME_S,
                basis=TIMING_BASIS,
                reference_name="laboratory",
                run=label,
                unit="s",
                explained=EXPLAINED_RISE.get((test, inlet)),
            ),
            check_near(
                f"{label}/inlet{inlet}/fall_time_s",
                f"{test} inlet {inlet}: time to half of the fall after the rain",
                float(model.t_fall_s[k]),
                float(measured.t_fall_s[k]),
                BAND_TIME_S,
                basis=TIMING_BASIS,
                reference_name="laboratory",
                run=label,
                unit="s",
            ),
            check_near(
                f"{label}/inlet{inlet}/share",
                f"{test} inlet {inlet}: share of the total steady inlet flow",
                float(share_model[k]),
                float(share_measured[k]),
                closure + BAND_SHARE,
                basis=share_basis,
                reference_name="laboratory",
                run=label,
                explained=EXPLAINED_SHARE.get((test, inlet)),
            ),
        ]
    rating = rating_scores(assets, run)
    outfall = outfall_scores(net, run)
    items += [
        check_near(
            f"{label}/inlets/total_flow_ratio",
            f"{test} total steady inlet flow, model over measured",
            float(rating["inlet_total_ratio"]),
            1.0,
            closure + BAND_RATIO,
            basis=ratio_basis,
            reference_name="laboratory",
            run=label,
        ),
        check_near(
            f"{label}/grate/flow_ratio",
            f"{test} steady flow through the end grate, model over measured",
            _grate_ratio(assets, run),
            1.0,
            closure + BAND_RATIO,
            basis=f"{ratio_basis}, for steady flows against this laboratory",
            reference_name="laboratory",
            run=label,
            explained=EXPLAINED_GRATE.get(test),
        ),
        check_near(
            f"{label}/outfall/steady_flow_ratio",
            f"{test} outfall steady flow above its base, model over measured",
            float(outfall["outfall_steady_ratio"]),
            1.0,
            closure + BAND_RATIO,
            basis=ratio_basis,
            reference_name="laboratory",
            run=label,
        ),
        check_near(
            f"{label}/outfall/volume_ratio",
            f"{test} outfall volume over the run above its base, model over measured",
            float(outfall["outfall_volume_ratio"]),
            1.0,
            closure + BAND_RATIO,
            basis=ratio_basis,
            reference_name="laboratory",
            run=label,
        ),
    ]
    for name, quantity in (
        ("rise_time_s", "time to half of the steady rise"),
        ("fall_time_s", "time to half of the fall after the rain"),
    ):
        key = name.removesuffix("_time_s")
        items.append(
            check_near(
                f"{label}/outfall/{name}",
                f"{test} outfall: {quantity}",
                float(outfall[f"outfall_t_{key}_model_s"]),
                float(outfall[f"outfall_t_{key}_measured_s"]),
                BAND_TIME_S,
                basis=TIMING_BASIS,
                reference_name="laboratory",
                run=label,
                unit="s",
                explained=EXPLAINED_OUTFALL.get((test, name)),
            )
        )
    for k, needed in enumerate(rating["weir_coefficient_measured"]):
        items.append(
            context(
                f"{label}/inlet{k + 1}/weir_coefficient_needed",
                f"{test} inlet {k + 1}: weir coefficient the measured flow would need",
                float(needed),
                reason=RATING_REASON,
                run=label,
                reference=float(rating["weir_coefficient_model"][k]),
                reference_name="the model's coefficient",
            )
        )
    return items


def _balance_variant_context(
    assets: coruna.Assets, net: coruna.Assets, run: Mapping[str, Any], label: str
) -> list[CheckItem]:
    """The balance run beside the laboratory, without a verdict."""
    test = str(run["test"])
    measured, model = _inlet_responses(assets, run)
    shares = model.steady / model.steady.sum() - measured.steady / measured.steady.sum()
    outfall = outfall_scores(net, run)
    rows: list[tuple[str, str, float, float]] = []
    for name, quantity, differences in (
        ("rise_time_diff_s", "time to half rise [s]", model.t_rise_s - measured.t_rise_s),
        ("fall_time_diff_s", "time to half fall [s]", model.t_fall_s - measured.t_fall_s),
        ("share_diff", "share of the inlet flow", shares),
    ):
        worst = float(differences[int(np.nanargmax(np.abs(differences)))])
        rows.append(
            (
                f"inlets/largest_{name}",
                f"inlets: {quantity}, model minus measured, largest of four",
                worst,
                0.0,
            )
        )
    rows += [
        (
            "inlets/total_flow_ratio",
            "total steady inlet flow, model over measured",
            float(rating_scores(assets, run)["inlet_total_ratio"]),
            1.0,
        ),
        (
            "grate/flow_ratio",
            "steady flow through the end grate, model over measured",
            _grate_ratio(assets, run),
            1.0,
        ),
        (
            "outfall/steady_flow_ratio",
            "outfall steady flow above its base, model over measured",
            float(outfall["outfall_steady_ratio"]),
            1.0,
        ),
        (
            "outfall/volume_ratio",
            "outfall volume over the run above its base, model over measured",
            float(outfall["outfall_volume_ratio"]),
            1.0,
        ),
        (
            "outfall/rise_time_diff_s",
            "outfall: time to half rise, model minus measured [s]",
            float(outfall["outfall_t_rise_model_s"] - outfall["outfall_t_rise_measured_s"]),
            0.0,
        ),
        (
            "outfall/fall_time_diff_s",
            "outfall: time to half fall, model minus measured [s]",
            float(outfall["outfall_t_fall_model_s"] - outfall["outfall_t_fall_measured_s"]),
            0.0,
        ),
    ]
    return [
        context(
            f"{label}/{name}",
            f"{test} {quantity}",
            value,
            reason=BALANCE_VARIANT_REASON,
            run=label,
            reference=reference,
            reference_name="laboratory",
        )
        for name, quantity, value, reference in rows
    ]


def run_checks(
    assets: coruna.Assets,
    net: coruna.Assets,
    run: Mapping[str, Any],
    *,
    repeats: int,
    repeats_identical: bool | None,
) -> list[CheckItem]:
    """Every check and context comparison of one run (module doc). No solver: a run is
    the dict ``run_case`` returns, so the list can be built from recorded series."""
    test, variant = str(run["test"]), str(run["variant"])
    label = run_label(test, variant)
    judged = variant == JUDGED_VARIANT
    residual = SINK_RESIDUAL_M3.get(test) if judged else None
    items = health_checks(
        label,
        finite=bool(run["finite"]),
        min_depth_m=float(run["h_min_m"]),
        repeats=repeats,
        repeats_identical=repeats_identical,
        # Street + network held + outfall + open out - open in - rain - lateral - clamp:
        # 0 when every volume is counted.
        volume_error=float(run["balance_residual_m3"]),
        volume_limit=BALANCE_RTOL * float(run["rain_volume_m3"]),
        volume_basis="street and network together within 1e-4 of the rain volume; fixed "
        "in the plan of effort 61 before the first run",
        volume_unit="m³",
        explained=None
        if residual is None
        else {"volume_balance": coruna.SINKS_DROP_WATER.at(residual)},
    )
    items.append(
        check_true(
            f"{label}/health/network_tally",
            "the network's tally closes at every snapshot: held = lateral + taken - returned - out",
            bool(run["tally_ok"]),
            basis="within 1e-6 of the water moved, or 1e-9 m³ when that is smaller; fixed "
            "in the plan of effort 61 before the first run",
            run=label,
            kind="health",
        )
    )
    # Gauge depths: context in every run, as in coruna.py.
    times = assets[f"{test}_time"]
    measured = coruna.response(coruna.on_seconds(times, assets[f"{test}_depth"]))
    model = coruna.response(coruna.on_seconds(run["times_s"], run["depth_m"]))
    g = np.array(coruna.GAUGES_SCORED) - 1
    for name, quantity, value, reference in (
        ("median_rise_ratio", "depth rise, model over measured, median of gauges 2 to 8",
         float(np.nanmedian((model.rise / measured.rise)[g])), 1.0),
        ("median_rise_time_diff_s", "time to half rise, model minus measured, median [s]",
         float(np.nanmedian((model.t_rise_s - measured.t_rise_s)[g])), 0.0),
        ("median_fall_time_diff_s", "time to half fall, model minus measured, median [s]",
         float(np.nanmedian((model.t_fall_s - measured.t_fall_s)[g])), 0.0),
    ):  # fmt: skip
        items.append(
            context(
                f"{label}/gauges/{name}",
                f"{test} gauges: {quantity}",
                value,
                reason=coruna.GAUGE_REASON,
                run=label,
                reference=reference,
                reference_name="laboratory",
            )
        )
    if judged:
        items += _laboratory_checks(assets, net, run, label)
    else:
        items += _balance_variant_context(assets, net, run, label)
    return items


def _save_plot(
    assets: coruna.Assets, net: coruna.Assets, runs: Sequence[dict[str, Any]], out: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt_any: Any = plt
    test = runs[0]["test"]
    times = assets[f"{test}_time"]
    fig, axes = plt_any.subplots(2, 4, figsize=(18, 8), sharex=True)
    flat = [ax for line in axes for ax in line]
    for k in range(4):
        ax = flat[k]
        ax.plot(times, 1e3 * assets[f"{test}_inlets"][:, k], "k-", lw=0.6, label="measured")
        for r in runs:
            ax.plot(r["times_s"], 1e3 * r["flows_m3s"][f"inlet{k + 1}"], label=r["variant"])
        ax.set_title(f"{test} inlet {k + 1} [L/s]")
    ax = flat[4]
    ax.plot(net[f"{test}_time"], 1e3 * net[f"{test}_outfall"], "k-", lw=0.6, label="measured")
    for r in runs:
        q = r["flows_m3s"]["network_out"] + r["flows_m3s"]["grate"]
        ax.plot(r["times_s"], 1e3 * q, label=f"{r['variant']}: network + grate")
    ax.set_title(f"{test} outfall [L/s]")
    ax = flat[5]
    roof_t, roofs = roof_inflow(net, test)
    for k in range(N_ROOFS):
        ax.plot(net[f"{test}_time"], 1e3 * net[f"{test}_roofs"][:, k], lw=0.5, color=f"C{k}")
        ax.plot(roof_t, 1e3 * roofs[:, k], "--", color=f"C{k}", label=f"roof {k + 1}")
    ax.set_title(f"{test} roofs, measured and as run [L/s]")
    ax = flat[6]
    names = runs[0]["node_names"]
    for name in INLET_MANHOLE.values():
        j = names.index(name)
        ax.plot(runs[0]["times_s"], 1e3 * runs[0]["node_depth_m"][:, j], label=name)
    ax.set_title(f"{test} manhole depth above invert [mm] ({runs[0]['variant']})")
    ax = flat[7]
    for k in range(len(INLET_MANHOLE)):
        ax.plot(runs[0]["times_s"], 1e3 * runs[0]["inlet_depth_m"][:, k], label=f"inlet {k + 1}")
    ax.set_title(f"{test} depth on the inlet cells [mm]")
    for ax in flat:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt_any.close(fig)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--asset", type=Path, default=coruna.DEFAULT_ASSET)
    parser.add_argument("--network-asset", type=Path, default=DEFAULT_ASSET)
    parser.add_argument("--build-assets", type=Path, metavar="RAW_DIR", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path(".tmp/coruna-network-bench"))
    parser.add_argument("--tests", default=",".join(TESTS))
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--repeats", type=int, default=2, help="2 or more checks repeat runs")
    parser.add_argument("--warmup", type=int, default=0, help="untimed runs before the first")
    parser.add_argument("--cfl", type=float, default=None)
    add_scheme_argument(parser)
    add_flux_argument(parser)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.build_assets is not None:
        build_assets(args.build_assets, args.network_asset)
        print(f"wrote {args.network_asset}")
        return 0
    assets = coruna.load_assets(args.asset)
    net = coruna.load_assets(args.network_asset)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    correctness: list[dict[str, Any]] = []
    performance: list[dict[str, Any]] = []
    items: list[CheckItem] = []
    tests = [t.strip() for t in args.tests.split(",") if t.strip()]
    for _ in range(max(0, args.warmup)):
        run_case(
            assets,
            net,
            tests[0],
            "network",
            args.output_dir,
            cfl=args.cfl,
            scheme=args.scheme,
            flux=args.flux,
        )
    for test in tests:
        shown: list[dict[str, Any]] = []
        for variant in [v.strip() for v in args.variants.split(",") if v.strip()]:
            repeats = max(1, args.repeats) if variant == "network" else 1
            runs = [
                run_case(
                    assets,
                    net,
                    test,
                    variant,
                    args.output_dir,
                    cfl=args.cfl,
                    scheme=args.scheme,
                    flux=args.flux,
                )
                for _ in range(repeats)
            ]
            hashes = {f"{r['hash']}:{r['network_hash']}" for r in runs}
            row = evaluate(assets, net, runs[0], len(runs))
            print(json.dumps(row), flush=True)
            correctness.append(row)
            items += run_checks(
                assets,
                net,
                runs[0],
                repeats=len(runs),
                repeats_identical=len(hashes) == 1 if len(runs) > 1 else None,
            )
            performance.append(
                {
                    "case": row["case"],
                    "cells": runs[0]["cells"],
                    "steps": runs[0]["steps"],
                    "wall_s": runs[0]["wall_s"],
                }
            )
            first = runs[0]
            np.savez_compressed(
                args.output_dir / f"{test}-{variant}.npz",
                times_s=first["times_s"],
                node_depth_m=first["node_depth_m"],
                inlet_depth_m=first["inlet_depth_m"],
                depth_m=first["depth_m"],
                **{f"q_{k}": v for k, v in cast("dict[str, Any]", first["flows_m3s"]).items()},
            )
            shown.append(first)
        _save_plot(assets, net, shown, args.output_dir / f"{test}.png")
    checks = checks_summary(BENCHMARK, items)
    summary = {
        "gates": {
            "TALLY_RTOL": TALLY_RTOL,
            "TALLY_ATOL_M3": TALLY_ATOL_M3,
            "BALANCE_RTOL": BALANCE_RTOL,
        },
        "bands": {
            "BAND_SHARE": BAND_SHARE,
            "BAND_TIME_S": BAND_TIME_S,
            "BAND_RATIO": BAND_RATIO,
            "note": "limits of the checks; share and ratio add the measured closure error",
        },
        "model": {
            "INLET_PERIMETER_M": INLET_PERIMETER_M,
            "INLET_AREA_M2": INLET_AREA_M2,
            "MANHOLE_AREA_M2": MANHOLE_AREA_M2,
            "MANNING_N": coruna.MANNING_N,
        },
        "correctness": correctness,
        "performance": performance,
        "checks": checks,
        "passed": checks["passed"],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n".join(format_checks(checks)))
    print(json.dumps({"passed": summary["passed"]}))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
