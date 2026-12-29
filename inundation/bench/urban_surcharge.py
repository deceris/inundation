"""EA Test 8B benchmark: a surcharging pipe floods an urban street through one manhole.

Runs Test 8B of the UK Environment Agency's "Benchmarking the latest generation of 2D
hydraulic modelling packages" (Néelz and Pender, 2013) from the published May-2010
dataset, on the Test 8A site and roughness with the buildings left out of the mesh. A
culvert of 1.4 m diameter, Manning's n 0.017, runs 1 340 m under the area at 2 m cover;
its inflow rises from a 1.6 m³/s baseflow to 6.28 m³/s at minute 118. Downstream of the
manhole at 467 m the pipe flattens and cannot carry the peak, so water rises through the
1 m² manhole onto the street. Free outfall, no rain, closed boundaries, dry street, 5 h.

The pipe is the drainage network of effort 49, fed through ``SimulationPhase.network_inflow_m3s``.
It first runs at the baseflow until the outfall passes it (the spin-up), then the
hydrograph starts; times are counted from the end of the spin-up.

The specification says the street does not affect the manhole's outflow. The network's
exchange is two-way: once the hollow over the manhole holds water, the manhole stands at
the street's level. The run is two-way; the depth over the manhole's cell is reported as
the size of that deviation.

The dataset carries no licence that lets the repo hold it; ``just benchmark-data
ea-test8`` downloads it.

Checks (``run_checks``; the rule is docs/implementation/72-checks-and-explanations/plan.md).
Every check passes or fails and a failed one fails the benchmark, at each order:

- health: the street's and the network's balance within 1e-6, the pipe's inflow against
  the table, a dry street and a steady baseflow at the end of the spin-up, depth finite
  and not negative, bit-identical repeat runs when more than one was made;
- the manhole's volume and peak discharge and the levels and the speed at points 1 to 3
  inside the spread of the packages (``Test8Benvelope.csv``). At first order the volume
  and the peak discharge are below every package; the check fails with its explanation,
  the two-way manhole.

Shown as context, with the reason in the code: the start, the peak time and the end of
the manhole's outflow (the report gives them in sentences only), and the one-way
reference run, which is no result of the model.

Run::

    .venv/bin/python -m inundation.bench.urban_surcharge
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from inundation.bench.common import (
    Band,
    Explanation,
    add_flux_argument,
    band_check,
    band_comparison,
    band_context,
    band_rows,
    check_limit,
    check_range,
    check_true,
    checks_summary,
    comparison_verdict,
    format_band_rows,
    format_checks,
    health_checks,
    load_bands,
    parse_schemes,
    second_order,
)
from inundation.bench.external_data import MissingDataError
from inundation.bench.urban_rain_source import (
    DEM_FILENAME,
    ENVELOPE_DIR,
    MANNING_ROAD,
    OUTPUT_INTERVAL_S,
    PHASE_S,
    POINTS_FILENAME,
    ROAD_FILENAME,
    T_END_S,
    Case,
    build_case,
    dataset_folder,
    envelope_values,
    grid_cell_of,
    load_table,
    point_series,
    repeat_rows,
    run_workflow,
    save_maps,
    save_series,
)
from inundation.network import (
    NETWORK_VOLUME_COLUMNS,
    NetworkTable,
    initial_state,
    network_dt_bound,
    network_step,
)
from inundation.workflow import SimulationPhase

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from inundation.bench.common import CheckItem

BENCHMARK = "urban_surcharge"
FOLDER_8B = "Test8B dataset 2010"
BUILDINGS_FILENAME = "Test8Buildings.asc"
PIPE_INFLOW_FILENAME = "Test8B-pipe-inflow.csv"

# Test8BPipeGeometry.xls (not machine-read: no reader for the old Excel format is a
# dependency). Ground is uniformly 2 m above the invert.
PIPE_CHAINAGE_M = (0.0, 467.0, 571.0, 677.0, 877.0, 991.0, 1145.0, 1340.0)
PIPE_INVERT_M = (39.17, 29.46, 27.70, 26.37, 25.70, 24.64, 24.29, 23.49)
PIPE_DIAMETER_M = 1.4
PIPE_MANNING_N = 0.017
COVER_M = 2.0
MANHOLE_NODE = 1  # the node at 467 m
MANHOLE_AREA_M2 = 1.0
MANHOLE_XY = (264896.0, 664747.0)
# The other nodes have no opening: their rims stand this far above the invert.
SEALED_RIM_M = 100.0
# The specification calls the pipe's course irrelevant: the sealed nodes sit on cells
# along a line west of the manhole, this many metres of map per metre of pipe, and the
# top node just east of it.
COURSE_SCALE = 0.6
TOP_NODE_OFFSET_M = 30.0
BASEFLOW_M3S = 1.6

# The baseflow runs this long before t = 0; the outfall must pass it to within this
# share over the spin-up's last LAST_S.
SPINUP_S = 3600.0
SPINUP_STEADY_REL = 0.01
SPINUP_LAST_S = 600.0
GATE_VOLUME_REL = 1e-6
# The step while the street is dry is dt_init (the spin-up, and the 80 minutes before the
# manhole overflows); the network's own bound shortens it where the pipe needs. The 8A
# default of 0.01 s took 540 000 steps for 90 dry minutes.
DT_INIT_S = 0.5

# The bands, fixed before the first run (docs/implementation/58-ea-test8/plan.md).
ENVELOPE_8B_FILENAME = "Test8Benvelope.csv"
# Outflow has started or ended when the manhole passes this discharge.
FLOWING_M3S = 0.01


@dataclass(frozen=True)
class PipeNode:
    node: int
    kind: str  # "manhole" or "outfall"
    x: float
    y: float
    invert: float
    rim: float
    area_m2: float


def nearest_open_centre(case: Case, xy: tuple[float, float]) -> tuple[float, float]:
    """The centre of the modelled cell nearest a point."""
    rows, cols = np.nonzero(case.open_cells)
    cx = case.x0_m + (cols + 0.5) * case.dx_m
    cy = case.y0_m + (rows + 0.5) * case.dx_m
    k = int(np.argmin((cx - xy[0]) ** 2 + (cy - xy[1]) ** 2))
    return float(cx[k]), float(cy[k])


def pipe_nodes(case: Case) -> list[PipeNode]:
    """The spreadsheet's nodes on cells: the manhole on the cell holding the published
    point, the others sealed on cells along a line, the last a free outfall."""
    row, col = grid_cell_of(np.array([MANHOLE_XY]), case.x0_m, case.y0_m, case.dx_m)[0]
    if not case.open_cells[row, col]:
        raise ValueError("the manhole falls on a cell that is not modelled")
    manhole_centre = (
        case.x0_m + (col + 0.5) * case.dx_m,
        case.y0_m + (row + 0.5) * case.dx_m,
    )
    at = PIPE_CHAINAGE_M[MANHOLE_NODE]
    nodes: list[PipeNode] = []
    last = len(PIPE_CHAINAGE_M) - 1
    for k, (chainage, invert) in enumerate(zip(PIPE_CHAINAGE_M, PIPE_INVERT_M, strict=True)):
        if k == MANHOLE_NODE:
            x, y = manhole_centre
            rim, area = invert + COVER_M, MANHOLE_AREA_M2
        else:
            along = TOP_NODE_OFFSET_M if chainage < at else -COURSE_SCALE * (chainage - at)
            x, y = nearest_open_centre(case, (MANHOLE_XY[0] + along, MANHOLE_XY[1]))
            rim, area = invert + SEALED_RIM_M, MANHOLE_AREA_M2
        kind = "outfall" if k == last else "manhole"
        nodes.append(PipeNode(k, kind, x, y, invert, rim, area))
    return nodes


def write_network(nodes: Sequence[PipeNode], folder: Path, name: str) -> Path:
    """The nodes and conduits files; returns the nodes file."""
    folder.mkdir(parents=True, exist_ok=True)
    node_lines = ["node,kind,x,y,invert,rim,area_m2,outfall"]
    for n in nodes:
        rim = "" if n.kind == "outfall" else f"{n.rim:.4f}"
        outfall = "free" if n.kind == "outfall" else ""
        node_lines.append(
            f"{n.node},{n.kind},{n.x:.3f},{n.y:.3f},{n.invert:.4f},{rim},{n.area_m2},{outfall}"
        )
    conduit_lines = ["conduit,from_node,to_node,length_m,shape,diameter_m,manning_n"]
    for k in range(len(nodes) - 1):
        length = PIPE_CHAINAGE_M[k + 1] - PIPE_CHAINAGE_M[k]
        conduit_lines.append(
            f"{k + 1},{nodes[k].node},{nodes[k + 1].node},{length},circular,"
            f"{PIPE_DIAMETER_M},{PIPE_MANNING_N}"
        )
    nodes_path = folder / f"{name}.nodes.csv"
    nodes_path.write_text("\n".join(node_lines) + "\n")
    (folder / f"{name}.conduits.csv").write_text("\n".join(conduit_lines) + "\n")
    return nodes_path


def schedule_8b(
    inflow: tuple[NDArray[np.float64], NDArray[np.float64]], t_end_s: float
) -> list[tuple[float, float]]:
    """(duration, discharge) phases: the spin-up at the baseflow, then 60 s phases at
    mid-phase values of the table, runs of equal values merged into one phase."""
    times, flow = inflow
    phases: list[tuple[float, float]] = [(SPINUP_S, BASEFLOW_M3S)]
    count = int(np.floor(t_end_s / PHASE_S))
    for k in range(count):
        q = float(np.interp((k + 0.5) * PHASE_S, times, flow))
        if len(phases) > 1 and phases[-1][1] == q:
            phases[-1] = (phases[-1][0] + PHASE_S, q)
        else:
            phases.append((PHASE_S, q))
    rest = t_end_s - count * PHASE_S
    if rest > 0.0:
        phases.append((rest, float(np.interp(t_end_s, times, flow))))
    return phases


def manhole_discharge(
    times_s: NDArray[np.float64], returned_m3: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Mean discharge onto the street over each output interval, at the interval's end.

    A phase's last output and the next phase's first can share a time; only the last of
    outputs at one time is kept."""
    keep = np.append(np.diff(times_s) > 0.0, True)
    times, returned = times_s[keep], returned_m3[keep]
    return times[1:], np.diff(returned) / np.diff(times)


def crossing_min(times_s: NDArray[np.float64], q: NDArray[np.float64], *, last: bool) -> float:
    above = np.flatnonzero(q >= FLOWING_M3S)
    if not above.size:
        return float("nan")
    return float(times_s[above[-1] if last else above[0]] / 60.0)


def one_way_reference(
    table: NetworkTable, schedule: Sequence[tuple[float, float]], *, spinup_s: float = SPINUP_S
) -> dict[str, Any]:
    """The specification's one-way manhole: the same pipe and phases in the float64
    reference with no street, so water above the manhole's rim leaves it whatever the
    street holds. Returns the manhole series in the shape run_8b gives them."""
    top = int(np.flatnonzero(table.node == 0)[0])
    manhole = int(np.flatnonzero(table.node == MANHOLE_NODE)[0])
    state = initial_state(table)
    t, flooded, next_output = 0.0, 0.0, 0.0
    times: list[float] = []
    returned: list[float] = []
    for duration, q in schedule:
        lateral = np.zeros(table.n_nodes)
        lateral[top] = q
        end = t + duration
        while t < end - 1e-9:
            if t >= next_output - 1e-9:
                times.append(t)
                returned.append(flooded)
                next_output += OUTPUT_INTERVAL_S
            step = min(DT_INIT_S, network_dt_bound(table, state), end - t, next_output - t)
            state, volumes = network_step(table, state, step, lateral)
            flooded += float(volumes.flooded[manhole])
            t += step
    times.append(t)
    returned.append(flooded)
    times_s = np.asarray(times) - spinup_s
    returned_m3 = np.asarray(returned)
    start = int(np.argmin(np.abs(times_s)))
    q_times, q_m3s = manhole_discharge(times_s[start:], returned_m3[start:] - returned_m3[start])
    return {
        "scheme": "one-way reference",
        "manhole_times_s": q_times,
        "manhole_q_m3s": q_m3s,
        "manhole_volume_m3": float(returned_m3[-1] - returned_m3[start]),
        "returned_before_start_m3": float(returned_m3[start]),
    }


def run_8b(
    case: Case,
    dataset_dir: Path,
    work_dir: Path,
    *,
    t_end_s: float,
    cfl: float | None,
    scheme: str,
    flux: str,
) -> dict[str, Any]:
    name = f"test8b-{case.bed.shape[1]}x{case.bed.shape[0]}"
    nodes = pipe_nodes(case)
    nodes_path = write_network(nodes, work_dir, name)
    schedule = schedule_8b(load_table(dataset_dir / PIPE_INFLOW_FILENAME), t_end_s)
    phases = [
        SimulationPhase(duration, [], network_inflow_m3s={nodes[0].node: q})
        for duration, q in schedule
    ]
    workflow, result, cells, wall_s = run_workflow(
        case,
        work_dir,
        phases,
        name=name,
        cfl=cfl,
        scheme=scheme,
        flux=flux,
        network_source=nodes_path,
        dt_init=DT_INIT_S,
    )
    volumes = result.network_volumes_m3
    if volumes is None or workflow.geom is None:
        raise RuntimeError("the run returned no network volumes")
    run = point_series(workflow, result, cells)
    columns = {column: k for k, column in enumerate(NETWORK_VOLUME_COLUMNS)}
    # A phase's last output and the next phase's first can share a time: keep the last.
    once = np.append(np.diff(run["times_s"]) > 0.0, True)
    for key in ("times_s", "depth_m", "level_m", "speed_ms"):
        run[key] = run[key][once]
    volumes = volumes[once]
    snapshots = [snap for snap, kept in zip(result.snapshots, once, strict=True) if kept]
    snap_times = [t for t, kept in zip(result.snap_times, once, strict=True) if kept]
    times_all = run["times_s"]
    after = times_all >= SPINUP_S - 1e-9
    start = int(np.flatnonzero(after)[0])
    if times_all[start] != SPINUP_S:
        raise RuntimeError(f"no output at the end of the spin-up ({SPINUP_S} s)")
    # The outfall's mean flow over the spin-up's last minutes.
    before = int(np.flatnonzero(times_all <= SPINUP_S - SPINUP_LAST_S + 1e-9)[-1])
    spinup_out = float(
        (volumes[start, columns["outfall"]] - volumes[before, columns["outfall"]])
        / (times_all[start] - times_all[before])
    )
    manhole_cell = int(workflow.network.cell[MANHOLE_NODE])
    manhole_depth = np.array([snap[manhole_cell] for snap in snapshots], dtype=np.float64)
    bed = float(np.asarray(workflow.geom.zb, dtype=np.float64)[manhole_cell])
    rim = float(workflow.network.rim[MANHOLE_NODE])
    # The series from t = 0, the end of the spin-up.
    for key in ("depth_m", "level_m", "speed_ms"):
        run[key] = run[key][start:]
    run["times_s"] = times_all[start:] - SPINUP_S
    returned = volumes[start:, columns["returned"]] - volumes[start, columns["returned"]]
    q_times, q = manhole_discharge(run["times_s"], returned)
    held, lateral, taken, ret, out = (volumes[-1, columns[c]] for c in NETWORK_VOLUME_COLUMNS)
    run.update(
        scheme=scheme,
        wall_s=wall_s,
        manhole_times_s=q_times,
        manhole_q_m3s=q,
        manhole_volume_m3=float(returned[-1]),
        returned_before_start_m3=float(volumes[start, columns["returned"]]),
        returned_total_m3=float(ret),
        network_held_m3=float(held),
        network_inflow_m3=float(lateral),
        network_taken_m3=float(taken),
        network_outfall_m3=float(out),
        expected_inflow_m3=float(sum(d * q for d, q in schedule)),
        spinup_outfall_m3s=spinup_out,
        manhole_bed_m=bed,
        manhole_rim_m=rim,
        manhole_street_level_m=bed + manhole_depth[start:],
        manhole_peak_depth_m=float(result.network_peak_depth_m[MANHOLE_NODE])
        if result.network_peak_depth_m is not None
        else float("nan"),
        node_peak_depth_m=[]
        if result.network_peak_depth_m is None
        else [float(d) for d in result.network_peak_depth_m],
        network_table=workflow.network,
        schedule=schedule,
        workflow=workflow,
        snapshots=snapshots[start:],
        snap_times=[t - SPINUP_S for t in snap_times[start:]],
    )
    return run


def manhole_value(run: dict[str, Any], quantity: str) -> float:
    """A manhole quantity a band names: the volume is the network's own returned volume,
    the rest come from the 30 s discharge series."""
    times, q = run["manhole_times_s"], run["manhole_q_m3s"]
    if quantity == "volume_m3":
        return float(run["manhole_volume_m3"])
    if quantity == "peak_discharge_m3s":
        return float(q.max())
    if quantity == "peak_discharge_time_s":
        return float(times[int(np.argmax(q))])
    if quantity in ("outflow_start_s", "outflow_end_s"):
        return 60.0 * crossing_min(times, q, last=quantity == "outflow_end_s")
    raise ValueError(f"no manhole quantity {quantity}")


def report_values(run: Mapping[str, Any], bands: Sequence[Band]) -> list[float]:
    """The run's value for each band, in the bands' order: the manhole's from its
    discharge series, a point's from its level and speed."""
    points = [band for band in bands if band.point != "manhole"]
    at_points = iter(envelope_values(run, points))
    return [
        manhole_value(dict(run), band.quantity) if band.point == "manhole" else next(at_points)
        for band in bands
    ]


def manhole_values(run: dict[str, Any], bands: Sequence[Band]) -> list[float]:
    """The manhole's value for each of its bands: all a run without a street has."""
    return [manhole_value(run, band.quantity) for band in bands if band.point == "manhole"]


# ── Checks ──────────────────────────────────────────────────────────────────

ONE_WAY_RUN = "one_way_reference"
# The value is the volume the manhole put on the street [m³] in the first-order run.
TWO_WAY_MANHOLE = Explanation(
    what="At first order the manhole puts 4 929 m³ on the street at up to 1.99 m³/s, below "
    "every package (4 954 m³ and 2.0 m³/s at the least).",
    why="The model's manhole exchanges water both ways and the test specifies a manhole "
    "that the street does not affect: while the manhole flows, the street stands up to "
    "0.98 m over its rim and holds the outflow back. The same pipe run one-way, without a "
    "street, spills 5 904 m³ at up to 2.28 m³/s, 975 m³ more. The solver has no one-way "
    "exchange. Second order gives 4 974 m³ and 2.02 m³/s, just inside.",
    documented_in="docs/implementation/58-ea-test8/results.md#two-way-deviation-report-only",
    value_when_written=4929.05,
    written_on="2026-12-28",
    tolerance=5.0,  # a fifth of the 25 m³ by which the run is below the packages
)
# (scheme, quantity) of a manhole band whose failure is explained.
EXPLAINED_MANHOLE: dict[tuple[str, str], Explanation] = {
    ("fv1_heun", "volume_m3"): TWO_WAY_MANHOLE,
    # peak discharge [m³/s], 0.009 below the packages
    ("fv1_heun", "peak_discharge_m3s"): TWO_WAY_MANHOLE.at(1.9915, tolerance=0.002),
}
TIMING_QUANTITIES = ("outflow_start_s", "peak_discharge_time_s", "outflow_end_s")
TIMING_REASON = (
    "the report gives the times of the manhole's outflow in sentences only (a start "
    "between 80 and 88 min, a peak at about 120 min, an end at about 155 min), two of "
    "them as one value without a spread, and the harness reads them on 30 s outputs with "
    "a threshold of its own (0.01 m³/s); the volume and the peak discharge are the checks"
)
ONE_WAY_REASON = (
    "the one-way reference is the pipe alone in the float64 network without a street, run "
    "to size the two-way deviation; it is not a result of the model, and it is shown "
    "beside the packages for that purpose only"
)


def run_checks(
    scheme: str,
    run_row: Mapping[str, Any],
    bands: Sequence[Band],
    values: Sequence[float],
    *,
    repeats: int,
    repeats_identical: bool | None,
) -> list[CheckItem]:
    """Every check and context comparison of one run of the model. No solver.

    ``run_row`` is the "run" row of ``evaluate_8b``, ``values`` the run's value for each
    band (``report_values``).
    """
    items = health_checks(
        scheme,
        finite=bool(run_row["finite"]),
        min_depth_m=float(run_row["min_depth_m"]),
        repeats=repeats,
        repeats_identical=repeats_identical,
        volume_error=float(run_row["street_volume_balance_rel"]),
        volume_limit=GATE_VOLUME_REL,
        volume_basis="1e-6 of the volume the manhole returned, the limit of effort 58: the "
        "street starts dry with closed boundaries, so it holds what the manhole gave it",
    )
    expected = float(run_row["network_inflow_expected_m3"])
    items += [
        check_limit(
            f"{scheme}/health/network_balance",
            "the pipe's balance: inflow + taken - held - outfall - returned, over the inflow",
            abs(float(run_row["network_volume_balance_rel"])),
            GATE_VOLUME_REL,
            basis="1e-6 of the inflow, the limit of effort 58: the network counts every "
            "volume it moves",
            run=scheme,
            kind="health",
        ),
        check_range(
            f"{scheme}/network_inflow_m3",
            "volume that entered the pipe",
            float(run_row["network_inflow_m3"]),
            expected * (1.0 - 1e-6),
            expected * (1.0 + 1e-6),
            basis="the volume under the published inflow table with the spin-up, to 1e-6: "
            "the 60 s phases at mid-phase values hold it exactly",
            run=scheme,
            unit="m³",
            reference=expected,
            reference_name="Test8B-pipe-inflow.csv",
            kind="health",
        ),
        check_limit(
            f"{scheme}/spinup/street_volume_m3",
            "water the manhole put on the street during the spin-up",
            float(run_row["returned_before_start_m3"]),
            0.0,
            basis="the specification starts with a dry street: the baseflow of 1.6 m³/s "
            "stays in the pipe",
            run=scheme,
            unit="m³",
            kind="health",
        ),
        check_range(
            f"{scheme}/spinup/outfall_m3s",
            "outfall discharge over the last 600 s of the spin-up",
            float(run_row["spinup_outfall_m3s"]),
            BASEFLOW_M3S * (1.0 - SPINUP_STEADY_REL),
            BASEFLOW_M3S * (1.0 + SPINUP_STEADY_REL),
            basis="within 1 % of the baseflow of 1.6 m³/s (plan of effort 58): the pipe is "
            "steady before the hydrograph starts",
            run=scheme,
            unit="m³/s",
            reference=BASEFLOW_M3S,
            reference_name="baseflow",
            kind="health",
        ),
    ]
    for band, value in zip(bands, values, strict=True):
        if band.quantity in TIMING_QUANTITIES:
            items.append(band_context(band, value, reason=TIMING_REASON, run=scheme))
            continue
        items.append(
            band_check(
                band,
                value,
                run=scheme,
                basis=f"{band.figure} ({band.page}): the spread of the nine packages that "
                "ran the test, as read in the survey and used as it stands (uncertainty "
                "0); fixed on 2026-12-22 in the plan of effort 58, before the first run",
                explained=EXPLAINED_MANHOLE.get((scheme, band.quantity))
                if band.point == "manhole"
                else None,
            )
        )
    return items


def one_way_checks(bands: Sequence[Band], values: Sequence[float]) -> list[CheckItem]:
    """The one-way reference run: context as a whole, and its own health.

    ``values`` are its manhole values (``manhole_values``), for the manhole's bands. The
    run has no street, so its health is that its values are finite.
    """
    manhole = [band for band in bands if band.point == "manhole"]
    items: list[CheckItem] = [
        check_true(
            f"{ONE_WAY_RUN}/health/finite",
            "every manhole value of the one-way reference is finite",
            bool(np.isfinite(np.asarray(values, dtype=np.float64)).all()),
            basis="a run that is not finite shows nothing",
            run=ONE_WAY_RUN,
            kind="health",
        )
    ]
    items += [
        band_context(band, value, reason=ONE_WAY_REASON, run=ONE_WAY_RUN)
        for band, value in zip(manhole, values, strict=True)
    ]
    return items


def two_way_deviation(run: dict[str, Any]) -> dict[str, Any]:
    """How far the street stood over the manhole's rim while the manhole flowed: the head
    the two-way exchange puts on the outflow, which the specification leaves out."""
    flowing = run["manhole_q_m3s"] >= FLOWING_M3S
    over_rim = run["manhole_street_level_m"][1:] - run["manhole_rim_m"]
    return {
        "street_over_rim_max_m": float(over_rim[flowing].max()) if flowing.any() else 0.0,
        "rim_m": run["manhole_rim_m"],
        "cell_bed_m": run["manhole_bed_m"],
        "note": "specification: the street does not affect the manhole; run: two-way",
    }


def evaluate_8b(run: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per point for the record and a "run" row with the balances and the health
    numbers. No verdicts: those are in the checks."""
    rows: list[dict[str, Any]] = []
    for k in range(run["depth_m"].shape[1]):
        rows.append(
            {
                "case": f"point {k + 1}",
                "bed_m": float(run["point_bed_m"][k]),
                "peak_level_m": float(run["level_m"][:, k].max()),
                "peak_depth_m": float(run["depth_m"][:, k].max()),
                "peak_speed_ms": float(run["speed_ms"][:, k].max()),
                "final_level_m": float(run["level_m"][-1, k]),
            }
        )
    returned = run["returned_total_m3"]
    inflow = run["network_inflow_m3"]
    network_gap = (
        inflow
        + run["network_taken_m3"]
        - run["network_held_m3"]
        - run["network_outfall_m3"]
        - returned
    )
    rows.append(
        {
            "case": "run",
            "cells": run["cells"],
            "area_km2": run["area_km2"],
            "street_volume_final_m3": run["volume_final_m3"],
            "manhole_returned_m3": returned,
            "street_volume_balance_rel": (run["volume_final_m3"] - returned) / max(returned, 1e-12),
            "network_inflow_m3": inflow,
            "network_inflow_expected_m3": run["expected_inflow_m3"],
            "network_outfall_m3": run["network_outfall_m3"],
            "network_held_m3": run["network_held_m3"],
            "network_volume_balance_rel": network_gap / inflow,
            "returned_before_start_m3": run["returned_before_start_m3"],
            "spinup_outfall_m3s": run["spinup_outfall_m3s"],
            "manhole_peak_depth_m": run["manhole_peak_depth_m"],
            "node_peak_depth_m": run.get("node_peak_depth_m", []),
            "clamp_m3": run["clamp_m3"],
            "min_depth_m": run["h_min_m"],
            "finite": run["finite"],
        }
    )
    return rows


def save_manhole(
    runs: Sequence[dict[str, Any]],
    bands: Sequence[Band],
    out_dir: Path,
    *,
    one_way: dict[str, Any] | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt_any: Any = plt
    fig, (top, bottom) = plt_any.subplots(2, 1, figsize=(10, 7), sharex=True)
    for run in runs:
        top.plot(run["manhole_times_s"] / 60.0, run["manhole_q_m3s"], label=run["scheme"])
        bottom.plot(
            run["times_s"] / 60.0,
            run["manhole_street_level_m"] - run["manhole_rim_m"],
            label=run["scheme"],
        )
    if one_way is not None:
        top.plot(
            one_way["manhole_times_s"] / 60.0,
            one_way["manhole_q_m3s"],
            color="0.3",
            linestyle="--",
            label="one-way (float64 pipe, no street)",
        )
    by_quantity = {band.quantity: band for band in bands if band.point == "manhole"}
    if "peak_discharge_m3s" in by_quantity:
        peak = by_quantity["peak_discharge_m3s"]
        top.axhspan(peak.low, peak.high, color="0.6", alpha=0.3, label="package peaks")
    if "outflow_start_s" in by_quantity:
        start = by_quantity["outflow_start_s"]
        top.axvspan(start.low / 60, start.high / 60, color="0.8", alpha=0.4, label="package starts")
    top.set_ylabel("Manhole discharge [m³/s]")
    top.set_title("EA Test 8B, manhole")
    top.grid(alpha=0.25)
    top.legend(fontsize=8)
    bottom.set_ylabel("Street over the rim [m]")
    bottom.set_xlabel("Time [min]")
    bottom.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "test8b-manhole.png", dpi=110)
    plt_any.close(fig)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path(".tmp/urban-surcharge-bench"))
    parser.add_argument("--t-end", type=float, default=T_END_S)
    parser.add_argument("--repeats", type=int, default=2, help="2 or more checks repeat runs")
    parser.add_argument("--warmup", type=int, default=0, help="untimed runs before the first")
    parser.add_argument("--cfl", type=float, default=None)
    parser.add_argument("--schemes", default="fv1_heun,muscl_heun")
    add_flux_argument(parser)
    parser.add_argument("--gif", action="store_true", help="depth animation")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    schemes = parse_schemes(args.schemes)
    second = second_order(schemes)
    try:
        dataset_dir = dataset_folder(FOLDER_8B, args.dataset_dir)
    except MissingDataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    case = build_case(
        dataset_dir / DEM_FILENAME,
        dataset_dir / ROAD_FILENAME,
        dataset_dir / POINTS_FILENAME,
        buildings_path=dataset_dir / BUILDINGS_FILENAME,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    correctness: list[dict[str, Any]] = []
    performance: list[dict[str, Any]] = []
    bands = load_bands(ENVELOPE_DIR / ENVELOPE_8B_FILENAME)
    items: list[CheckItem] = []
    deviation: dict[str, dict[str, Any]] = {}
    shown: list[dict[str, Any]] = []
    for scheme in schemes:
        runs: list[dict[str, Any]] = []
        warmup = max(0, args.warmup)
        for k in range(warmup + max(1, args.repeats)):
            run = run_8b(
                case,
                dataset_dir,
                args.output_dir,
                t_end_s=args.t_end,
                cfl=args.cfl,
                scheme=scheme,
                flux=args.flux,
            )
            if k < warmup:
                continue
            if k == warmup:
                save_maps(run, args.output_dir, prefix="test8b", title="EA Test 8B", gif=args.gif)
            run["snapshots"], run["snap_times"], run["workflow"] = [], [], None
            runs.append(run)
        first = runs[0]
        rows = evaluate_8b(first)
        repeat, identical = repeat_rows(runs)
        items += run_checks(
            scheme,
            rows[-1],
            bands,
            report_values(first, bands),
            repeats=len(runs),
            repeats_identical=identical if len(runs) > 1 else None,
        )
        rows.append(repeat)
        for row in rows:
            row["case"] = f"{scheme}: {row['case']}"
        correctness += rows
        deviation[scheme] = two_way_deviation(first)
        performance.append(
            {
                "case": scheme,
                "solver_impl": "gpu_resident_batch",
                "cells": first["cells"],
                "steps": first["steps"],
                "wall_s": first["wall_s"],
            }
        )
        shown.append(first)
    one_way = one_way_reference(shown[0]["network_table"], shown[0]["schedule"])
    items += one_way_checks(bands, manhole_values(one_way, bands))
    for scheme, run in zip(deviation, shown, strict=True):
        deviation[scheme]["one_way_volume_m3"] = one_way["manhole_volume_m3"]
        deviation[scheme]["volume_minus_one_way_m3"] = (
            run["manhole_volume_m3"] - one_way["manhole_volume_m3"]
        )
    save_series(shown, args.output_dir, prefix="test8b", title="Test 8B", bands=bands)
    save_manhole(shown, bands, args.output_dir, one_way=one_way)
    envelope = band_rows(items)
    compared = (
        band_comparison(
            [row for row in envelope if row["run"] == "fv1_heun"],
            [row for row in envelope if row["run"] == second],
        )
        if {"fv1_heun", second} <= {str(row["run"]) for row in envelope}
        else []
    )
    checks = checks_summary(BENCHMARK, items)
    summary = {
        "setup": {
            "cells": case.cell_count,
            "area_m2": case.area_m2,
            "road_cells": int((case.manning[case.open_cells] == MANNING_ROAD).sum()),
            "spinup_s": SPINUP_S,
            "output_interval_s": OUTPUT_INTERVAL_S,
            "nodes": [vars(n) for n in pipe_nodes(case)],
        },
        "correctness": correctness,
        "performance": performance,
        "comparison": [*compared, comparison_verdict(compared)] if compared else [],
        "two_way_deviation": deviation,
        "manhole_series": {
            run["scheme"]: {
                "t_min": (run["manhole_times_s"] / 60.0).tolist(),
                "q_m3s": run["manhole_q_m3s"].tolist(),
            }
            for run in [*shown, one_way]
        },
        "checks": checks,
        "passed": checks["passed"],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    shown_keys = ("setup", "correctness", "performance", "two_way_deviation")
    print(json.dumps({k: summary[k] for k in shown_keys}, indent=2))
    for line in format_band_rows(envelope):
        print(line)
    print("\n".join(format_checks(checks)))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
