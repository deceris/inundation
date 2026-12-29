"""Drainage network stress cases: SWMM's QA challenge networks and mixed flow in the slot.

The float64 reference of the drainage network (``inundation/network.py``, effort 49) on
cases its own SWMM tests do not cover. Design, sources and the bands fixed before the first
run: ``docs/implementation/64-network-stress/plan.md``.

- ``qa``: the five challenge networks of the SWMM 5 QA report (Rossman 2006, section 5):
  TEST1 flat, TEST2 constriction, TEST3 drop, TEST4 inverted siphon, TEST5 offsets. The
  published inputs (``just benchmark-data swmm-qa``) are read into the network and run
  against SWMM 5.3 (EPA's ``epaswmm``, optional) with its options set to the network's
  equations, against SWMM 5.3 as published, and against the SWMM 4.4h results in the
  same zip. Depth and flow errors per node and conduit, and how much each series swings.
- ``kerger``: Kerger et al. (2011) section 4.3, two pressurisation bores in a closed
  square pipe meeting in a water hammer, against its exact Rankine-Hugoniot solution
  recomputed for the network's slot; and, as a diagnostic, with the slot of the paper's
  celerity.
- ``trajkovic``: Trajkovic et al. (1999) Type A, a sloping 0.1 m pipe filling after its
  downstream gate shuts, against the laboratory pressure heads digitised by Hodges (2020).

Checks (the rule is docs/implementation/72-checks-and-explanations/plan.md). Every check
passes or fails and a failed one fails the benchmark; the written explanation of a known
failure stands beside its check in the code and does not change the verdict.

- Every run: finite, no negative depth, the network's volume closes to 1e-10 of the
  inflow, and bit-identical repeat runs when more than one was made (``qa``).
- ``qa``, with a SWMM interpreter: flow and depth against SWMM 5.3 with matched options,
  in the bands of the plan. Without an interpreter the comparison is listed as not
  checked, with the reason; without the inputs the networks are listed as not run.
- ``kerger``, the two planned runs (the network's slot, conduits of 0.5 and 0.25 m): bore
  position, plateau, water hammer and profile error against the exact solution. All fail:
  the constant slot does not carry a pressurisation bore (explained).
- ``trajkovic``, Figure 3 (slope 0.027, conduits of 0.1 and 0.05 m): arrival, time to the
  crown, head at 29.5 s and RMS against the laboratory heads. 15 of 16 fail (explained).

Shown as context, each with its reason in the code: the diagnostic runs (the paper's slot,
manhole shafts, 5 m conduits, the workflow's lengthening), Trajkovic's Figure 4 (its slope
and inflow are not in the source), SWMM as published and SWMM 4.4h, and two numbers the
plan fixed no limit for (the largest head, the steady outflow before the gate shuts).

Run::

    .venv/bin/python -m inundation.bench.network_stress
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from inundation import network as network_module
from inundation.bench.common import (
    Check,
    CheckItem,
    Explanation,
    NotChecked,
    add_flux_argument,
    add_scheme_argument,
    check_limit,
    check_near,
    check_range,
    check_true,
    checks_summary,
    context,
    format_checks,
    health_checks,
)
from inundation.bench.external_data import MissingDataError, require
from inundation.links import SHAPE_BOX, SHAPE_CIRCULAR
from inundation.network import (
    NODE_MANHOLE,
    NODE_OUTFALL,
    OUTFALL_FREE,
    OUTFALL_STAGE,
    NetworkState,
    NetworkTable,
    initial_state,
    lengthened,
    network_dt_bound,
    network_step,
)
from inundation.tuning import (
    GRAVITY_G,
    NETWORK_LENGTHEN_STEP_S,
    NETWORK_NODE_AREA_M2,
    NETWORK_SLOT_FRACTION,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from numpy.typing import NDArray

PLAN = "64-network-stress/plan.md"
BENCHMARK = "network_stress"
REPO = Path(__file__).resolve().parents[2]
ASSET_DIR = REPO / "benchmark_assets" / "network_stress"
F64 = np.float64

# ── Limits of the checks (plan.md; fixed before the first run) ────────────────

# The reference's volume closes to this share of its inflow.
CLOSURE_RTOL = 1e-10
QA_WORST = 0.10
QA_PEAK = 0.05
QA_SWING_RATIO = 1.5
KERGER_FRONT_M = 1.0
KERGER_PLATEAU_REL = 0.05
KERGER_HAMMER_REL = 0.10
KERGER_L1_M = 0.10
TRAJ_ARRIVAL_S = 1.0
TRAJ_CROWN_S = 2.0
TRAJ_HEAD_M = 0.02
TRAJ_RMS_M = 0.015

# ``spikes`` is a diagnostic, not run unless asked.
PARTS = ("qa", "kerger", "trajkovic")
EXTRA_PARTS = ("spikes",)

# ── SWMM QA challenge networks ────────────────────────────────────────────────

QA_KEY = "swmm-qa"
QA_ZIP = "epaswmm5_qa.zip"
QA_CASES = ("test1", "test2", "test3", "test4", "test5")
QA_WHAT = {
    "test1": "flat run",
    "test2": "constriction",
    "test3": "drop",
    "test4": "inverted siphon",
    "test5": "inlet offsets",
}
FT = 0.3048
CFS = FT**3
# The network's own step limit for the reference, as effort 49's SWMM tests use.
QA_DT_MAX_S = 1.0
# SWMM's options set to the network's equations (effort 49's SWMM tests, ``_network.py``).
MATCHED_OPTIONS = {
    "ROUTING_STEP": "0.5",
    "VARIABLE_STEP": "0",
    "LENGTHENING_STEP": "0",
    "MIN_SURFAREA": f"{NETWORK_NODE_AREA_M2 / FT**2:.6f}",
    "INERTIAL_DAMPING": "PARTIAL",
    "NORMAL_FLOW_LIMITED": "BOTH",
    "SURCHARGE_METHOD": "SLOT",
    "ALLOW_PONDING": "NO",
    "SKIP_STEADY_STATE": "NO",
    "MAX_TRIALS": "8",
    "HEAD_TOLERANCE": f"{0.0015 / FT:.6f}",
    "THREADS": "1",
}
# The published options, but for one: epaswmm 5.3.0.dev9 crashes in its first routing
# step with ``NORMAL_FLOW_LIMITED NO``; FROUDE limits only supercritical inflow ends.
PUBLISHED_FIX = {"NORMAL_FLOW_LIMITED": "FROUDE"}
# A slope reversal counts when the series moves by more than this share of its peak.
SWING_STEP = 0.01


@dataclass(frozen=True)
class Junction:
    name: str
    invert: float
    max_depth: float
    init_depth: float


@dataclass(frozen=True)
class Outfall:
    name: str
    invert: float
    kind: str


@dataclass(frozen=True)
class Conduit:
    name: str
    start: str
    end: str
    length: float
    manning_n: float
    offset_in: float
    offset_out: float
    shape: str
    geom1: float


@dataclass(frozen=True)
class SwmmInput:
    """The parts of a SWMM input the stress networks use, in the input's units."""

    text: str
    options: dict[str, str]
    junctions: list[Junction]
    outfalls: list[Outfall]
    conduits: list[Conduit]
    # Node name -> its inflow time series, as (seconds from the start, value) points.
    inflows: dict[str, list[tuple[float, float]]]

    @property
    def start(self) -> datetime:
        return _date(self.options["START_DATE"]) + _clock(self.options.get("START_TIME", "0:0"))

    @property
    def duration_s(self) -> float:
        end = _date(self.options["END_DATE"]) + _clock(self.options["END_TIME"])
        return (end - self.start).total_seconds()

    @property
    def report_s(self) -> float:
        return _clock(self.options["REPORT_STEP"]).total_seconds()

    @property
    def node_names(self) -> list[str]:
        return [j.name for j in self.junctions] + [o.name for o in self.outfalls]

    @property
    def conduit_names(self) -> list[str]:
        return [c.name for c in self.conduits]


def _date(text: str) -> datetime:
    return datetime.strptime(text, "%m/%d/%Y").replace(tzinfo=UTC)


def _clock(text: str) -> timedelta:
    """A SWMM time of day or duration: ``H:M[:S]`` or decimal hours."""
    if ":" in text:
        parts = [float(p) for p in text.split(":")]
        while len(parts) < 3:
            parts.append(0.0)
        return timedelta(hours=parts[0], minutes=parts[1], seconds=parts[2])
    return timedelta(hours=float(text))


def _sections(text: str) -> dict[str, list[list[str]]]:
    """Each ``[SECTION]``'s data lines as tokens, comments dropped."""
    out: dict[str, list[list[str]]] = {}
    current: list[list[str]] | None = None
    for raw in text.splitlines():
        line = raw.split(";", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            current = out.setdefault(line[1:-1].upper(), [])
            continue
        if current is not None:
            current.append(line.split())
    return out


def parse_inp(text: str) -> SwmmInput:
    """Read the sections a QA challenge network uses; refuse anything else it would need."""
    sec = _sections(text)
    options = {row[0].upper(): " ".join(row[1:]) for row in sec.get("OPTIONS", [])}
    if options.get("FLOW_ROUTING", "").upper() != "DYNWAVE":
        raise ValueError("only dynamic-wave inputs")
    junctions = [
        Junction(r[0], float(r[1]), float(r[2]), float(r[3]) if len(r) > 3 else 0.0)
        for r in sec.get("JUNCTIONS", [])
    ]
    outfalls = [Outfall(r[0], float(r[1]), r[2].upper()) for r in sec.get("OUTFALLS", [])]
    for o in outfalls:
        if o.kind != "FREE":
            raise ValueError(f"outfall {o.name}: only FREE outfalls, got {o.kind}")
    shapes = {r[0]: (r[1].upper(), float(r[2])) for r in sec.get("XSECTIONS", [])}
    conduits: list[Conduit] = []
    for r in sec.get("CONDUITS", []):
        shape, geom1 = shapes[r[0]]
        if shape != "CIRCULAR":
            raise ValueError(f"conduit {r[0]}: only CIRCULAR, got {shape}")
        conduits.append(
            Conduit(
                r[0], r[1], r[2], float(r[3]), float(r[4]), float(r[5]), float(r[6]), shape, geom1
            )
        )
    for name in ("PUMPS", "ORIFICES", "WEIRS", "OUTLETS", "STORAGE", "DIVIDERS"):
        if sec.get(name):
            raise ValueError(f"[{name}] is not supported by the network")
    start = _date(options["START_DATE"]) + _clock(options.get("START_TIME", "0:0"))
    series: dict[str, list[tuple[float, float]]] = {}
    dates: dict[str, datetime] = {}
    for r in sec.get("TIMESERIES", []):
        name, rest = r[0], r[1:]
        if "/" in rest[0]:
            dates[name] = _date(rest[0])
            rest = rest[1:]
        day = dates.get(name, _date(options["START_DATE"]))
        at = day + _clock(rest[0])
        series.setdefault(name, []).append(((at - start).total_seconds(), float(rest[1])))
    inflows: dict[str, list[tuple[float, float]]] = {}
    for r in sec.get("INFLOWS", []):
        if r[1].upper() != "FLOW":
            continue
        scale = float(r[5]) if len(r) > 5 else 1.0
        inflows[r[0]] = [(t, q * scale) for t, q in series[r[2]]]
    return SwmmInput(text, options, junctions, outfalls, conduits, inflows)


def qa_table(inp: SwmmInput) -> NetworkTable:
    """The network in metres: junctions then outfalls in file order, rims at the
    junctions' maximum depth, SWMM's default node area, no inlets, losses or flaps."""
    names = inp.node_names
    index = {name: k for k, name in enumerate(names)}
    n_j = len(inp.junctions)
    invert = np.array([j.invert for j in inp.junctions] + [o.invert for o in inp.outfalls]) * FT
    rise = np.array([c.geom1 for c in inp.conduits]) * FT
    node_from = np.array([index[c.start] for c in inp.conduits], dtype=np.int64)
    node_to = np.array([index[c.end] for c in inp.conduits], dtype=np.int64)
    rim = invert.copy()
    rim[:n_j] += np.array([j.max_depth for j in inp.junctions]) * FT
    for k in range(n_j, len(names)):
        ends = (node_from == k) | (node_to == k)
        rim[k] += float(rise[ends].max()) if ends.any() else 0.0
    n = len(names)
    m = len(inp.conduits)
    offset_in = np.array([c.offset_in for c in inp.conduits]) * FT
    offset_out = np.array([c.offset_out for c in inp.conduits]) * FT
    return NetworkTable(
        node=np.arange(1, n + 1, dtype=np.int64),
        kind=np.array([NODE_MANHOLE] * n_j + [NODE_OUTFALL] * (n - n_j), dtype=np.int64),
        cell=np.arange(n, dtype=np.int64),
        bed=rim.copy(),
        invert=invert,
        rim=rim,
        area=np.full(n, NETWORK_NODE_AREA_M2),
        inlet_perimeter=np.zeros(n),
        inlet_area=np.zeros(n),
        outfall=np.full(n, OUTFALL_FREE, dtype=np.int64),
        stage=np.zeros(n),
        conduit=np.arange(1, m + 1, dtype=np.int64),
        node_from=node_from,
        node_to=node_to,
        length=np.array([c.length for c in inp.conduits]) * FT,
        shape=np.full(m, SHAPE_CIRCULAR, dtype=np.int64),
        rise=rise,
        width=rise.copy(),
        z_from=invert[node_from] + offset_in,
        z_to=invert[node_to] + offset_out,
        manning_n=np.array([c.manning_n for c in inp.conduits]),
        ke_in=np.zeros(m),
        ke_out=np.zeros(m),
        flap=np.zeros(m, dtype=bool),
    )


def qa_inflow(inp: SwmmInput) -> Callable[[float], NDArray[np.float64]]:
    """Lateral inflow [m^3/s] per node at a time, linear between the series' points."""
    names = inp.node_names
    parts = [
        (names.index(node), np.array([t for t, _ in pts]), np.array([q for _, q in pts]) * CFS)
        for node, pts in inp.inflows.items()
    ]

    def at(t: float) -> NDArray[np.float64]:
        q = np.zeros(len(names))
        for k, times, flows in parts:
            q[k] += float(np.interp(t, times, flows))
        return q

    return at


def qa_initial_depth(inp: SwmmInput) -> NDArray[np.float64]:
    return np.array([j.init_depth * FT for j in inp.junctions] + [0.0] * len(inp.outfalls))


def with_options(text: str, override: dict[str, str]) -> str:
    """The input with its ``[OPTIONS]`` keys set to ``override`` (added where absent)."""
    lines = text.splitlines()
    out: list[str] = []
    in_options = False
    seen: set[str] = set()
    for raw in lines:
        stripped = raw.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            if in_options:
                out += [f" {k:<22}{v}" for k, v in override.items() if k not in seen]
                out.append("")
            in_options = stripped.upper() == "[OPTIONS]"
            out.append(raw)
            continue
        tokens = stripped.split()
        if in_options and tokens and not stripped.startswith(";") and tokens[0].upper() in override:
            key = tokens[0].upper()
            seen.add(key)
            out.append(f" {key:<22}{override[key]}")
            continue
        out.append(raw)
    return "\n".join(out) + "\n"


@dataclass(frozen=True)
class Series:
    """Node depths [m] and conduit flows [m^3/s] at each report time [s]."""

    times: NDArray[np.float64]
    depth: NDArray[np.float64]
    flow: NDArray[np.float64]


@dataclass(frozen=True)
class ReferenceRun:
    series: Series
    inflow_m3: float
    flooded_m3: float
    outfall_m3: float
    stored0_m3: float
    stored_m3: float
    steps: int
    finite: bool
    min_depth_m: float
    wall_s: float

    @property
    def closure_m3(self) -> float:
        """What went in and was there, less what is held, flooded and left."""
        return self.stored0_m3 + self.inflow_m3 - self.stored_m3 - self.flooded_m3 - self.outfall_m3

    def digest(self) -> str:
        h = hashlib.sha256()
        for a in (self.series.depth, self.series.flow):
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()[:16]


def run_reference(
    table: NetworkTable,
    inflow: Callable[[float], NDArray[np.float64]],
    t_end: float,
    report: float,
    *,
    dt_max: float = QA_DT_MAX_S,
    depth0: NDArray[np.float64] | None = None,
) -> ReferenceRun:
    """The float64 reference from ``depth0``, at its own step bound (at most ``dt_max``),
    landing on every report time; it stops at the first non-finite state."""
    start = time.perf_counter()
    state = initial_state(table, depth0)
    stored0 = float(state.volume.sum())
    times, depth, flow = [0.0], [state.depth.copy()], [state.flow.copy()]
    t, total_in, total_flood, total_out, steps = 0.0, 0.0, 0.0, 0.0, 0
    min_depth = float(state.depth.min())
    finite = True
    next_report = report
    while next_report <= t_end + 1e-9:
        dt = min(dt_max, network_dt_bound(table, state), next_report - t)
        state, moved = network_step(table, state, dt, inflow(t + 0.5 * dt))
        steps += 1
        total_in += float(moved.inflow.sum())
        total_flood += float(moved.flooded.sum())
        total_out += float(moved.outfall.sum())
        t += dt
        if not (np.all(np.isfinite(state.depth)) and np.all(np.isfinite(state.flow))):
            finite = False
            break
        min_depth = min(min_depth, float(state.depth.min()))
        if t >= next_report - 1e-9:
            t = next_report
            times.append(t)
            depth.append(state.depth.copy())
            flow.append(state.flow.copy())
            next_report += report
    return ReferenceRun(
        Series(np.array(times), np.array(depth), np.array(flow)),
        total_in,
        total_flood,
        total_out,
        stored0,
        float(state.volume.sum()),
        steps,
        finite,
        min_depth,
        time.perf_counter() - start,
    )


# Run in a separate interpreter: EPA's ``epaswmm`` wheel may need another numpy than the
# project's, and a mismatch crashes the process. It reads its job as JSON on stdin, runs
# SWMM to the end and writes every node's depth and every link's flow at each report time
# after the start, in the input's units, from SWMM's binary output. (The solver's
# ``get_value`` cannot be used: epaswmm 5.3.0.dev9 takes a negative flow for an error
# code and raises.)
_SWMM_SCRIPT = """
import json, sys
from epaswmm import solver as swmm
from epaswmm import output as out
job = json.load(sys.stdin)
sim = swmm.Solver(job["inp"], job["rpt"], job["out"])
sim.stride_step = job["stride"]
sim.initialize()
while sim.step()[0] > 0.0:
    pass
sim.finalize()
res = out.Output(job["out"])
def series(get, name, attr):
    values = get(name, attr)
    return [values[t] for t in sorted(values)]
depth = [series(res.get_node_timeseries, n, out.NodeAttribute.INVERT_DEPTH) for n in job["nodes"]]
flow = [series(res.get_link_timeseries, n, out.LinkAttribute.FLOW_RATE) for n in job["links"]]
json.dump({"depth": depth, "flow": flow}, sys.stdout)
"""


def swmm_python(given: str | None) -> str | None:
    """The interpreter that runs SWMM: ``given``, or this one if it has ``epaswmm``."""
    if given:
        return given
    return sys.executable if importlib.util.find_spec("epaswmm") is not None else None


def run_swmm(inp: SwmmInput, text: str, work: Path, python: str) -> Series:
    """Run a SWMM input (US units) in ``python`` and read node depths and conduit flows,
    in SI, at each report time; at the start, the input's initial depths and no flow.
    Every node and link is added to ``[REPORT]`` so the binary output holds them."""
    work.mkdir(parents=True, exist_ok=True)
    path = work / "network.inp"
    path.write_text(text + "\n[REPORT]\nNODES ALL\nLINKS ALL\n", encoding="utf-8")
    report = inp.report_s
    job = {
        "inp": str(path),
        "rpt": str(work / "network.rpt"),
        "out": str(work / "network.out"),
        "stride": round(report),
        "nodes": inp.node_names,
        "links": inp.conduit_names,
    }
    done = subprocess.run(  # noqa: S603
        [python, "-I", "-c", _SWMM_SCRIPT],
        input=json.dumps(job),
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        raise RuntimeError(f"SWMM failed ({done.returncode}): {done.stderr.strip()[-2000:]}")
    got = json.loads(done.stdout)
    depth = np.vstack([qa_initial_depth(inp), np.array(got["depth"]).T * FT])
    flow = np.vstack([np.zeros(len(inp.conduits)), np.array(got["flow"]).T * CFS])
    times = np.arange(depth.shape[0], dtype=F64) * report
    return Series(times, depth, flow)


def parse_swmm4(text: str, names: Sequence[str], scale: float) -> NDArray[np.float64] | None:
    """SWMM 4.4h results (``testN_q.dat``/``_y.dat``): a name line, then ``day hh:mm:ss
    value`` rows. Values per report time [s] for ``names``, in SI; None if any is missing."""
    blocks: dict[str, list[tuple[float, float]]] = {}
    current: list[tuple[float, float]] | None = None
    for raw in text.splitlines():
        tokens = raw.split()
        if len(tokens) == 1:
            current = blocks.setdefault(tokens[0], [])
        elif len(tokens) == 3 and current is not None:
            seconds = float(tokens[0]) * 86400.0 + _clock(tokens[1]).total_seconds()
            current.append((seconds, float(tokens[2]) * scale))
    if not all(n in blocks for n in names):
        return None
    times = np.array([t for t, _ in blocks[names[0]]])
    rows = [np.interp(times, [t for t, _ in blocks[n]], [v for _, v in blocks[n]]) for n in names]
    return np.vstack([times, *rows])


def errors(
    times: NDArray[np.float64], ref: NDArray[np.float64], other: NDArray[np.float64]
) -> dict[str, Any]:
    """Per object (column): largest difference and difference of peaks, absolute and as
    a share of the other series' largest value over all objects; and the peak time lag."""
    scale = float(np.abs(other).max())
    scale = scale if scale > 0.0 else 1.0
    worst = np.abs(ref - other).max(axis=0)
    peak = np.abs(ref).max(axis=0) - np.abs(other).max(axis=0)
    lag = times[np.abs(ref).argmax(axis=0)] - times[np.abs(other).argmax(axis=0)]
    shown = np.abs(other).max(axis=0) > 0.01 * scale
    return {
        "scale": scale,
        "worst_abs": worst.tolist(),
        "worst": (worst / scale).tolist(),
        "peak_abs": peak.tolist(),
        "peak": (np.abs(peak) / scale).tolist(),
        "peak_lag_s": [float(v) if s else None for v, s in zip(lag, shown, strict=True)],
        "worst_all": float(worst.max() / scale),
        "peak_all": float(np.abs(peak).max() / scale),
    }


def swing(series: NDArray[np.float64]) -> tuple[float, int]:
    """Total variation over twice the peak (1 for one rise and fall), and the number of
    slope reversals among moves larger than ``SWING_STEP`` of the peak."""
    peak = float(np.abs(series).max())
    if peak <= 0.0:
        return 0.0, 0
    d = np.diff(series)
    tv = float(np.abs(d).sum() / (2.0 * peak))
    big = d[np.abs(d) > SWING_STEP * peak]
    reversals = int(np.count_nonzero(np.sign(big[1:]) != np.sign(big[:-1])))
    return tv, reversals


def swings(flow: NDArray[np.float64]) -> tuple[list[float], list[int]]:
    pairs = [swing(flow[:, c]) for c in range(flow.shape[1])]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def read_qa_case(qa_zip: Path, case: str) -> tuple[str, str | None, str | None]:
    """``testN.inp`` and the SWMM 4.4h ``_q.dat`` and ``_y.dat`` from the EPA zip (which
    holds ``data.zip``, which holds ``testN.zip``)."""
    with zipfile.ZipFile(qa_zip) as outer:
        data = outer.read("data.zip")
    with zipfile.ZipFile(io.BytesIO(data)) as inner:
        case_zip = inner.read(f"{case}.zip")
    with zipfile.ZipFile(io.BytesIO(case_zip)) as z:
        members = {Path(n).name.lower(): n for n in z.namelist()}

        def text(name: str) -> str | None:
            key = members.get(name)
            return None if key is None else z.read(key).decode("latin-1")

        inp = text(f"{case}.inp")
        if inp is None:
            raise ValueError(f"{case}.zip has no {case}.inp")
        return inp, text(f"{case}_q.dat"), text(f"{case}_y.dat")


def run_qa_case(
    qa_zip: Path, case: str, out_dir: Path, *, repeats: int, python: str | None
) -> dict[str, Any]:
    inp_text, q4, y4 = read_qa_case(qa_zip, case)
    inp = parse_inp(inp_text)
    table = qa_table(inp)
    inflow = qa_inflow(inp)
    depth0 = qa_initial_depth(inp)
    runs = [
        run_reference(table, inflow, inp.duration_s, inp.report_s, depth0=depth0)
        for _ in range(max(1, repeats))
    ]
    ref = runs[0]
    total_in = max(ref.inflow_m3, 1e-300)
    row: dict[str, Any] = {
        "case": case,
        "what": QA_WHAT[case],
        "nodes": inp.node_names,
        "conduits": inp.conduit_names,
        "duration_s": inp.duration_s,
        "report_s": inp.report_s,
        "steps": ref.steps,
        "wall_s": ref.wall_s,
        "finite": ref.finite,
        "min_depth_m": ref.min_depth_m,
        "inflow_m3": ref.inflow_m3,
        "flooded_m3": ref.flooded_m3,
        "outfall_m3": ref.outfall_m3,
        "closure_m3": ref.closure_m3,
        "closure_rel": abs(ref.closure_m3) / total_in,
        "digests": [r.digest() for r in runs],
        "peak_depth_m": ref.series.depth.max(axis=0).tolist(),
        "peak_flow_m3s": np.abs(ref.series.flow).max(axis=0).tolist(),
    }
    tv, rev = swings(ref.series.flow)
    row["swing"] = {"reference": tv, "reversals_reference": rev}
    deterministic = len({r.digest() for r in runs}) == 1 if len(runs) > 1 else None
    row["deterministic"] = deterministic
    series: dict[str, Series] = {"reference": ref.series}
    if python is not None:
        for label, text in (
            ("matched", with_options(inp_text, MATCHED_OPTIONS)),
            ("published", with_options(inp_text, PUBLISHED_FIX)),
        ):
            try:
                got = run_swmm(inp, text, out_dir / f"{case}-swmm-{label}", python)
            except RuntimeError as exc:
                row[f"vs_swmm_{label}"] = {"error": str(exc)}
                continue
            series[f"swmm_{label}"] = got
            n = min(got.times.size, ref.series.times.size)
            row[f"vs_swmm_{label}"] = {
                "depth": errors(got.times[:n], ref.series.depth[:n], got.depth[:n]),
                "flow": errors(got.times[:n], ref.series.flow[:n], got.flow[:n]),
            }
            tv_s, rev_s = swings(got.flow)
            row["swing"][f"swmm_{label}"] = tv_s
            row["swing"][f"reversals_swmm_{label}"] = rev_s
        matched = row["vs_swmm_matched"]
        if "error" not in matched:
            tv_m = np.array(row["swing"]["swmm_matched"])
            ratio = np.array(tv) / np.where(tv_m > 0.0, tv_m, 1.0)
            row["swing_ratio"] = ratio.tolist()
    else:
        row["swmm"] = "not run: no interpreter with epaswmm (--swmm-python)"
    for label, text, names, scale, attr in (
        ("depth", y4, inp.node_names, FT, "depth"),
        ("flow", q4, inp.conduit_names, CFS, "flow"),
    ):
        old = None if text is None else parse_swmm4(text, names, scale)
        if old is None:
            row.setdefault("vs_swmm4", {})[label] = None
            continue
        times = old[0]
        ours = getattr(ref.series, attr)
        mine = np.vstack(
            [np.interp(times, ref.series.times, ours[:, k]) for k in range(ours.shape[1])]
        ).T
        row.setdefault("vs_swmm4", {})[label] = errors(times, mine, old[1:].T)
        series[f"swmm4_{label}"] = Series(times, old[1:].T, old[1:].T)
    _save_qa_plot(case, inp, series, out_dir / f"{case}.png")
    np.savez_compressed(
        out_dir / f"{case}.npz",
        **{f"{k}_times": v.times for k, v in series.items()},
        **{f"{k}_depth": v.depth for k, v in series.items()},
        **{f"{k}_flow": v.flow for k, v in series.items()},
    )
    return row


def _save_qa_plot(case: str, inp: SwmmInput, series: dict[str, Series], path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return
    ref = series["reference"]
    conduits = sorted({0, ref.flow.shape[1] // 2, ref.flow.shape[1] - 1})
    nodes = sorted({0, ref.depth.shape[1] // 2, len(inp.junctions) - 1})
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    styles = {"reference": "-", "swmm_matched": "--", "swmm_published": ":"}
    for label, style in styles.items():
        got = series.get(label)
        if got is None:
            continue
        for c in conduits:
            axes[0].plot(
                got.times / 3600, got.flow[:, c], style, label=f"{label} {inp.conduit_names[c]}"
            )
        for k in nodes:
            axes[1].plot(
                got.times / 3600, got.depth[:, k], style, label=f"{label} {inp.node_names[k]}"
            )
    axes[0].set_ylabel("Flow [m³/s]")
    axes[1].set_ylabel("Depth [m]")
    axes[1].set_xlabel("Time [h]")
    axes[0].set_title(f"SWMM QA {case.upper()} ({QA_WHAT[case]})")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=6, ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ── Mixed flow: pipes as chains of short conduits ─────────────────────────────

PIPE_NODE_AREA_M2 = 1e-6
PIPE_RIM_ABOVE_CROWN_M = 100.0


def pipe_table(
    x: NDArray[np.float64],
    invert: NDArray[np.float64],
    *,
    shape: int,
    rise: float,
    width: float,
    manning_n: float,
    outfall_last: bool = False,
) -> NetworkTable:
    """A pipe as nodes at ``x`` joined in order; the last node an outfall if asked."""
    n = x.size
    m = n - 1
    kind = np.full(n, NODE_MANHOLE, dtype=np.int64)
    if outfall_last:
        kind[-1] = NODE_OUTFALL
    rim = invert + rise + PIPE_RIM_ABOVE_CROWN_M
    node_from = np.arange(m, dtype=np.int64)
    node_to = node_from + 1
    return NetworkTable(
        node=np.arange(1, n + 1, dtype=np.int64),
        kind=kind,
        cell=np.arange(n, dtype=np.int64),
        bed=rim.copy(),
        invert=invert.astype(F64),
        rim=rim,
        area=np.full(n, PIPE_NODE_AREA_M2),
        inlet_perimeter=np.zeros(n),
        inlet_area=np.zeros(n),
        outfall=np.full(n, OUTFALL_FREE, dtype=np.int64),
        stage=np.zeros(n),
        conduit=np.arange(1, m + 1, dtype=np.int64),
        node_from=node_from,
        node_to=node_to,
        length=np.diff(x).astype(F64),
        shape=np.full(m, shape, dtype=np.int64),
        rise=np.full(m, rise),
        width=np.full(m, width),
        z_from=invert[:-1].astype(F64),
        z_to=invert[1:].astype(F64),
        manning_n=np.full(m, manning_n),
        ke_in=np.zeros(m),
        ke_out=np.zeros(m),
        flap=np.zeros(m, dtype=bool),
    )


@contextlib.contextmanager
def slot_fraction(fraction: float) -> Iterator[None]:
    """Diagnostic only: the reference's slot width set to ``fraction`` of the conduit's
    width in this process, restored afterwards. The solver and its kernels are untouched."""
    saved = network_module.NETWORK_SLOT_FRACTION
    network_module.NETWORK_SLOT_FRACTION = fraction
    try:
        yield
    finally:
        network_module.NETWORK_SLOT_FRACTION = saved


@dataclass
class PipeRun:
    """Heads (node depths) at chosen nodes every step, and full profiles at output times."""

    step_t: NDArray[np.float64]
    step_depth: NDArray[np.float64]
    out_t: NDArray[np.float64]
    out_depth: NDArray[np.float64]
    state: NetworkState
    inflow_m3: float
    outfall_m3: float
    flooded_m3: float
    stored0_m3: float
    steps: int
    finite: bool
    min_depth_m: float
    # The deepest any storage node got.
    max_depth_m: float

    @property
    def closure_m3(self) -> float:
        return (
            self.stored0_m3
            + self.inflow_m3
            - float(self.state.volume.sum())
            - self.flooded_m3
            - self.outfall_m3
        )


def run_pipe(
    table: NetworkTable,
    lateral: NDArray[np.float64],
    t_end: float,
    *,
    watch: Sequence[int],
    out_every: float,
    state: NetworkState | None = None,
    dt_max: float = 1.0,
) -> PipeRun:
    """The reference from ``state`` (default: empty) for ``t_end`` seconds of constant
    lateral inflow, landing on every output time."""
    state = initial_state(table) if state is None else state
    stored0 = float(state.volume.sum())
    watch_idx = np.asarray(watch, dtype=np.int64)
    step_t, step_d = [0.0], [state.depth[watch_idx].copy()]
    out_t, out_d = [0.0], [state.depth.copy()]
    t, steps, total_in, total_out, total_flood = 0.0, 0, 0.0, 0.0, 0.0
    finite, min_depth = True, float(state.depth.min())
    max_depth = float(state.depth[table.storage].max())
    next_out = out_every
    while t < t_end - 1e-12:
        dt = min(dt_max, network_dt_bound(table, state), next_out - t, t_end - t)
        state, moved = network_step(table, state, dt, lateral)
        steps += 1
        t += dt
        total_in += float(moved.inflow.sum())
        total_out += float(moved.outfall.sum())
        total_flood += float(moved.flooded.sum())
        if not (np.all(np.isfinite(state.depth)) and np.all(np.isfinite(state.flow))):
            finite = False
            break
        min_depth = min(min_depth, float(state.depth.min()))
        max_depth = max(max_depth, float(state.depth[table.storage].max()))
        step_t.append(t)
        step_d.append(state.depth[watch_idx].copy())
        if t >= next_out - 1e-9:
            t = next_out
            out_t.append(t)
            out_d.append(state.depth.copy())
            next_out += out_every
    return PipeRun(
        np.array(step_t),
        np.array(step_d),
        np.array(out_t),
        np.array(out_d),
        state,
        total_in,
        total_out,
        total_flood,
        stored0,
        steps,
        finite,
        min_depth,
        max_depth,
    )


# ── Kerger et al. (2011) section 4.3: crossing pressurisation bores ──────────


@dataclass(frozen=True)
class KergerCase:
    """Section 4.3, p. 2038: square pipe, horizontal and frictionless, still water, the
    same inflow switched on at both ends."""

    width: float = 0.5
    height: float = 0.5
    length: float = 50.0
    depth0: float = 0.4
    inflow: float = 0.3026
    celerity: float = 50.0

    @property
    def paper_slot_fraction(self) -> float:
        """The slot whose gravity wave speed is the paper's celerity: ``T = g A / a^2``."""
        return GRAVITY_G * self.width * self.height / self.celerity**2 / self.width


KERGER = KergerCase()
KERGER_PAPER_SLOT = KERGER.paper_slot_fraction
KERGER_DX = (0.5, 0.25)
# Diagnostics beside the planned runs: the slot of the paper's celerity; SWMM's minimum
# node area (the network's default) in place of a pipe's; conduits of 5 m, about the
# shortest the workflow keeps for this slot (``network_lengthen_step_s`` 0.2 s).
KERGER_RUNS: tuple[tuple[str, float, float, float], ...] = (
    *(("slot", NETWORK_SLOT_FRACTION, PIPE_NODE_AREA_M2, dx) for dx in KERGER_DX),
    *(("paper-slot", KERGER_PAPER_SLOT, PIPE_NODE_AREA_M2, dx) for dx in KERGER_DX),
    ("slot-manhole", NETWORK_SLOT_FRACTION, NETWORK_NODE_AREA_M2, 0.5),
    ("slot", NETWORK_SLOT_FRACTION, PIPE_NODE_AREA_M2, 5.0),
    ("slot-manhole", NETWORK_SLOT_FRACTION, NETWORK_NODE_AREA_M2, 5.0),
)
KERGER_T_END_S = 8.0
KERGER_OUT_S = 0.25
KERGER_FRONT_TIMES_S = (2.0, 3.5)
KERGER_PLATEAU_TIME_S = 3.5
KERGER_PLATEAU_MARGIN_M = 2.0
KERGER_HAMMER_PAST_M = 2.0
KERGER_HAMMER_WINDOW_S = 0.5
# Frictionless: the reference divides by Manning's n, so a vanishing one.
KERGER_MANNING_N = 1e-9


def box_area_force(h: float, width: float, height: float, slot: float) -> tuple[float, float]:
    """Flow area and hydrostatic force over density, ``g`` times the integral of ``(h - z) b(z) dz`` up to ``h`` (``b`` the width at ``z``), of a box
    with a slot ``slot`` wide above its crown."""
    g = GRAVITY_G
    if h <= height:
        return width * h, g * width * h * h / 2.0
    over = h - height
    return width * height + slot * over, g * width * height * (
        h - height / 2.0
    ) + g * slot * over**2 / 2.0


def _bisect(f: Callable[[float], float], lo: float, hi: float) -> float:
    flo = f(lo)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if (fm < 0.0) == (flo < 0.0):
            lo, flo = mid, fm
        else:
            hi = mid
    return 0.5 * (lo + hi)


def bore_into_still(case: KergerCase, h_still: float, slot: float) -> tuple[float, float]:
    """Inflow ``q`` driving a bore into still water at ``h_still``: the head behind it and
    its speed, from eq. 35 (continuity and momentum across the bore)."""
    q = case.inflow
    a0, p0 = box_area_force(h_still, case.width, case.height, slot)

    def residual(h: float) -> float:
        a, p = box_area_force(h, case.width, case.height, slot)
        return q * q / a + p - p0 - q * q / (a - a0)

    h = _bisect(residual, h_still + 1e-9, h_still + 1e4)
    a, _ = box_area_force(h, case.width, case.height, slot)
    return h, q / (a - a0)


def collision(case: KergerCase, h_moving: float, slot: float) -> tuple[float, float]:
    """Flows ``+q`` and ``-q`` at ``h_moving`` meeting: the still head between the two
    shocks that leave the meeting point, and their speed."""
    q = case.inflow
    a0, p0 = box_area_force(h_moving, case.width, case.height, slot)

    def residual(h: float) -> float:
        a, p = box_area_force(h, case.width, case.height, slot)
        return p - p0 - q * q / a0 - q * q / (a - a0)

    h = _bisect(residual, h_moving + 1e-9, h_moving + 1e4)
    a, _ = box_area_force(h, case.width, case.height, slot)
    return h, q / (a - a0)


@dataclass(frozen=True)
class Stage:
    """One leg of the exact solution: shocks running ``inward`` from both ends or
    ``outward`` from the centre, from ``t0`` to ``t1`` at ``speed``, ``before`` ahead of
    them and ``after`` behind."""

    t0: float
    t1: float
    inward: bool
    speed: float
    before: float
    after: float


def kerger_stages(case: KergerCase, slot: float, t_end: float) -> list[Stage]:
    """The exact solution as alternating legs until ``t_end``: bores in from the ends,
    a water hammer out from the centre, a new pair of bores in from the ends, ..."""
    half = case.length / 2.0
    stages: list[Stage] = []
    t, h_still = 0.0, case.depth0
    while t < t_end:
        h_moving, s_in = bore_into_still(case, h_still, slot)
        stages.append(Stage(t, t + half / s_in, True, s_in, h_still, h_moving))
        t += half / s_in
        h_new, s_out = collision(case, h_moving, slot)
        stages.append(Stage(t, t + half / s_out, False, s_out, h_moving, h_new))
        t += half / s_out
        h_still = h_new
    return stages


def kerger_exact(
    case: KergerCase, stages: Sequence[Stage], x: NDArray[np.float64], t: float
) -> NDArray[np.float64]:
    """The exact head (depth above the invert) along the pipe at time ``t``."""
    stage = next((s for s in stages if s.t0 <= t < s.t1), stages[-1])
    d = stage.speed * (t - stage.t0)
    if stage.inward:
        behind = (x < d) | (x > case.length - d)
    else:
        behind = np.abs(x - case.length / 2.0) < d
    return np.where(behind, stage.after, stage.before)


def left_front(x: NDArray[np.float64], h: NDArray[np.float64], level: float) -> float:
    """Where the head first falls below ``level`` from the left end, interpolated."""
    below = np.flatnonzero(h < level)
    if below.size == 0 or below[0] == 0:
        return float("nan")
    k = int(below[0])
    return float(x[k - 1] + (h[k - 1] - level) / (h[k - 1] - h[k]) * (x[k] - x[k - 1]))


def kerger_table(case: KergerCase, dx: float, node_area: float = PIPE_NODE_AREA_M2) -> NetworkTable:
    n = round(case.length / dx)
    x = np.linspace(0.0, case.length, n + 1)
    table = pipe_table(
        x,
        np.zeros(n + 1),
        shape=SHAPE_BOX,
        rise=case.height,
        width=case.width,
        manning_n=KERGER_MANNING_N,
    )
    return replace(table, area=np.full(table.n_nodes, node_area))


def run_kerger(
    case: KergerCase, dx: float, fraction: float, node_area: float = PIPE_NODE_AREA_M2
) -> dict[str, Any]:
    """One run at a slot of ``fraction`` of the width and nodes of ``node_area``, scored
    against the exact solution for that slot."""
    slot = fraction * case.width
    table = kerger_table(case, dx, node_area)
    x = np.concatenate([[0.0], np.cumsum(table.length)])
    n = x.size
    centre = n // 2
    lateral = np.zeros(n)
    lateral[0] = lateral[-1] = case.inflow
    start = time.perf_counter()
    with slot_fraction(fraction):
        state = initial_state(table, np.full(n, case.depth0))
        run = run_pipe(
            table, lateral, KERGER_T_END_S, watch=[centre], out_every=KERGER_OUT_S, state=state
        )
    wall = time.perf_counter() - start
    stages = kerger_stages(case, slot, KERGER_T_END_S + 1.0)
    first, hammer = stages[0], stages[1]
    l1 = [
        float(np.abs(run.out_depth[k] - kerger_exact(case, stages, x, float(t))).mean())
        for k, t in enumerate(run.out_t)
    ]
    fronts: dict[str, Any] = {}
    for when in KERGER_FRONT_TIMES_S:
        k = int(np.argmin(np.abs(run.out_t - when)))
        level = 0.5 * (first.before + first.after)
        left = left_front(x, run.out_depth[k], level)
        # The right-hand bore, as a distance from the right end.
        right = left_front(case.length - x[::-1], run.out_depth[k][::-1], level)
        got = 0.5 * (left + right)
        fronts[f"{when:g}"] = {
            "model_m": got,
            "exact_m": first.speed * when,
            "diff_m": got - first.speed * when,
        }
    k = int(np.argmin(np.abs(run.out_t - KERGER_PLATEAU_TIME_S)))
    d = first.speed * KERGER_PLATEAU_TIME_S
    inside = (x >= KERGER_PLATEAU_MARGIN_M) & (x <= d - KERGER_PLATEAU_MARGIN_M)
    inside |= (x <= case.length - KERGER_PLATEAU_MARGIN_M) & (
        x >= case.length - d + KERGER_PLATEAU_MARGIN_M
    )
    plateau = float(run.out_depth[k][inside].mean())
    jump = first.after - first.before
    t_from = hammer.t0 + KERGER_HAMMER_PAST_M / hammer.speed
    window = (run.step_t >= t_from) & (run.step_t <= t_from + KERGER_HAMMER_WINDOW_S)
    centre_head = float(np.mean(run.step_depth[window, 0])) if window.any() else float("nan")
    hammer_jump = hammer.after - hammer.before
    total_in = max(run.inflow_m3, 1e-300)
    exact_max = max(s.after for s in stages if s.t0 <= KERGER_T_END_S)
    return {
        "dx_m": dx,
        "node_area_m2": node_area,
        "max_head_m": float(run.out_depth.max()),
        "exact_max_head_m": exact_max,
        "max_neighbour_jump_m": float(np.abs(np.diff(run.out_depth, axis=1)).max()),
        "slot_fraction": fraction,
        "slot_m": slot,
        "celerity_m_s": float(np.sqrt(GRAVITY_G * case.width * case.height / slot)),
        "steps": run.steps,
        "wall_s": wall,
        "finite": run.finite,
        "min_depth_m": run.min_depth_m,
        "closure_rel": abs(run.closure_m3) / total_in,
        "exact": {
            "bore_speed_m_s": first.speed,
            "head_behind_bore_m": first.after,
            "meet_s": first.t1,
            "hammer_speed_m_s": hammer.speed,
            "head_after_hammer_m": hammer.after,
            "stages": [s.__dict__ for s in stages],
        },
        "fronts": fronts,
        "plateau_m": plateau,
        "plateau_err_rel": (plateau - first.after) / jump,
        "hammer_window_s": [t_from, t_from + KERGER_HAMMER_WINDOW_S],
        "hammer_head_m": centre_head,
        "hammer_err_rel": (centre_head - hammer.after) / hammer_jump,
        "l1_m": l1,
        "l1_max_m": max(l1),
        "times_s": run.out_t.tolist(),
        "_profiles": run.out_depth,
        "_x": x,
        "_stages": stages,
    }


def _save_kerger_plot(case: KergerCase, rows: Sequence[dict[str, Any]], path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return
    fig, axes = plt.subplots(len(rows), 1, figsize=(10, 3.2 * len(rows)), squeeze=False)
    for ax, row in zip(axes[:, 0], rows, strict=True):
        x = row["_x"]
        fine = np.linspace(0.0, case.length, 2001)
        for t in (1.0, 2.0, 3.5, 5.0, 6.5, 8.0):
            k = int(np.argmin(np.abs(np.array(row["times_s"]) - t)))
            (line,) = ax.plot(x, row["_profiles"][k], label=f"{t:g} s")
            ax.plot(
                fine,
                kerger_exact(case, row["_stages"], fine, t),
                "--",
                color=line.get_color(),
                lw=0.8,
            )
        ax.set_title(
            f"dx {row['dx_m']:g} m, slot {100 * row['slot_fraction']:.3g} % "
            f"(c {row['celerity_m_s']:.1f} m/s); dashed: exact"
        )
        ax.set_ylabel("Head above invert [m]")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, ncol=6)
    axes[-1, 0].set_xlabel("x [m]")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ── Trajkovic et al. (1999) Type A: filling behind a shut gate ────────────────


@dataclass(frozen=True)
class TrajkovicCase:
    """Hodges (2020) Tables 1 and 2: G1 at 0, G2 at 8.3 m, 0.1 m pipe, n 0.008."""

    slope: float
    inflow: float = 0.0013
    diameter: float = 0.1
    manning_n: float = 0.008
    gate_m: float = 8.3
    # The last conduit, from G2 to the outfall that stands for the tank beyond it.
    tail_m: float = 0.05
    spin_up_s: float = 120.0
    closed_s: float = 30.0


TAPS_M = {"P3": 3.7, "P4": 4.7, "P5": 5.7, "P6": 6.7, "P7": 7.7}
TRAJ_DX = (0.1, 0.05)
TRAJ_SAMPLE_S = 0.05
TRAJ_RISE_M = 0.01
TRAJ_HEAD_TIME_S = 29.5
# A tap's head moving more than this in one step counts as a jump.
TRAJ_JUMP_M = 0.05


@dataclass(frozen=True)
class TrajkovicFigure:
    """A digitised figure: the pipe slope it was run at and each tap's file."""

    slope: float
    files: dict[str, str]


# Figure 3 (slope 0.027, cases A1 to A3, alike while G2 is shut) and Figure 4 (A4, slope
# 0.014 as inferred by Hodges 2020 section 5.2).
TRAJ_FIGURES = {
    "fig3": TrajkovicFigure(0.027, {"P7": "trajkovic_fig3_p7.csv", "P5": "trajkovic_fig3_p5.csv"}),
    "fig4": TrajkovicFigure(0.014, dict.fromkeys(TAPS_M, "trajkovic_fig4.csv")),
}


def load_digitised(path: Path, tap: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Time [s] and head [m] of one tap from a digitised figure: the tap's own column,
    or the mean of every curve column in a one-tap figure, sorted by time."""
    lines = path.read_text(encoding="utf-8").splitlines()
    header = [h.strip() for h in lines[0].split(",")]
    rows = [
        [float(v) if v.strip() else np.nan for v in line.split(",")]
        for line in lines[1:]
        if line.strip()
    ]
    data = np.array(rows, dtype=F64)
    t = data[:, 0]
    if tap in header:
        h = data[:, header.index(tap)]
    else:
        h = np.nanmean(data[:, 1:], axis=1)
    keep = np.isfinite(t) & np.isfinite(h)
    order = np.argsort(t[keep], kind="stable")
    return t[keep][order], h[keep][order]


def trajkovic_table(
    case: TrajkovicCase, dx: float | None
) -> tuple[NetworkTable, NDArray[np.float64]]:
    """The pipe from G1 to G2 and the tail to the outfall, nodes ``dx`` apart; with
    ``dx`` None, nodes at G1, the taps and G2 only, and the conduits lengthened as the
    workflow lengthens them (``network_lengthen_step_s``)."""
    if dx is None:
        x = np.array([0.0, *TAPS_M.values(), case.gate_m, case.gate_m + case.tail_m])
    else:
        n = round(case.gate_m / dx)
        x = np.concatenate([np.linspace(0.0, case.gate_m, n + 1), [case.gate_m + case.tail_m]])
    invert = 1.0 - case.slope * x
    table = pipe_table(
        x,
        invert,
        shape=SHAPE_CIRCULAR,
        rise=case.diameter,
        width=case.diameter,
        manning_n=case.manning_n,
        outfall_last=True,
    )
    if dx is None:
        table = lengthened(table, NETWORK_LENGTHEN_STEP_S)
    return table, x


def shut(table: NetworkTable) -> NetworkTable:
    """G2 shut: a flap on the last conduit and the outfall's stage far above it."""
    k = table.n_nodes - 1
    outfall = table.outfall.copy()
    outfall[k] = OUTFALL_STAGE
    stage = table.stage.copy()
    stage[k] = table.invert[k] + PIPE_RIM_ABOVE_CROWN_M
    flap = table.flap.copy()
    flap[-1] = True
    return replace(table, outfall=outfall, stage=stage, flap=flap)


def first_crossing(t: NDArray[np.float64], h: NDArray[np.float64], level: float) -> float:
    above = np.flatnonzero(h >= level)
    if above.size == 0:
        return float("nan")
    k = int(above[0])
    if k == 0:
        return float(t[0])
    return float(t[k - 1] + (level - h[k - 1]) / (h[k] - h[k - 1]) * (t[k] - t[k - 1]))


def tap_scores(
    t_model: NDArray[np.float64],
    h_model: NDArray[np.float64],
    t_meas: NDArray[np.float64],
    h_meas: NDArray[np.float64],
    crown: float,
) -> dict[str, Any]:
    """Arrival, time to the crown, head at ``TRAJ_HEAD_TIME_S`` and RMS from the
    measured arrival, model minus measurement."""
    h0_model = float(np.interp(0.0, t_model, h_model))
    h0_meas = float(np.interp(0.0, t_meas, h_meas))
    arr_model = first_crossing(t_model, h_model, h0_model + TRAJ_RISE_M)
    arr_meas = first_crossing(t_meas, h_meas, h0_meas + TRAJ_RISE_M)
    crown_model = first_crossing(t_model, h_model, crown)
    crown_meas = first_crossing(t_meas, h_meas, crown)
    head_model = float(np.interp(TRAJ_HEAD_TIME_S, t_model, h_model))
    head_meas = float(np.interp(TRAJ_HEAD_TIME_S, t_meas, h_meas))
    window = (t_meas >= arr_meas) & (t_meas <= TRAJ_HEAD_TIME_S)
    rms = (
        float(np.sqrt(np.mean((np.interp(t_meas[window], t_model, h_model) - h_meas[window]) ** 2)))
        if window.any()
        else float("nan")
    )
    return {
        "head0_model_m": h0_model,
        "head0_measured_m": h0_meas,
        "arrival_model_s": arr_model,
        "arrival_measured_s": arr_meas,
        "arrival_diff_s": arr_model - arr_meas,
        "crown_model_s": crown_model,
        "crown_measured_s": crown_meas,
        "crown_diff_s": crown_model - crown_meas,
        "head_model_m": head_model,
        "head_measured_m": head_meas,
        "head_diff_m": head_model - head_meas,
        "rms_m": rms,
    }


def run_trajkovic(case: TrajkovicCase, dx: float | None) -> dict[str, Any]:
    table, x = trajkovic_table(case, dx)
    taps = {name: int(np.argmin(np.abs(x - pos))) for name, pos in TAPS_M.items()}
    for name, k in taps.items():
        if abs(x[k] - TAPS_M[name]) > 1e-9:
            raise ValueError(f"dx {dx}: no node at tap {name}")
    lateral = np.zeros(table.n_nodes)
    lateral[0] = case.inflow
    watch = list(taps.values())
    start = time.perf_counter()
    spin = run_pipe(table, lateral, case.spin_up_s, watch=watch, out_every=case.spin_up_s)
    steady_out = float(spin.state.flow[-1])
    closed = shut(table)
    run = run_pipe(
        closed, lateral, case.closed_s, watch=watch, out_every=TRAJ_SAMPLE_S, state=spin.state
    )
    wall = time.perf_counter() - start
    total_in = spin.inflow_m3 + run.inflow_m3
    closure = spin.closure_m3 + run.closure_m3
    jumps = {
        name: int(np.count_nonzero(np.abs(np.diff(run.step_depth[:, j])) > TRAJ_JUMP_M))
        for j, name in enumerate(taps)
    }
    return {
        "dx_m": dx,
        "conduit_m": [float(table.length.min()), float(table.length.max())],
        "slope": case.slope,
        "flooded_m3": spin.flooded_m3 + run.flooded_m3,
        "max_depth_m": run.max_depth_m,
        "jumps_over_5cm": jumps,
        "steps": spin.steps + run.steps,
        "wall_s": wall,
        "finite": spin.finite and run.finite,
        "min_depth_m": min(spin.min_depth_m, run.min_depth_m),
        "closure_rel": abs(closure) / max(total_in, 1e-300),
        "steady_outflow_ratio": steady_out / case.inflow,
        "steady_head_m": {name: float(spin.state.depth[k]) for name, k in taps.items()},
        "_t": run.step_t,
        "_h": {name: run.step_depth[:, j] for j, name in enumerate(taps)},
    }


def _save_trajkovic_plot(
    figure: str, runs: Sequence[dict[str, Any]], measured: dict[str, Any], path: Path
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    for tap, (t, h) in measured.items():
        (line,) = ax.plot(t, h, "o", ms=2, label=f"{tap} measured")
        for run, style in zip(runs, ("-", "--", ":"), strict=False):
            ax.plot(
                run["_t"],
                run["_h"][tap],
                style,
                color=line.get_color(),
                lw=1,
                label=f"{tap} {'workflow' if run['dx_m'] is None else run['dx_m']}",
            )
    ax.axhline(0.1, color="black", lw=0.8)
    ax.set_xlim(0.0, 30.0)
    ax.set_xlabel("Time after G2 shuts [s]")
    # Spikes reach tens of metres (their size is in summary.json); clip to the measurement.
    ax.set_ylim(-0.02, 0.3)
    ax.set_ylabel("Head above the pipe bottom [m]")
    ax.set_title(f"Trajkovic et al. (1999) {figure}, slope {runs[0]['slope']:g} (clipped at 0.3 m)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6, ncol=4)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ── Checks ───────────────────────────────────────────────────────────────────

_DOC_64 = "docs/implementation/64-network-stress/results.md"
_REVIEW = "docs/implementation/55-benchmark-survey/decisions-for-review.md"
_WRITTEN = "2026-12-28"
_FIXED = "fixed in the plan of effort 64 before the first run"
CLOSURE_BASIS = f"the network's volume closes to 1e-10 of its inflow; {_FIXED}"

NO_SWMM_REASON = (
    "no interpreter with epaswmm was given (--swmm-python), so SWMM was not run and the "
    "five comparisons of this network with it were not made. SWMM is not a project "
    "dependency, and the report runs without it by a recorded decision "
    f"({_REVIEW}, 2026-12-22)"
)
SWMM_PUBLISHED_REASON = (
    "SWMM with its published options solves other equations than the network (no inertial "
    "damping, another surcharge method, a 5 s step); the plan of effort 64 keeps it as "
    "context, to show how far SWMM's own options move it. SWMM with matched options is "
    "the check"
)
SWMM4_REASON = (
    "SWMM 4.4h is an older solver with its own explicit scheme; the plan of effort 64 "
    "keeps it as context and fixes no band. SWMM's own versions and options lie as far "
    "from each other as the reference lies from them (results of effort 64, section 1)"
)
DIAGNOSTIC_REASON = (
    "a diagnostic run added after the first run to separate causes of the failure at "
    "pressurisation (the slot of the paper's celerity, manhole shafts, 5 m conduits, the "
    "workflow's lengthening); it is not the setup the plan of effort 64 judges"
)
FIG4_REASON = (
    "the slope and the inflow of this test (Type A4, Figure 4) are not in the source: "
    "Hodges infers a slope of 0.014 and the run takes test A1's inflow, so a difference "
    "from the measured heads may be the setup's. Figure 3, whose setup is given, is judged"
)
NO_LIMIT_REASON = (
    "the plan of effort 64 fixed no limit for this number, and nothing in the reference "
    "gives one; the checks of the same run against the reference judge it"
)

# The constant slot at pressurisation: one cause for every failing check of the two mixed
# flow parts. Each check gets its own value below; a failure has moved when it changes by
# more than the width of its own band.
SLOT_FAILS = Explanation(
    what="Mixed flow does not work with the constant 1 % slot at conduits under a metre: "
    "nodes at the crown flip between free surface and slot and throw heads of 3 to 100 m. "
    "No pressurisation bore forms in the Kerger pipe, and the shut Trajkovic pipe never "
    "builds a smooth column; its arrivals are early because the first spike, not the "
    "surge, crosses the threshold. At 0.05 m conduits the Trajkovic pipe is not steady "
    "before the gate shuts.",
    why="The top width falls to near zero just under the crown and jumps to the slot, the "
    "node head is updated once per step without iteration, and the step bound reads "
    "mid-conduit sections, not the node surface at the crown. Smaller steps and longer "
    "conduits do not remove the spikes. A change to the network's numerics, deferred to "
    f"an owner in the review list ({_REVIEW}).",
    documented_in=_DOC_64 + "#2-mixed-flow-with-the-1--slot",
    value_when_written=None,
    written_on=_WRITTEN,
)
# Check id to its value in the run of 2026-12-28 (the same as on 2026-12-22); None where
# no front was found.
MIXED_FLOW_VALUES: dict[str, float | None] = {
    "kerger-slot-dx0.5/front_at_2s_m": None,
    "kerger-slot-dx0.5/front_at_3.5s_m": None,
    "kerger-slot-dx0.5/plateau_err_rel": 5.0525,
    "kerger-slot-dx0.5/hammer_err_rel": -1.3344,
    "kerger-slot-dx0.5/profile_l1_max_m": 10.669,
    "kerger-slot-dx0.25/front_at_2s_m": None,
    "kerger-slot-dx0.25/front_at_3.5s_m": None,
    "kerger-slot-dx0.25/plateau_err_rel": -0.8866,
    "kerger-slot-dx0.25/hammer_err_rel": -1.3268,
    "kerger-slot-dx0.25/profile_l1_max_m": 10.273,
    "trajkovic-fig3-dx0.1/P7/crown_s": 6.0879,
    "trajkovic-fig3-dx0.1/P7/head_m": 0.09044,
    "trajkovic-fig3-dx0.1/P7/rms_m": 0.17996,
    "trajkovic-fig3-dx0.1/P5/arrival_s": 9.3891,
    "trajkovic-fig3-dx0.1/P5/crown_s": 13.482,
    "trajkovic-fig3-dx0.1/P5/head_m": 0.01857,
    "trajkovic-fig3-dx0.1/P5/rms_m": 0.20290,
    "trajkovic-fig3-dx0.05/P7/arrival_s": 0.02266,
    "trajkovic-fig3-dx0.05/P7/crown_s": 0.05015,
    "trajkovic-fig3-dx0.05/P7/head_m": 0.01713,
    "trajkovic-fig3-dx0.05/P7/rms_m": 0.36703,
    "trajkovic-fig3-dx0.05/P5/arrival_s": 0.04706,
    "trajkovic-fig3-dx0.05/P5/crown_s": 2.4708,
    "trajkovic-fig3-dx0.05/P5/head_m": 0.01098,
    "trajkovic-fig3-dx0.05/P5/rms_m": 0.06049,
}


def _slot_explained(check_id: str, band_width: float) -> Explanation | None:
    if check_id not in MIXED_FLOW_VALUES:
        return None
    return SLOT_FAILS.at(MIXED_FLOW_VALUES[check_id], band_width)


# QA against SWMM 5.3 with matched options: the rows outside their bands in the run of
# 2026-12-22, the last one made with SWMM (results of effort 64, section 1; the table
# gives three decimals, the swing ratio two).
_QA_WORST = Explanation(
    what="The largest difference from SWMM over the run is more than 10 % of SWMM's "
    "largest value, while the peaks agree (within 0.5 % in flow on four of five networks).",
    why="The worst differences come from fronts and switches (dry pipes filling, the end "
    "of the inflow, the constriction and the drop surcharging) that the reference places "
    "minutes earlier or later than SWMM; where each sits is tabulated in the results.",
    documented_in=_DOC_64 + "#1-swmm-qa-networks",
    value_when_written=0.197,
    written_on=_WRITTEN,
    tolerance=0.001,
)
_QA_SURCHARGE = Explanation(
    what="The constriction (TEST2) and the drop (TEST3) oscillate as they surcharge: the "
    "reference's flow swings 2.3 and 2.4 times as much as SWMM's, and at TEST2 its peak "
    "head is 0.7 m above SWMM's.",
    why="The same slot and surcharge numerics that fail the mixed flow cases: the node "
    "head is updated once per step without iteration while surcharged. Deferred to an "
    f"owner in the review list ({_REVIEW}).",
    documented_in=_DOC_64 + "#1-swmm-qa-networks",
    value_when_written=2.27,
    written_on=_WRITTEN,
    tolerance=0.01,
)
_QA_SIPHON = Explanation(
    what="While the inverted siphon (TEST4) fills, the reference's flow swings 1.6 times "
    "as much as SWMM's: it fills the low nodes first with a spike, and one conduit "
    "briefly runs backwards.",
    why="Cause not investigated.",
    cause_known=False,
    documented_in=_DOC_64 + "#1-swmm-qa-networks",
    value_when_written=1.62,
    written_on=_WRITTEN,
    tolerance=0.01,
)
EXPLAINED_QA: dict[tuple[str, str], Explanation] = {
    ("test1", "flow_worst"): _QA_WORST,
    ("test2", "flow_worst"): _QA_WORST.at(0.204),
    ("test2", "depth_worst"): _QA_WORST.at(0.188),
    ("test2", "flow_peak"): _QA_SURCHARGE.at(0.104, 0.001),
    ("test2", "depth_peak"): _QA_SURCHARGE.at(0.106, 0.001),
    ("test2", "swing_ratio"): _QA_SURCHARGE,
    ("test3", "flow_worst"): _QA_WORST.at(0.230),
    ("test3", "depth_worst"): _QA_WORST.at(0.232),
    ("test3", "flow_peak"): _QA_SURCHARGE.at(0.052, 0.001),
    ("test3", "swing_ratio"): _QA_SURCHARGE.at(2.38),
    ("test4", "flow_worst"): _QA_WORST.at(0.460),
    ("test4", "depth_worst"): _QA_WORST.at(0.324),
    ("test4", "swing_ratio"): _QA_SIPHON,
    ("test5", "flow_worst"): _QA_WORST.at(0.237),
    ("test5", "depth_worst"): _QA_WORST.at(0.483),
}


def _value(number: float | None) -> float:
    """A row's number; NaN for the null a summary.json holds where there was no value."""
    return float("nan") if number is None else float(number)


def _health(row: Mapping[str, Any], run: str, repeats: int = 1) -> list[CheckItem]:
    """The health checks of one run of the reference, from its row of numbers."""
    return health_checks(
        run,
        finite=bool(row["finite"]),
        min_depth_m=float(row["min_depth_m"]),
        repeats=repeats,
        repeats_identical=row.get("deterministic") if repeats > 1 else None,
        volume_error=float(row["closure_rel"]),
        volume_limit=CLOSURE_RTOL,
        volume_basis=CLOSURE_BASIS,
    )


def qa_checks(row: Mapping[str, Any]) -> list[CheckItem]:
    """Every check and context comparison of one QA network, from ``run_qa_case``'s row."""
    case = str(row["case"])
    run = f"qa-{case}"
    items = _health(row, run, repeats=len(row["digests"]))
    matched = row.get("vs_swmm_matched")
    if matched is None:
        items.append(
            NotChecked(
                f"{run}/swmm",
                "flow and depth against SWMM 5.3 with matched options (5 checks)",
                NO_SWMM_REASON,
                run,
            )
        )
    elif "error" in matched:
        items.append(
            check_true(
                f"{run}/swmm/ran",
                f"{case}: SWMM with matched options ran to the end",
                False,
                basis="SWMM was asked for (--swmm-python); a comparison that cannot be "
                "made is not a pass",
                run=run,
            )
        )
    else:
        basis = f"against SWMM 5.3 with its options matched to the network's equations; {_FIXED}"
        for name, quantity, value, limit in (
            ("flow_worst", "largest flow difference over SWMM's largest flow",
             matched["flow"]["worst_all"], QA_WORST),
            ("depth_worst", "largest depth difference over SWMM's largest depth",
             matched["depth"]["worst_all"], QA_WORST),
            ("flow_peak", "difference of the flow peaks over SWMM's largest flow",
             matched["flow"]["peak_all"], QA_PEAK),
            ("depth_peak", "difference of the depth peaks over SWMM's largest depth",
             matched["depth"]["peak_all"], QA_PEAK),
            ("swing_ratio", "total variation of the flow over SWMM's, worst conduit",
             float(np.max(row["swing_ratio"])), QA_SWING_RATIO),
        ):  # fmt: skip
            items.append(
                check_limit(
                    f"{run}/swmm/{name}",
                    f"{case}: {quantity}",
                    float(value),
                    limit,
                    basis=f"at most {limit:g}, {basis}",
                    run=run,
                    explained=EXPLAINED_QA.get((case, name)),
                )
            )
    for label, key, reason in (
        ("swmm_published", "vs_swmm_published", SWMM_PUBLISHED_REASON),
        ("swmm4", "vs_swmm4", SWMM4_REASON),
    ):
        other = row.get(key) or {}
        if "error" in other:
            continue
        for what in ("flow", "depth"):
            scores = other.get(what)
            if scores is None:
                continue
            items.append(
                context(
                    f"{run}/{label}/{what}_worst",
                    f"{case}: largest {what} difference from {label.replace('_', ' ')}, over "
                    "its largest value",
                    float(scores["worst_all"]),
                    reason=reason,
                    run=run,
                    reference=0.0,
                    reference_name=label.replace("_", " "),
                )
            )
    return items


def kerger_checks(row: Mapping[str, Any]) -> list[CheckItem]:
    """Every check and context comparison of one Kerger run, from ``run_kerger``'s row."""
    run = str(row["run"])
    items = _health(row, run)
    judged = not row["diagnostic"]
    basis = f"against the exact Rankine-Hugoniot solution for the run's slot; {_FIXED}"
    exact = "exact solution"
    for when in KERGER_FRONT_TIMES_S:
        front = row["fronts"][f"{when:g}"]
        check_id = f"{run}/front_at_{when:g}s_m"
        quantity = f"bore position at {when:g} s, from the pipe's end"
        if judged:
            items.append(
                check_near(
                    check_id,
                    quantity,
                    _value(front["model_m"]),
                    float(front["exact_m"]),
                    KERGER_FRONT_M,
                    basis=f"±{KERGER_FRONT_M:g} m, {basis}",
                    reference_name=exact,
                    run=run,
                    unit="m",
                    explained=_slot_explained(check_id, KERGER_FRONT_M),
                )
            )
        else:
            items.append(
                context(
                    check_id,
                    quantity,
                    _value(front["model_m"]),
                    reason=DIAGNOSTIC_REASON,
                    run=run,
                    unit="m",
                    reference=float(front["exact_m"]),
                    reference_name=exact,
                )
            )
    for name, quantity, key, limit in (
        ("plateau_err_rel", "head behind the bore at 3.5 s: error as a share of the exact jump",
         "plateau_err_rel", KERGER_PLATEAU_REL),
        ("hammer_err_rel", "centre head after the water hammer: error as a share of the exact jump",
         "hammer_err_rel", KERGER_HAMMER_REL),
    ):  # fmt: skip
        check_id = f"{run}/{name}"
        if judged:
            items.append(
                check_range(
                    check_id,
                    quantity,
                    _value(row[key]),
                    -limit,
                    limit,
                    basis=f"±{100 * limit:g} % of the exact jump, {basis}",
                    run=run,
                    reference=0.0,
                    reference_name=exact,
                    explained=_slot_explained(check_id, limit),
                )
            )
        else:
            items.append(
                context(
                    check_id,
                    quantity,
                    _value(row[key]),
                    reason=DIAGNOSTIC_REASON,
                    run=run,
                    reference=0.0,
                    reference_name=exact,
                )
            )
    check_id = f"{run}/profile_l1_max_m"
    quantity = "head profile: mean absolute error, worst output time to 8 s"
    if judged:
        items.append(
            check_limit(
                check_id,
                quantity,
                _value(row["l1_max_m"]),
                KERGER_L1_M,
                basis=f"at most {KERGER_L1_M:g} m, {basis}",
                run=run,
                unit="m",
                explained=_slot_explained(check_id, KERGER_L1_M),
            )
        )
    else:
        items.append(
            context(
                check_id,
                quantity,
                _value(row["l1_max_m"]),
                reason=DIAGNOSTIC_REASON,
                run=run,
                unit="m",
                reference=0.0,
                reference_name=exact,
            )
        )
    items.append(
        context(
            f"{run}/max_head_m",
            "largest head at any node and output time",
            _value(row["max_head_m"]),
            reason=NO_LIMIT_REASON if judged else DIAGNOSTIC_REASON,
            run=run,
            unit="m",
            reference=float(row["exact_max_head_m"]),
            reference_name="largest exact head to 8 s",
        )
    )
    return items


def trajkovic_checks(row: Mapping[str, Any]) -> list[CheckItem]:
    """Every check and context comparison of one Trajkovic run, from its row."""
    run = str(row["run"])
    items = _health(row, run)
    reason = (
        DIAGNOSTIC_REASON if row["diagnostic"] else FIG4_REASON if row["figure"] != "fig3" else ""
    )
    basis = f"against the laboratory head digitised by Hodges (2020); {_FIXED}"
    lab = "laboratory"
    items.append(
        context(
            f"{run}/steady_outflow_ratio",
            "outflow over inflow at the end of the 120 s before the gate shuts",
            float(row["steady_outflow_ratio"]),
            reason=reason or NO_LIMIT_REASON,
            run=run,
            reference=1.0,
            reference_name="steady flow",
        )
    )
    for tap, scores in row["taps"].items():
        for name, quantity, model, measured, tolerance, unit in (
            ("arrival_s", "first time the head is 0.01 m above its start",
             scores["arrival_model_s"], scores["arrival_measured_s"], TRAJ_ARRIVAL_S, "s"),
            ("crown_s", "first time the head reaches the crown",
             scores["crown_model_s"], scores["crown_measured_s"], TRAJ_CROWN_S, "s"),
            ("head_m", f"head at {TRAJ_HEAD_TIME_S:g} s",
             scores["head_model_m"], scores["head_measured_m"], TRAJ_HEAD_M, "m"),
        ):  # fmt: skip
            check_id = f"{run}/{tap}/{name}"
            measured, model = _value(measured), _value(model)
            if reason or not np.isfinite(measured):
                items.append(
                    context(
                        check_id,
                        f"{tap}: {quantity}",
                        model,
                        reason=reason
                        or "the measured head never reaches this level at this tap, so "
                        "there is no measured time to compare with",
                        run=run,
                        unit=unit,
                        reference=measured,
                        reference_name=lab,
                    )
                )
                continue
            items.append(
                check_near(
                    check_id,
                    f"{tap}: {quantity}",
                    model,
                    measured,
                    tolerance,
                    basis=f"±{tolerance:g} {unit}, {basis}",
                    reference_name=lab,
                    run=run,
                    unit=unit,
                    explained=_slot_explained(check_id, tolerance),
                )
            )
        check_id = f"{run}/{tap}/rms_m"
        quantity = f"{tap}: RMS difference from the measured arrival to {TRAJ_HEAD_TIME_S:g} s"
        rms = _value(scores["rms_m"])
        if reason:
            items.append(
                context(
                    check_id,
                    quantity,
                    rms,
                    reason=reason,
                    run=run,
                    unit="m",
                    reference=0.0,
                    reference_name=lab,
                )
            )
        else:
            items.append(
                check_limit(
                    check_id,
                    quantity,
                    rms,
                    TRAJ_RMS_M,
                    basis=f"at most {TRAJ_RMS_M:g} m, {basis}",
                    run=run,
                    unit="m",
                    explained=_slot_explained(check_id, TRAJ_RMS_M),
                )
            )
    return items


# ── Driver ────────────────────────────────────────────────────────────────────


def _strip(row: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if not k.startswith("_")}


def part_qa(
    out_dir: Path, repeats: int, cases: Sequence[str], python: str | None
) -> tuple[dict[str, Any], list[CheckItem]]:
    try:
        qa_zip = require(QA_KEY, QA_ZIP)
    except MissingDataError as exc:
        print(f"qa: not run: {exc}", flush=True)
        not_run: list[CheckItem] = [
            NotChecked(
                f"qa-{case}/run",
                f"{case}, {QA_WHAT[case]}: the network was not run",
                f"the SWMM QA inputs are missing: {exc}",
                f"qa-{case}",
            )
            for case in cases
        ]
        return {"skipped": str(exc), "cases": []}, not_run
    if python is None:
        print(
            "qa: no interpreter with epaswmm (--swmm-python); the reference runs alone", flush=True
        )
    rows: list[dict[str, Any]] = []
    items: list[CheckItem] = []
    for case in cases:
        row = run_qa_case(qa_zip, case, out_dir, repeats=repeats, python=python)
        print(
            json.dumps(
                {
                    "case": case,
                    "closure_rel": row["closure_rel"],
                    "flow_worst": row.get("vs_swmm_matched", {}).get("flow", {}).get("worst_all"),
                    "depth_worst": row.get("vs_swmm_matched", {}).get("depth", {}).get("worst_all"),
                    "wall_s": round(row["wall_s"], 1),
                }
            ),
            flush=True,
        )
        rows.append(row)
        items += qa_checks(row)
    return {"swmm_python": python, "cases": rows}, items


def part_kerger(out_dir: Path) -> tuple[dict[str, Any], list[CheckItem]]:
    rows: list[dict[str, Any]] = []
    items: list[CheckItem] = []
    for label, fraction, node_area, dx in KERGER_RUNS:
        row = run_kerger(KERGER, dx, fraction, node_area)
        row["run"] = f"kerger-{label}-dx{dx:g}"
        row["variant"] = label
        row["diagnostic"] = not (label == "slot" and dx in KERGER_DX)
        items += kerger_checks(row)
        print(
            json.dumps(
                {k: row[k] for k in ("run", "plateau_err_rel", "hammer_err_rel", "l1_max_m")}
            ),
            flush=True,
        )
        rows.append(row)
    _save_kerger_plot(KERGER, rows, out_dir / "kerger.png")
    return {
        "case": KERGER.__dict__,
        "paper_slot_fraction": KERGER.paper_slot_fraction,
        "runs": [_strip(r) for r in rows],
    }, items


def part_trajkovic(out_dir: Path) -> tuple[dict[str, Any], list[CheckItem]]:
    rows: list[dict[str, Any]] = []
    items: list[CheckItem] = []
    for figure, spec in TRAJ_FIGURES.items():
        case = TrajkovicCase(slope=spec.slope)
        measured = {tap: load_digitised(ASSET_DIR / name, tap) for tap, name in spec.files.items()}
        runs = [run_trajkovic(case, dx) for dx in (*TRAJ_DX, None)]
        for run in runs:
            dx = run["dx_m"]
            grid = "workflow" if dx is None else f"dx{dx:g}"
            run["run"] = f"trajkovic-{figure}-{grid}"
            # The pipe as the workflow would lengthen it: a diagnostic beside the plan.
            run["diagnostic"] = dx is None
            run["figure"] = figure
            run["taps"] = {
                tap: tap_scores(run["_t"], run["_h"][tap], t, h, case.diameter)
                for tap, (t, h) in measured.items()
            }
            items += trajkovic_checks(run)
            print(json.dumps({"run": run["run"], "taps": run["taps"]}), flush=True)
            rows.append(run)
        _save_trajkovic_plot(figure, runs, measured, out_dir / f"trajkovic-{figure}.png")
    return {"runs": [_strip(r) for r in rows]}, items


# ── Where the crown spikes start (diagnostic, after the first run) ───────────

# A spike: a node's head more than this above the exact solution's highest head then.
SPIKE_MARGIN_M = 1.0
# Caps on the network step [s]; 1.0 is the harness's own (the bound decides).
SPIKE_DT_MAX_S = (1.0, 0.01, 0.002, 0.0005)
SPIKE_DX_M = 0.5


def spike_probe(case: KergerCase, dx: float, dt_max: float, t_end: float) -> dict[str, Any]:
    """Step the Kerger pipe (1 % slot, pipe nodes) with steps of at most ``dt_max`` and
    describe the first step that leaves a node ``SPIKE_MARGIN_M`` above the exact
    solution's highest head: when, which node, the step and the network's bound, the
    node's fill before it and what flowed in."""
    table = kerger_table(case, dx)
    n = table.n_nodes
    lateral = np.zeros(n)
    lateral[0] = lateral[-1] = case.inflow
    x = np.concatenate([[0.0], np.cumsum(table.length)])
    stages = kerger_stages(case, NETWORK_SLOT_FRACTION * case.width, t_end + 1.0)
    state = initial_state(table, np.full(n, case.depth0))
    t, steps, spike_steps, first = 0.0, 0, 0, None
    first_crown: dict[str, Any] | None = None
    max_head = float(state.depth.max())
    smallest_dt = float("inf")
    while t < t_end - 1e-12:
        bound = network_dt_bound(table, state)
        dt = min(dt_max, bound, t_end - t)
        before = state.depth.copy()
        state, _ = network_step(table, state, dt, lateral)
        steps += 1
        t += dt
        smallest_dt = min(smallest_dt, dt)
        if not np.all(np.isfinite(state.depth)):
            break
        max_head = max(max_head, float(state.depth.max()))
        if first_crown is None and (state.depth > case.height).any():
            k = int(np.argmax(state.depth))
            first_crown = {"t_s": t, "step": steps, "dt_s": dt, "node": k}
        limit = float(kerger_exact(case, stages, x, t).max()) + SPIKE_MARGIN_M
        over = np.flatnonzero(state.depth > limit)
        if over.size == 0:
            continue
        spike_steps += 1
        if first is None:
            k = int(over[np.argmax(state.depth[over])])
            nb = [j for j in (k - 1, k + 1) if 0 <= j < n]
            first = {
                "t_s": t,
                "step": steps,
                "dt_s": dt,
                "bound_s": bound,
                "node": k,
                "x_m": float(x[k]),
                "depth_before_m": float(before[k]),
                "fill_before": float(before[k] / case.height),
                "depth_after_m": float(state.depth[k]),
                "neighbours_before_m": [float(before[j]) for j in nb],
                "nodes_over_crown_before": int((before > case.height).sum()),
                "limit_m": limit,
            }
    return {
        "dx_m": dx,
        "dt_max_s": dt_max,
        "t_end_s": t,
        "steps": steps,
        "smallest_dt_s": smallest_dt,
        "max_head_m": max_head,
        "exact_max_head_m": max(s.after for s in stages if s.t0 <= t_end),
        "spike_steps": spike_steps,
        "first_spike": first,
        "first_over_crown": first_crown,
    }


def part_spikes(t_end: float) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for dt_max in SPIKE_DT_MAX_S:
        start = time.perf_counter()
        row = spike_probe(KERGER, SPIKE_DX_M, dt_max, t_end)
        row["wall_s"] = time.perf_counter() - start
        print(json.dumps(row), flush=True)
        rows.append(row)
    return {"diagnostic": True, "margin_m": SPIKE_MARGIN_M, "runs": rows}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=Path(".tmp/network-stress-bench"))
    parser.add_argument("--parts", default=",".join(PARTS))
    parser.add_argument("--cases", default=",".join(QA_CASES), help="QA networks")
    parser.add_argument(
        "--swmm-python",
        default=None,
        help="an interpreter with epaswmm for the SWMM runs (default: this one, if it has it)",
    )
    parser.add_argument(
        "--spike-t-end", type=float, default=KERGER_T_END_S, help="seconds of the spike probe"
    )
    parser.add_argument("--repeats", type=int, default=2, help="2 or more checks repeat runs")
    parser.add_argument(
        "--warmup", type=int, default=0, help="accepted; the reference is not timed"
    )
    parser.add_argument(
        "--cfl", type=float, default=None, help="accepted; the network sets its own step"
    )
    # The report passes these to every suite; the network reference has no 2D scheme or flux.
    add_scheme_argument(parser)
    add_flux_argument(parser)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    parts = [p.strip() for p in args.parts.split(",") if p.strip()]
    unknown = set(parts) - set(PARTS) - set(EXTRA_PARTS)
    if unknown:
        raise SystemExit(f"unknown parts: {sorted(unknown)}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "gates": {"CLOSURE_RTOL": CLOSURE_RTOL},
        "bands": {
            "QA_WORST": QA_WORST,
            "QA_PEAK": QA_PEAK,
            "QA_SWING_RATIO": QA_SWING_RATIO,
            "KERGER_FRONT_M": KERGER_FRONT_M,
            "KERGER_PLATEAU_REL": KERGER_PLATEAU_REL,
            "KERGER_HAMMER_REL": KERGER_HAMMER_REL,
            "KERGER_L1_M": KERGER_L1_M,
            "TRAJ_ARRIVAL_S": TRAJ_ARRIVAL_S,
            "TRAJ_CROWN_S": TRAJ_CROWN_S,
            "TRAJ_HEAD_M": TRAJ_HEAD_M,
            "TRAJ_RMS_M": TRAJ_RMS_M,
            "note": f"limits of the checks; fixed in {PLAN} before the first run",
        },
    }
    items: list[CheckItem] = []
    if "qa" in parts:
        cases = [c.strip() for c in args.cases.split(",") if c.strip()]
        python = swmm_python(args.swmm_python)
        summary["qa"], made = part_qa(args.output_dir, args.repeats, cases, python)
        items += made
    if "kerger" in parts:
        summary["kerger"], made = part_kerger(args.output_dir)
        items += made
    if "trajkovic" in parts:
        summary["trajkovic"], made = part_trajkovic(args.output_dir)
        items += made
    if "spikes" in parts:
        summary["spikes"] = part_spikes(args.spike_t_end)
    path = args.output_dir / "summary.json"
    if not any(isinstance(item, Check) for item in items):
        # Only the spike diagnostic, or the QA part without its inputs: nothing was
        # judged, so there is no verdict to give.
        path.write_text(json.dumps(summary, indent=2, default=_json) + "\n")
        missing = [item.reason for item in items if isinstance(item, NotChecked)]
        print("no check was made" + (f": {missing[0]}" if missing else ""), file=sys.stderr)
        return 2 if missing else 0
    checks = checks_summary(BENCHMARK, items)
    summary["checks"] = checks
    summary["passed"] = checks["passed"]
    path.write_text(json.dumps(summary, indent=2, default=_json) + "\n")
    print("\n".join(format_checks(checks)))
    print(json.dumps({"passed": summary["passed"]}))
    return 0 if summary["passed"] else 1


def _json(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON: {type(value)}")


if __name__ == "__main__":
    sys.exit(main())
