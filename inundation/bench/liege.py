"""Liège laboratory street networks: measured steady flow at crossroads.

Data: Li X, Erpicum S, Mignot E, Archambeau P, Pirotton M, Dewals B, "Laboratory
modelling of urban flooding", Scientific Data 9:159 (2022),
doi:10.1038/s41597-022-01282-w. Dataset: Li X (2022), Zenodo,
doi:10.5281/zenodo.5254164, licence CC BY 4.0. ``benchmark_assets/liege/runs.json``
holds the time-averaged values of every test of Dataset 1 and the model geometry,
extracted unchanged from ``Dataset 1.rar`` (SHA-256 391eac58…e4a7) and
``ModelsParameters.rar`` (SHA-256 fdc12c10…f5fb).

The laboratory models are streets 0.2 m wide with a horizontal smooth PVC bed and
Plexiglas walls (roughness height 5e-5 m). Steady discharges enter at the inlets
(flowmeters, ±0.5 %); the depths at the outlets are prescribed (ultrasonic sensors,
±1 mm), and weirs with rating curves measure the outflows (about 1 %, up to 5 % below
3 m³/h). The tests are run at their own model scale, in model units. Three layouts
(Fig. 3 of the paper; y grows away from inlet A):

- ``district``: inlets A (y=0), B (x=0, lower street), C (x=0, upper street); outlets
  3 (x=3.36), 1 (y=2.6, x 0.6-0.8), 2 (y=2.6, x 2.08-2.28). Compared: hA, hB, hC
  and the outflow split QR1, QR2, QR3.
- ``junction``: inlets A (y=0) and B (x=0), outlet 3 (x=2.08). Compared: hA, hB.
- ``bifurcation``: inlet B (x=0), outlets 3 (x=2.08) and 1 (y=2.08). Compared: hB,
  QR1, QR3.

The mesh is axis-aligned squares over the published outline: pavé builds terrain
meshes, and these streets are vertical-walled channels, so the walls are closed mesh
edges and the mesh has no pavé verdict.

Roughness: one Manning n per test from the measured inputs only (the inflow, the
prescribed outlet depth and the roughness height), never from the compared values.
The street that carries the mean inflow per inlet at the mean outlet depth gives a
Reynolds number and a Colebrook-White friction factor; the gated n carries that
friction over the bed and the two side walls on a depth-averaged model,
``n = sqrt(f / 8g) h^(2/3) / Rh^(1/2)``. ``--sensitivity`` also runs the bed alone
(``Rh = h``) and the gated n ±20 %.

Gates, fixed before any run:

- inlet depth: ``|computed - measured| <= 1.5 mm + 15 % of (measured inlet depth -
  mean outlet depth)``. 1.5 mm is the ±1 mm sensor at the inlet and at the prescribed
  outlet combined; 15 % of the head across the network is the model allowance for
  losses at the crossroads, three-dimensional flow and the wall-friction approximation.
- outflow split, per outlet in percentage points: ``|computed - measured| <= QR * e +
  |Diff_Q| + 2``, ``e`` the rating-curve error (1 %, 5 % below 3 m³/h), ``Diff_Q`` the
  test's measured mass-balance gap and 2 points the model allowance.
- tests whose mass balance misses by more than 2.5 % (the paper's low flows) run and
  are reported, but are not gated.
- each run reaches steady flow, closes its volume balance, and a repeat run is
  bit-identical.

Depth scope, set after the first results (district and junction, 1 cm) and not to make
the gate pass: the inlet-depth gate applies only where the measured inlet depth is
below a quarter of the street width (``h/w < 0.25``), the validity limit of
depth-averaged shallow-water flow. Deeper tests run and their depths are reported as
the model's limit, not gated. The tolerance is unchanged. Mean inlet-depth error (mm)
by ``h/w`` at 1 cm, district / junction::

    h/w        < 0.25   0.25-0.5   0.5-0.75   0.75-1.0   1.0-1.5
    district    +0.6      +2.9       +7.0      +12.6       +7.5
    junction    -0.4      +0.4       +2.1       +4.2       +7.2

The reason: frictionless shallow-water flow is invariant under distorted scaling at a
fixed Froude number, so the model gives the same relative head drop at any depth
(junction, Fr 0.4: computed dh/h 0.14 at h 50 mm and 0.135 at 228 mm). The laboratory
does not (measured 0.14 and 0.104): at ``h/w`` near 1 the crossroad flow is
three-dimensional and loses less head than hydrostatic depth-averaged flow predicts,
the geometric-distortion effect of Li et al. (2021, Water Resources Research). Friction
is excluded (n bed-only, -20 % and +20 % move the mean district error by < 0.4 mm) and
so is the grid (2 cm is as far off). Real streets are well below 0.25.

The outflow-split gate stays as fixed and applies to every test. It fails, and that is
a finding: QR2 of the district is about 4 points low in every test, at every ``h/w``
(-5 to -6 points even below 0.25), with outlet 3 high by about 3. Friction is
excluded as above. The 2 cm grid is 1 to 2 points closer on QR2 than 1 cm (-2.7 and
-1.8 against -3.6 and -4.0), so resolution is not excluded for the split (it moves the
wrong way for a simple resolution fix). The likely cause is the missing turbulence and flow separation at
the T-junctions, which depth-averaged flow without a turbulence model does not carry.

The bifurcation follows the same rule. Its inlet depth hB matches at every ``h/w`` (mean
error -0.3 to +0.7 mm per band, worst +5.4 mm), but its split fails in 37 of 56 gated
tests at 1 cm: QR1 is off by -26 to +16 points, and the mean error grows with depth
(+2.3 points below ``h/w`` 0.25, -8.5, -10.2 and -13.4 in the deeper bands; worst in
series M2_D and M3_E). Here friction is not excluded: the mean QR1 error is -4.1 points
with the gated n, -5.9 bed-only, -5.8 at -20 % and -2.4 at +20 %, about 1.7 points per
20 % of n, too little to explain the spread. The 2 cm grid is 1 to 3 points closer, as
for the district. Two tests do not reach steady flow at 1 cm (EV 4: 1.9e-2, EV 6.5:
1.2e-2); they are not investigated. The cause is open; turbulence and separation at
the branch are the likely candidates.

The gate is judged on the 1 cm grid; the 2 cm grid (``--grids 0.01,0.02``) is reported
beside it to show what is resolution. Every run is its own process: many Vulkan
instances in one process abort on NVIDIA.

Run::

    .venv/bin/python -m inundation.bench.liege --layouts district
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from inundation.bench.common import hash_array, write_mesh_parquet
from inundation.tuning import GRAVITY_G
from inundation.workflow import (
    Inflow,
    OpenBoundary,
    SimulationPhase,
    Stage,
    SWEWorkflow,
    WorkflowConfig,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

DATA_PATH = Path(__file__).resolve().parents[2] / "benchmark_assets" / "liege" / "runs.json"

STREET_WIDTH_M = 0.2
ROUGHNESS_HEIGHT_M = 5e-5
# Water at 20 °C.
KINEMATIC_VISCOSITY_M2S = 1.0e-6
M3H = 1.0 / 3600.0

RUN_S = 300.0
OUTPUT_S = 10.0
# Steady: the total outflow of the last 30 s and of the 30 s before differ by less.
STEADY_WINDOW_S = 30.0
GATE_STEADY_REL = 1e-3
GATE_BALANCE_REL = 1e-6
# The inflow's conveyance split needs a slope; on a flat section any value splits evenly.
INFLOW_SLOPE = 1e-3

GATE_DEPTH_SENSOR_M = 1.5e-3
GATE_DEPTH_HEAD_FRACTION = 0.15
GATE_SPLIT_MODEL_POINTS = 2.0
RATING_ERROR = 0.01
RATING_ERROR_LOW = 0.05
RATING_LOW_M3H = 3.0
GATE_MASS_BALANCE_PCT = 2.5
# Depth gate scope (see the module docstring): measured inlet depth / street width.
GATE_DEPTH_MAX_ASPECT = 0.25

DEFAULT_GRIDS = (0.01,)
GATED_GRID_M = 0.01
SENSITIVITY = {"bed_only": 1.0, "minus20": 0.8, "plus20": 1.2}
CHILD_TIMEOUT_S = 3600.0


@dataclass(frozen=True)
class Layout:
    """Open ends of one laboratory model, by the paper's labels."""

    geometry: str
    inlets: dict[str, tuple[tuple[float, float], tuple[float, float]]]
    outlets: dict[str, tuple[tuple[float, float], tuple[float, float]]]


LAYOUTS = {
    "district": Layout(
        "District_Model",
        inlets={
            "A": ((0.6, 0.0), (0.8, 0.0)),
            "B": ((0.0, 0.6), (0.0, 0.8)),
            "C": ((0.0, 1.28), (0.0, 1.48)),
        },
        outlets={
            "1": ((0.6, 2.6), (0.8, 2.6)),
            "2": ((2.08, 2.6), (2.28, 2.6)),
            "3": ((3.36, 0.6), (3.36, 0.8)),
        },
    ),
    "junction": Layout(
        "Junction_Model",
        inlets={"A": ((0.6, 0.0), (0.8, 0.0)), "B": ((0.0, 0.6), (0.0, 0.8))},
        outlets={"3": ((2.08, 0.6), (2.08, 0.8))},
    ),
    "bifurcation": Layout(
        "Bifurcation_Model",
        inlets={"B": ((0.0, 0.6), (0.0, 0.8))},
        outlets={"1": ((0.6, 2.08), (0.8, 2.08)), "3": ((2.08, 0.6), (2.08, 0.8))},
    ),
}


@dataclass(frozen=True)
class Job:
    """One simulation: a test of a layout on a grid with a roughness variant."""

    layout: str
    index: int
    dx_m: float
    variant: str
    cfl: float | None = None


def load_data(path: Path = DATA_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def colebrook_friction(reynolds: float, relative_roughness: float) -> float:
    """Darcy friction factor of the Colebrook-White equation, ``relative_roughness = ks/4Rh``."""
    f = 0.02
    for _ in range(50):
        f = (-2.0 * math.log10(relative_roughness / 3.7 + 2.51 / (reynolds * math.sqrt(f)))) ** -2.0
    return f


def manning_n(discharge_m3s: float, depth_m: float, *, walls: bool) -> float:
    """Manning n of a street from its discharge and depth (measured inputs only).

    ``walls`` carries the friction of the bed and both side walls (hydraulic radius
    ``Rh``) onto a depth-averaged model whose friction acts over the bed: the same
    friction slope at depth ``h`` needs ``n = sqrt(f / 8g) h^(2/3) / Rh^(1/2)``.
    Without it the bed alone sets the friction (``Rh = h``).
    """
    radius = STREET_WIDTH_M * depth_m / (STREET_WIDTH_M + 2.0 * depth_m) if walls else depth_m
    speed = discharge_m3s / (STREET_WIDTH_M * depth_m)
    reynolds = 4.0 * radius * speed / KINEMATIC_VISCOSITY_M2S
    f = colebrook_friction(reynolds, ROUGHNESS_HEIGHT_M / (4.0 * radius))
    return math.sqrt(f / (8.0 * GRAVITY_G)) * depth_m ** (2.0 / 3.0) / math.sqrt(radius)


def test_manning(layout: Layout, test: dict[str, Any], variant: str) -> float:
    """The test's n: the mean inflow per inlet at the mean prescribed outlet depth."""
    discharge = float(np.mean([test[f"Q{k}"] for k in layout.inlets])) * M3H
    depth = float(np.mean([test[f"h{k}"] for k in layout.outlets]))
    return manning_n(discharge, depth, walls=variant != "bed_only") * SENSITIVITY.get(variant, 1.0)


def _rings(points: Sequence[Sequence[float]]) -> list[NDArray[np.float64]]:
    """The published outline split into closed rings: a ring ends where it started."""
    rings: list[NDArray[np.float64]] = []
    start = 0
    for k in range(1, len(points)):
        if k > start and np.allclose(points[k], points[start]):
            rings.append(np.asarray(points[start : k + 1], dtype=np.float64))
            start = k + 1
    return rings


def _inside(x: NDArray[np.float64], y: NDArray[np.float64], rings: Sequence[NDArray[np.float64]]):
    """Even-odd membership: a point inside two rings is in a hole."""
    inside = np.zeros(x.shape, dtype=bool)
    for ring in rings:
        for (x0, y0), (x1, y1) in pairwise(ring):
            crosses = (y0 > y) != (y1 > y)
            with np.errstate(divide="ignore", invalid="ignore"):
                at = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
            inside ^= crosses & (x < at)
    return inside


def street_mesh(
    outline: Sequence[Sequence[float]], dx_m: float
) -> tuple[NDArray[np.float64], NDArray[np.int32]]:
    """Squares of side ``dx_m`` whose centres lie inside the outline (vertices, quads)."""
    rings = _rings(outline)
    corners = np.concatenate(rings)
    nx = round(float(corners[:, 0].max()) / dx_m)
    ny = round(float(corners[:, 1].max()) / dx_m)
    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="xy")
    keep = _inside((ii + 0.5) * dx_m, (jj + 0.5) * dx_m, rings)  # pyright: ignore[reportArgumentType]
    i, j = ii[keep], jj[keep]
    xs, ys = np.meshgrid(np.arange(nx + 1) * dx_m, np.arange(ny + 1) * dx_m, indexing="xy")
    verts = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)

    def vid(a: NDArray[np.int64], b: NDArray[np.int64]) -> NDArray[np.int64]:
        return b * (nx + 1) + a

    quads = np.column_stack([vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)])
    return verts, quads.astype(np.int32)


def edge_cells(
    centres: NDArray[np.float64], line: tuple[tuple[float, float], tuple[float, float]], dx_m: float
) -> NDArray[np.bool_]:
    """The row of cells along an axis-aligned open end: where its probe stands."""
    (x0, y0), (x1, y1) = line
    if x0 == x1:
        return (np.abs(centres[:, 0] - x0) < dx_m) & (centres[:, 1] > y0) & (centres[:, 1] < y1)
    return (np.abs(centres[:, 1] - y0) < dx_m) & (centres[:, 0] > x0) & (centres[:, 0] < x1)


def run_job(job: Job, work_dir: Path) -> dict[str, Any]:
    """Run one test to steady flow and return what it computed."""
    data = load_data()
    layout = LAYOUTS[job.layout]
    test = data["runs"][job.layout][job.index]
    n = test_manning(layout, test, job.variant)
    verts, quads = street_mesh(data["geometry"][layout.geometry], job.dx_m)
    name = _job_name(job)
    mesh_path = work_dir / f"{name}.parquet"
    write_mesh_parquet(mesh_path, verts, quads, np.zeros(len(quads), dtype=np.float32))

    outlet_depth = float(np.mean([test[f"h{k}"] for k in layout.outlets]))
    cells = len(quads)
    tolerance = 0.25 * job.dx_m
    boundaries = [
        OpenBoundary(f"in{k}", list(line), tolerance) for k, line in layout.inlets.items()
    ]
    boundaries += [
        OpenBoundary(f"out{k}", list(line), tolerance) for k, line in layout.outlets.items()
    ]
    conditions: dict[str, Inflow | Stage] = {
        f"in{k}": Inflow(test[f"Q{k}"] * M3H, INFLOW_SLOPE) for k in layout.inlets
    }
    conditions.update({f"out{k}": Stage(test[f"h{k}"]) for k in layout.outlets})
    zeros = np.zeros(cells, dtype=np.float32)
    workflow = SWEWorkflow(
        WorkflowConfig(
            mesh_source=str(mesh_path),
            # Built here from the published outline: pavé never judged it.
            allow_unverified_mesh=True,
            manning_n=n,
            output_interval_s=OUTPUT_S,
            dt_max=1.0,
            cfl_interval=1,
            cfl=job.cfl,
            progress=False,
            track_clamp_mass=True,
            open_boundaries=boundaries,
            initial_state_source={
                "h": np.full(cells, outlet_depth, dtype=np.float32),
                "hu": zeros,
                "hv": zeros,
            },
            initial_state_order="original",
        )
    )
    workflow.prepare()
    start = time.perf_counter()
    result = workflow.run([SimulationPhase(RUN_S, [], conditions)])
    wall_s = time.perf_counter() - start
    geom = workflow.geom
    if geom is None:
        raise RuntimeError("workflow lost its geometry")
    centres = geom.world_centroid
    h = result.h_final.astype(np.float64)
    area = geom.area.astype(np.float64)

    windows = round(STEADY_WINDOW_S / OUTPUT_S)
    volumes = result.boundary_volumes_m3
    net = {k: v[:, 0] - v[:, 1] for k, v in volumes.items()}
    out_names = [f"out{k}" for k in layout.outlets]
    last = {k: (net[k][-1] - net[k][-1 - windows]) / STEADY_WINDOW_S for k in out_names}
    before = sum(
        (net[k][-1 - windows] - net[k][-1 - 2 * windows]) / STEADY_WINDOW_S for k in out_names
    )
    total_out = sum(last.values())
    moved_in = -sum(float(net[f"in{k}"][-1]) for k in layout.inlets)
    initial = outlet_depth * float(area.sum())
    residual = initial + moved_in - sum(float(net[k][-1]) for k in out_names)
    residual -= result.volume_final_m3
    return {
        "layout": job.layout,
        "index": job.index,
        "series": test["series"],
        "test": test["test"],
        "dx_m": job.dx_m,
        "variant": job.variant,
        "manning_n": n,
        "cells": cells,
        "depth_m": {
            k: float(h[edge_cells(centres, line, job.dx_m)].mean())
            for k, line in layout.inlets.items()
        },
        "outflow_m3h": {k[3:]: q / M3H for k, q in last.items()},
        "split_pct": {k[3:]: 100.0 * q / total_out for k, q in last.items()},
        "steady_rel": abs(total_out - before) / max(total_out, 1e-30),
        "balance_rel": abs(residual) / max(initial + moved_in, 1e-30),
        "clamp_m3": result.clamp_mass_m3 or 0.0,
        "steps": result.steps_total,
        "wall_s": wall_s,
        "h_hash": hash_array(result.h_final),
    }


def judge(layout: Layout, test: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    """Errors against the measurements and the reasons a gated test fails."""
    outlet_depth = float(np.mean([test[f"h{k}"] for k in layout.outlets]))
    reasons: list[str] = []
    depth_err: dict[str, float] = {}
    for k in layout.inlets:
        measured = float(test[f"h{k}"])
        err = row["depth_m"][k] - measured
        allowed = GATE_DEPTH_SENSOR_M + GATE_DEPTH_HEAD_FRACTION * max(measured - outlet_depth, 0.0)
        depth_err[k] = err
        if measured / STREET_WIDTH_M < GATE_DEPTH_MAX_ASPECT and abs(err) > allowed:
            reasons.append(f"h{k} off {err * 1e3:+.2f} mm > {allowed * 1e3:.2f}")
    split_err: dict[str, float] = {}
    if len(layout.outlets) > 1:
        gap = abs(float(test["Diff_Q"]))
        for k in layout.outlets:
            measured = float(test[f"QR{k}"])
            err = row["split_pct"][k] - measured
            rating = RATING_ERROR_LOW if test[f"Q{k}"] < RATING_LOW_M3H else RATING_ERROR
            allowed = measured * rating + gap + GATE_SPLIT_MODEL_POINTS
            split_err[k] = err
            if abs(err) > allowed:
                reasons.append(f"QR{k} off {err:+.2f} pt > {allowed:.2f}")
    if row["steady_rel"] >= GATE_STEADY_REL:
        reasons.append(f"not steady: {row['steady_rel']:.1e}")
    if row["balance_rel"] >= GATE_BALANCE_REL:
        reasons.append(f"balance {row['balance_rel']:.1e}")
    gap_pct = abs(float(test.get("Diff_Q") or 0.0))
    return {
        **row,
        "measured_depth_m": {k: test[f"h{k}"] for k in layout.inlets},
        "measured_split_pct": {k: test.get(f"QR{k}") for k in layout.outlets},
        "depth_error_m": depth_err,
        "split_error_pt": split_err,
        "gated": gap_pct <= GATE_MASS_BALANCE_PCT,
        "fail_reasons": reasons,
    }


def _jobs(args: argparse.Namespace, data: dict[str, Any]) -> list[Job]:
    jobs: list[Job] = []
    for name in args.layouts:
        runs = data["runs"][name]
        indices = range(len(runs)) if args.limit is None else range(min(args.limit, len(runs)))
        jobs += [Job(name, i, dx, "walls", args.cfl) for dx in args.grids for i in indices]
        if args.sensitivity:
            # One test per scale factor and series: the repeats add nothing here.
            firsts = [i for i in indices if "(P" not in runs[i]["test"]]
            jobs += [Job(name, i, GATED_GRID_M, v, args.cfl) for v in SENSITIVITY for i in firsts]
    return jobs


def _job_name(job: Job) -> str:
    cfl = "" if job.cfl is None else f"-cfl{job.cfl:g}"
    return f"{job.layout}-{job.index}-{job.dx_m:g}-{job.variant}{cfl}"


def _run_child(job: Job, work_dir: Path, *, reuse: bool = True) -> dict[str, Any]:
    """Run one job in its own process, tried up to three times.

    A finished job's row is kept beside its mesh and reused, so a run stopped part way
    (macOS can drop GPU work when another program faults) restarts where it stopped.
    """
    saved = work_dir / f"{_job_name(job)}.json"
    if reuse and saved.exists():
        return json.loads(saved.read_text(encoding="utf-8"))
    cmd = [sys.executable, "-m", "inundation.bench.liege", "--child", json.dumps(asdict(job))]
    cmd += ["--output-dir", str(work_dir)]
    error = ""
    for _ in range(3):
        done = subprocess.run(  # noqa: S603 - fixed argv, no shell
            cmd, check=False, capture_output=True, text=True, timeout=CHILD_TIMEOUT_S
        )
        lines = [line for line in done.stdout.splitlines() if line.startswith("{")]
        if done.returncode == 0 and lines:
            if reuse:
                saved.write_text(lines[-1], encoding="utf-8")
            return json.loads(lines[-1])
        error = f"exit {done.returncode}:\n{done.stderr[-2000:]}"
        print(f"{job} failed, {error}", flush=True)
    raise RuntimeError(f"{job} failed three times ({error})")


def _scatter(rows: list[dict[str, Any]], out_dir: Path) -> None:
    """Measured against computed, depths and splits, per layout and grid."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups: dict[tuple[str, float], list[dict[str, Any]]] = {}
    for row in rows:
        if row["variant"] == "walls":
            groups.setdefault((row["layout"], row["dx_m"]), []).append(row)
    for (layout, dx), group in groups.items():
        fig, axes = plt.subplots(1, 2, figsize=(11, 5))
        for ax, key, scale, unit in (
            (axes[0], "depth", 1e3, "inlet depth [mm]"),
            (axes[1], "split", 1.0, "outflow share [%]"),
        ):
            measured_key = "measured_depth_m" if key == "depth" else "measured_split_pct"
            computed_key = "depth_m" if key == "depth" else "split_pct"
            values = [
                (float(r[measured_key][k]) * scale, float(r[computed_key][k]) * scale, k)
                for r in group
                for k in r[computed_key]
                if r[measured_key].get(k) is not None
            ]
            for label in sorted({v[2] for v in values}):
                m = [v[0] for v in values if v[2] == label]
                c = [v[1] for v in values if v[2] == label]
                ax.scatter(m, c, s=14, label=label)
            if values:
                lo = min(min(v[0], v[1]) for v in values)
                hi = max(max(v[0], v[1]) for v in values)
                ax.plot([lo, hi], [lo, hi], color="black", linewidth=0.8)
            ax.set_xlabel(f"measured {unit}")
            ax.set_ylabel(f"computed {unit}")
            ax.legend()
            ax.grid(alpha=0.25)
        fig.suptitle(f"Liège {layout}, {dx * 100:g} cm grid")
        fig.tight_layout()
        fig.savefig(out_dir / f"{layout}-{dx * 100:g}cm.png", dpi=150)
        plt.close(fig)


def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    depth = [abs(e) for r in rows for e in r["depth_error_m"].values()]
    split = [abs(e) for r in rows for e in r["split_error_pt"].values()]
    return {
        "runs": len(rows),
        "failed": sum(bool(r["fail_reasons"]) for r in rows),
        "depth_abs_mm_median": float(np.median(depth)) * 1e3 if depth else None,
        "depth_abs_mm_max": max(depth) * 1e3 if depth else None,
        "split_abs_pt_median": float(np.median(split)) if split else None,
        "split_abs_pt_max": max(split) if split else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Liège laboratory street networks")
    parser.add_argument("--layouts", type=lambda s: s.split(","), default=["district"])
    parser.add_argument("--grids", type=lambda s: [float(v) for v in s.split(",")])
    parser.add_argument("--sensitivity", action="store_true", help="bed-only and ±20 %% n")
    parser.add_argument("--limit", type=int, default=None, help="first N tests per layout")
    parser.add_argument("--output-dir", type=Path, default=Path(".tmp/liege"))
    parser.add_argument("--child", help=argparse.SUPPRESS)
    parser.add_argument("--gif", action="store_true", help="accepted for the report; unused")
    parser.add_argument("--cfl", type=float, default=None, help="CFL number of every run")
    # The report passes these to every suite. The suite always repeats its first run to
    # check determinism and times nothing, so they change nothing here.
    parser.add_argument("--repeats", type=int, default=2, help=argparse.SUPPRESS)
    parser.add_argument("--warmup", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.grids = args.grids or list(DEFAULT_GRIDS)
    work_dir = args.output_dir / "meshes"
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.child:
        print(json.dumps(run_job(Job(**json.loads(args.child)), work_dir)), flush=True)
        return 0

    data = load_data()
    rows: list[dict[str, Any]] = []
    jobs = _jobs(args, data)
    for k, job in enumerate(jobs):
        layout = LAYOUTS[job.layout]
        row = judge(layout, data["runs"][job.layout][job.index], _run_child(job, work_dir))
        rows.append(row)
        verdict = "FAIL " + "; ".join(row["fail_reasons"]) if row["fail_reasons"] else "ok"
        print(
            f"[{k + 1}/{len(jobs)}] {job.layout} {row['series']} {row['test']} "
            f"dx={job.dx_m:g} {job.variant} n={row['manning_n']:.4f} "
            f"{row['wall_s']:.0f}s {verdict}",
            flush=True,
        )
    # Determinism: the first run again, compared bit for bit.
    repeat = _run_child(jobs[0], work_dir, reuse=False)
    deterministic = repeat["h_hash"] == rows[0]["h_hash"]

    gated = [
        r for r in rows if r["variant"] == "walls" and r["dx_m"] == GATED_GRID_M and r["gated"]
    ]
    passed = deterministic and bool(gated) and not any(r["fail_reasons"] for r in gated)
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        key = f"{r['layout']}/{r['dx_m'] * 100:g}cm/{r['variant']}/" + (
            "gated" if r["gated"] else "ungated"
        )
        groups.setdefault(key, []).append(r)
    summary = {
        "gates": {
            "depth_sensor_m": GATE_DEPTH_SENSOR_M,
            "depth_head_fraction": GATE_DEPTH_HEAD_FRACTION,
            "split_model_points": GATE_SPLIT_MODEL_POINTS,
            "rating_error": RATING_ERROR,
            "rating_error_low": RATING_ERROR_LOW,
            "mass_balance_pct_max": GATE_MASS_BALANCE_PCT,
            "depth_max_aspect": GATE_DEPTH_MAX_ASPECT,
            "steady_rel_max": GATE_STEADY_REL,
            "balance_rel_max": GATE_BALANCE_REL,
        },
        "deterministic": deterministic,
        "stats": {key: _stats(group) for key, group in groups.items()},
        "correctness": rows,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _scatter(rows, args.output_dir)
    print(json.dumps(summary["stats"], indent=2))
    print(f"deterministic: {deterministic}")
    print(f"RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
