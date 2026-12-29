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

Checks (the rule is docs/implementation/72-checks-and-explanations/plan.md). Every check
passes or fails and a failed one fails the benchmark; the written explanation of a known
failure stands beside its check in the code (``NO_MIXING``) and does not change the
verdict. The limits were fixed before any run:

- inlet depth: ``|computed - measured| <= 1.5 mm + 15 % of (measured inlet depth -
  mean outlet depth)``. 1.5 mm is the ±1 mm sensor at the inlet and at the prescribed
  outlet combined; 15 % of the head across the network is the model allowance for
  losses at the crossroads, three-dimensional flow and the wall-friction approximation.
- outflow split, per outlet in percentage points: ``|computed - measured| <= QR * e +
  |Diff_Q| + 2``, ``e`` the rating-curve error (1 %, 5 % below 3 m³/h), ``Diff_Q`` the
  test's measured mass-balance gap and 2 points the model allowance.
- every run of the judged setup reaches steady flow; every run of any setup is finite,
  has no negative depth and closes its volume balance; the repeat of the first run is
  bit-identical.

Shown as context, without a verdict, each with its reason in the code:

- the depths and shares of a test whose measured mass balance misses by more than 2.5 %
  (the paper's low flows): the measurement does not close. The run is still checked on
  health and steadiness;
- an inlet depth above a quarter of the street width (the depth scope below);
- every run that is not the judged setup (1 cm grid, friction with the walls, stage
  outlets): the 2 cm grid, ``--sensitivity`` and the outlet diagnostics of effort 60.
  They carry the health checks. A run of the judged setup with another scheme
  (``--scheme``) is judged like the first-order one: the laboratory can judge it. The
  written explanations hold first-order values, so its failures show without one.

Depth scope, set after the first results (district and junction, 1 cm) and not to make
the check pass: the inlet-depth check applies only where the measured inlet depth is
below a quarter of the street width (``h/w < 0.25``), the validity limit of
depth-averaged shallow-water flow. Deeper tests run and their depths are shown as
context, the model's limit. The tolerance is unchanged. Mean inlet-depth error (mm)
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

The outflow-split check stays as fixed and applies to every test. It fails, and that is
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

Effort 60 (``docs/implementation/60-liege-flow-split``) found both. The outlet depth is
held to 0.01 mm, but the stage outlet lets the separation bubble of a branch draw water
back in through the outlet, where the facility's overflow weir passes water one way only.
With outflow-only rated outlets holding the same depths, bifurcation QR1 moves from -12
and -24 to -0.3 and -4.5 points (tests 44 and 51). What remains, and the district's QR2,
grows as numerical diffusion falls (finer grid, MUSCL): no turbulent mixing. Diagnostic
options of that effort, none of which changes a default run: ``--tests``,
``--scheme``, ``--outlet-shift-mm``, ``--outlet-rating-iterations``,
``--save-state``; every row carries ``outlet_profile``. ``--eddy-alpha`` (effort 73) adds
the missing mixing as an eddy viscosity; the gated run stays without it.

The checks are made on the 1 cm grid; the 2 cm grid (``--grids 0.01,0.02``) is shown
beside it as context, to show what is resolution. Every run is its own process: many Vulkan
instances in one process abort on NVIDIA.

Twenty of the district's 42 tests (2 of 21 for the junction, 14 of 65 for the
bifurcation) are the laboratory's second measurement of a condition, named ``(P2)``:
the same inflows and outlet depths set again, so nearly the same run.
``--first-measurements-only`` leaves them out; the validation report passes it at
standard depth. The limits do not change, but the checks are then made on the tests
that remain (21 of 22 against the laboratory, instead of 40 of 42), and the statistics
are over those.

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
from dataclasses import asdict, dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from inundation.bench.common import (
    Check,
    CheckItem,
    Explanation,
    add_flux_argument,
    add_scheme_argument,
    check_limit,
    check_near,
    checks_summary,
    context,
    format_checks,
    hash_array,
    health_checks,
    order_suffix,
    write_mesh_parquet,
)
from inundation.tuning import GRAVITY_G, SCHEMES
from inundation.workflow import (
    Inflow,
    NormalDepth,
    OpenBoundary,
    SimulationPhase,
    Stage,
    SWEWorkflow,
    WorkflowConfig,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

BENCHMARK = "liege"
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
    # Diagnostics (effort 60), off by default: the scheme, and one outlet's
    # prescribed depth moved by ``outlet_shift_m`` (``shift_outlet`` names it).
    scheme: str = "fv1_heun"
    shift_outlet: str = ""
    outlet_shift_m: float = 0.0
    # Keep the final state beside the mesh (``<name>-state.npz``); not part of the name.
    save_state: bool = False
    # Outflow-only outlets on a rating ``q = K h^(5/3)`` [m^(1/3)/s] per outlet instead of
    # the stage (``NormalDepth`` with ``S = (K n)^2``); ``rating_iteration`` names the step
    # of the search for the K that holds the prescribed depth (``rating_step``).
    outlet_rating: dict[str, float] | None = None
    rating_iteration: int = 0
    flux: str = "hllc"
    eddy_alpha: float = 0.0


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


PROFILE_ROWS = 10


def outlet_profile(
    centres: NDArray[np.float64],
    line: tuple[tuple[float, float], tuple[float, float]],
    dx_m: float,
    h_window: NDArray[np.float64],
    h: NDArray[np.float64],
    hu: NDArray[np.float64],
    hv: NDArray[np.float64],
    target_m: float,
) -> dict[str, Any]:
    """What the solver holds at an outlet: depth by cell row upstream of the open end.

    Row ``k`` is the cells whose centres stand ``(k + 1/2) dx`` inside the end. ``h_window``
    is (snapshots, cells), the snapshots of the steady window; its mean per row is
    reported against the prescribed depth, with the extrapolation of rows 0 and 1 to the
    end itself, the spread of the window means across the street, and, from the final
    state, the outward Froude number of each row-0 cell: a cell at Froude 1 or more
    releases its flow past the stage (``ghost_state``).
    """
    (x0, y0), (x1, y1) = line
    axis, across, at, lo, hi = (0, 1, x0, y0, y1) if x0 == x1 else (1, 0, y0, x0, x1)
    within = (centres[:, across] > lo) & (centres[:, across] < hi)
    inward = -1.0 if float(np.median(centres[within, axis])) < at else 1.0
    rows: list[NDArray[np.bool_]] = []
    for k in range(PROFILE_ROWS):
        place = at + inward * (k + 0.5) * dx_m
        rows.append(within & (np.abs(centres[:, axis] - place) < 0.25 * dx_m))
    mean = [float(h_window[:, r].mean()) for r in rows]
    first = rows[0]
    speed = np.where(
        h[first] > 0.0, np.stack([hu, hv])[:, first] / np.maximum(h[first], 1e-12), 0.0
    )
    outward = -inward * speed[axis]
    froude = outward / np.sqrt(GRAVITY_G * np.maximum(h[first], 1e-12))
    across_mean = h_window[:, first].mean(axis=0)
    return {
        "target_m": target_m,
        "row_depth_m": mean,
        "row_minus_target_m": [m - target_m for m in mean],
        "end_minus_target_m": 1.5 * mean[0] - 0.5 * mean[1] - target_m,
        "row0_spread_m": float(across_mean.max() - across_mean.min()),
        "row0_window_range_m": float(np.ptp(h_window[:, first].mean(axis=1))),
        "row0_froude_mean": float(froude.mean()),
        "row0_froude_max": float(froude.max()),
        "row0_supercritical": int((froude >= 1.0).sum()),
    }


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
    conditions: dict[str, Inflow | Stage | NormalDepth] = {
        f"in{k}": Inflow(test[f"Q{k}"] * M3H, INFLOW_SLOPE) for k in layout.inlets
    }
    targets = {
        k: float(test[f"h{k}"]) + (job.outlet_shift_m if k == job.shift_outlet else 0.0)
        for k in layout.outlets
    }
    if job.outlet_rating is None:
        conditions.update({f"out{k}": Stage(targets[k]) for k in layout.outlets})
    else:
        conditions.update(
            {f"out{k}": NormalDepth((job.outlet_rating[k] * n) ** 2) for k in layout.outlets}
        )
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
            scheme=job.scheme,
            flux=job.flux,
            eddy_alpha=job.eddy_alpha,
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
    if job.save_state:
        np.savez_compressed(
            work_dir / f"{name}-state.npz",
            centres=centres,
            h=result.h_final,
            hu=result.hu_final if result.hu_final is not None else np.zeros_like(result.h_final),
            hv=result.hv_final if result.hv_final is not None else np.zeros_like(result.h_final),
        )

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
        "case": _job_case(job),
        "outlet_rating": job.outlet_rating,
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
        "finite": bool(np.isfinite(h).all()),
        "min_depth_m": float(h.min()),
        "steps": result.steps_total,
        "wall_s": wall_s,
        "h_hash": hash_array(result.h_final),
        "outlet_profile": {
            k: outlet_profile(
                centres,
                line,
                job.dx_m,
                np.stack(result.snapshots[-1 - windows :]).astype(np.float64),
                h,
                (result.hu_final if result.hu_final is not None else h * 0.0).astype(np.float64),
                (result.hv_final if result.hv_final is not None else h * 0.0).astype(np.float64),
                targets[k],
            )
            for k, line in layout.outlets.items()
        },
    }


def evaluate(layout: Layout, test: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    """The run's numbers beside the measurements and the limits; no verdict.

    ``run_checks`` turns them into checks.
    """
    outlet_depth = float(np.mean([test[f"h{k}"] for k in layout.outlets]))
    depth_err: dict[str, float] = {}
    depth_allowed: dict[str, float] = {}
    for k in layout.inlets:
        measured = float(test[f"h{k}"])
        depth_err[k] = row["depth_m"][k] - measured
        depth_allowed[k] = GATE_DEPTH_SENSOR_M + GATE_DEPTH_HEAD_FRACTION * max(
            measured - outlet_depth, 0.0
        )
    split_err: dict[str, float] = {}
    split_allowed: dict[str, float] = {}
    gap_pct = abs(float(test.get("Diff_Q") or 0.0))
    if len(layout.outlets) > 1:
        for k in layout.outlets:
            measured = float(test[f"QR{k}"])
            rating = RATING_ERROR_LOW if test[f"Q{k}"] < RATING_LOW_M3H else RATING_ERROR
            split_err[k] = row["split_pct"][k] - measured
            split_allowed[k] = measured * rating + gap_pct + GATE_SPLIT_MODEL_POINTS
    return {
        **row,
        "measured_depth_m": {k: test[f"h{k}"] for k in layout.inlets},
        "measured_split_pct": {k: test.get(f"QR{k}") for k in layout.outlets},
        "depth_error_m": depth_err,
        "depth_allowed_m": depth_allowed,
        "split_error_pt": split_err,
        "split_allowed_pt": split_allowed,
        "measured_mass_balance_gap_pct": gap_pct,
    }


# ── Checks ───────────────────────────────────────────────────────────────────

_DOC_60 = "docs/implementation/60-liege-flow-split/results.md"
_FIXED = "fixed before any run"
DEPTH_BASIS = (
    "±(1.5 mm + 15 % of the measured head across the network): the ±1 mm sensors at the "
    "inlet and at the prescribed outlet combined, and the model allowance for losses at "
    f"the crossroads, three-dimensional flow and the wall-friction approximation; {_FIXED}"
)
SPLIT_BASIS = (
    "±(the weir's rating-curve error, 1 % of the share or 5 % below 3 m³/h, + the test's "
    f"measured mass-balance gap + 2 points of model allowance); {_FIXED}"
)
STEADY_BASIS = (
    "the measurements are of steady flow: the total outflow of the last 30 s and of the "
    f"30 s before differ by less than 1e-3 of it; {_FIXED}"
)
BALANCE_BASIS = (
    "the water in the streets, what entered and what left close to 1e-6 of the volume "
    f"handled; {_FIXED}"
)
MASS_BALANCE_REASON = (
    "the laboratory's own mass balance of this test misses by more than 2.5 % (the "
    "paper's low flows, where the weirs' rating curves are least accurate): the measured "
    "outflows do not add up to the measured inflow, so a difference cannot be put on the "
    "solver. The exclusion was fixed before any run"
)
DEPTH_SCOPE_REASON = (
    "the measured inlet depth is a quarter of the street width or more, outside the "
    "validity of depth-averaged shallow-water flow: there the crossroad flow is "
    "three-dimensional and loses less head than hydrostatic depth-averaged flow predicts "
    "(the geometric-distortion effect of Li et al. 2021, Water Resources Research). "
    "Friction and the grid are excluded (module docstring). Real streets are well below "
    "a quarter"
)
OTHER_SETUP_REASON = (
    "not the judged setup, which is the 1 cm grid, friction with the side walls and "
    "stage outlets: this run is the 2 cm grid, a roughness sensitivity or an outlet "
    "diagnostic of effort 60, shown beside the judged run to tell causes apart. The 2 cm "
    "grid scores better for the wrong reason, more numerical diffusion "
    f"({_DOC_60}, section 7)"
)

# The district's known failure. A share has moved when it differs by more than 0.2 points,
# a tenth of the model allowance, from its value below.
SHARE_MOVED_PT = 0.2
NO_MIXING = Explanation(
    what="In the district the share of outlet 2 is 3 to 6 points low in nearly every "
    "test, at every depth and both Froude numbers, and outlet 3 takes most of the "
    "difference.",
    why="No turbulent mixing: without a closure the only exchange across the shear layer "
    "at a branch entry is numerical diffusion, and the error grows with every step that "
    "removes diffusion (finer grid, second order). The outlet condition, the outlet-depth "
    "precision, friction and resolution are excluded for the district. A depth-averaged "
    "eddy viscosity is a solver effort, deferred in the review list "
    "(docs/implementation/55-benchmark-survey/decisions-for-review.md).",
    documented_in=_DOC_60 + "#answer",
    value_when_written=18.15,
    written_on="2026-12-28",
    tolerance=SHARE_MOVED_PT,
)
# (test index, outlet) to the computed share [%] of every district share outside its
# limit: the full run of December 2026 (all 42 tests); the first measurements were the
# same in the run of 2026-12-28.
DISTRICT_SHARE_WHEN_WRITTEN: dict[tuple[int, str], float] = {
    (0, "2"): 18.15,
    (1, "2"): 18.60,
    (2, "3"): 48.32,
    (10, "2"): 16.14,
    (10, "3"): 46.71,
    (11, "2"): 17.59,
    (11, "3"): 48.82,
    (14, "2"): 18.54,
    (14, "3"): 47.38,
    (15, "2"): 18.51,
    (16, "2"): 18.23,
    (16, "3"): 50.50,
    (17, "2"): 18.52,
    (17, "3"): 50.60,
    (18, "2"): 18.80,
    (18, "3"): 50.06,
    (19, "2"): 18.03,
    (20, "2"): 18.78,
    (21, "2"): 18.46,
    (22, "2"): 18.93,
    (23, "2"): 18.23,
    (24, "2"): 18.32,
    (25, "2"): 19.97,
    (26, "2"): 19.61,
    (27, "2"): 17.82,
    (27, "3"): 48.30,
    (28, "2"): 17.93,
    (28, "3"): 48.38,
    (31, "2"): 17.95,
    (32, "2"): 17.99,
    (32, "3"): 48.43,
    (33, "2"): 18.02,
    (34, "2"): 18.04,
    (34, "3"): 48.09,
    (35, "2"): 17.98,
    (35, "3"): 48.18,
    (38, "2"): 18.02,
    (38, "3"): 47.94,
    (39, "2"): 17.96,
    (40, "2"): 18.15,
    (41, "2"): 18.09,
}


def is_judged_setup(row: Mapping[str, Any]) -> bool:
    """The setup the laboratory judges: 1 cm, wall friction, stage outlets; any scheme."""
    plain = not row["case"] or row["case"] in SCHEMES
    return row["variant"] == "walls" and row["dx_m"] == GATED_GRID_M and plain


def run_label(row: Mapping[str, Any]) -> str:
    """``district-17``; a run of another setup also names what it changes."""
    label = f"{row['layout']}-{row['index']}"
    if row["dx_m"] != GATED_GRID_M:
        label += f"-{row['dx_m'] * 100:g}cm"
    if row["variant"] != "walls":
        label += f"-{row['variant']}"
    return label + (f"-{row['case']}" if row["case"] else "")


def run_checks(
    row: Mapping[str, Any], *, repeats: int = 1, repeats_identical: bool | None = None
) -> list[CheckItem]:
    """Every check and context comparison of one run, from ``evaluate``'s row."""
    run = run_label(row)
    name = f"{row['series']} {row['test']}"
    judged = is_judged_setup(row)
    items = health_checks(
        run,
        finite=bool(row["finite"]),
        min_depth_m=float(row["min_depth_m"]),
        repeats=repeats,
        repeats_identical=repeats_identical,
        volume_error=float(row["balance_rel"]),
        volume_limit=GATE_BALANCE_REL,
        volume_basis=BALANCE_BASIS,
    )
    steady = "change of the total outflow between the last two 30 s windows, over the outflow"
    if judged:
        items.append(
            check_limit(
                f"{run}/health/steady_rel",
                steady,
                float(row["steady_rel"]),
                GATE_STEADY_REL,
                basis=STEADY_BASIS,
                run=run,
                kind="health",
            )
        )
    else:
        items.append(
            context(
                f"{run}/steady_rel",
                steady,
                float(row["steady_rel"]),
                reason=OTHER_SETUP_REASON,
                run=run,
                high=GATE_STEADY_REL,
            )
        )
    reason = (
        OTHER_SETUP_REASON
        if not judged
        else MASS_BALANCE_REASON
        if row["measured_mass_balance_gap_pct"] > GATE_MASS_BALANCE_PCT
        else ""
    )
    lab = "laboratory"
    for k, value in row["depth_m"].items():
        measured = float(row["measured_depth_m"][k])
        allowed = float(row["depth_allowed_m"][k])
        deep = measured / STREET_WIDTH_M >= GATE_DEPTH_MAX_ASPECT
        check_id = f"{run}/depth_{k}_m"
        quantity = f"{name}: depth at inlet {k}"
        if reason or deep:
            items.append(
                context(
                    check_id,
                    quantity,
                    float(value),
                    reason=reason or DEPTH_SCOPE_REASON,
                    run=run,
                    low=measured - allowed,
                    high=measured + allowed,
                    unit="m",
                    reference=measured,
                    reference_name=lab,
                )
            )
        else:
            items.append(
                check_near(
                    check_id,
                    quantity,
                    float(value),
                    measured,
                    allowed,
                    basis=DEPTH_BASIS,
                    reference_name=lab,
                    run=run,
                    unit="m",
                )
            )
    for k, allowed in row["split_allowed_pt"].items():
        value = float(row["split_pct"][k])
        measured = float(row["measured_split_pct"][k])
        check_id = f"{run}/share_{k}_pct"
        quantity = f"{name}: share of the outflow leaving by outlet {k}"
        if reason:
            items.append(
                context(
                    check_id,
                    quantity,
                    value,
                    reason=reason,
                    run=run,
                    low=measured - allowed,
                    high=measured + allowed,
                    unit="%",
                    reference=measured,
                    reference_name=lab,
                )
            )
            continue
        written = (
            DISTRICT_SHARE_WHEN_WRITTEN.get((int(row["index"]), k))
            # The recorded shares are those of the first-order run.
            if row["layout"] == "district" and not row["case"]
            else None
        )
        items.append(
            check_near(
                check_id,
                quantity,
                value,
                measured,
                float(allowed),
                basis=SPLIT_BASIS,
                reference_name=lab,
                run=run,
                unit="%",
                explained=None if written is None else NO_MIXING.at(written),
            )
        )
    return items


def failed_ids(items: Sequence[CheckItem]) -> list[str]:
    return [item.id for item in items if isinstance(item, Check) and not item.passed]


def is_later_measurement(test: dict[str, Any]) -> bool:
    """The laboratory measured this condition again: the test's name ends in ``(P2)``.

    The first measurement of the same series and condition carries the name without the
    mark, so a test without it is a first (or the only) measurement.
    """
    return "(P" in test["test"]


def _jobs(args: argparse.Namespace, data: dict[str, Any]) -> list[Job]:
    jobs: list[Job] = []
    for name in args.layouts:
        runs = data["runs"][name]
        indices = range(len(runs)) if args.limit is None else range(min(args.limit, len(runs)))
        if args.tests is not None:
            indices = [i for i in args.tests.get(name, []) if i < len(runs)]
        if args.first_measurements_only:
            indices = [i for i in indices if not is_later_measurement(runs[i])]
        jobs += [
            Job(
                name,
                i,
                dx,
                "walls",
                args.cfl,
                args.scheme,
                save_state=args.save_state,
                flux=args.flux,
                eddy_alpha=args.eddy_alpha,
            )
            for dx in args.grids
            for i in indices
        ]
        if args.outlet_shift_mm:
            shift = args.outlet_shift_mm * 1e-3
            jobs += [
                Job(
                    name,
                    i,
                    args.grids[0],
                    "walls",
                    args.cfl,
                    args.scheme,
                    k,
                    s,
                    save_state=args.save_state,
                    flux=args.flux,
                    eddy_alpha=args.eddy_alpha,
                )
                for i in indices
                for k in LAYOUTS[name].outlets
                for s in (-shift, shift)
            ]
        if args.sensitivity:
            # One test per scale factor and series: the repeats add nothing here.
            firsts = [i for i in indices if not is_later_measurement(runs[i])]
            jobs += [
                Job(
                    name,
                    i,
                    GATED_GRID_M,
                    v,
                    args.cfl,
                    args.scheme,
                    flux=args.flux,
                    eddy_alpha=args.eddy_alpha,
                )
                for v in SENSITIVITY
                for i in firsts
            ]
    return jobs


def _job_case(job: Job) -> str:
    """What a diagnostic job changes, empty for a plain one."""
    parts = [] if job.scheme == "fv1_heun" else [job.scheme]
    if job.shift_outlet:
        parts.append(f"h{job.shift_outlet}{job.outlet_shift_m * 1e3:+g}mm")
    if job.outlet_rating is not None:
        parts.append(f"rating{job.rating_iteration}")
    return "-".join(parts)


RATING_TOLERANCE_M = 1e-4


RATING_PROBE = 1.15


def rating_step(
    layout: Layout, test: dict[str, Any], history: Sequence[dict[str, Any]]
) -> dict[str, float]:
    """The rating K of each outlet for the next run of the search for the prescribed depth.

    ``history`` is the stage run, then the rated runs so far. The first rated run takes
    a fixed-point step: outlet ``k`` passes the stage run's ``Q_k`` at its prescribed
    depth ``h_k`` when ``K = Q_k / (w h_k^(5/3))``. The outlets are coupled (the inflow
    is fixed, so one K moves every depth), so the next runs probe one outlet's K at a
    time by ``RATING_PROBE``, and from then on an affine fit of the depth errors in
    row 0 against log K through every rated run gives a Newton step, each
    K kept within half and twice its last value. Only the prescribed depths enter; the
    compared outflows never do.
    """
    outlets = list(layout.outlets)
    rated = [row for row in history if row.get("outlet_rating")]
    if not rated:
        row = history[-1]
        return {
            k: row["outflow_m3h"][k] * M3H / (STREET_WIDTH_M * float(test[f"h{k}"]) ** (5 / 3))
            for k in outlets
        }
    if len(rated) <= len(outlets):
        probe = dict(rated[0]["outlet_rating"])
        probe[outlets[len(rated) - 1]] *= RATING_PROBE
        return probe
    logk = np.array([[math.log(r["outlet_rating"][k]) for k in outlets] for r in rated])
    err = np.array(
        [[r["outlet_profile"][k]["row_minus_target_m"][0] for k in outlets] for r in rated]
    )
    # err = err[-1] + J (logk - logk[-1]), J fitted to every rated run so far.
    jac = np.linalg.lstsq(logk[:-1] - logk[-1], err[:-1] - err[-1], rcond=None)[0].T
    step = np.linalg.lstsq(jac, -err[-1], rcond=None)[0]
    step = np.clip(step, -math.log(2.0), math.log(2.0))
    return {k: float(math.exp(logk[-1, i] + step[i])) for i, k in enumerate(outlets)}


def rating_converged(row: dict[str, Any]) -> bool:
    """Every outlet's row-0 depth is within ``RATING_TOLERANCE_M`` of its target."""
    return all(
        abs(p["row_minus_target_m"][0]) < RATING_TOLERANCE_M for p in row["outlet_profile"].values()
    )


def _job_name(job: Job) -> str:
    cfl = "" if job.cfl is None else f"-cfl{job.cfl:g}"
    scheme = order_suffix(job.scheme)
    flux = "" if job.flux == "hllc" else f"-{job.flux}"
    flux += f"-eddy{job.eddy_alpha:g}" if job.eddy_alpha else ""
    shift = f"-h{job.shift_outlet}{job.outlet_shift_m * 1e3:+g}mm" if job.shift_outlet else ""
    rating = "" if job.outlet_rating is None else f"-rating{job.rating_iteration}"
    return f"{job.layout}-{job.index}-{job.dx_m:g}-{job.variant}{cfl}{scheme}{flux}{shift}{rating}"


def _run_child(job: Job, work_dir: Path, *, reuse: bool = True) -> dict[str, Any]:
    """Run one job in its own process, tried up to three times.

    A finished job's row is kept beside its mesh and reused, so a run stopped part way
    (macOS can drop GPU work when another program faults) restarts where it stopped.
    """
    saved = work_dir / f"{_job_name(job)}.json"
    if reuse and saved.exists():
        kept = json.loads(saved.read_text(encoding="utf-8"))
        # A row kept by an older harness lacks the health numbers: run it again.
        if "finite" in kept and "min_depth_m" in kept:
            return kept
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


def parse_tests(text: str) -> dict[str, list[int]]:
    """``layout:i,j;layout:k`` as the test indices per layout."""
    tests: dict[str, list[int]] = {}
    for part in text.split(";"):
        name, _, indices = part.partition(":")
        tests[name.strip()] = [int(i) for i in indices.split(",") if i.strip()]
    return tests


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
        "depth_abs_mm_median": float(np.median(depth)) * 1e3 if depth else None,
        "depth_abs_mm_max": max(depth) * 1e3 if depth else None,
        "split_abs_pt_median": float(np.median(split)) if split else None,
        "split_abs_pt_max": max(split) if split else None,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Liège laboratory street networks")
    parser.add_argument("--layouts", type=lambda s: s.split(","), default=["district"])
    parser.add_argument(
        "--grids", type=lambda s: [float(v) for v in s.split(",")], default=list(DEFAULT_GRIDS)
    )
    parser.add_argument(
        "--first-measurements-only",
        action="store_true",
        help="leave out the laboratory's second measurement of a condition, the tests "
        "named (P2): 22 of the district's 42 tests remain",
    )
    parser.add_argument("--sensitivity", action="store_true", help="bed-only and ±20 %% n")
    parser.add_argument("--limit", type=int, default=None, help="first N tests per layout")
    parser.add_argument("--output-dir", type=Path, default=Path(".tmp/liege"))
    parser.add_argument("--child", help=argparse.SUPPRESS)
    parser.add_argument("--gif", action="store_true", help="accepted for the report; unused")
    parser.add_argument("--cfl", type=float, default=None, help="CFL number of every run")
    # Diagnostics of effort 60; none of them changes a default run.
    parser.add_argument(
        "--tests",
        type=parse_tests,
        default=None,
        help="run only these tests, by index: 'bifurcation:2,22;district:17'",
    )
    add_scheme_argument(parser)
    add_flux_argument(parser)
    parser.add_argument("--eddy-alpha", type=float, default=0.0, help="eddy viscosity alpha u* h")
    parser.add_argument(
        "--outlet-shift-mm",
        type=float,
        default=0.0,
        help="also run each test with each outlet depth moved by - and + this, one at a time",
    )
    parser.add_argument("--save-state", action="store_true", help="keep each final state (npz)")
    parser.add_argument(
        "--outlet-rating-iterations",
        type=int,
        default=0,
        help="then rerun each plain test this many times with outflow-only rated outlets",
    )
    # The report passes these to every suite. The suite always repeats its first run to
    # check determinism and times nothing, so they change nothing here.
    parser.add_argument("--repeats", type=int, default=2, help=argparse.SUPPRESS)
    parser.add_argument("--warmup", type=int, default=0, help=argparse.SUPPRESS)
    return parser


def covered_tests(jobs: Sequence[Job], data: dict[str, Any]) -> dict[str, dict[str, int]]:
    """Per layout, how many of the data's tests the jobs cover."""
    return {
        name: {
            "run": len({job.index for job in jobs if job.layout == name}),
            "in_data": len(data["runs"][name]),
        }
        for name in dict.fromkeys(job.layout for job in jobs)
    }


def main() -> int:
    args = build_parser().parse_args()
    work_dir = args.output_dir / "meshes"
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.child:
        print(json.dumps(run_job(Job(**json.loads(args.child)), work_dir)), flush=True)
        return 0

    data = load_data()
    rows: list[dict[str, Any]] = []
    items: list[CheckItem] = []
    jobs = _jobs(args, data)
    covered = covered_tests(jobs, data)
    for name, count in covered.items():
        only = ", first measurements only" if args.first_measurements_only else ""
        print(f"{name}: {count['run']} of {count['in_data']} tests{only}", flush=True)
    deterministic = True
    for k, job in enumerate(jobs):
        layout = LAYOUTS[job.layout]
        row = evaluate(layout, data["runs"][job.layout][job.index], _run_child(job, work_dir))
        rows.append(row)
        if k == 0:
            # Determinism: the first run again, compared bit for bit.
            repeat = _run_child(job, work_dir, reuse=False)
            deterministic = repeat["h_hash"] == row["h_hash"]
            made = run_checks(row, repeats=2, repeats_identical=deterministic)
        else:
            made = run_checks(row)
        items += made
        failed = failed_ids(made)
        verdict = "FAIL " + "; ".join(failed) if failed else "ok"
        print(
            f"[{k + 1}/{len(jobs)}] {job.layout} {row['series']} {row['test']} "
            f"dx={job.dx_m:g} {job.variant} n={row['manning_n']:.4f} "
            f"{row['wall_s']:.0f}s {verdict}",
            flush=True,
        )
    if args.outlet_rating_iterations:
        plain = [(job, row) for job, row in zip(jobs, rows, strict=True) if not row["case"]]
        for job, row in plain:
            layout = LAYOUTS[job.layout]
            test = data["runs"][job.layout][job.index]
            history = [row]
            for step in range(1, args.outlet_rating_iterations + 1):
                rating = rating_step(layout, test, history)
                job = replace(job, outlet_rating=rating, rating_iteration=step)
                row = evaluate(layout, test, _run_child(job, work_dir))
                history.append(row)
                rows.append(row)
                items += run_checks(row)
                print(
                    f"[rating {step}] {job.layout} {row['series']} {row['test']} "
                    f"dx={job.dx_m:g} split "
                    + " ".join(f"{k} {v:+.2f}" for k, v in row["split_error_pt"].items())
                    + " outlet depth "
                    + " ".join(
                        f"{k} {p['row_minus_target_m'][0] * 1e3:+.3f}"
                        for k, p in row["outlet_profile"].items()
                    )
                    + " mm",
                    flush=True,
                )
                if rating_converged(row):
                    break

    checks = checks_summary(BENCHMARK, items)
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        key = f"{r['layout']}/{r['dx_m'] * 100:g}cm/{r['variant']}"
        key += f"/{r['case']}" if r["case"] else ""
        groups.setdefault(key, []).append(r)
    summary = {
        "limits": {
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
        "first_measurements_only": args.first_measurements_only,
        "tests_run": covered,
        "stats": {key: _stats(group) for key, group in groups.items()},
        "correctness": rows,
        "checks": checks,
        "passed": checks["passed"],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _scatter(rows, args.output_dir)
    print(json.dumps(summary["stats"], indent=2))
    print("\n".join(format_checks(checks)))
    print(f"RESULT: {'PASS' if checks['passed'] else 'FAIL'}")
    return 0 if checks["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
