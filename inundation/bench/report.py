"""Run the validation suites and the unit tests by level and render one HTML report.

Two independent choices say how much runs:

- the tier (what kind of evidence): ``analytical``, ``synthetic``, ``lab``, ``field``,
  plus the two pytest levels ``smoke`` (``-m "not gpu"``) and ``unit`` (every test);
- the depth: ``standard`` runs each case once and keeps a suite to a subset of its
  cases where the others dominate its cost; ``full`` repeats each case, warms up and
  adds the runs the validation figures need. The depth decides only which simulations
  run: every plot and animation a harness can draw from them is made at both depths
  (``--no-gif`` leaves the animations out).

Each harness runs as a subprocess through its own CLI, so the metrics are exactly the
ones the harness produces. Every run writes ``run.json`` (command, exit code, wall time,
start, tier, depth, commit, machine, status) and ``run.log`` into its own folder, which
is emptied first. ``report.html`` is rendered from the output directory alone: every
registered suite appears, also the ones not run, so running one suite refreshes its
section and leaves the others as they were.

Suites that need the GPU run one at a time, in registry order. A suite declared
``needs_gpu=False`` runs beside them, ``--cpu-jobs`` at a time (default 1; 0 runs
everything one after another). Its ``run.json`` then names the runs it overlapped, since
a wall time measured beside another run is not the time of the suite alone, and
``invocations.json`` keeps the elapsed time of each invocation next to the sum of its
runs' times.

With ``--until HH:MM`` (local time) no run starts whose expected duration would pass
that time, and at that time the live runs of both lanes are stopped as a Ctrl-C stops
them (INTERRUPTED); the report is then rendered as usual. A GPU run that ends on the
device-stall error (docs/implementation/66-gpu-device-stall/) is recorded STALLED and
run again at the end of the GPU lane, ``--stall-retries`` times.

An invocation stops before any run (exit code 2) when a dataset of a selected suite is not
on disk, and names the command that fetches it; ``--allow-missing-data`` runs anyway.

The report is written even when suites fail; the exit code reflects the runs of this
invocation (0 = every one passed, has known failures only, or was skipped for absent
data). KNOWN FAILURES is the verdict of a suite whose failed checks are all explained,
unchanged since the explanation was written, and of a known cause.

Run (macOS host, MoltenVK, needs an unsandboxed shell)::

    .venv/bin/python -m inundation.bench.report --list
    .venv/bin/python -m inundation.bench.report --tiers smoke,analytical
    .venv/bin/python -m inundation.bench.report --suites liege --depth full
    .venv/bin/python -m inundation.bench.report --render-only

or through the dev container::

    just validate --list
"""

from __future__ import annotations

import argparse
import contextlib
import heapq
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, fields
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, cast

from inundation.bench import external_data
from inundation.bench.common import (
    CHECKS_VERSION,
    checks_line,
)
from inundation.bench.external_data import RECIPE
from inundation.tuning import DEVICE_STALL_ENV, FLUXES, SCHEMES

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from typing import Any

DEFAULT_OUTPUT_ROOT = "validation"
REPO_ROOT = Path(__file__).resolve().parents[2]

# What kind of evidence a suite gives. "synthetic" is a designed test without a
# measurement: the EA tests against other packages or a numerical reference.
TIERS = ("analytical", "synthetic", "lab", "field")
# The unit tests are selected like a tier: without a GPU, or all of them.
PYTEST_TIERS = ("smoke", "unit")
DEPTHS = ("standard", "full")
# Selected when neither --tiers nor --suites is given: "unit" is left out, it needs a GPU
# for some fourteen minutes and "smoke" stands in for it.
DEFAULT_TIERS = ("smoke", *TIERS)

RUN_JSON = "run.json"
RUN_LOG = "run.log"
INVOCATIONS_JSON = "invocations.json"
# Written by the solver where it raises the device-stall error (tuning.note_device_stall).
STALL_JSON = "device-stall.json"
# A summary.json a stalled run still wrote is moved here: a stalled run has no result.
STALLED_SUMMARY = "summary.stalled.json"
# First on PYTHONPATH of a run declared to need no GPU: its kp.py refuses the import of
# the Vulkan binding, so the run cannot open a device beside the suite that holds it.
NO_GPU_PATH = Path(__file__).resolve().parent / "no_gpu"


@dataclass(frozen=True)
class SuiteSpec:
    """One benchmark harness, its tier, and the flags each depth adds."""

    name: str
    module: str
    title: str
    description: str
    tier: str
    # The flags that turn on what the harness draws only when asked (its animations).
    # Passed at both depths; --no-gif leaves them out.
    gif_args: tuple[str, ...]
    # Takes --schemes: runs first order and a second-order scheme side by side.
    compares_orders: bool = False
    # Standard depth: keeps the suite to a subset of its cases, or to one run per condition.
    standard_args: tuple[str, ...] = ()
    # Full depth: the runs beyond the harness's defaults that the validation figures use.
    full_args: tuple[str, ...] = ()
    # Entries of benchmark_assets/_external/manifest.json the harness reads. Without one
    # a suite is skipped, or runs thinner: dambreak_building leaves out the laboratory
    # velocities, network_stress its SWMM QA part, river_floodplain the extent comparison.
    datasets: tuple[str, ...] = ()
    # False for a harness that never reaches the solver. It then runs beside the suites
    # that hold the GPU, with the Vulkan binding made unimportable. A test compares this
    # with what the harness imports.
    needs_gpu: bool = True


@dataclass(frozen=True)
class PytestSpec:
    """One level of the unit tests; its name is also its tier."""

    name: str
    title: str
    marker_args: tuple[str, ...]
    # Also true for smoke: collecting the tests opens a device once to decide the
    # requires_vulkan skips, and the test files import the solver modules, so the level
    # can neither run with the binding blocked nor safely beside a suite on the GPU.
    needs_gpu: bool = True

    @property
    def folder(self) -> str:
        return f"pytest-{self.name}"


PYTEST_LEVELS: tuple[PytestSpec, ...] = (
    PytestSpec("smoke", 'Unit tests without a GPU (pytest -m "not gpu")', ("-m", "not gpu")),
    PytestSpec("unit", "Unit tests, all (pytest)", ()),
)


SUITES: tuple[SuiteSpec, ...] = (
    SuiteSpec(
        name="dambreak",
        module="inundation.bench.dambreak",
        title="1D dam-break (Stoker/Ritter analytical)",
        description=(
            "Purpose: 1D analytical dam-break regression against the Stoker and Ritter solutions.\n"
            "Setup: 1000 m × 10 m flat channel with the dam at x=500 m; upstream depth is 10 m, "
            "and the Stoker downstream depth is 1 m while the Ritter case is dry-bed.\n"
            "Forcing and runtime: instantaneous dam removal, frictionless/minimal Manning floor, "
            "20 s run.\n"
            "Validation: depth error against the exact solution, the water beyond Ritter's "
            "front, volume conservation, and determinism. The front positions are context."
        ),
        tier="analytical",
        gif_args=("--gif",),
    ),
    SuiteSpec(
        name="radial_dambreak",
        module="inundation.bench.radial_dambreak",
        title="Radial dam-break (axisymmetric FV reference)",
        description=(
            "Purpose: circular 2D dam-break regression and Cartesian-grid isotropy check.\n"
            "Setup: 40 m × 40 m flat square with a centered radius-2.5 m water column; inner "
            "depth is 2.5 m and outer depth is 0.5 m.\n"
            "Forcing and runtime: instantaneous collapse over minimal friction, 1.5 s run.\n"
            "Reference and validation: compared with a fine radial reference using depth-error, "
            "front-radius, isotropy, volume-conservation, and determinism checks."
        ),
        tier="analytical",
        gif_args=("--gif", "--gif-2d"),
    ),
    SuiteSpec(
        name="disconnected_water_body",
        module="inundation.bench.disconnected_water_body",
        title="EA Test 1 — disconnected water body",
        description=(
            "Purpose: a level boundary that fills and drains, and a water body cut off from it.\n"
            "Setup: published 700 m × 100 m sloping floodplain with one depression at 10 m "
            "resolution; still water at 9.7 m.\n"
            "Forcing and runtime: the published water level on one side (raised to 10.35 m, "
            "held, lowered back), 20 h run.\n"
            "Validation: peak level, final level against the terrain's sill, a level pond, "
            "the balance through the boundary, and determinism."
        ),
        tier="synthetic",
        gif_args=("--gif",),
        compares_orders=True,
    ),
    SuiteSpec(
        name="floodplain_depressions",
        module="inundation.bench.floodplain_depressions",
        title="EA Test 2 — floodplain depressions",
        description=(
            "Purpose: EA Test 2 wetting/drying and basin-filling case.\n"
            "Setup: 2000 m × 2000 m DEM domain at 20 m resolution, initially dry, with Manning "
            "n=0.03.\n"
            "Forcing and runtime: western-edge inflow represented by near-boundary volume sources "
            "following the published hydrograph, 48 h run.\n"
            "Validation: levels and arrivals at the 16 points against the packages' ranges; "
            "volume conservation, pond storage and sill behavior, far-column dryness, and "
            "determinism."
        ),
        tier="synthetic",
        gif_args=("--gif",),
    ),
    SuiteSpec(
        name="momentum_obstruction",
        module="inundation.bench.momentum_obstruction",
        title="EA Test 3 — momentum over an obstruction",
        description=(
            "Purpose: EA Test 3 momentum-over-obstruction case.\n"
            "Setup: 300 m × 100 m DEM domain at 2 m resolution, initially dry, Manning n=0.01, "
            "with two depressions separated by a crest.\n"
            "Forcing and runtime: the published hydrograph is represented by near-boundary volume "
            "sources, 900 s run.\n"
            "Validation: levels and speeds at the two points against the packages' ranges; "
            "volume, pond-level, control, and determinism checks. The first pond and "
            "crest isolation are controls; water retained in the second depression is the momentum "
            "signature."
        ),
        tier="synthetic",
        gif_args=("--gif",),
    ),
    SuiteSpec(
        name="flood_propagation",
        module="inundation.bench.flood_propagation",
        title="EA Test 4 — flood-front propagation",
        description=(
            "Purpose: EA Test 4 flood-front-speed case.\n"
            "Setup: 1000 m × 2000 m flat dry domain at 5 m resolution with Manning n=0.05.\n"
            "Forcing and runtime: western-wall line inflow represented by volume sources following "
            "the published hydrograph, 5 h run.\n"
            "Reference and validation: at 2 h, compare with an axisymmetric radial reference for "
            "arrival time, depth, speed, isotropy, volume conservation, and determinism."
        ),
        tier="synthetic",
        gif_args=("--gif",),
    ),
    SuiteSpec(
        name="valley_flooding",
        module="inundation.bench.valley_flooding",
        title="EA Test 5 — valley flooding",
        description=(
            "Purpose: a dam-failure wave down a real valley: travel times, peak levels and "
            "speeds, and the water settling at the bottom.\n"
            "Setup: published valley terrain, 19 km² modelled at 50 m resolution, dry bed, "
            "closed boundaries.\n"
            "Forcing and runtime: published inflow, 3 000 m³/s at its peak and 9.45 million m³ "
            "in all, 30 h run.\n"
            "Validation: arrival at the bottom of the valley and peak speeds against the ranges "
            "the report states for the full shallow-water packages, volume conservation, the "
            "lower pond at rest, and determinism."
        ),
        tier="synthetic",
        gif_args=("--gif",),
        compares_orders=True,
    ),
    SuiteSpec(
        name="dambreak_building",
        module="inundation.bench.dambreak_building",
        title="EA Tests 6A and 6B — dam break past a building",
        description=(
            "Purpose: shocks, a hydraulic jump and the wake behind a building.\n"
            "Setup: published flume of the Soares-Frazão and Zech experiment, 99 m × 3.6 m "
            "with a 1 m dam opening and one building; 6A at laboratory size on a 0.1 m grid, "
            "6B twenty times larger on a 2 m grid; first and second order.\n"
            "Forcing and runtime: still water at 0.4 m above the dam and 0.02 m below "
            "(8 m and 0.4 m in 6B), closed walls, 2 min and 30 min.\n"
            "Validation: level above the dam against the report's Figure 4.25, arrival and "
            "peak behind the building, volume conservation, and determinism."
        ),
        tier="lab",
        gif_args=("--gif",),
        datasets=("ea-test6a-lab",),
        compares_orders=True,
    ),
    SuiteSpec(
        name="coruna",
        module="inundation.bench.coruna",
        title="A Coruña rain street — measured rainfall-runoff",
        description=(
            "Purpose: rain on a real-scale laboratory street against measured depths and "
            "inlet flows (Sañudo et al., Zenodo 7941067, CC BY 4.0).\n"
            "Setup: 100 m² T-intersection street, the 5 cm lidar DEM as the mesh, n=0.016; "
            "the grate and, in the free variant, the four inlets are overfalls.\n"
            "Forcing and runtime: measured rain maps, 30, 50 and 80 mm/h for 240 s; measured "
            "inlet flows as sinks in the prescribed variant; 600 s runs.\n"
            "Validation: the free inlets' timing and share of the flow in all six tests, and "
            "in T01 to T03 the total inlet flow and the grate flow, against the measurements; "
            "finite, positivity, volume balance and determinism in every run. The gauge "
            "depths are context: their rises are below the DEM's accuracy."
        ),
        tier="lab",
        gif_args=(),
        # The checks against the laboratory sit on the free variant at n 0.016, in all six
        # tests; the prescribed variant and the two other Manning values carry health
        # checks only and are left to full depth.
        standard_args=("--variants", "free", "--manning", "0.016"),
    ),
    SuiteSpec(
        name="coruna_network",
        module="inundation.bench.coruna_network",
        title="A Coruña rain street with its sewer — drainage network against measurements",
        description=(
            "Purpose: the drainage network's street inlets and pipes against the measured "
            "inlet and outfall flows of the same laboratory street (Zenodo 7941067).\n"
            "Setup: the coruna street with each 0.5 m × 0.2 m inlet as one cell and a weir "
            "inlet of the generic coefficients; the dataset's sewer of four manholes, six "
            "pipes and a free outfall; roofs and manhole covers as lateral inflow.\n"
            "Forcing and runtime: measured rain maps, 30, 50 and 80 mm/h for 240 s (T01 to "
            "T03); 600 s runs.\n"
            "Validation: inlet shares and timing, grate flow, and outfall flow, timing and "
            "volume against the measurements; network tally, street and network balance, "
            "and determinism in every run. The runs without cover sinks are judged on "
            "health only."
        ),
        tier="lab",
        gif_args=(),
    ),
    SuiteSpec(
        name="network_stress",
        module="inundation.bench.network_stress",
        title="Drainage network stress cases — SWMM QA networks and mixed pipe flow",
        description=(
            "Purpose: the drainage network's float64 reference on layouts and regimes its "
            "own SWMM tests do not cover.\n"
            "Setup: the five SWMM 5 QA challenge networks (flat, constriction, drop, "
            "inverted siphon, offsets; `just benchmark-data swmm-qa`); Kerger et al. (2011) "
            "crossing pressurisation bores in a closed box pipe; Trajkovic et al. (1999) "
            "Type A, a 0.1 m pipe filling behind a shut gate.\n"
            "Forcing and runtime: the QA inputs' own hydrographs, 5 to 12 h; constant "
            "inflow, 8 s (Kerger) and 120 s spin-up plus 30 s shut (Trajkovic). CPU only.\n"
            "Validation: depth and flow errors per node and conduit against SWMM 5.3 (with "
            "--swmm-python), the exact Rankine-Hugoniot solution and the digitised "
            "laboratory heads of Trajkovic's Figure 3; finite, non-negative, volume closure "
            "and determinism in every run. The diagnostic runs and Figure 4 are context."
        ),
        tier="synthetic",
        gif_args=(),
        datasets=("swmm-qa",),
        needs_gpu=False,
    ),
    SuiteSpec(
        name="parabolic_bowl",
        module="inundation.bench.parabolic_bowl",
        title="Thacker parabolic bowl (exact wetting and drying)",
        description=(
            "Purpose: repeated wetting and drying against an exact solution.\n"
            "Setup: frictionless paraboloid, 4 m × 4 m at 200 × 200 cells, tilted planar "
            "surface, so the shoreline moves across cells every period.\n"
            "Forcing and runtime: none, three periods.\n"
            "Validation: depth error, thin-film speed, clamp mass, volume, and determinism."
        ),
        tier="analytical",
        gif_args=(),
    ),
    SuiteSpec(
        name="exact_solutions",
        module="inundation.bench.exact_solutions",
        title="Exact solutions (Toro Riemann tests, Dressler, Thacker radial)",
        description=(
            "Purpose: convergence to exact and first-order analytical solutions.\n"
            "Setup: Toro's five Riemann tests on a 50 m window (100 to 800 cells), "
            "Dressler's dam break with Manning n 0.02 (500 to 4000 cells), Thacker's "
            "radial paraboloid (50² to 400², three periods); first order and MUSCL.\n"
            "Validation: first-order depth L1 at the finest grid against 1.5 times a "
            "float64 textbook HLL scheme, fitted order and Dressler's friction effect, at "
            "both orders on the first-order limits; finite, non-negative, volume and "
            "bit-identical repeats."
        ),
        tier="analytical",
        gif_args=(),
        compares_orders=True,
    ),
    SuiteSpec(
        name="open_boundary",
        module="inundation.bench.open_boundary",
        title="Open boundaries (analytical cases and basin exchange)",
        description=(
            "Purpose: water leaving and entering a mesh at named stretches.\n"
            "Setup: straight channels. Uniform flow, Ritter and Stoker dam breaks leaving a "
            "cut, a lake held by its own level, M1 and M2 backwater, and one channel run "
            "whole and in two basins.\n"
            "Forcing and runtime: discharge inflow, normal depth, stage and free outflow.\n"
            "Validation: analytic depth, measured volume balance, clamp mass, and the volume "
            "passed between basins."
        ),
        tier="analytical",
        gif_args=(),
    ),
    SuiteSpec(
        name="liege",
        module="inundation.bench.liege",
        title="Liège laboratory urban district (measured steady flow)",
        description=(
            "Purpose: depths and outflow split against laboratory measurements "
            "(Li et al. 2022, Sci Data 9:159, CC BY 4.0).\n"
            "Setup: the district model at its own scale, streets 0.2 m wide, smooth flat bed, "
            "1 cm squares; Manning n per test from Colebrook-White with the side walls.\n"
            "Forcing and runtime: measured inflows at three inlets, measured depths at three "
            "outlets, 300 s to steady flow, one process per test.\n"
            "Validation: inlet depths within 1.5 mm plus 15 % of the head across the network, "
            "outflow shares within the measurement error plus 2 points, balance, determinism."
        ),
        tier="lab",
        gif_args=(),
        # 20 of the 42 district tests are the laboratory's second measurement of a
        # condition already run; they are left to full depth.
        standard_args=("--first-measurements-only",),
    ),
    SuiteSpec(
        name="swashes",
        module="inundation.bench.swashes",
        title="SWASHES analytic solutions",
        description=(
            "Purpose: compare against SWASHES (Delestre et al. 2013) analytic solutions.\n"
            "Setup: SWASHES' own beds, initial states, open boundaries and Manning "
            "coefficients: steady flow over a bump (subcritical, transcritical, with shock), "
            "emerged lake at rest, MacDonald channels with friction, and Thacker's 1D and 2D "
            "oscillations.\n"
            "Reference and validation: the SWASHES program evaluated at the mesh's cell centres; "
            "depth L1, discharge, and mass balance against the open-boundary volumes."
        ),
        tier="analytical",
        gif_args=(),
    ),
    SuiteSpec(
        name="rain_runoff",
        module="inundation.bench.rain_runoff",
        title="Rain against the kinematic wave",
        description=(
            "Purpose: rain on a dry slope against kinematic-wave references.\n"
            "Setup: a 100 m plane at slopes 0.002 to 0.05 under 50 to 200 mm/h with a "
            "normal-depth or free outlet; the tilted V-catchment (two 800 m x 1000 m "
            "hillslopes and a 20 m channel) under 10.8 mm/h for 90 min.\n"
            "Forcing and runtime: rain, then recession; first order and MUSCL.\n"
            "Reference and validation: the Woolhiser-Liggett rising hydrograph and its "
            "recession on the plane (hydrograph, equilibrium, half-rise and half-recession "
            "times, mass); the V-catchment against a kinematic plane-and-channel solution. "
            "The free-outlet plane, the plane near the kinematic limit and the spread of "
            "the published models are context."
        ),
        tier="analytical",
        gif_args=(),
        # The three planes at slope 0.01 and 0.25 m cells; the steep plane, the 1 m planes
        # and the V-catchment are judged too and run at full depth.
        standard_args=("--cases", "plane_s1_i50,plane_s1_i100,plane_s1_i200"),
        compares_orders=True,
    ),
    # EA Test 8: the dataset stays out of git; without `just benchmark-data ea-test8`
    # both suites stop before running and the report shows them as skipped.
    SuiteSpec(
        name="urban_rain_source",
        module="inundation.bench.urban_rain_source",
        title="EA Test 8A — rain and a point source over an urban area",
        description=(
            "Purpose: rain and a surcharging culvert flooding a real street layout.\n"
            "Setup: Cockenzie Street, Glasgow, published 2010 LiDAR modelled at 2 m; "
            "Manning n 0.02 on roads and pavements, 0.05 elsewhere; dry bed, closed "
            "boundaries; first order and MUSCL.\n"
            "Forcing and runtime: 400 mm/h rain from minute 1 to 4 and a point source "
            "peaking at 5 m³/s between minutes 20 and 55, 5 h run.\n"
            "Validation: levels and speeds at the points against the packages' ranges, and "
            "within 0.04 m of HEC-RAS where the report draws no range; volume, positivity "
            "and determinism."
        ),
        tier="synthetic",
        gif_args=("--gif",),
        datasets=("ea-test8",),
        compares_orders=True,
    ),
    SuiteSpec(
        name="urban_surcharge",
        module="inundation.bench.urban_surcharge",
        title="EA Test 8B — a surcharging pipe floods a street",
        description=(
            "Purpose: a pipe in the drainage network surcharging through one manhole onto "
            "the street.\n"
            "Setup: the Test 8A site without buildings; a 1.4 m culvert, 1 340 m long, free "
            "outfall; dry street, closed boundaries; first order and MUSCL.\n"
            "Forcing and runtime: baseflow spin-up, then the published pipe inflow rising "
            "from 1.6 to 6.28 m³/s, 5 h run.\n"
            "Validation: street and network balance, a dry street after the spin-up, "
            "positivity and determinism; manhole volume and peak discharge and point "
            "levels and speeds against the packages' ranges. The manhole's timing is "
            "context."
        ),
        tier="synthetic",
        gif_args=("--gif",),
        datasets=("ea-test8",),
        compares_orders=True,
    ),
    # Merewether: the geometry stays out of git; without `just benchmark-data merewether`
    # the suite stops before running and the report shows it as skipped.
    SuiteSpec(
        name="merewether",
        module="inundation.bench.merewether",
        title="Merewether — urban flood through 59 buildings (ARR Project 15)",
        description=(
            "Purpose: steep urban overland flow around buildings, with flood marks, a physical "
            "model and two packages to compare with.\n"
            "Setup: WRL's 1 m topography of a Merewether (Newcastle, NSW) street block, "
            "buildings cut out of the grid, Manning n 0.02 on roads and 0.04 elsewhere; dry "
            "start, free outflow north and east; first order and MUSCL.\n"
            "Forcing and runtime: 19.7 m³/s held over a 10 m circle upstream, 1 000 s.\n"
            "Validation: balance through the edges, positivity, steadiness and determinism; the "
            "steady level at five flood marks against the physical model and the marks "
            "(ARR Table 4) and against MIKE FLOOD and TUFLOW (Table 8). Tables 9 and 10 "
            "are context."
        ),
        tier="field",
        gif_args=("--gif",),
        datasets=("merewether",),
        compares_orders=True,
    ),
    # Malpasset: the TELEMAC mesh stays out of git; without `just benchmark-data malpasset`
    # the suite stops before running and the report shows it as skipped.
    SuiteSpec(
        name="malpasset",
        module="inundation.bench.malpasset",
        title="Malpasset dam break (1959) — field and physical-model data",
        description=(
            "Purpose: a real dam-break wave over steep dry terrain to the sea, against the "
            "measurements and published models.\n"
            "Setup: the openTELEMAC mesh (1931 IGN map) interpolated to 20 m and 10 m "
            "grids; reservoir at 100 m, sea at 0 m, valley dry, closed boundary; Strickler "
            "30 and 40.\n"
            "Forcing and runtime: instantaneous total breach, 4000 s run.\n"
            "Validation: on the 20 m run at Strickler 30, the transformer arrival times "
            "against the published models' envelope, the error at the police marks and at "
            "the 1:400 model gauges against the worst published model, and the gauges' "
            "arrivals against the measured ones; volume, positivity and determinism in "
            "every run. Single marks and peaks, the 10 m run and Strickler 40 are context."
        ),
        tier="field",
        gif_args=("--gif",),
        datasets=("malpasset",),
        compares_orders=True,
    ),
    SuiteSpec(
        name="river_floodplain",
        module="inundation.bench.river_floodplain",
        title="EA Test 7: River Severn at Upton, river and floodplains (fully 2D)",
        description=(
            "Purpose: a 72 h river flood over three embanked floodplains with a culvert, a "
            "sluice and a road opening, against the EA SC120002 packages and HEC-RAS 2D.\n"
            "Setup: the 1 m DEM on a 20 m grid; the river from the 42 cross-sections "
            "burned into it (n 0.028, floodplain 0.04); bank and embankment breaklines as "
            "raised cells; Pool Brook culvert as a link; initial level 9.8 m.\n"
            "Forcing and runtime: the upstream hydrograph (200 to 1000 m^3/s) as an inflow "
            "boundary, the downstream rating imposed by updating a stage boundary every "
            "300 s from the measured outflow; 72 h.\n"
            "Validation: volume, positivity and determinism; river and floodplain "
            "levels and the final wet extent against the packages' envelope and HEC-RAS "
            "RD-51. A run on another grid is context."
        ),
        tier="synthetic",
        gif_args=("--gif",),
        datasets=(
            "ea-test7",
            "ea-test6a-lab",
        ),
        # The validation figures use the 20 m, 10 m and 20 m second-order runs.
        full_args=("--dx", "20,10", "--schemes", "fv1_heun,muscl_heun"),
        compares_orders=True,
    ),
)


# A skipped suite (external data absent) does not fail the report.
# Checks failed, and every one is explained, unchanged and of a known cause. Derived from
# the checks when results are read (``verdict``); run.json keeps the harness's own FAIL.
KNOWN_FAILURES = "KNOWN FAILURES"
SUITE_OK = ("PASS", KNOWN_FAILURES, "SKIP")
# A run that says nothing good: failed gates, a crash, or a run that never finished.
SUITE_BAD = ("FAIL", "ERROR", "INTERRUPTED", "STALLED")
# The device stopped running submitted work (effort 66): the run has no result, and the
# code under test is not what failed.
STALLED = "STALLED"
NOT_RUN = "NOT RUN"
# A folder from before run.json existed: results, but no exit code, time or commit.
RECORDED = "RECORDED"


# ── Run records ──────────────────────────────────────────────────────────────


@dataclass
class RunRecord:
    """``run.json``: what ran, on which code and machine, and how it ended.

    Written with status ``RUNNING`` before the process starts and again when it ends, so
    a run that was cut off (the report killed, the machine restarted) is still on disk.
    """

    name: str
    kind: str  # "suite" or "pytest"
    tier: str
    depth: str
    argv: list[str]
    started_utc: str
    git_sha: str | None
    git_dirty: bool | None
    platform: str
    python: str
    status: str = "RUNNING"
    exit_code: int | None = None
    wall_s: float | None = None
    skip_reason: str | None = None
    # Every entry of the external-data manifest, and whether it was on disk when the run
    # started. None in a record from before this was written.
    datasets: dict[str, bool] | None = None
    # Whether the run was given the GPU; False means the Vulkan binding was blocked.
    needs_gpu: bool | None = None
    # The runs that were live at some time during this one, so its wall time was measured
    # under their load; empty when it ran alone. None in a record from before the lanes.
    beside: list[str] | None = None
    # started_utc of the invocation that made the run (invocations.json).
    invocation: str | None = None
    # The counts of the suite's checks block (common.checks_summary) as the run wrote it;
    # None for a pytest level, a suite without the block, or an older record.
    checks: dict[str, int] | None = None
    # One entry per attempt of this run in its invocation, the present one last: attempt
    # (from 1), started_utc, wall_s, exit_code, status. More than one only after a device
    # stall; an earlier attempt's log is kept as run.attempt-<n>.log. None in an older record.
    attempts: list[dict[str, Any]] | None = None

    def write(self, folder: Path) -> None:
        tmp = folder / (RUN_JSON + ".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
        tmp.replace(folder / RUN_JSON)

    @classmethod
    def read(cls, folder: Path) -> RunRecord | None:
        """The folder's record, or None when it has none; unknown keys are ignored."""
        path = folder / RUN_JSON
        if not path.is_file():
            return None
        parsed: object = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError(f"{path}: not a JSON object")
        raw = cast("dict[str, object]", parsed)
        known = {f.name for f in fields(cls)}
        return cls(**cast("dict[str, Any]", {k: v for k, v in raw.items() if k in known}))


def git_state(repo_root: Path) -> tuple[str | None, bool | None]:
    """HEAD's sha and whether tracked files differ from it; (None, None) outside git."""

    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(  # noqa: S603 - fixed argv, no shell
                ["git", *args],  # noqa: S607 - git from PATH, as the developer's shell has it
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError:
            return None
        return done.stdout if done.returncode == 0 else None

    sha = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no")
    if sha is None or status is None:
        return None, None
    return sha.strip(), bool(status.strip())


def datasets_present(root: Path | None = None) -> dict[str, bool]:
    """Each manifest dataset and whether all its files are on disk (a link counts)."""
    root = external_data.EXTERNAL_ROOT if root is None else root
    return {
        key: external_data.is_present(dataset, root)
        for key, dataset in external_data.load_manifest().items()
    }


def missing_datasets(chosen: Sequence[SuiteSpec]) -> dict[str, list[str]]:
    """Each dataset the chosen suites read that is not on disk, and those suites."""
    present = datasets_present()
    missing: dict[str, list[str]] = {}
    for spec in chosen:
        for key in spec.datasets:
            if not present.get(key, False):
                missing.setdefault(key, []).append(spec.name)
    return missing


def missing_text(missing: Mapping[str, Sequence[str]]) -> str:
    """What is missing, which suites read it, and the command that fetches it."""
    return "\n".join(
        [
            "datasets missing for the selected suites:",
            *(f"  {key}: read by {', '.join(suites)}" for key, suites in missing.items()),
            f"fetch: {RECIPE} {' '.join(missing)}",
        ]
    )


def absent_datasets(spec: SuiteSpec, record: RunRecord | None) -> list[str] | None:
    """The suite's datasets that were not on disk for this run; None when not recorded."""
    if record is None or record.datasets is None:
        return None
    return [key for key in spec.datasets if not record.datasets.get(key, False)]


def checks_block(summary: dict[str, object] | None) -> dict[str, Any] | None:
    """The ``checks`` block of a summary.json (common.checks_summary), or None.

    None for a harness that does not write one yet and for a result folder from before
    the block existed; such a suite still renders, without counts of checks.
    """
    block = summary.get("checks") if summary else None
    if not isinstance(block, dict):
        return None
    found = cast("dict[str, Any]", block)
    if found.get("version") != CHECKS_VERSION or not isinstance(found.get("counts"), dict):
        return None
    return found


def check_counts(block: dict[str, Any]) -> dict[str, int]:
    """The block's counts, and ``cause_open``: the explained ones without a known cause.

    An explanation from before ``cause_known`` was written counts as a known cause, the
    field's default.
    """
    rows = cast("list[dict[str, Any]]", block.get("checks") or [])
    cause_open = sum(
        1
        for row in rows
        if row.get("state") == "explained"
        and (row.get("explanation") or {}).get("cause_known", True) is False
    )
    return {**block["counts"], "cause_open": cause_open}


def verdict(status: str, counts: dict[str, int] | None) -> str:
    """A suite's status, with FAIL turned into KNOWN FAILURES where the checks allow it."""
    if status != "FAIL" or counts is None:
        return status
    return KNOWN_FAILURES if counts["failed"] and not needs_attention(counts) else status


def read_check_counts(folder: Path) -> dict[str, int] | None:
    """The counts of the checks block a finished run left in its folder."""
    path = folder / "summary.json"
    if not path.is_file():
        return None
    try:
        parsed: object = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return None
    block = checks_block(cast("dict[str, object]", parsed) if isinstance(parsed, dict) else None)
    return None if block is None else check_counts(block)


def checks_short(counts: dict[str, int] | None) -> str:
    """The counts on one short line, for the listing and the runner's final lines."""
    if counts is None:
        return "no check list"
    text = f"checks {counts['passed']}/{counts['checks']}"
    if counts["failed"]:
        text += (
            f", failed: {counts['explained']} explained"
            + (f" ({counts['cause_open']} cause not known)" if counts.get("cause_open") else "")
            + f", {counts['moved']} moved, "
            f"{counts['unexplained']} unexplained"
        )
    if counts["stale"]:
        text += f", {counts['stale']} stale explanation(s)"
    return text


def total_counts(blocks: Sequence[dict[str, int] | None]) -> dict[str, int] | None:
    """The counts of several suites added up; None when none of them has a check list."""
    found = [counts for counts in blocks if counts is not None]
    if not found:
        return None
    return {key: sum(counts.get(key, 0) for counts in found) for key in found[0]}


def needs_attention(counts: dict[str, int]) -> int:
    """Failed checks to look at today: moved, unexplained, or explained without a known cause."""
    return counts["moved"] + counts["unexplained"] + counts.get("cause_open", 0)


def attention_line(total: dict[str, int]) -> str:
    cause_open = total.get("cause_open", 0)
    return (
        f"needs attention: {needs_attention(total)} "
        f"({total['moved']} moved, {total['unexplained']} unexplained"
        + (f", {cause_open} explained but cause not known)" if cause_open else ")")
    )


def classify_suite(exit_code: int, has_summary: bool, log_text: str) -> tuple[str, str | None]:
    """A finished suite's status, and the skip reason when it stopped for absent data.

    A harness whose data stays out of git (``external_data.require``) exits non-zero
    before running anything and prints a hint naming ``just benchmark-data``.
    """
    if exit_code == 0 and has_summary:
        return "PASS", None
    if exit_code != 0 and not has_summary:
        hint = next((line.strip() for line in log_text.splitlines() if RECIPE in line), None)
        if hint is not None:
            return "SKIP", hint
    if exit_code == 1 and has_summary:
        return "FAIL", None
    return "ERROR", None


# ── Selection and commands ───────────────────────────────────────────────────


def _csv(text: str | None) -> list[str]:
    return [s.strip() for s in (text or "").split(",") if s.strip()]


def select(
    tiers: str | None, suites: str | None, *, skip_unit_tests: bool = False
) -> tuple[list[PytestSpec], list[SuiteSpec]]:
    """The pytest levels and suites to run: the union of ``--tiers`` and ``--suites``.

    With neither, ``DEFAULT_TIERS``. ``all`` is every tier and ``unit``. ``unit`` covers
    ``smoke``, so with both only ``unit`` runs.
    """
    by_name = {s.name: s for s in SUITES}
    suite_names = _csv(suites)
    unknown = [s for s in suite_names if s not in by_name]
    if unknown:
        raise ValueError(f"unknown suite(s) {unknown}; choose from {tuple(by_name)}")
    tier_names = _csv(tiers)
    known = (*PYTEST_TIERS, *TIERS, "all")
    unknown = [t for t in tier_names if t not in known]
    if unknown:
        raise ValueError(f"unknown tier(s) {unknown}; choose from {known}")
    if tiers is None and suites is None:
        tier_names = list(DEFAULT_TIERS)
    if "all" in tier_names:
        tier_names = [*TIERS, "unit"]
    if "unit" in tier_names:
        tier_names = [t for t in tier_names if t != "smoke"]
    if skip_unit_tests:
        tier_names = [t for t in tier_names if t not in PYTEST_TIERS]
    levels = [level for level in PYTEST_LEVELS if level.name in tier_names]
    chosen = [s for s in SUITES if s.tier in tier_names or s.name in suite_names]
    return levels, chosen


@dataclass(frozen=True)
class RunOptions:
    """The depth, and what the command line set on top of it."""

    depth: str = "standard"
    repeats: int | None = None
    warmup: int | None = None
    gif: bool | None = None
    cfl: float | None = None
    scheme: str = "fv1_heun"
    flux: str = "hllc"


def _scheme_args(spec: SuiteSpec, scheme: str) -> list[str]:
    """A suite that compares orders keeps first order beside the chosen scheme."""
    if not spec.compares_orders:
        return ["--scheme", scheme]
    if scheme == "fv1_heun":
        return []
    return ["--schemes", f"fv1_heun,{scheme}"]


def suite_command(spec: SuiteSpec, output_dir: Path, options: RunOptions) -> list[str]:
    """The harness command for a depth. Explicit repeats and warmup override it.

    The animation flags are passed at both depths unless ``--no-gif`` was given: the depth
    says how many simulations run, not what is drawn from them.
    """
    full = options.depth == "full"
    repeats = options.repeats if options.repeats is not None else (2 if full else 1)
    warmup = options.warmup if options.warmup is not None else (1 if full else 0)
    gif = options.gif if options.gif is not None else True
    return [
        sys.executable,
        "-m",
        spec.module,
        "--output-dir",
        str(output_dir),
        *(spec.gif_args if gif else ()),
        *("--repeats", str(repeats), "--warmup", str(warmup), "--flux", options.flux),
        *(("--cfl", str(options.cfl)) if options.cfl is not None else ()),
        *(spec.full_args if full else spec.standard_args),
        # Last, so a chosen second-order scheme replaces a --schemes of the depth.
        *_scheme_args(spec, options.scheme),
    ]


def pytest_command(level: PytestSpec) -> list[str]:
    return [sys.executable, "-m", "pytest", "tests", "-q", "--color=no", *level.marker_args]


# ── Execution ────────────────────────────────────────────────────────────────


class Lanes:
    """What the runs of one invocation share: who is live, the console, and the stop."""

    def __init__(self, invocation: str | None = None) -> None:
        self.invocation = invocation
        # Set when the invocation is cut off; a run that sees it leaves its record RUNNING.
        self.stop = threading.Event()
        # Set as well when the stop is the --until time, not a Ctrl-C.
        self.timed_out = threading.Event()
        self._lock = threading.Lock()
        self._live: dict[str, list[str]] = {}
        self._processes: list[subprocess.Popen[bytes]] = []

    def say(self, text: str) -> None:
        """One whole console line; two live runs never mix theirs."""
        with self._lock:
            print(text, flush=True)

    @contextlib.contextmanager
    def live(self, name: str) -> Iterator[list[str]]:
        """Hold ``name`` as live; yields the list of runs it overlaps, which grows."""
        with self._lock:
            beside = list(self._live)
            for others in self._live.values():
                others.append(name)
            self._live[name] = beside
        try:
            yield beside
        finally:
            with self._lock:
                del self._live[name]

    @contextlib.contextmanager
    def tracked(self, process: subprocess.Popen[bytes]) -> Iterator[None]:
        with self._lock:
            self._processes.append(process)
        try:
            yield
        finally:
            with self._lock:
                self._processes.remove(process)

    def has_live_process(self) -> bool:
        with self._lock:
            return bool(self._processes)

    def terminate(self, grace_s: float = 10.0) -> None:
        """Stop every live child, so the other lane does not run on after a Ctrl-C."""
        self.stop.set()
        with self._lock:
            processes = list(self._processes)
        for process in processes:
            with contextlib.suppress(OSError):
                process.terminate()
        deadline = time.monotonic() + grace_s
        for process in processes:
            try:
                process.wait(timeout=max(deadline - time.monotonic(), 0.0))
            except subprocess.TimeoutExpired:
                process.kill()


def child_environment(*, needs_gpu: bool, stall_file: Path | None = None) -> dict[str, str]:
    """The environment of a run; without the GPU, ``import kp`` is made to fail.

    ``stall_file`` is where the solver leaves a marker when the device stalls.
    """
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    if stall_file is not None:
        env[DEVICE_STALL_ENV] = str(stall_file.resolve())
    if not needs_gpu:
        inherited = env.get("PYTHONPATH")
        env["PYTHONPATH"] = os.pathsep.join([str(NO_GPU_PATH), *([inherited] if inherited else [])])
    return env


def _execute(
    cmd: Sequence[str], log_path: Path, cwd: Path | None, lanes: Lanes, *, needs_gpu: bool = True
) -> int:
    """Run ``cmd`` with stdout and stderr going to ``log_path`` as they are printed."""
    with (
        log_path.open("w", encoding="utf-8") as log,
        subprocess.Popen(  # noqa: S603 - fixed argv, no shell
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=cwd,
            env=child_environment(needs_gpu=needs_gpu, stall_file=log_path.parent / STALL_JSON),
        ) as process,
        lanes.tracked(process),
    ):
        try:
            return process.wait()
        except BaseException:
            # Ctrl-C in the main thread: do not leave the child running.
            process.kill()
            raise


def _read_log(folder: Path) -> str:
    path = folder / RUN_LOG
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


def _start_run(
    folder: Path,
    *,
    name: str,
    kind: str,
    tier: str,
    depth: str,
    cmd: list[str],
    needs_gpu: bool,
    lanes: Lanes,
) -> RunRecord:
    """Empty the run's folder and leave a RUNNING record in it.

    Emptying first means a crash cannot be reported with an older summary.json or older
    images, and a harness cannot reuse results an earlier code version left there. Only
    when the folder holds a stalled attempt of this same invocation does something stay:
    the list of attempts, and each earlier attempt's log as ``run.attempt-<n>.log``.
    """
    earlier: list[dict[str, Any]] = []
    logs: dict[str, str] = {}
    if folder.exists():
        with contextlib.suppress(ValueError, TypeError):
            before = RunRecord.read(folder)
            if (
                before is not None
                and before.status == STALLED
                and lanes.invocation is not None
                and before.invocation == lanes.invocation
            ):
                earlier = list(before.attempts or [])
                logs = {
                    path.name: path.read_text(encoding="utf-8", errors="replace")
                    for path in folder.glob("run.attempt-*.log")
                }
                logs[f"run.attempt-{len(earlier)}.log"] = _read_log(folder)
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    for log_name, text in logs.items():
        (folder / log_name).write_text(text, encoding="utf-8")
    sha, dirty = git_state(REPO_ROOT)
    record = RunRecord(
        name=name,
        kind=kind,
        tier=tier,
        depth=depth,
        argv=cmd,
        started_utc=datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        git_sha=sha,
        git_dirty=dirty,
        platform=platform.platform(),
        python=platform.python_version(),
        datasets=datasets_present(),
        needs_gpu=needs_gpu,
        invocation=lanes.invocation,
    )
    record.attempts = [
        *earlier,
        {
            "attempt": len(earlier) + 1,
            "started_utc": record.started_utc,
            "wall_s": None,
            "exit_code": None,
            "status": record.status,
        },
    ]
    record.write(folder)
    return record


def _beside_text(beside: Sequence[str] | None) -> str:
    return f"beside {', '.join(beside)}" if beside else ""


def _run(
    folder: Path,
    *,
    name: str,
    kind: str,
    tier: str,
    depth: str,
    cmd: list[str],
    cwd: Path | None,
    needs_gpu: bool,
    lanes: Lanes,
) -> RunRecord | None:
    """One run from its RUNNING record to its end; None when the invocation was cut off.

    A run that is cut off keeps its RUNNING record, which the report shows as
    INTERRUPTED: its child was stopped, so its exit code says nothing about the suite.
    """
    record = _start_run(
        folder,
        name=name,
        kind=kind,
        tier=tier,
        depth=depth,
        cmd=cmd,
        needs_gpu=needs_gpu,
        lanes=lanes,
    )
    attempt = len(record.attempts or [])
    with lanes.live(name) as beside:
        started = ", ".join(
            filter(
                None,
                [
                    "" if needs_gpu else "no GPU",
                    _beside_text(beside),
                    f"attempt {attempt} after a device stall" if attempt > 1 else "",
                ],
            )
        )
        lanes.say(f"[{name}] running{f' ({started})' if started else ''}: {shlex.join(cmd)}")
        t0 = time.perf_counter()
        exit_code = _execute(cmd, folder / RUN_LOG, cwd, lanes, needs_gpu=needs_gpu)
        wall_s = time.perf_counter() - t0
    # A Ctrl-C at the terminal reaches the children too, and one of them can end before
    # the main thread has set the stop: a failed run waits a moment for it.
    if lanes.stop.is_set() or (exit_code != 0 and lanes.stop.wait(0.5)):
        return None
    record.exit_code = exit_code
    record.wall_s = wall_s
    record.beside = list(beside)
    if kind == "pytest":
        record.status = "PASS" if exit_code == 0 else "FAIL"
    else:
        record.status, record.skip_reason = classify_suite(
            exit_code, (folder / "summary.json").is_file(), _read_log(folder)
        )
        record.checks = read_check_counts(folder)
    if exit_code != 0 and (folder / STALL_JSON).is_file():
        # The solver left its marker and the run did not recover: whatever the harness
        # still wrote is not a result.
        record.status, record.skip_reason, record.checks = STALLED, None, None
        if (folder / "summary.json").is_file():
            (folder / "summary.json").replace(folder / STALLED_SUMMARY)
    if record.attempts:
        record.attempts[-1] |= {"wall_s": wall_s, "exit_code": exit_code, "status": record.status}
    record.write(folder)
    under_load = f", {_beside_text(beside)}" if beside else ""
    under_load += f", attempt {attempt}" if attempt > 1 else ""
    counted = f"; {checks_short(record.checks)}" if record.checks else ""
    status = verdict(record.status, record.checks)
    lanes.say(f"[{name}] {status} in {wall_s:.1f} s (exit {exit_code}{under_load}){counted}")
    return record


def run_suite(
    spec: SuiteSpec, output_root: Path, options: RunOptions, lanes: Lanes | None = None
) -> RunRecord | None:
    folder = output_root / spec.name
    return _run(
        folder,
        name=spec.name,
        kind="suite",
        tier=spec.tier,
        depth=options.depth,
        cmd=suite_command(spec, folder, options),
        cwd=None,
        needs_gpu=spec.needs_gpu,
        lanes=lanes or Lanes(),
    )


def run_pytest(
    level: PytestSpec, output_root: Path, depth: str, lanes: Lanes | None = None
) -> RunRecord | None:
    return _run(
        output_root / level.folder,
        name=level.folder,
        kind="pytest",
        tier=level.name,
        depth=depth,
        cmd=pytest_command(level),
        cwd=REPO_ROOT,
        needs_gpu=level.needs_gpu,
        lanes=lanes or Lanes(),
    )


# ── Lanes ────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Task:
    """One run to schedule: a suite or a pytest level."""

    name: str
    needs_gpu: bool
    run: Callable[[], object]


def split_lanes(tasks: Sequence[Task], cpu_jobs: int) -> tuple[list[Task], list[Task]]:
    """The tasks that run one at a time, and the ones that run beside them.

    Only a task that needs no GPU runs beside, and only with ``cpu_jobs`` of 1 or more;
    both lists keep the given order.
    """
    beside = [task for task in tasks if cpu_jobs > 0 and not task.needs_gpu]
    return [task for task in tasks if task not in beside], beside


# With no recorded time at the depth asked for, the time at the other depth is scaled:
# full depth runs each case three times (one warm-up, two repeats) where standard runs it
# once, and may add cases; an estimate of a standard run from a full one is kept high.
FULL_FROM_STANDARD = 3.0
STANDARD_FROM_FULL = 0.5
# With no recorded time at all.
DEFAULT_EXPECTED_S = 900.0
# A run that ended one of these ways took the time the benchmark takes.
_TIMED = ("PASS", "FAIL", "SKIP")


@dataclass(frozen=True)
class Expected:
    """How long a run is expected to take, and where the number comes from."""

    seconds: float
    source: str


def expected_durations(output_root: Path, names: Sequence[str], depth: str) -> dict[str, Expected]:
    """The expected wall time of each run at ``depth``, from what the directory recorded.

    The newest complete run (passed, failed or skipped) at the same depth, from the run's
    own ``run.json`` or from ``invocations.json``; without one, the newest at the other
    depth times ``FULL_FROM_STANDARD`` or ``STANDARD_FROM_FULL``; without any,
    ``DEFAULT_EXPECTED_S``. The pytest levels do not depend on the depth.
    """
    records: dict[str, RunRecord] = {}
    for name in names:
        with contextlib.suppress(ValueError, TypeError):
            found = RunRecord.read(output_root / name)
            if found is not None:
                records[name] = found
    invocations = read_invocations(output_root)
    depth_of = {i.started_utc: i.depth for i in invocations}
    for found in records.values():
        if found.invocation is not None and depth_of.get(found.invocation) is None:
            depth_of[found.invocation] = found.depth

    def recorded(name: str) -> list[tuple[str, str | None, float]]:
        """(start, depth, wall time) of every complete run of ``name`` on record."""
        walls: list[tuple[str, str | None, float]] = []
        own = records.get(name)
        if own is not None and own.wall_s is not None and own.status in _TIMED:
            walls.append((own.started_utc, own.depth, own.wall_s))
        for invocation in invocations:
            wall = invocation.runs.get(name)
            status = (invocation.statuses or {}).get(name)
            if status is None and own is not None and own.invocation == invocation.started_utc:
                status = own.status
            if wall is None or (status is not None and status not in _TIMED):
                continue
            walls.append((invocation.started_utc, depth_of.get(invocation.started_utc), wall))
        return sorted(walls)

    other = "standard" if depth == "full" else "full"
    factor = FULL_FROM_STANDARD if depth == "full" else STANDARD_FROM_FULL
    expected: dict[str, Expected] = {}
    for name in names:
        walls = recorded(name)
        any_depth = name.startswith("pytest-")
        same = [w for _, d, w in walls if any_depth or d == depth]
        scaled = [w for _, d, w in walls if d == other]
        unknown = [w for _, d, w in walls if d is None]
        if same:
            expected[name] = Expected(same[-1], "last run" if any_depth else f"last {depth} run")
        elif scaled:
            expected[name] = Expected(scaled[-1] * factor, f"last {other} run x {factor:g}")
        elif unknown:
            expected[name] = Expected(unknown[-1], "last run, depth not recorded")
        else:
            expected[name] = Expected(DEFAULT_EXPECTED_S, "no recorded run, default")
    return expected


def parse_until(text: str, now: datetime) -> datetime:
    """``HH:MM`` as the next time the local clock shows it: today, or tomorrow if past."""
    try:
        hour, minute = (int(part) for part in text.split(":"))
        until = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    except ValueError:
        raise ValueError(f"--until takes a local time HH:MM, got {text!r}") from None
    return until if until > now else until + timedelta(days=1)


def _local_now() -> datetime:
    return datetime.now().astimezone()


def _too_late(until: datetime) -> str:
    return f"not started: would not finish before {until:%H:%M}"


@dataclass
class Schedule:
    """When the invocation must end, and what a stalled run gets.

    ``not_started`` collects, per run, why it was not started (or not tried again).
    """

    until: datetime | None = None
    expected: Mapping[str, Expected] = field(default_factory=lambda: dict[str, Expected]())
    stall_retries: int = 0
    stall_pause_s: float = 0.0
    now: Callable[[], datetime] = _local_now
    not_started: dict[str, str] = field(default_factory=lambda: dict[str, str]())

    def seconds(self, name: str) -> float:
        found = self.expected.get(name)
        return DEFAULT_EXPECTED_S if found is None else found.seconds

    def fits(self, name: str, after_s: float = 0.0) -> bool:
        """Whether ``name``, started ``after_s`` from now, is expected to end in time."""
        if self.until is None:
            return True
        return self.now() + timedelta(seconds=after_s + self.seconds(name)) <= self.until


@dataclass(frozen=True)
class Planned:
    """One run of the plan: when it would start and end, or why it would not start."""

    name: str
    needs_gpu: bool
    expected: Expected
    start: datetime | None = None
    end: datetime | None = None
    not_started: str | None = None


def plan_runs(tasks: Sequence[Task], cpu_jobs: int, schedule: Schedule) -> list[Planned]:
    """What ``run_lanes`` would do if every run took its expected time and none stalled."""
    now = schedule.now()
    one_at_a_time, beside = split_lanes(tasks, cpu_jobs)
    planned: dict[str, Planned] = {}

    def place(task: Task, start: datetime) -> datetime:
        expected = schedule.expected.get(task.name) or Expected(DEFAULT_EXPECTED_S, "default")
        end = start + timedelta(seconds=expected.seconds)
        if schedule.until is not None and end > schedule.until:
            planned[task.name] = Planned(
                task.name, task.needs_gpu, expected, not_started=_too_late(schedule.until)
            )
            return start
        planned[task.name] = Planned(task.name, task.needs_gpu, expected, start, end)
        return end

    clock = now
    for task in one_at_a_time:
        clock = place(task, clock)
    workers = [now] * max(cpu_jobs, 1)
    heapq.heapify(workers)
    for task in beside:
        heapq.heappush(workers, place(task, heapq.heappop(workers)))
    return [planned[task.name] for task in tasks]


def plan_text(plan: Sequence[Planned], schedule: Schedule) -> str:
    """The plan as lines: each run's expected time and window, and the estimated end."""
    now = schedule.now()
    lines = [
        f"plan from {now:%H:%M}"
        + (f", nothing may run past {schedule.until:%H:%M}" if schedule.until else "")
        + "; expected time from the last recorded run"
    ]
    for row in plan:
        lane = "" if row.needs_gpu else " (no GPU, beside)"
        when = (
            row.not_started
            if row.start is None or row.end is None
            else f"{row.start:%H:%M} to {row.end:%H:%M}"
        )
        lines.append(
            f"  {row.name:24} {row.expected.seconds:7.0f} s ({row.expected.source}): {when}{lane}"
        )
    ends = [row.end for row in plan if row.end is not None]
    skipped = [row.name for row in plan if row.not_started is not None]
    lines.append(
        f"estimated end {max(ends):%H:%M}, {len(ends)} run(s) planned"
        if ends
        else "nothing would start"
    )
    if skipped:
        lines.append(f"not started ({len(skipped)}): {', '.join(skipped)}")
    return "\n".join(lines)


def run_lanes(
    tasks: Sequence[Task], cpu_jobs: int, lanes: Lanes, schedule: Schedule | None = None
) -> list[str]:
    """Run every task and return the names of those whose runner raised.

    The GPU lane is this thread: its tasks run one after another in the given order, so
    two never hold the device at once. The tasks that need no GPU run on ``cpu_jobs``
    worker threads beside it, also in the given order. A task that raises is named and
    left behind; the rest of both lanes still runs. A Ctrl-C stops the live children of
    both lanes, starts nothing more, and is raised again once the workers have returned.

    With a ``schedule``: a task whose expected time would pass ``schedule.until`` is not
    started and is named in ``schedule.not_started``; at that time the live children of
    both lanes are stopped as by a Ctrl-C, nothing more starts, and the call returns. A
    task of the GPU lane whose record comes back STALLED runs again once the lane is
    through, after ``stall_pause_s``, up to ``stall_retries`` times: the other tasks are
    not held up, and the device has had time since the stall.
    """
    schedule = schedule or Schedule()
    one_at_a_time, beside = split_lanes(tasks, cpu_jobs)
    crashed: list[str] = []
    until = schedule.until

    def skip(task: Task, reason: str) -> None:
        schedule.not_started[task.name] = reason
        lanes.say(f"[{task.name}] {reason}")

    def guarded(task: Task) -> object:
        if lanes.stop.is_set():
            if until is not None and lanes.timed_out.is_set():
                skip(task, f"not started: the run was stopped at {until:%H:%M}")
            return None
        if until is not None and not schedule.fits(task.name):
            skip(task, _too_late(until))
            return None
        try:
            return task.run()
        except Exception as exc:  # noqa: BLE001 - one run's failure must not end the others
            crashed.append(task.name)
            lanes.say(f"[{task.name}] the runner failed, its record is unfinished: {exc!r}")
            return None

    def stalled(outcome: object) -> bool:
        return isinstance(outcome, RunRecord) and outcome.status == STALLED

    def on_time() -> None:
        lanes.timed_out.set()
        if until is not None:
            lanes.say(f"[until] it is {until:%H:%M}: stopping the live runs, starting no more")
        lanes.terminate()

    timer: threading.Timer | None = None
    if until is not None:
        timer = threading.Timer(max((until - schedule.now()).total_seconds(), 0.0), on_time)
        timer.daemon = True
        timer.start()
    with ThreadPoolExecutor(max_workers=max(cpu_jobs, 1), thread_name_prefix="cpu-lane") as pool:
        try:
            futures = [pool.submit(guarded, task) for task in beside]
            again = [task for task in one_at_a_time if stalled(guarded(task))]
            for retry in range(schedule.stall_retries):
                waiting, again = again, []
                for task in waiting:
                    if lanes.stop.is_set():
                        break
                    if until is not None and not schedule.fits(task.name, schedule.stall_pause_s):
                        lanes.say(f"[{task.name}] stalled; not tried again: {_too_late(until)}")
                        continue
                    lanes.say(
                        f"[{task.name}] stalled; attempt {retry + 2} of "
                        f"{schedule.stall_retries + 1} after {schedule.stall_pause_s:g} s"
                    )
                    if lanes.stop.wait(schedule.stall_pause_s):
                        break
                    if stalled(guarded(task)):
                        again.append(task)
            for future in futures:
                future.result()
        except BaseException:
            # The workers return once their children are gone; the pool waits for them.
            lanes.terminate()
            raise
        finally:
            if timer is not None:
                timer.cancel()
    return [task.name for task in tasks if task.name in crashed]


# ── Invocations ──────────────────────────────────────────────────────────────


@dataclass
class Invocation:
    """One call of the report that ran something: its elapsed time beside its runs' times.

    With a CPU lane the elapsed time is shorter than the sum of the runs. ``elapsed_s``
    stays None when the invocation never reached its end.
    """

    started_utc: str
    cpu_jobs: int
    # Wall time per run of the invocation, None for a run that did not finish.
    runs: dict[str, float | None]
    elapsed_s: float | None = None
    # The fields below are None or empty in an entry from before they were written.
    depth: str | None = None
    # How each run of the invocation ended, as its record said when the invocation ended.
    statuses: dict[str, str] | None = None
    # The --until time (local, ISO), and the runs it kept from starting, each with its
    # reason ("not started: would not finish before HH:MM"). Their folders are untouched.
    until: str | None = None
    not_started: dict[str, str] = field(default_factory=lambda: dict[str, str]())

    @property
    def sum_wall_s(self) -> float:
        return sum(wall for wall in self.runs.values() if wall is not None)


def read_invocations(output_root: Path) -> list[Invocation]:
    path = output_root / INVOCATIONS_JSON
    if not path.is_file():
        return []
    parsed: object = json.loads(path.read_text(encoding="utf-8"))
    known = {f.name for f in fields(Invocation)}
    entries = cast("list[dict[str, Any]]", parsed) if isinstance(parsed, list) else []
    return [Invocation(**{k: v for k, v in entry.items() if k in known}) for entry in entries]


def write_invocation(output_root: Path, invocation: Invocation) -> None:
    """Add the invocation to ``invocations.json``, or replace its earlier entry."""
    kept = [i for i in read_invocations(output_root) if i.started_utc != invocation.started_utc]
    tmp = output_root / (INVOCATIONS_JSON + ".tmp")
    tmp.write_text(
        json.dumps([asdict(i) for i in [*kept, invocation]], indent=2) + "\n", encoding="utf-8"
    )
    tmp.replace(output_root / INVOCATIONS_JSON)


def current_invocations(
    invocations: Sequence[Invocation], records: Sequence[RunRecord | None]
) -> list[tuple[Invocation, list[str]]]:
    """The invocations that still have a run in the directory, newest first, with those runs."""
    shown: list[tuple[Invocation, list[str]]] = []
    for invocation in sorted(invocations, key=lambda i: i.started_utc, reverse=True):
        names = [r.name for r in records if r and r.invocation == invocation.started_utc]
        if names:
            shown.append((invocation, names))
    return shown


def invocation_text(invocation: Invocation, current: Sequence[str]) -> str:
    """One line: when, how many runs, elapsed against the sum of the runs' times."""
    elapsed = "did not finish" if invocation.elapsed_s is None else f"{invocation.elapsed_s:.1f} s"
    skipped = "".join(f"; {name} {why}" for name, why in invocation.not_started.items())
    return (
        f"{invocation.started_utc[:16].replace('T', ' ')} UTC: {len(invocation.runs)} run(s), "
        f"{len(current)} still shown; elapsed {elapsed}, sum of run times "
        f"{invocation.sum_wall_s:.1f} s; --cpu-jobs {invocation.cpu_jobs}{skipped}"
    )


# ── Loading results from the output directory ────────────────────────────────


def _status(record: RunRecord | None, *, has_results: bool) -> str:
    if record is None:
        return RECORDED if has_results else NOT_RUN
    # RUNNING on disk after the fact: the run never wrote its end.
    return "INTERRUPTED" if record.status == "RUNNING" else record.status


@dataclass
class SuiteResult:
    """One suite as its output folder shows it; ``record`` is None without a run.json."""

    spec: SuiteSpec
    record: RunRecord | None = None
    summary: dict[str, object] | None = None
    log_text: str = ""
    gif_paths: list[Path] = field(default_factory=lambda: list[Path]())
    graph_paths: list[Path] = field(default_factory=lambda: list[Path]())

    @property
    def status(self) -> str:
        return verdict(_status(self.record, has_results=self.summary is not None), self.counts)

    @property
    def checks(self) -> dict[str, Any] | None:
        return checks_block(self.summary)

    @property
    def counts(self) -> dict[str, int] | None:
        block = self.checks
        return None if block is None else check_counts(block)


@dataclass
class PytestResult:
    """One pytest level as its output folder shows it."""

    spec: PytestSpec
    record: RunRecord | None = None
    log_text: str = ""

    @property
    def status(self) -> str:
        return _status(self.record, has_results=False)


def load_suite(spec: SuiteSpec, output_root: Path) -> SuiteResult:
    folder = output_root / spec.name
    summary: dict[str, object] | None = None
    summary_path = folder / "summary.json"
    if summary_path.is_file():
        parsed: object = json.loads(summary_path.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            summary = cast("dict[str, object]", parsed)
    return SuiteResult(
        spec=spec,
        record=RunRecord.read(folder),
        summary=summary,
        log_text=_read_log(folder),
        gif_paths=sorted(folder.glob("*.gif")),
        graph_paths=sorted(folder.glob("*.png")),
    )


def load_pytest(level: PytestSpec, output_root: Path) -> PytestResult:
    folder = output_root / level.folder
    return PytestResult(spec=level, record=RunRecord.read(folder), log_text=_read_log(folder))


def newest_commit(records: Sequence[RunRecord | None]) -> str | None:
    """The commit of the latest run in the directory; other commits are marked against it."""
    dated = [r for r in records if r is not None and r.git_sha]
    return max(dated, key=lambda r: r.started_utc).git_sha if dated else None


# ── HTML rendering (inundation/bench/report_view.py) ─────────────────────────


def load_results(output_root: Path) -> tuple[list[PytestResult], list[SuiteResult]]:
    """Every registered pytest level and suite, as the output directory shows it."""
    return (
        [load_pytest(level, output_root) for level in PYTEST_LEVELS],
        [load_suite(spec, output_root) for spec in SUITES],
    )


def render_results(
    pytest_results: Sequence[PytestResult],
    results: Sequence[SuiteResult],
    invocations: Sequence[Invocation] = (),
) -> str:
    """The standalone report for loaded results; the rendering is in ``report_view``."""
    # Imported here: report_view reads this module's records and registry.
    from inundation.bench import report_view

    return report_view.render_results(pytest_results, results, invocations)


def render_html(output_root: Path) -> str:
    """Render the report from the output directory alone; nothing is run."""
    return render_results(*load_results(output_root), read_invocations(output_root))


# ── Listing ──────────────────────────────────────────────────────────────────


def _last_run(record: RunRecord | None, status: str) -> str:
    if record is None:
        return "recorded before provenance, time unknown" if status == RECORDED else "no run"
    wall = f"{record.wall_s:.1f} s" if record.wall_s is not None else "unknown time"
    sha = record.git_sha[:7] if record.git_sha else "no commit"
    under_load = f", {_beside_text(record.beside)}" if record.beside else ""
    return f"{wall}, {status}, {record.depth}, {record.started_utc[:10]}, {sha}{under_load}"


def list_text(
    output_root: Path,
    options: RunOptions,
    levels: Sequence[PytestSpec],
    chosen: Sequence[SuiteSpec],
    cpu_jobs: int = 1,
) -> str:
    """Tiers, suites, their commands at this depth, and what their last recorded run cost."""
    pytest_results, results = load_results(output_root)
    lines = [
        f"depth {options.depth}; last runs from {output_root}; * = selected by these arguments",
        "last run: wall time, status, depth, date, commit; 'beside' names the runs that were "
        "live at the same time, so the time was measured under load",
        "checks: passed/made; failed ones as explained (unchanged since written), moved "
        "(explained, value changed since) and unexplained; a suite with only explained failures "
        "of a known cause is KNOWN FAILURES, any other failed check makes it FAIL",
        "runs go one at a time"
        + (
            f"; a suite marked 'no GPU' runs beside them, {cpu_jobs} at a time (--cpu-jobs)"
            if cpu_jobs > 0
            else ", also the suites marked 'no GPU' (--cpu-jobs 0)"
        ),
    ]
    no_gpu = {spec.name for spec in SUITES if not spec.needs_gpu}

    def block(tier: str, entries: list[tuple[bool, str, str, list[str], RunRecord | None]]) -> None:
        lines.append("")
        lines.append(f"tier {tier}")
        for selected, name, last, cmd, _ in entries:
            lines.append(f"  {'*' if selected else ' '} {name:24} last run: {last}")
            command = shlex.join(["python", *cmd[1:]])
            lines.append(f"      {'no GPU: ' if name in no_gpu else ''}{command}")
        walls = [r.wall_s for *_, r in entries if r is not None and r.wall_s is not None]
        lines.append(
            f"    total of last runs: {sum(walls):.1f} s "
            f"({len(walls)} of {len(entries)} with a recorded time)"
        )

    for p in pytest_results:
        block(
            p.spec.name,
            [
                (
                    p.spec in levels,
                    p.spec.folder,
                    _last_run(p.record, p.status),
                    pytest_command(p.spec),
                    p.record,
                )
            ],
        )
    for tier in TIERS:
        block(
            tier,
            [
                (
                    r.spec in chosen,
                    r.spec.name,
                    _last_run(r.record, r.status)
                    + "".join(f", without {k}" for k in absent_datasets(r.spec, r.record) or [])
                    + (f"; {checks_short(r.counts)}" if r.summary is not None else ""),
                    suite_command(r.spec, output_root / r.spec.name, options),
                    r.record,
                )
                for r in results
                if r.spec.tier == tier
            ],
        )
    total = total_counts([r.counts for r in results])
    if total is not None:
        lines += ["", f"all suites with a check list: {checks_line(total)}"]
        lines.append(attention_line(total))
    records = [p.record for p in pytest_results] + [r.record for r in results]
    shown = current_invocations(read_invocations(output_root), records)
    if shown:
        lines += ["", "invocations that made the runs above"]
        lines += [f"  {invocation_text(i, current)}" for i, current in shown]
    return "\n".join(lines)


# ── CLI ──────────────────────────────────────────────────────────────────────


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run validation suites and unit tests by level and render an HTML report",
        epilog=f"With neither --tiers nor --suites: --tiers {','.join(DEFAULT_TIERS)}.",
    )
    parser.add_argument(
        "--tiers",
        default=None,
        help=f"CSV of {(*PYTEST_TIERS, *TIERS)}, or all (every tier and unit); unit covers smoke",
    )
    parser.add_argument(
        "--suites",
        default=None,
        help=f"CSV of {tuple(s.name for s in SUITES)}; added to --tiers when both are given",
    )
    parser.add_argument(
        "--depth",
        choices=DEPTHS,
        default="standard",
        help="standard: one run per case, a subset of the cases where the others dominate a "
        "suite's cost; full: 2 repeats, 1 warmup, all cases. Plots and animations are made "
        "at both",
    )
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--list",
        action="store_true",
        help="print tiers, suites, their commands and the cost of their last run; run nothing",
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="rebuild report.html from the output directory; run nothing",
    )
    parser.add_argument(
        "--html",
        default=None,
        help="where to write the report (default: report.html in the output directory)",
    )
    parser.add_argument(
        "--repeats", type=int, default=None, help="override the depth; >=2 checks determinism"
    )
    parser.add_argument("--warmup", type=int, default=None, help="override the depth")
    parser.add_argument(
        "--gif",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="--no-gif leaves the animations out (they are rendered at both depths)",
    )
    parser.add_argument(
        "--cpu-jobs",
        type=int,
        default=1,
        help="how many suites that need no GPU run beside the GPU suites, which always run "
        "one at a time; 0 runs everything one after another (default: 1)",
    )
    parser.add_argument(
        "--until",
        default=None,
        metavar="HH:MM",
        help="local time the invocation must end by: no run starts whose expected time "
        "(its last recorded one) would pass it, and the live runs are stopped at it; "
        "with --list, print the plan and its estimated end",
    )
    parser.add_argument(
        "--stall-retries",
        type=int,
        default=2,
        help="how many times a run that ended on the device stall is run again, at the "
        "end of the GPU lane (default: 2)",
    )
    parser.add_argument(
        "--stall-pause",
        type=float,
        default=60.0,
        help="seconds to wait before each such retry (default: 60)",
    )
    parser.add_argument(
        "--allow-missing-data",
        action="store_true",
        help="run although a selected suite's dataset is not on disk: the suite is then "
        "skipped or checks less, and the report says so (default: stop before any run)",
    )
    parser.add_argument(
        "--skip-unit-tests",
        action="store_true",
        help="leave the pytest levels (smoke, unit) out of the selection",
    )
    parser.add_argument(
        "--cfl",
        type=float,
        default=None,
        help="CFL number passed to every suite (default: each suite's)",
    )
    parser.add_argument(
        "--scheme",
        choices=SCHEMES,
        default="fv1_heun",
        help="scheme for every suite; a suite that compares orders runs it beside first order",
    )
    parser.add_argument(
        "--flux", choices=FLUXES, default="hllc", help="face flux (Riemann solver) for every suite"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        levels, chosen = select(args.tiers, args.suites, skip_unit_tests=args.skip_unit_tests)
    except ValueError as exc:
        print(exc)
        return 2
    options = RunOptions(
        depth=args.depth,
        repeats=args.repeats,
        warmup=args.warmup,
        gif=args.gif,
        cfl=args.cfl,
        scheme=args.scheme,
        flux=args.flux,
    )
    if args.cpu_jobs < 0:
        print("--cpu-jobs must be 0 or more")
        return 2
    if args.stall_retries < 0 or args.stall_pause < 0:
        print("--stall-retries and --stall-pause must be 0 or more")
        return 2
    output_root = Path(args.output_dir)
    names = [*(level.folder for level in levels), *(spec.name for spec in chosen)]
    try:
        schedule = Schedule(
            until=None if args.until is None else parse_until(args.until, _local_now()),
            expected=expected_durations(output_root, names, args.depth),
            stall_retries=args.stall_retries,
            stall_pause_s=args.stall_pause,
        )
    except ValueError as exc:
        print(exc)
        return 2
    missing = {} if args.render_only else missing_datasets(chosen)
    if args.list:
        print(list_text(output_root, options, levels, chosen, args.cpu_jobs))
        if missing:
            print(f"\n{missing_text(missing)}")
        if schedule.until is not None:
            listed = [
                *(Task(level.folder, level.needs_gpu, lambda: None) for level in levels),
                *(Task(spec.name, spec.needs_gpu, lambda: None) for spec in chosen),
            ]
            print()
            print(plan_text(plan_runs(listed, args.cpu_jobs, schedule), schedule))
        return 0
    if missing:
        print(missing_text(missing), flush=True)
        if not args.allow_missing_data:
            print("nothing was run; --allow-missing-data runs without them")
            return 2

    output_root.mkdir(parents=True, exist_ok=True)
    ran: list[str] = []
    crashed: list[str] = []
    invocation: Invocation | None = None
    if not args.render_only and (levels or chosen):
        lanes = Lanes(datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ"))

        def pytest_task(level: PytestSpec) -> Task:
            return Task(
                level.folder,
                level.needs_gpu,
                lambda: run_pytest(level, output_root, args.depth, lanes),
            )

        def suite_task(spec: SuiteSpec) -> Task:
            return Task(
                spec.name, spec.needs_gpu, lambda: run_suite(spec, output_root, options, lanes)
            )

        tasks = [*map(pytest_task, levels), *map(suite_task, chosen)]
        ran = [task.name for task in tasks]
        one_at_a_time, beside = split_lanes(tasks, args.cpu_jobs)
        if beside:
            held = ", ".join(t.name for t in one_at_a_time)
            print(
                (f"[lanes] one at a time: {held}; beside them, " if held else "[lanes] ")
                + f"{args.cpu_jobs} at a time (no GPU): {', '.join(t.name for t in beside)}",
                flush=True,
            )
        # Written before the runs and again after them, like run.json: an invocation that
        # is cut off stays on disk without an elapsed time.
        invocation = Invocation(
            started_utc=lanes.invocation or "",
            cpu_jobs=args.cpu_jobs,
            runs=dict.fromkeys(ran),
            depth=args.depth,
            until=None if schedule.until is None else schedule.until.isoformat(),
        )
        write_invocation(output_root, invocation)
        if schedule.until is not None:
            print(plan_text(plan_runs(tasks, args.cpu_jobs, schedule), schedule), flush=True)
        t0 = time.perf_counter()
        crashed = run_lanes(tasks, args.cpu_jobs, lanes, schedule)
        invocation.elapsed_s = time.perf_counter() - t0
        invocation.not_started = dict(schedule.not_started)

    pytest_results, results = load_results(output_root)
    by_name = {p.spec.folder: (p.status, p.record) for p in pytest_results}
    by_name |= {r.spec.name: (r.status, r.record) for r in results}
    counts_by_name = {r.spec.name: r.counts for r in results}
    if invocation is not None:
        # Only the runs this invocation finished: a run whose runner failed may have left
        # an older record in its folder.
        mine = {
            name: record
            for name, (_, record) in ((name, by_name[name]) for name in ran)
            if record is not None and record.invocation == invocation.started_utc
        }
        invocation.runs = {name: mine[name].wall_s if name in mine else None for name in ran}
        invocation.statuses = {name: by_name[name][0] for name in mine}
        write_invocation(output_root, invocation)
    report_path = Path(args.html) if args.html else output_root / "report.html"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        render_results(pytest_results, results, read_invocations(output_root)), encoding="utf-8"
    )
    print(f"\n[report] {report_path} ({report_path.stat().st_size / 1e6:.1f} MB)")

    # The verdict covers the runs of this invocation as the directory now shows them;
    # with --render-only, everything recorded in the directory.
    # A run the --until time kept from starting is listed apart: its folder still shows an
    # earlier run, which is not this invocation's.
    not_started = {} if invocation is None else invocation.not_started
    started = [name for name in ran if name not in not_started]
    shown = [(name, *by_name[name]) for name in (by_name if args.render_only else started)]
    for name, status, record in shown:
        failed_runner = " (the runner failed)" if name in crashed else ""
        under_load = f"  {_beside_text(record.beside)}" if record and record.beside else ""
        if record is not None and len(record.attempts or []) > 1:
            under_load += f"  {len(record.attempts or [])} attempts"
        counts = counts_by_name.get(name)
        counted = f"  {checks_short(counts)}" if counts else ""
        print(f"  {name:24} {status}{failed_runner}{under_load}{counted}")
        if record is not None and record.skip_reason:
            print(f"  {'':24} {record.skip_reason}")
    for name, reason in not_started.items():
        print(f"  {name:24} {reason}")
    if invocation is not None and invocation.elapsed_s is not None:
        print(
            f"elapsed {invocation.elapsed_s:.1f} s; sum of run times {invocation.sum_wall_s:.1f} s"
        )
    total = total_counts([counts_by_name.get(name) for name, _, _ in shown])
    if total is not None:
        print(checks_line(total))
        print(attention_line(total))
    overall_ok = not crashed and not any(status in SUITE_BAD for _, status, _ in shown)
    known = any(status == KNOWN_FAILURES for _, status, _ in shown)
    print(f"RESULT: {(KNOWN_FAILURES if known else 'PASS') if overall_ok else 'FAIL'}")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())
