"""Rain on a slope against the kinematic wave (docs/implementation/56-rain-analytical).

Two cases, both uniform rain on a dry mesh with Manning friction, scored on the
outlet hydrograph:

- Kinematic plane: a tilted strip with a wall at its top and an open outlet at
  its foot. The kinematic wave has a closed form: the rising hydrograph of
  Woolhiser and Liggett (1967, doi:10.1029/WR003i003p00753) and, after the rain
  stops on a plane at equilibrium, the recession along characteristics
  (Morris and Woolhiser 1980, doi:10.1029/WR016i002p00355). The shallow-water
  solution approaches it as the kinematic-wave number k = S0 L / (H0 F0^2)
  grows; each case states k and k F0^2 (Woolhiser and Liggett ask k > 10;
  Morris and Woolhiser k F0^2 >= 5).
- Tilted V-catchment (Di Giammarco et al. 1996, J. Hydrol. 175:267-291; the
  surface case of Maxwell et al. 2014, doi:10.1002/2013WR013725): two
  800 m x 1000 m hillslopes draining to a 20 m channel. The reference is the
  kinematic one these papers compare against: the plane closed form feeding a
  kinematic channel, which is solved here on a fine 1D grid; and, second, the
  spread of the seven models in Maxwell et al. (2014, Figure 6, Table 4), read
  from the paper into data/v_catchment_maxwell2014.csv.

Checks (``plane_checks``, ``v_checks``; the rule is
docs/implementation/72-checks-and-explanations/plan.md). Every run: finite, no negative
depth, the mass balance against the rain, identical repeats when more than one run was
made. Every plane: the outflow at the end of rain against i L. Against the kinematic
wave: the hydrograph and the two half-times of each plane the reference can judge, and
the V-catchment's hydrograph and outflow at the end of rain. The steep plane and the
1 m planes are judged like the others; a check effort 56 recorded as failing for the
bed step carries that explanation (``BED_STEP_RECORDED``), and a check that fails
without a recorded cause carries none. Context, with the reason at the
declaration: the free-outflow plane, the plane near the kinematic limit, and the
V-catchment in the spread of the seven published models.

The outlet hydrograph is the volume through the open edge between snapshots,
so every comparison is of interval means; the reference is averaged over the
same intervals.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import math
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from inundation.bench.common import (
    CheckItem,
    Context,
    Explanation,
    add_flux_argument,
    band_comparison,
    band_context,
    band_rows,
    band_value,
    build_channel_mesh,
    check_limit,
    checks_summary,
    context,
    format_checks,
    health_checks,
    load_bands,
    order_suffix,
    parse_schemes,
    save_line_plot,
    second_order,
    write_mesh_parquet,
)
from inundation.tuning import GRAVITY_G
from inundation.workflow import (
    FreeOutflow,
    NormalDepth,
    OpenBoundary,
    SimulationPhase,
    SWEWorkflow,
    WorkflowConfig,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from numpy.typing import NDArray

    from inundation.workflow import BoundaryCondition, WorkflowResult

# A result row: the numbers of one run. The verdicts are in the check list
# (plane_checks, v_checks), never in the row.
Row = dict[str, float | bool | str | None]
BENCHMARK = "rain_runoff"
MANNING_EXPONENT = 5.0 / 3.0  # q = alpha h^m, wide section
MM_PER_HOUR = 1e-3 / 3600.0  # [m/s]
DT_MAX_S = 5.0  # the CFL step is about 1 s on the planes; the solver caps dt at 16 s
Outlet = Literal["normal", "free"]


# ── Kinematic-wave reference ────────────────────────────────────────────────


def kinematic_alpha(slope: float, manning_n: float) -> float:
    """alpha in q = alpha h^(5/3): sqrt(S0) / n."""
    return math.sqrt(slope) / manning_n


def equilibrium_time(length_m: float, rain_m_per_s: float, alpha: float) -> float:
    """Time for the plane's outlet to reach equilibrium, t_c = (L / (alpha i^(m-1)))^(1/m)."""
    m = MANNING_EXPONENT
    return (length_m / (alpha * rain_m_per_s ** (m - 1.0))) ** (1.0 / m)


@dataclass(frozen=True)
class KinematicNumbers:
    """Outlet scales at equilibrium and the kinematic-wave number."""

    depth_m: float  # H0
    velocity_m_s: float  # V0
    froude: float  # F0
    k: float  # S0 L / (H0 F0^2)

    @property
    def k_froude2(self) -> float:
        """k F0^2 = S0 L / H0 (Morris and Woolhiser 1980)."""
        return self.k * self.froude**2


def kinematic_numbers(
    length_m: float, slope: float, manning_n: float, rain_m_per_s: float, g: float = GRAVITY_G
) -> KinematicNumbers:
    """Equilibrium outlet depth, velocity, Froude number and k for a plane."""
    q = rain_m_per_s * length_m
    h = (q / kinematic_alpha(slope, manning_n)) ** (1.0 / MANNING_EXPONENT)
    v = q / h
    froude = v / math.sqrt(g * h)
    return KinematicNumbers(h, v, froude, slope * length_m / (h * froude**2))


def plane_outflow(
    t_s: NDArray[np.float64], length_m: float, alpha: float, rain_m_per_s: float, rain_s: float
) -> NDArray[np.float64]:
    """Outlet discharge per unit width [m^2/s] of a kinematic plane, dry at t = 0.

    Rising: alpha (i t)^m until t_c, then i L until the rain stops at rain_s.
    Recession (needs rain_s >= t_c, the plane at equilibrium): the characteristic
    leaving x0 at rain_s carries h0 = (i x0 / alpha)^(1/m) at speed
    m alpha h0^(m-1), so the outlet discharge q solves
    q / i + m alpha^(1/m) q^((m-1)/m) (t - rain_s) = L.
    """
    m = MANNING_EXPONENT
    i = rain_m_per_s
    t_c = equilibrium_time(length_m, i, alpha)
    if rain_s < t_c:
        raise ValueError(f"rain stops at {rain_s} s, before equilibrium at {t_c:.1f} s")
    t = np.asarray(t_s, dtype=np.float64)
    q = np.where(t < t_c, alpha * (i * np.maximum(t, 0.0)) ** m, i * length_m)
    after = t > rain_s
    if after.any():
        q[after] = _recession(t[after] - rain_s, length_m, alpha, i)
    return q


def _recession(
    dt_s: NDArray[np.float64], length_m: float, alpha: float, rain_m_per_s: float
) -> NDArray[np.float64]:
    """Solve q / i + m alpha^(1/m) q^((m-1)/m) dt = L for q in (0, i L] by bisection.

    The left side rises with q, so 60 halvings of [0, i L] reach float64 precision.
    """
    m = MANNING_EXPONENT
    coef = m * alpha ** (1.0 / m) * dt_s
    lo = np.zeros_like(dt_s)
    hi = np.full_like(dt_s, rain_m_per_s * length_m)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        f = mid / rain_m_per_s + coef * mid ** ((m - 1.0) / m) - length_m
        lo = np.where(f < 0.0, mid, lo)
        hi = np.where(f < 0.0, hi, mid)
    return 0.5 * (lo + hi)


def interval_means(
    rate: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    edges_s: NDArray[np.float64],
    breaks_s: tuple[float, ...] = (),
    samples: int = 64,
) -> NDArray[np.float64]:
    """Mean of rate(t) over each [edges[k], edges[k+1]], by Simpson's rule on sub-intervals.

    Sub-intervals are cut at ``breaks_s`` (kinks: t_c, the end of rain), so each
    piece is smooth.
    """
    out = np.empty(edges_s.size - 1, dtype=np.float64)
    for k in range(out.size):
        a, b = float(edges_s[k]), float(edges_s[k + 1])
        cuts = [a, *sorted(x for x in breaks_s if a < x < b), b]
        total = 0.0
        for lo, hi in itertools.pairwise(cuts):
            t = np.linspace(lo, hi, 2 * samples + 1)
            w = np.ones_like(t)
            w[1:-1:2] = 4.0
            w[2:-1:2] = 2.0
            total += float((w * rate(t)).sum()) * (hi - lo) / (6.0 * samples)
        out[k] = total / (b - a)
    return out


def kinematic_channel_outflow(
    t_s: NDArray[np.float64],
    lateral_m2_s: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    length_m: float,
    width_m: float,
    slope: float,
    manning_n: float,
    rain_m_per_s: Callable[[float], float],
    cells: int = 1000,
) -> NDArray[np.float64]:
    """Outlet discharge [m^3/s] of a kinematic wide channel fed from both banks.

    A dA/dt + dQ/dy = 2 q_lat(t) + i(t) W, Q = W alpha (A / W)^(5/3), dry at
    t = 0, solved by first-order upwinding in float64 at a Courant number of
    0.5. Returns Q at the outlet sampled at ``t_s`` (linear in time between
    steps). The grid converges at first order; ``cells`` sets the error.
    """
    alpha = kinematic_alpha(slope, manning_n)
    m = MANNING_EXPONENT
    dy = length_m / cells
    t_end = float(np.max(t_s))
    # Celerity bound: dQ/dA = m alpha (A/W)^(m-1) at the largest depth the
    # catchment's steady discharge can reach, so one dt serves the whole run.
    probe = np.linspace(0.0, t_end, 2001)
    q_max = float(2.0 * np.max(lateral_m2_s(probe)) * length_m)
    q_max += max(rain_m_per_s(float(t)) for t in probe) * width_m * length_m
    h_max = (max(q_max, 1e-12) / (width_m * alpha)) ** (1.0 / m)
    steps = math.ceil(t_end / (0.5 * dy / (m * alpha * h_max ** (m - 1.0))))
    dt = t_end / steps
    mids = (np.arange(steps) + 0.5) * dt
    rain = np.array([rain_m_per_s(float(t)) for t in mids])
    inflow = (2.0 * lateral_m2_s(mids) + rain * width_m) * dy
    area = np.zeros(cells, dtype=np.float64)
    outlet = np.zeros(steps + 1, dtype=np.float64)
    for k in range(steps):
        q = width_m * alpha * (area / width_m) ** m
        upstream = np.concatenate(([0.0], q[:-1]))  # the channel's head is closed
        area = np.maximum(area + dt * (inflow[k] + upstream - q) / dy, 0.0)
        outlet[k + 1] = width_m * alpha * (area[-1] / width_m) ** m
    times = np.arange(steps + 1) * dt
    return np.interp(t_s, times, outlet)


# ── Cases ────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PlaneCase:
    """A kinematic plane: rain on a tilted strip, outlet at its foot (x = L)."""

    name: str
    slope: float
    rain_mm_h: float
    outlet: Outlet = "normal"
    gated: bool = True  # in the standard validation run; every case is judged either way
    warning: str = ""  # the known limit a case is kept to show
    length_m: float = 100.0
    manning_n: float = 0.03
    nx: int = 100  # COARSE_NX: dx = 1 m
    ny: int = 2
    rain_tc: float = 3.0  # rain for this many t_c, then recede for recession_tc
    recession_tc: float = 3.0
    intervals_per_tc: int = 40

    @property
    def rain_m_per_s(self) -> float:
        return self.rain_mm_h * MM_PER_HOUR

    @property
    def alpha(self) -> float:
        return kinematic_alpha(self.slope, self.manning_n)

    @property
    def t_c(self) -> float:
        return equilibrium_time(self.length_m, self.rain_m_per_s, self.alpha)

    @property
    def numbers(self) -> KinematicNumbers:
        return kinematic_numbers(self.length_m, self.slope, self.manning_n, self.rain_m_per_s)

    @property
    def interval_s(self) -> float:
        return self.t_c / self.intervals_per_tc

    @property
    def rain_s(self) -> float:
        return self.rain_tc * self.intervals_per_tc * self.interval_s

    @property
    def end_s(self) -> float:
        return (self.rain_tc + self.recession_tc) * self.intervals_per_tc * self.interval_s

    @property
    def dx_m(self) -> float:
        return self.length_m / self.nx

    @property
    def width_m(self) -> float:
        return self.ny * self.dx_m

    @property
    def bed_step_over_h0(self) -> float:
        """Bed drop per cell over the equilibrium outlet depth, S0 dx / H0."""
        return self.slope * self.dx_m / self.numbers.depth_m


# Limits fixed before the first run (plan.md of effort 56). Hydrograph L1 is the outflow error
# integrated over the run, relative to the rain volume; t50 is the time the
# outflow first reaches half its equilibrium value, rising (error relative to
# t_c) and in the recession (relative to the reference's time from the end of
# rain); equilibrium is the outflow over the last interval of rain.
PLANE_GATES = {
    "hydrograph_l1_rel": 0.05,
    "equilibrium_err_rel": 0.01,
    "t50_rise_err_rel": 0.05,
    "t50_recession_err_rel": 0.10,
    "mass_err_rel": 5e-4,
}
# Resolution of the standard run (decided 2026-12-22, plan.md): dx = 0.25 m. At the
# planned dx = 1 m the cell-centred bed drops S0 dx per cell, close to the film depth
# H0, and the hydrostatic reconstruction turns each face into an overfall (results.md);
# the 1 m runs stay, are judged on the same limits, and what fails there carries that
# explanation (BED_STEP_RECORDED).
GATED_NX = 400
COARSE_NX = 100
BED_STEP_WARNING = "known resolution limit: bed drop per cell over film depth (S0 dx / H0)"
PLANE_CASES: tuple[PlaneCase, ...] = (
    PlaneCase("plane_s1_i50", 0.01, 50.0, nx=GATED_NX),
    PlaneCase("plane_s1_i100", 0.01, 100.0, nx=GATED_NX),
    PlaneCase("plane_s1_i200", 0.01, 200.0, nx=GATED_NX),
    # S0 = 0.05 still misses at 0.25 m at first order (S0 dx / H0 = 1.4): explained
    # at both cell sizes.
    PlaneCase("plane_s5_i100", 0.05, 100.0, nx=GATED_NX, gated=False, warning=BED_STEP_WARNING),
    PlaneCase("plane_s1_i50_dx1", 0.01, 50.0, gated=False, warning=BED_STEP_WARNING),
    PlaneCase("plane_s1_i100_dx1", 0.01, 100.0, gated=False, warning=BED_STEP_WARNING),
    PlaneCase("plane_s1_i200_dx1", 0.01, 200.0, gated=False, warning=BED_STEP_WARNING),
    PlaneCase("plane_s5_i100_dx1", 0.05, 100.0, gated=False, warning=BED_STEP_WARNING),
    # Zero-gradient outlet on a subcritical outflow: partly reflects (effort 29).
    PlaneCase("plane_s1_i100_free", 0.01, 100.0, outlet="free", gated=False),
    # Near Morris and Woolhiser's limit k F0^2 = 5: where the kinematic wave
    # starts to fail, so context (NEAR_LIMIT_REASON).
    PlaneCase("plane_s02_i200", 0.002, 200.0, gated=False),
)
PLAN_56 = "fixed before the first run in the plan of effort 56"
PLANE_QUANTITIES = {
    "hydrograph_l1_rel": "outflow error against the kinematic wave, over the rain volume",
    "t50_rise_err_rel": "time the rising outflow reaches half of i L, error over t_c",
    "t50_recession_err_rel": "time the receding outflow reaches half of i L, relative error",
}
FREE_OUTLET_REASON = (
    "a run to show what the outlet condition changes, at the 1 m cells where the bed step "
    "already limits the match: the kinematic wave has no downstream condition, and a "
    "zero-gradient outlet on this subcritical outflow (Froude 0.52) partly reflects "
    "(effort 29). The same plane with the normal-depth outlet is judged as "
    "plane_s1_i100_dx1"
)
NEAR_LIMIT_REASON_HEAD = (
    "the kinematic wave is itself an approximation here: Morris and Woolhiser (1980) ask "
    "k F0^2 >= 5 for it to stand for the shallow-water solution and this plane sits at "
)
# k F0^2 below which the closed form is context. Morris and Woolhiser's limit is 5; a
# plane within a factor of two of it counts as near it. The judged planes are at 46 and
# above, the one plane kept near the limit at 5.7.
K_FROUDE2_JUDGED = 10.0


def plane_context_reason(case: PlaneCase) -> str | None:
    """Why the kinematic closed form cannot judge this plane; None when it can."""
    if case.outlet == "free":
        return FREE_OUTLET_REASON
    kf2 = case.numbers.k_froude2
    if kf2 < K_FROUDE2_JUDGED:
        return (
            NEAR_LIMIT_REASON_HEAD + f"{kf2:.1f}, so a difference from the closed form "
            "is as much the reference's error as the solver's"
        )
    return None


# The checks effort 56 recorded as failing for the bed step, by (case, scheme)
# (docs/implementation/56-rain-analytical/results.md: the 1 m table and "Harness after
# the decision"), with the value each has on the merged code (full run of 2026-12-28).
# First order has not moved since effort 56. Second order has: a change to its gradient
# (commit 64d9f40) makes it fall back to first order where the water is shallower than
# the bed drop to the next cell, so its five values here are now first order's. The
# eight second-order checks that passed in effort 56 and fail since that commit are in
# FALLBACK_RECORDED below.
BED_STEP_RECORDED: dict[tuple[str, str], dict[str, float]] = {
    ("plane_s5_i100", "fv1_heun"): {
        "hydrograph_l1_rel": 0.05584,
        "t50_rise_err_rel": 0.09003,
        "t50_recession_err_rel": 0.1556,
    },
    ("plane_s1_i50_dx1", "fv1_heun"): {
        "hydrograph_l1_rel": 0.09479,
        "t50_rise_err_rel": 0.1713,
        "t50_recession_err_rel": 0.2040,
    },
    ("plane_s1_i50_dx1", "muscl_heun"): {"hydrograph_l1_rel": 0.09479, "t50_rise_err_rel": 0.1713},
    ("plane_s1_i100_dx1", "fv1_heun"): {"hydrograph_l1_rel": 0.07681, "t50_rise_err_rel": 0.1563},
    ("plane_s1_i100_dx1", "muscl_heun"): {"t50_rise_err_rel": 0.1563},
    ("plane_s1_i200_dx1", "fv1_heun"): {"t50_rise_err_rel": 0.05616},
    ("plane_s5_i100_dx1", "fv1_heun"): {
        "hydrograph_l1_rel": 0.09536,
        "t50_rise_err_rel": 0.1477,
        "t50_recession_err_rel": 0.2938,
    },
    ("plane_s5_i100_dx1", "muscl_heun"): {"hydrograph_l1_rel": 0.09536, "t50_rise_err_rel": 0.1477},
}
BED_STEP = Explanation(
    what="The outflow of this plane leaves the kinematic closed form by more than the "
    "limit: the plane drains too fast.",
    why="A known resolution limit, not an error in the rain. The cell-centred bed drops "
    "S0 dx per cell; where that drop nears the depth of the rain film (S0 dx / H0 above "
    "about 0.4) the downstream water surface lies below the upstream bed, the hydrostatic "
    "reconstruction gives the face an empty downstream state and the face passes the "
    "flux of a free overfall, so friction no longer sets the discharge (Delestre et al. "
    "2012). The three planes at slope 0.01 and 0.25 m cells are inside every limit.",
    documented_in="docs/implementation/56-rain-analytical/results.md",
    value_when_written=0.0,
    written_on="2026-12-28",
    tolerance=0.002,
)
# Second-order checks that passed in effort 56 and fail since commit 64d9f40, with their
# values on the merged code (full run of 2026-12-28). Where the bed drop per cell is
# larger than the film (the steep plane, the 50 mm/h plane at 1 m) the values are first
# order's to the printed digit; on the 100 and 200 mm/h planes at 1 m the scheme switches
# during the run.
FALLBACK_RECORDED: dict[tuple[str, str], dict[str, float]] = {
    ("plane_s5_i100", "muscl_heun"): {
        "hydrograph_l1_rel": 0.05584,
        "t50_rise_err_rel": 0.09003,
        "t50_recession_err_rel": 0.1556,
    },
    ("plane_s1_i50_dx1", "muscl_heun"): {"t50_recession_err_rel": 0.2040},
    ("plane_s1_i100_dx1", "muscl_heun"): {
        "hydrograph_l1_rel": 0.08291,
        "t50_recession_err_rel": 0.4751,
    },
    ("plane_s1_i200_dx1", "muscl_heun"): {"hydrograph_l1_rel": 0.05216},
    ("plane_s5_i100_dx1", "muscl_heun"): {"t50_recession_err_rel": 0.2938},
}
FIRST_ORDER_FALLBACK = Explanation(
    what="At second order the outflow of this plane leaves the kinematic closed form by "
    "more than the limit; before commit 64d9f40 it was inside.",
    why="Since commit 64d9f40 the second-order gradient skips a face where the lower "
    "water surface is less than 1 mm above the higher bed. On a slope that is every cell "
    "whose film is thinner than the bed drop per cell plus 1 mm, so the scheme falls back "
    "to first order there and meets the bed step first order already fails on: each "
    "face passes the flux of a free overfall. Where the switch happens during the "
    "recession the outflow holds a constant value for a while, which moves the time to "
    "half outflow. The attribution to the commit is measured on the three planes at "
    "0.25 m cells and follows for this plane from the same condition; why the outflow "
    "holds is not established.",
    documented_in="docs/implementation/56-rain-analytical/results.md"
    "#second-order-after-commit-64d9f40",
    value_when_written=0.0,
    written_on="2026-12-28",
    tolerance=0.002,
)


@dataclass(frozen=True)
class VCatchment:
    """Tilted V-catchment: hillslopes either side of a channel, outlet at y = 0."""

    name: str
    dx_m: float
    hill_m: float = 800.0
    channel_width_m: float = 20.0
    length_m: float = 1000.0
    hill_slope: float = 0.05  # towards the channel
    channel_slope: float = 0.02  # along y, everywhere
    hill_n: float = 0.015
    channel_n: float = 0.15
    rain_m_per_s: float = 3e-6  # 10.8 mm/h
    rain_s: float = 5400.0
    end_s: float = 10800.0
    interval_s: float = 60.0

    @property
    def nx(self) -> int:
        return round((2.0 * self.hill_m + self.channel_width_m) / self.dx_m)

    @property
    def ny(self) -> int:
        return round(self.length_m / self.dx_m)

    @property
    def area_m2(self) -> float:
        return (2.0 * self.hill_m + self.channel_width_m) * self.length_m

    def bed_and_roughness(
        self, centroids: NDArray[np.float64]
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Bed elevation and Manning n at cell centres: the channel's bed at the hill toe."""
        x, y = centroids[:, 0], centroids[:, 1]
        left, right = self.hill_m, self.hill_m + self.channel_width_m
        across = np.maximum(left - x, 0.0) + np.maximum(x - right, 0.0)
        z = self.hill_slope * across + self.channel_slope * y
        n = np.where(across > 0.0, self.hill_n, self.channel_n)
        return z.astype(np.float32), n.astype(np.float32)


# Limits fixed before the first run (plan.md): the 2D shallow-water outflow against
# the 1D kinematic reference. The hillslope flow runs down the fall line (0.05, 0.02),
# not straight at the channel as the reference has it.
V_BANDS = {
    "hydrograph_l1_rel": 0.10,
    "q_end_rain_err_rel": 0.05,
    "mass_err_rel": 5e-4,
}
# Second V-catchment reference, context: the spread of the seven models of Maxwell et
# al. (2014, Figure 6 and Table 4), read from the paper with its reading uncertainty; see
# the file's header. Both meshes are placed in it (the paper's models ran at dx 20 m).
MAXWELL_BANDS_FILE = Path(__file__).parent / "data" / "v_catchment_maxwell2014.csv"
MAXWELL_REASON = (
    "the spread of seven published models, read from one figure. All seven solve the "
    "kinematic or the diffusive wave, which has no inertia; the paper states no outlet "
    "condition; and on the rising limb they differ from each other by a factor of three "
    "(0.95 to 3.05 m3/s at 30 min). Leaving their spread shows a difference from those "
    "models, not an error of a shallow-water solution; the kinematic solution of the "
    "same catchment is the check"
)
V_QUANTITIES = {
    "hydrograph_l1_rel": "outflow error against the kinematic solution, over the rain volume",
    "q_end_rain_err_rel": "outflow at the end of rain against the kinematic solution, relative",
}
V_CASES: tuple[VCatchment, ...] = (
    VCatchment("v_catchment_dx20", 20.0),
    VCatchment("v_catchment_dx10", 10.0),
)
CASE_NAMES = tuple(c.name for c in PLANE_CASES) + tuple(c.name for c in V_CASES)


# ── Runs ─────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SolverOptions:
    """How every case runs: scheme, and diagnostic overrides (None = default)."""

    scheme: str = "fv1_heun"
    dry_tol: float | None = None
    cfl: float | None = None
    flux: str = "hllc"


@dataclass(frozen=True)
class Run:
    """The outlet's interval-mean discharge [m^3/s] and the run's volumes."""

    edges_s: NDArray[np.float64]
    outflow_m3_s: NDArray[np.float64]
    result: WorkflowResult
    wall_s: float


def _simulate(
    mesh: Path,
    manning_n: float,
    outlet: OpenBoundary,
    condition: BoundaryCondition,
    rain_m_per_s: float,
    rain_s: float,
    end_s: float,
    interval_s: float,
    opts: SolverOptions,
) -> Run:
    extra = {} if opts.dry_tol is None else {"dry_tol": opts.dry_tol}
    wf = SWEWorkflow(
        WorkflowConfig(
            mesh_source=str(mesh),
            # A synthetic mesh: pave never judged it.
            allow_unverified_mesh=True,
            manning_n=manning_n,
            output_interval_s=interval_s,
            dt_max=min(interval_s, DT_MAX_S),
            cfl_interval=1,
            progress=False,
            solver_impl="gpu_resident_batch",
            scheme=opts.scheme,
            flux=opts.flux,
            cfl=opts.cfl,
            open_boundaries=[outlet],
            **extra,  # pyright: ignore[reportArgumentType]
        )
    )
    wf.prepare()
    phases = [
        SimulationPhase(rain_s, [], {outlet.name: condition}, rain_m_per_s=rain_m_per_s),
        SimulationPhase(end_s - rain_s, [], {outlet.name: condition}),
    ]
    t0 = time.perf_counter()
    result = wf.run(phases)
    wall = time.perf_counter() - t0
    times = np.asarray(result.snap_times, dtype=np.float64)
    out = np.asarray(result.boundary_volumes_m3[outlet.name][:, 0], dtype=np.float64)
    if times[0] > 0.0:
        times = np.concatenate(([0.0], times))
        out = np.concatenate(([0.0], out))
    # A phase's end and the next phase's start share a time: keep the later record.
    keep = np.append(np.diff(times) > 0.0, True)
    times, out = times[keep], out[keep]
    return Run(times, np.diff(out) / np.diff(times), result, wall)


def _mass_err(result: WorkflowResult, outlet: str) -> float:
    vol = result.boundary_volumes_m3[outlet][-1]
    balance = result.volume_final_m3 + float(vol[0] - vol[1]) - result.volume_injected_m3
    return abs(balance) / result.volume_injected_m3


def _t_cross(
    edges_s: NDArray[np.float64], q: NDArray[np.float64], level: float, rising: bool
) -> float:
    """First time the interval-mean series, placed at interval midpoints, crosses level."""
    mid = 0.5 * (edges_s[:-1] + edges_s[1:])
    above = q >= level if rising else q <= level
    k = int(np.argmax(above))
    if not above[k]:
        return float("nan")
    if k == 0:
        return float(mid[0])
    f = (level - q[k - 1]) / (q[k] - q[k - 1])
    return float(mid[k - 1] + f * (mid[k] - mid[k - 1]))


def plane_metrics(
    case: PlaneCase, edges_s: NDArray[np.float64], q_sim: NDArray[np.float64]
) -> dict[str, float]:
    """Score an interval-mean outlet series [m^2/s] against the kinematic closed form."""
    i, length = case.rain_m_per_s, case.length_m

    def rate(t: NDArray[np.float64]) -> NDArray[np.float64]:
        return plane_outflow(t, length, case.alpha, i, case.rain_s)

    q_ref = interval_means(rate, edges_s, (case.t_c, case.rain_s))
    dt = np.diff(edges_s)
    q_eq = i * length
    rain_end = last_rain_interval(edges_s, case.rain_s)
    half = 0.5 * q_eq
    t50_rise_ref = case.t_c * 0.5 ** (1.0 / MANNING_EXPONENT)
    t50_rec_ref = case.rain_s + _recession_time(half, case)
    t50_rec = _t_cross(edges_s[rain_end:], q_sim[rain_end:], half, rising=False)
    return {
        "hydrograph_l1_rel": float((np.abs(q_sim - q_ref) * dt).sum() / (q_eq * case.rain_s)),
        "equilibrium_err_rel": abs(float(q_sim[rain_end]) - q_eq) / q_eq,
        "t50_rise_err_rel": abs(_t_cross(edges_s, q_sim, half, rising=True) - t50_rise_ref)
        / case.t_c,
        "t50_recession_err_rel": abs(t50_rec - t50_rec_ref) / (t50_rec_ref - case.rain_s),
        "peak_rel": float(q_sim.max()) / q_eq,
    }


def last_rain_interval(edges_s: NDArray[np.float64], rain_s: float) -> int:
    """Index of the last output interval of rain: the last whose midpoint is before rain_s.

    The phase ends on the solver's tick grid, so the snapshot there can sit a
    fraction of a tick either side of rain_s; a midpoint is half an interval clear.
    """
    mids = 0.5 * (edges_s[:-1] + edges_s[1:])
    return int(np.searchsorted(mids, rain_s)) - 1


def _recession_time(q: float, case: PlaneCase) -> float:
    """Time after the rain stops at which the closed-form recession reaches q."""
    m = MANNING_EXPONENT
    return (case.length_m - q / case.rain_m_per_s) / (
        m * case.alpha ** (1.0 / m) * q ** ((m - 1.0) / m)
    )


def run_plane(case: PlaneCase, opts: SolverOptions, workdir: Path) -> tuple[Row, Run]:
    """Run one plane case and score it."""
    verts, quads = build_channel_mesh(case.nx, case.ny, case.length_m, case.width_m)
    x = verts[quads].mean(axis=1)[:, 0].astype(np.float64)
    bed = (case.slope * (case.length_m - x)).astype(np.float32)
    mesh = workdir / f"{case.name}.parquet"
    write_mesh_parquet(mesh, verts, quads, bed)
    dx = case.dx_m
    outlet = OpenBoundary(
        "outlet", [(case.length_m, 0.0), (case.length_m, case.width_m)], 0.25 * dx
    )
    condition: BoundaryCondition = (
        NormalDepth(case.slope) if case.outlet == "normal" else FreeOutflow()
    )
    run = _simulate(
        mesh,
        case.manning_n,
        outlet,
        condition,
        case.rain_m_per_s,
        case.rain_s,
        case.end_s,
        case.interval_s,
        opts,
    )
    metrics = plane_metrics(case, run.edges_s, run.outflow_m3_s / case.width_m)
    metrics["mass_err_rel"] = _mass_err(run.result, "outlet")
    nums = case.numbers
    row: Row = {
        "case": case.name,
        "scheme": opts.scheme,
        "outlet": case.outlet,
        "dx_m": dx,
        "k": nums.k,
        "k_froude2": nums.k_froude2,
        "froude0": nums.froude,
        "depth0_m": nums.depth_m,
        # Bed drop per cell over the equilibrium outlet depth: where it nears 1 the
        # hydrostatic reconstruction turns each face into an overfall (results.md).
        "bed_step_over_h0": case.bed_step_over_h0,
        "t_c_s": case.t_c,
        "steps": run.result.steps_total,
        "wall_s": run.wall_s,
        **metrics,
        "finite": bool(np.isfinite(run.result.h_final).all()),
        "min_depth_m": float(np.min(run.result.h_final)),
    }
    if case.warning:
        row["warning"] = case.warning
    return row, run


def _health(
    run: str, row: Mapping[str, Any], repeats: int, repeats_identical: bool | None
) -> list[CheckItem]:
    return health_checks(
        run,
        finite=bool(row["finite"]),
        min_depth_m=float(row["min_depth_m"]),
        repeats=repeats,
        repeats_identical=repeats_identical,
        volume_error=float(row["mass_err_rel"]),
        volume_limit=PLANE_GATES["mass_err_rel"],
        volume_basis=f"{PLANE_GATES['mass_err_rel']:g} of the rain volume, " + PLAN_56,
    )


def _bed_step(case: str, scheme: str, metric: str) -> Explanation | None:
    value = BED_STEP_RECORDED.get((case, scheme), {}).get(metric)
    if value is not None:
        return BED_STEP.at(value)
    value = FALLBACK_RECORDED.get((case, scheme), {}).get(metric)
    return None if value is None else FIRST_ORDER_FALLBACK.at(value)


def plane_checks(
    case: PlaneCase,
    row: Mapping[str, Any],
    *,
    repeats: int = 1,
    repeats_identical: bool | None = None,
) -> list[CheckItem]:
    """Every check and context comparison of one plane run, from its row. No solver."""
    scheme = str(row["scheme"])
    run = case.name + order_suffix(scheme)
    items = _health(run, row, repeats, repeats_identical)
    limit = PLANE_GATES["equilibrium_err_rel"]
    items.append(
        check_limit(
            f"{run}/equilibrium_err_rel",
            "outflow over the last interval of rain against i L, relative",
            float(row["equilibrium_err_rel"]),
            limit,
            basis=f"{limit:g} of i L, {PLAN_56}: a plane rained on for 3 t_c is at "
            "equilibrium and passes on all the rain, whatever its outlet",
            run=run,
        )
    )
    reason = plane_context_reason(case)
    for metric, quantity in PLANE_QUANTITIES.items():
        value, limit = float(row[metric]), PLANE_GATES[metric]
        if reason is not None:
            items.append(context(f"{run}/{metric}", quantity, value, reason=reason, run=run))
            continue
        items.append(
            check_limit(
                f"{run}/{metric}",
                quantity,
                value,
                limit,
                basis=f"{limit:g}, {PLAN_56}; the reference is the closed form of "
                "Woolhiser and Liggett (1967) and Morris and Woolhiser (1980), averaged over "
                "the same output intervals",
                run=run,
                explained=_bed_step(case.name, scheme, metric),
            )
        )
    return items


def v_reference(case: VCatchment, edges_s: NDArray[np.float64]) -> NDArray[np.float64]:
    """Kinematic interval-mean outflow [m^3/s]: closed-form planes into a kinematic channel."""
    alpha = kinematic_alpha(case.hill_slope, case.hill_n)

    def lateral(t: NDArray[np.float64]) -> NDArray[np.float64]:
        return plane_outflow(t, case.hill_m, alpha, case.rain_m_per_s, case.rain_s)

    def rain(t: float) -> float:
        return case.rain_m_per_s if t < case.rain_s else 0.0

    fine = np.linspace(0.0, case.end_s, 20 * (edges_s.size - 1) + 1)
    q = kinematic_channel_outflow(
        fine, lateral, case.length_m, case.channel_width_m, case.channel_slope, case.channel_n, rain
    )
    cum = np.concatenate(([0.0], np.cumsum(0.5 * (q[1:] + q[:-1]) * np.diff(fine))))
    at = np.interp(edges_s, fine, cum)
    return np.diff(at) / np.diff(edges_s)


def run_v(
    case: VCatchment, opts: SolverOptions, workdir: Path
) -> tuple[Row, Run, NDArray[np.float64]]:
    """Run the V-catchment and score it against the kinematic reference."""
    width = 2.0 * case.hill_m + case.channel_width_m
    verts, quads = build_channel_mesh(case.nx, case.ny, width, case.length_m)
    bed, n = case.bed_and_roughness(verts[quads].mean(axis=1).astype(np.float64))
    mesh = workdir / f"{case.name}.parquet"
    write_mesh_parquet(mesh, verts, quads, bed, manning_n=n)
    outlet = OpenBoundary(
        "outlet",
        [(case.hill_m, 0.0), (case.hill_m + case.channel_width_m, 0.0)],
        0.25 * case.dx_m,
    )
    run = _simulate(
        mesh,
        case.channel_n,
        outlet,
        NormalDepth(case.channel_slope),
        case.rain_m_per_s,
        case.rain_s,
        case.end_s,
        case.interval_s,
        opts,
    )
    q_ref = v_reference(case, run.edges_s)
    q = run.outflow_m3_s
    rain_volume = case.rain_m_per_s * case.area_m2 * case.rain_s
    end_rain = last_rain_interval(run.edges_s, case.rain_s)
    metrics = {
        "hydrograph_l1_rel": float((np.abs(q - q_ref) * np.diff(run.edges_s)).sum() / rain_volume),
        "q_end_rain_err_rel": abs(float(q[end_rain] - q_ref[end_rain])) / float(q_ref[end_rain]),
        "mass_err_rel": _mass_err(run.result, "outlet"),
    }
    hill = kinematic_numbers(case.hill_m, case.hill_slope, case.hill_n, case.rain_m_per_s)
    row: Row = {
        "case": case.name,
        "scheme": opts.scheme,
        "cells": case.nx * case.ny,
        "hill_k": hill.k,
        "hill_k_froude2": hill.k_froude2,
        "q_end_rain_m3_s": float(q[end_rain]),
        "q_end_rain_ref_m3_s": float(q_ref[end_rain]),
        "q_peak_m3_s": float(q.max()),
        "q_equilibrium_m3_s": case.rain_m_per_s * case.area_m2,
        "steps": run.result.steps_total,
        "wall_s": run.wall_s,
        **metrics,
        "finite": bool(np.isfinite(run.result.h_final).all()),
        "min_depth_m": float(np.min(run.result.h_final)),
    }
    return row, run, q_ref


def maxwell_contexts(
    case_name: str, scheme: str, edges_s: NDArray[np.float64], q_m3_s: NDArray[np.float64]
) -> list[Context]:
    """The interval-mean outlet discharge, at interval midpoints, in the published spread."""
    mids = 0.5 * (edges_s[:-1] + edges_s[1:])
    run = case_name + order_suffix(scheme)
    return [
        band_context(
            dataclasses.replace(band, point=f"{case_name}:maxwell2014"),
            band_value(band, mids, discharge=q_m3_s),
            reason=MAXWELL_REASON,
            run=run,
        )
        for band in load_bands(MAXWELL_BANDS_FILE)
    ]


def inside_count(published: Sequence[Context]) -> int:
    """How many of the published bands, widened by their reading uncertainty, hold the run."""
    return sum(row["verdict"] == "inside" for row in band_rows(published))


def v_checks(
    case: VCatchment,
    row: Mapping[str, Any],
    published: Sequence[Context] = (),
    *,
    repeats: int = 1,
    repeats_identical: bool | None = None,
) -> list[CheckItem]:
    """Every check and context comparison of one V-catchment run. No solver."""
    scheme = str(row["scheme"])
    run = case.name + order_suffix(scheme)
    items = _health(run, row, repeats, repeats_identical)
    for metric, quantity in V_QUANTITIES.items():
        limit = V_BANDS[metric]
        items.append(
            check_limit(
                f"{run}/{metric}",
                quantity,
                float(row[metric]),
                limit,
                basis=f"{limit:g}, {PLAN_56}; the reference is the closed-form planes "
                "feeding a kinematic channel solved on 1000 cells (2000 move it by 1e-4 m3/s)",
                run=run,
            )
        )
    return [*items, *published]


def _print_row(row: Row) -> None:
    print(
        " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
        flush=True,
    )


def _repeat(runs: list[tuple[Row, Run]]) -> tuple[Row, bool | None]:
    """The first run's row and, with repeats, whether every repeat scored the same bits."""
    row = runs[0][0]
    if len(runs) < 2:
        return row, None
    metrics = [{k: v for k, v in r.items() if k != "wall_s"} for r, _ in runs]
    identical = all(m == metrics[0] for m in metrics)
    row["deterministic"] = identical
    return row, identical


def main() -> None:
    """CLI entry point; exits non-zero when any check fails."""
    parser = argparse.ArgumentParser(description="Rain against the kinematic wave")
    parser.add_argument("--cases", default=",".join(CASE_NAMES), help=f"CSV of {CASE_NAMES}")
    parser.add_argument("--schemes", default="fv1_heun,muscl_heun")
    add_flux_argument(parser)
    parser.add_argument("--dry-tol", type=float, default=None, help="diagnostic: override dry_tol")
    parser.add_argument(
        "--refine", type=int, default=1, help="diagnostic: plane cells along the slope x this"
    )
    parser.add_argument("--cfl", type=float, default=None, help="CFL number")
    parser.add_argument("--repeats", type=int, default=1, help=">=2 checks repeats match")
    parser.add_argument("--warmup", type=int, default=0, help="Runs of the first case to discard")
    parser.add_argument("--output-dir", help="write summary.json and hydrograph plots here")
    args = parser.parse_args()
    names = args.cases.split(",")
    unknown = sorted(set(names) - set(CASE_NAMES))
    if unknown:
        parser.error(f"unknown cases: {unknown}")
    schemes = parse_schemes(args.schemes)
    options = [SolverOptions(name, args.dry_tol, args.cfl, args.flux) for name in schemes]
    repeats = max(1, args.repeats)
    out = Path(args.output_dir) if args.output_dir else None
    rows: list[Row] = []
    items: list[CheckItem] = []
    planes = [dataclasses.replace(c, nx=c.nx * args.refine) for c in PLANE_CASES if c.name in names]
    vs = [c for c in V_CASES if c.name in names]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for _ in range(args.warmup):
            if planes:
                run_plane(planes[0], options[0], work)
            else:
                run_v(vs[0], options[0], work)
        for case in planes:
            series: list[NDArray[np.float64]] = []
            edges = np.zeros(0)
            for opts in options:
                runs = [run_plane(case, opts, work) for _ in range(repeats)]
                row, identical = _repeat(runs)
                _print_row(row)
                rows.append(row)
                items += plane_checks(case, row, repeats=repeats, repeats_identical=identical)
                series.append(runs[0][1].outflow_m3_s / case.width_m)
                edges = runs[0][1].edges_s
            if out is not None:

                def rate(t: NDArray[np.float64], c: PlaneCase = case) -> NDArray[np.float64]:
                    return plane_outflow(t, c.length_m, c.alpha, c.rain_m_per_s, c.rain_s)

                ref = interval_means(rate, edges, (case.t_c, case.rain_s))
                save_line_plot(
                    list(0.5 * (edges[:-1] + edges[1:])),
                    [ref, *series],
                    ["kinematic closed form", *schemes],
                    out / f"{case.name}.png",
                    ylabel="outlet discharge [m^2/s]",
                    title=f"{case.name}: k = {case.numbers.k:.0f}, dx = {case.dx_m:g} m",
                )
        for case in vs:
            series = []
            edges = np.zeros(0)
            q_ref = np.zeros(0)
            for opts in options:
                v_runs = [run_v(case, opts, work) for _ in range(repeats)]
                row, identical = _repeat([(r, run) for r, run, _ in v_runs])
                _, run, q_ref = v_runs[0]
                published = maxwell_contexts(case.name, opts.scheme, run.edges_s, run.outflow_m3_s)
                row["maxwell2014_inside"] = inside_count(published)
                row["maxwell2014_bands"] = len(published)
                _print_row(row)
                rows.append(row)
                items += v_checks(
                    case, row, published, repeats=repeats, repeats_identical=identical
                )
                series.append(run.outflow_m3_s)
                edges = run.edges_s
            if out is not None:
                save_line_plot(
                    list(0.5 * (edges[:-1] + edges[1:])),
                    [q_ref, *series],
                    ["kinematic reference", *schemes],
                    out / f"{case.name}.png",
                    ylabel="outlet discharge [m^3/s]",
                    title=f"{case.name}",
                )
    checks = checks_summary(BENCHMARK, items)
    print("\n".join(format_checks(checks)), flush=True)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        gates = {
            f"{c.name}:{metric}": limit
            for c in PLANE_CASES
            if c.name in names and plane_context_reason(c) is None
            for metric, limit in PLANE_GATES.items()
        } | {
            f"{c.name}:{metric}": limit
            for c in V_CASES
            if c.name in names
            for metric, limit in V_BANDS.items()
        }
        # The published spread, first order against the second-order scheme of this run.
        other = order_suffix(second_order(schemes))
        placed = band_rows(items)
        first = [b for b in placed if not str(b["run"]).endswith(other)]
        second = [b for b in placed if str(b["run"]).endswith(other)]
        summary = {
            "passed": checks["passed"],
            "gates": gates,
            "correctness": rows,
            "comparison": band_comparison(first, second) if other else [],
            "checks": checks,
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"RESULT: {'PASS' if checks['passed'] else 'FAIL'}", flush=True)
    sys.exit(0 if checks["passed"] else 1)


if __name__ == "__main__":
    main()
