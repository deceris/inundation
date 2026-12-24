# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false, reportAttributeAccessIssue=false
"""The state beyond an open edge, kernel by kernel, against the formulas (needs Vulkan).

Runs ``open_ghost`` and ``boundary_mass_flux`` themselves on the device, because most
of what they get wrong barely shows in a steady depth.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest

from inundation.tuning import (
    GRAVITY_G,
    OPEN_FREE,
    OPEN_INFLOW,
    OPEN_NORMAL,
    OPEN_STAGE,
    OPEN_WALL,
)

# Importing the solver turns MoltenVK's fast math off, which has to happen before
# this file's first Vulkan instance or every later solver in the process fails.
from inundation.vulkan import solver as _solver  # noqa: F401  # pyright: ignore[reportUnusedImport]
from inundation.vulkan.shaders import compile_glsl
from inundation.vulkan.shaders.flux import HLLC_GLSL, OPEN_GHOST_GLSL

from ._fixtures import requires_vulkan

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

pytestmark = requires_vulkan

DRY_TOL = 1e-4
CASE_WORDS = 6
RESULT_WORDS = 4

_PROBE_GLSL = (
    """\
#version 450

layout(local_size_x = 1) in;

layout(set=0, binding=0) buffer CASES  { float cases[];   };
layout(set=0, binding=1) buffer OPEN   { uint  open_u[];  };
layout(set=0, binding=2) buffer RESULT { float results[]; };

layout(push_constant) uniform PC {
    float g;
    float dry_tol;
    float clock;
    float psi;
} pc;

float run_clock() { return pc.clock; }
float pressure_head(int c) { return pc.psi; }

"""
    + HLLC_GLSL
    + OPEN_GHOST_GLSL
    + """\
void main() {
    uint k = gl_GlobalInvocationID.x;
    int cR = -2 - int(k);
    uint o = 6u * k;
    float hG, huG, hvG;
    open_ghost(0, cR, cases[o], cases[o + 1u], cases[o + 2u], cases[o + 3u], cases[o + 4u],
               hG, huG, hvG);
    results[4u * k]      = hG;
    results[4u * k + 1u] = huG;
    results[4u * k + 2u] = hvG;
    results[4u * k + 3u] = boundary_mass_flux(cR, cases[o + 5u]);
}
"""
)


def _ghost(
    h: float,
    hu: float,
    hv: float,
    kind: int,
    value: float = 0.0,
    *,
    normal: tuple[float, float] = (1.0, 0.0),
    hllc_flux: float = 0.0,
    rate: float = 0.0,
    clock: float = 0.0,
    psi: float = 0.0,
) -> tuple[float, ...]:
    return _ghosts(
        [(h, hu, hv, kind, value, normal, hllc_flux)], rates=[rate], clock=clock, psi=psi
    )[0]


def _ghosts(
    cases: Sequence[tuple[float, float, float, int, float, tuple[float, float], float]],
    *,
    rates: Sequence[float] | None = None,
    clock: float = 0.0,
    psi: float = 0.0,
) -> NDArray[np.float32]:
    import kp

    inputs = np.array(
        [[h, hu, hv, n[0], n[1], flux] for h, hu, hv, _, _, n, flux in cases], dtype=np.float32
    )
    words = np.zeros((len(cases), 3), dtype=np.uint32)
    words[:, 0] = [case[3] for case in cases]
    words[:, 1] = np.array([case[4] for case in cases], dtype=np.float32).view(np.uint32)
    words[:, 2] = np.array(rates or [0.0] * len(cases), dtype=np.float32).view(np.uint32)
    manager = kp.Manager()
    tensors = [
        manager.tensor(inputs.ravel()),
        manager.tensor(words.ravel().view(np.float32).copy()),
        manager.tensor(np.zeros(RESULT_WORDS * len(cases), dtype=np.float32)),
    ]
    algorithm = manager.algorithm(
        tensors,
        compile_glsl(_PROBE_GLSL, "open_ghost_probe"),
        workgroup=(len(cases), 1, 1),
        push_consts=[GRAVITY_G, DRY_TOL, clock, psi],
    )
    sequence = manager.sequence()
    sequence.record(kp.OpTensorSyncDevice(tensors))
    sequence.record(kp.OpAlgoDispatch(algorithm))
    sequence.record(kp.OpTensorSyncLocal(tensors))
    sequence.eval()
    results: NDArray[np.float32] = np.array(tensors[2].data(), dtype=np.float32)
    return results.reshape(-1, RESULT_WORDS)


def _root(q: float, riemann: float) -> float:
    """``hG`` solving ``-q/hG + 2 sqrt(g hG) = riemann``, by bisection on sqrt(hG)."""
    root_g = math.sqrt(GRAVITY_G)
    low, high = 1e-9, 100.0
    for _ in range(200):
        s = 0.5 * (low + high)
        if 2.0 * root_g * s - q / (s * s) < riemann:
            low = s
        else:
            high = s
    return high * high


def test_free_outflow_copies_the_interior() -> None:
    assert _ghost(1.0, 0.5, 0.2, OPEN_FREE, hllc_flux=0.5) == pytest.approx(
        (1.0, 0.5, 0.2, 0.5), rel=1e-6
    )


def test_free_outflow_mirrors_flow_running_inward() -> None:
    assert _ghost(1.0, -0.5, 0.2, OPEN_FREE, hllc_flux=-0.5) == pytest.approx(
        (1.0, 0.5, 0.2, 0.0), rel=1e-6
    )


@pytest.mark.parametrize("kind", [OPEN_FREE, OPEN_NORMAL])
def test_outflow_conditions_never_take_a_negative_flux(kind: int) -> None:
    assert _ghost(1.0, 0.0, 0.0, kind, 1.0, hllc_flux=-0.25)[3] == 0.0


def test_normal_depth_uses_the_manning_velocity() -> None:
    value = math.sqrt(1e-3) / 0.03
    h = 0.8
    un = value * h ** (2.0 / 3.0)
    assert _ghost(h, 0.1, 0.05, OPEN_NORMAL, value) == pytest.approx(
        (h, h * un, 0.05, 0.0), rel=1e-5
    )


def _head_and_riemann(ghost: Sequence[float]) -> tuple[float, float]:
    """The ghost's depth plus velocity head, and its outgoing characteristic, on normal +x."""
    h, un = float(ghost[0]), float(ghost[1]) / float(ghost[0])
    return h + un * un / (2.0 * GRAVITY_G), un + 2.0 * math.sqrt(GRAVITY_G * h)


def test_a_stage_holds_its_depth_against_outflow() -> None:
    h, u, depth = 2.0, 0.5, 1.8
    un = u + 2.0 * (math.sqrt(GRAVITY_G * h) - math.sqrt(GRAVITY_G * depth))
    ghost = _ghost(h, h * u, 0.0, OPEN_STAGE, depth, hllc_flux=0.7)
    assert ghost == pytest.approx((depth, depth * un, 0.0, 0.7), rel=1e-5)


@pytest.mark.parametrize(("h", "u"), [(1.0, 0.5), (1.35, -0.4), (1.35, -2.0)])
def test_stage_inflow_keeps_the_stage_head_on_the_outgoing_characteristic(
    h: float, u: float
) -> None:
    depth = 2.0 if u > 0.0 else 1.37
    ghost = _ghost(h, h * u, 0.0, OPEN_STAGE, depth, hllc_flux=-0.7)
    assert ghost[1] < 0.0 and ghost[3] == pytest.approx(-0.7)
    assert _head_and_riemann(ghost) == pytest.approx(
        (depth, u + 2.0 * math.sqrt(GRAVITY_G * h)), rel=1e-5
    )


def test_stage_inflow_brings_no_velocity_along_the_edge() -> None:
    h, u, v = 1.35, -0.4, 0.8
    assert _ghost(h, h * u, h * v, OPEN_STAGE, 1.37)[2] == 0.0
    # Outflow keeps the cell's velocity along the edge.
    outflow = _ghost(h, h * 0.4, h * v, OPEN_STAGE, 1.3)
    assert outflow[2] / outflow[0] == pytest.approx(v, rel=1e-5)


def test_a_stage_feeds_inflow_at_most_at_critical_depth() -> None:
    depth = 1.37
    critical = 2.0 * depth / 3.0
    ghost = _ghost(1.35, 1.35 * -6.0, 0.0, OPEN_STAGE, depth)
    assert ghost[:2] == pytest.approx(
        (critical, -critical * math.sqrt(GRAVITY_G * critical)), rel=1e-5
    )


def test_a_stage_cannot_reach_a_supercritical_outflow() -> None:
    h, u = 0.1, 3.0
    assert _ghost(h, h * u, 0.0, OPEN_STAGE, 2.0)[:3] == pytest.approx((h, h * u, 0.0), rel=1e-5)


def test_a_stage_over_a_dry_cell_enters_at_critical_depth() -> None:
    critical = 2.0 * 0.5 / 3.0
    assert _ghost(0.0, 0.0, 0.0, OPEN_STAGE, 0.5)[:2] == pytest.approx(
        (critical, -critical * math.sqrt(GRAVITY_G * critical)), rel=1e-5
    )


def test_a_stage_depth_moves_at_its_rate() -> None:
    h, depth, rate, clock = 1.0, 0.5, 1e-3, 600.0
    now = depth + rate * clock
    ghost = _ghost(h, 0.0, 0.0, OPEN_STAGE, depth, rate=rate, clock=clock)
    assert _head_and_riemann(ghost) == pytest.approx(
        (now, 2.0 * math.sqrt(GRAVITY_G * h)), rel=1e-5
    )


def test_a_stage_below_the_bed_is_a_dry_ghost_until_it_rises() -> None:
    falling = _ghost(0.0, 0.0, 0.0, OPEN_STAGE, -0.4, rate=1e-3, clock=100.0)
    assert falling[:3] == pytest.approx((0.0, 0.0, 0.0), abs=1e-7)
    risen = _ghost(0.0, 0.0, 0.0, OPEN_STAGE, -0.4, rate=1e-3, clock=900.0)
    assert _head_and_riemann(risen)[0] == pytest.approx(0.5, rel=1e-5)


def test_a_stage_stands_at_the_inverse_barometer_level_of_its_cell() -> None:
    # Under a low (negative head) the ghost stands higher by the head; a cell
    # already at that level sees a ghost of its own depth, so nothing moves.
    depth, psi = 1.0, -0.3
    ghost = _ghost(depth - psi, 0.0, 0.0, OPEN_STAGE, depth, psi=psi)
    assert ghost[:3] == pytest.approx((depth - psi, 0.0, 0.0), abs=1e-6)
    # High pressure can lower a shallow stage below the bed: a dry ghost.
    dry = _ghost(0.0, 0.0, 0.0, OPEN_STAGE, 0.1, psi=0.2)
    assert dry[:3] == pytest.approx((0.0, 0.0, 0.0), abs=1e-7)


def test_only_a_stage_reads_the_pressure_head() -> None:
    q = 0.25
    base = _ghost(1.0, 0.0, 0.0, OPEN_INFLOW, q)
    lifted = _ghost(1.0, 0.0, 0.0, OPEN_INFLOW, q, psi=-0.3)
    assert lifted == pytest.approx(base, rel=1e-6)


def test_only_a_stage_reads_the_rate() -> None:
    q = 0.25
    base = _ghost(1.0, 0.0, 0.0, OPEN_INFLOW, q)
    ramped = _ghost(1.0, 0.0, 0.0, OPEN_INFLOW, q, rate=5.0, clock=100.0)
    assert ramped == pytest.approx(base, rel=1e-6)


def test_a_wall_kind_mirrors_and_passes_nothing() -> None:
    assert _ghost(1.0, 0.5, 0.2, OPEN_WALL, hllc_flux=0.3) == pytest.approx(
        (1.0, -0.5, 0.2, 0.0), rel=1e-6
    )


@pytest.mark.parametrize(
    ("h", "u", "q"),
    [(0.0, 0.0, 0.25), (0.05, 0.0, 2.0), (1.0, -0.2, 0.25), (3.0, 0.5, 5.0), (0.2, 0.0, 17.0)],
)
def test_inflow_solves_the_outgoing_characteristic(h: float, u: float, q: float) -> None:
    riemann = u + 2.0 * math.sqrt(GRAVITY_G * h)
    depth = _root(q, riemann)
    ghost = _ghost(h, h * u, 0.7 * h, OPEN_INFLOW, q, hllc_flux=9.0)
    assert ghost == pytest.approx((depth, -q, 0.0, -q), rel=1e-4, abs=1e-6)


def test_ghosts_follow_the_edge_normal() -> None:
    nx, ny = 0.6, 0.8
    h, q = 1.0, 0.5
    depth = _root(q, 2.0 * math.sqrt(GRAVITY_G * h))
    ghost = _ghost(h, 0.0, 0.0, OPEN_INFLOW, q, normal=(nx, ny))
    assert ghost[:3] == pytest.approx((depth, -q * nx, -q * ny), rel=1e-4)
