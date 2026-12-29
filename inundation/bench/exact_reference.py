"""Exact and first-order solutions for effort 67, and a float64 textbook scheme.

- ``riemann_solution``: the exact solution of the 1D shallow-water Riemann problem on a
  flat frictionless bed, wet or dry on either side or dry in the middle (Toro 2001,
  *Shock-Capturing Methods for Free-Surface Shallow Flows*, chapters 5 and 6).
- ``dressler_solution``: Dressler's (1952) first-order friction correction of Ritter's
  dry-bed dam break, for Chézy friction (his closed form) and for Manning friction (the
  same expansion with the Manning slope; derivation in ``exact_solutions.md``).
- ``thacker_radial``: Thacker's (1981) radially symmetric oscillating paraboloid.
- ``textbook_run``: a first-order HLL finite-volume scheme on a Cartesian grid in float64,
  hydrostatic reconstruction, Heun steps and semi-implicit Manning friction. It shares no
  code with the solver; effort 67 fixes its L1 gates from it before the first GPU run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from inundation.tuning import GRAVITY_G

if TYPE_CHECKING:
    from numpy.typing import NDArray

# ── Exact Riemann solver ─────────────────────────────────────────────────────


@dataclass(frozen=True)
class RiemannProblem:
    """Left and right states and where the discontinuity sits at t = 0."""

    h_left: float
    u_left: float
    h_right: float
    u_right: float
    x0: float

    def initial(self, x: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        left = x < self.x0
        return (
            np.where(left, self.h_left, self.h_right),
            np.where(left, self.u_left, self.u_right),
        )


def _f_and_derivative(h: float, h_k: float, g: float) -> tuple[float, float]:
    """Toro's depth function f_K(h) and its derivative: rarefaction below h_K, shock above."""
    if h <= h_k:
        c, c_k = math.sqrt(g * h), math.sqrt(g * h_k)
        return 2.0 * (c - c_k), g / c
    gk = math.sqrt(0.5 * g * (h + h_k) / (h * h_k))
    return (h - h_k) * gk, gk - 0.25 * g * (h - h_k) / (gk * h * h)


def star_state(problem: RiemannProblem, g: float = GRAVITY_G) -> tuple[float, float]:
    """Depth and velocity of the middle state when both sides are wet and it stays wet.

    Newton's method on f_L(h) + f_R(h) + u_R - u_L = 0 from the two-rarefaction guess,
    falling back to bisection when a step leaves the bracket.
    """
    h_l, h_r = problem.h_left, problem.h_right
    du = problem.u_right - problem.u_left
    c_l, c_r = math.sqrt(g * h_l), math.sqrt(g * h_r)
    if h_l <= 0.0 or h_r <= 0.0 or du >= 2.0 * (c_l + c_r):
        raise ValueError("the middle state is dry or a side is dry; no star state")

    def residual(h: float) -> tuple[float, float]:
        fl, dl = _f_and_derivative(h, h_l, g)
        fr, dr = _f_and_derivative(h, h_r, g)
        return fl + fr + du, dl + dr

    lo, hi = 0.0, max(h_l, h_r)
    while residual(hi)[0] < 0.0:
        hi *= 2.0
    h = (0.5 * (c_l + c_r) - 0.25 * du) ** 2 / g
    h = min(max(h, 1e-12), hi)
    for _ in range(200):
        value, slope = residual(h)
        if value > 0.0:
            hi = h
        else:
            lo = h
        step = h - value / slope
        h_next = step if lo < step < hi else 0.5 * (lo + hi)
        if abs(h_next - h) <= 1e-15 * max(1.0, h):
            h = h_next
            break
        h = h_next
    fl = _f_and_derivative(h, h_l, g)[0]
    fr = _f_and_derivative(h, h_r, g)[0]
    return h, 0.5 * (problem.u_left + problem.u_right) + 0.5 * (fr - fl)


def riemann_solution(
    problem: RiemannProblem, x: NDArray[np.float64], t: float, g: float = GRAVITY_G
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Exact depth and velocity at positions ``x`` and time ``t`` > 0; u is 0 where dry."""
    if t <= 0.0:
        return problem.initial(np.asarray(x, dtype=np.float64))
    s = (np.asarray(x, dtype=np.float64) - problem.x0) / t
    h_l, u_l, h_r, u_r = problem.h_left, problem.u_left, problem.h_right, problem.u_right
    c_l, c_r = math.sqrt(g * h_l), math.sqrt(g * h_r)
    h = np.zeros_like(s)
    u = np.zeros_like(s)

    def left_fan(mask: NDArray[np.bool_]) -> None:
        c = (u_l + 2.0 * c_l - s[mask]) / 3.0
        h[mask] = c * c / g
        u[mask] = (u_l + 2.0 * c_l + 2.0 * s[mask]) / 3.0

    def right_fan(mask: NDArray[np.bool_]) -> None:
        c = (-u_r + 2.0 * c_r + s[mask]) / 3.0
        h[mask] = c * c / g
        u[mask] = (u_r - 2.0 * c_r + 2.0 * s[mask]) / 3.0

    if h_l <= 0.0 and h_r <= 0.0:
        return h, u
    if h_r <= 0.0:  # dry on the right: one left rarefaction ending at the wet front
        head, front = u_l - c_l, u_l + 2.0 * c_l
        lft = s <= head
        h[lft], u[lft] = h_l, u_l
        left_fan((s > head) & (s < front))
        return h, u
    if h_l <= 0.0:  # dry on the left: one right rarefaction
        front, head = u_r - 2.0 * c_r, u_r + c_r
        rgt = s >= head
        h[rgt], u[rgt] = h_r, u_r
        right_fan((s > front) & (s < head))
        return h, u
    if u_r - u_l >= 2.0 * (c_l + c_r):  # two rarefactions with a dry middle
        lft, rgt = s <= u_l - c_l, s >= u_r + c_r
        h[lft], u[lft] = h_l, u_l
        h[rgt], u[rgt] = h_r, u_r
        left_fan((s > u_l - c_l) & (s < u_l + 2.0 * c_l))
        right_fan((s > u_r - 2.0 * c_r) & (s < u_r + c_r))
        return h, u

    h_s, u_s = star_state(problem, g)
    c_s = math.sqrt(g * h_s)
    left_of_contact = s <= u_s
    # Left wave.
    if h_s > h_l:
        speed = u_l - c_l * math.sqrt(0.5 * (h_s + h_l) * h_s) / h_l
        outer = left_of_contact & (s <= speed)
        star = left_of_contact & (s > speed)
        h[outer], u[outer] = h_l, u_l
        h[star], u[star] = h_s, u_s
    else:
        head, tail = u_l - c_l, u_s - c_s
        outer = left_of_contact & (s <= head)
        fan = left_of_contact & (s > head) & (s < tail)
        star = left_of_contact & (s >= tail)
        h[outer], u[outer] = h_l, u_l
        left_fan(fan)
        h[star], u[star] = h_s, u_s
    # Right wave.
    right_of_contact = ~left_of_contact
    if h_s > h_r:
        speed = u_r + c_r * math.sqrt(0.5 * (h_s + h_r) * h_s) / h_r
        outer = right_of_contact & (s >= speed)
        star = right_of_contact & (s < speed)
        h[outer], u[outer] = h_r, u_r
        h[star], u[star] = h_s, u_s
    else:
        tail, head = u_s + c_s, u_r + c_r
        outer = right_of_contact & (s >= head)
        fan = right_of_contact & (s > tail) & (s < head)
        star = right_of_contact & (s <= tail)
        h[outer], u[outer] = h_r, u_r
        right_fan(fan)
        h[star], u[star] = h_s, u_s
    return h, u


# ── Dressler: Ritter's dam break with a first-order friction correction ──────

FrictionLaw = Literal["chezy", "manning"]


@dataclass(frozen=True)
class DresslerProfile:
    """Corrected depth and velocity, and the region where the correction is valid.

    ``x_a`` is the head of the rarefaction (x0 - c0 t), ``x_t`` the point where the
    corrected velocity peaks (Dressler's start of the tip region), ``x_b`` Ritter's
    tip (x0 + 2 c0 t). Only ``x_a`` <= x <= ``x_t`` carries the first-order solution;
    past ``x_t`` the arrays hold Dressler's constant tip velocity and the corrected
    depth, which is not a solution there.
    """

    h: NDArray[np.float64]
    u: NDArray[np.float64]
    x_a: float
    x_t: float
    x_b: float


def friction_constants(law: FrictionLaw, coefficient: float, g: float) -> tuple[float, float]:
    """(K, m) with g S_f = K u^2 / c^(2m), c = sqrt(g h).

    Chézy: g u^2 / (C^2 h) gives K = g^2 / C^2, m = 1. Manning: g n^2 u^2 / h^(4/3)
    gives K = n^2 g^(7/3), m = 4/3.
    """
    if law == "chezy":
        return g * g / coefficient**2, 1.0
    return coefficient**2 * g ** (7.0 / 3.0), 4.0 / 3.0


def dressler_rates(
    xi: NDArray[np.float64], c_up: float, law: FrictionLaw, coefficient: float, g: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """First-order rates (U, Cc) with u = u_Ritter + t U, c = c_Ritter + t Cc at x0 + xi t.

    Along the characteristics of Ritter's fan the invariant R+ = u + 2c obeys
    r+ + (2/3)(2 c0 - xi) r+' = -F(xi) with r+(-c0) = 0, and R- = u - 2c gives
    r- = -(F + r+/3) / 2, where F is g S_f on Ritter's solution. Integrated in closed
    form with s = 2 c0 - xi; for Chézy this is Dressler's alpha_1 and alpha_2.
    """
    k, m = friction_constants(law, coefficient, g)
    s = 2.0 * c_up - np.asarray(xi, dtype=np.float64)
    s_head = 3.0 * c_up
    coeffs = (4.0 * c_up * c_up, -8.0 / 3.0 * c_up, 4.0 / 9.0)
    integral = np.zeros_like(s)
    for power, a in enumerate(coeffs):
        p = power - 2.0 * m - 1.5
        integral += 1.5 * k * 3.0 ** (2.0 * m) * a * (s_head**p - s**p) / p
    r_plus = -(s**1.5) * integral
    forcing = k * (3.0 / s) ** (2.0 * m) * (coeffs[0] + coeffs[1] * s + coeffs[2] * s * s)
    r_minus = -0.5 * (forcing + r_plus / 3.0)
    return 0.5 * (r_plus + r_minus), 0.25 * (r_plus - r_minus)


def dressler_solution(
    x: NDArray[np.float64],
    t: float,
    *,
    h_up: float,
    dam_x: float,
    law: FrictionLaw,
    coefficient: float,
    g: float = GRAVITY_G,
) -> DresslerProfile:
    """Dressler's corrected profile at time ``t`` > 0 (SWASHES section 4.1.3 layout)."""
    xs = np.asarray(x, dtype=np.float64)
    c_up = math.sqrt(g * h_up)
    x_a, x_b = dam_x - c_up * t, dam_x + 2.0 * c_up * t
    # Locate the peak of the corrected velocity on a fine grid of the fan.
    probe = np.linspace(-c_up, 2.0 * c_up, 20001)[1:-1]
    rate_u, _ = dressler_rates(probe, c_up, law, coefficient, g)
    u_probe = 2.0 / 3.0 * (probe + c_up) + t * rate_u
    peak = int(np.argmax(u_probe))
    x_t, u_tip = dam_x + probe[peak] * t, float(u_probe[peak])

    h = np.where(xs <= x_a, h_up, 0.0)
    u = np.zeros_like(xs)
    fan = (xs > x_a) & (xs < x_b)
    xi = (xs[fan] - dam_x) / t
    rate_u, rate_c = dressler_rates(xi, c_up, law, coefficient, g)
    c = np.maximum((2.0 * c_up - xi) / 3.0 + t * rate_c, 0.0)
    h[fan] = c * c / g
    u[fan] = np.where(xs[fan] <= x_t, 2.0 / 3.0 * (xi + c_up) + t * rate_u, u_tip)
    return DresslerProfile(h=h, u=u, x_a=x_a, x_t=x_t, x_b=x_b)


# ── Thacker: radially symmetric oscillating paraboloid ──────────────────────


@dataclass(frozen=True)
class ThackerRadial:
    """Bowl z = -h0 (1 - r^2/a^2) centred at the origin, in SWASHES' parameters.

    A = (a^2 - r0^2) / (a^2 + r0^2); with SWASHES' formula the shoreline at t = 0 lies
    at r = sqrt(a r0), not at r0.
    """

    h0: float = 0.1
    a: float = 1.0
    r0: float = 0.8
    g: float = GRAVITY_G

    @property
    def amplitude(self) -> float:
        return (self.a**2 - self.r0**2) / (self.a**2 + self.r0**2)

    @property
    def omega(self) -> float:
        return math.sqrt(8.0 * self.g * self.h0) / self.a

    @property
    def period(self) -> float:
        return 2.0 * math.pi / self.omega

    def bed(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]:
        return -self.h0 * (1.0 - (x * x + y * y) / self.a**2)

    def exact(
        self, x: NDArray[np.float64], y: NDArray[np.float64], t: float
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Depth and velocity components (SWASHES section 4.2.2); velocity 0 where dry."""
        amp, w = self.amplitude, self.omega
        d = 1.0 - amp * math.cos(w * t)
        r2 = (x * x + y * y) / self.a**2
        surface = self.h0 * (
            math.sqrt(1.0 - amp * amp) / d - 1.0 - r2 * ((1.0 - amp * amp) / d**2 - 1.0)
        )
        h = np.maximum(surface - self.bed(x, y), 0.0)
        rate = 0.5 * w * amp * math.sin(w * t) / d
        wet = h > 0.0
        return h, np.where(wet, rate * x, 0.0), np.where(wet, rate * y, 0.0)


# ── Textbook first-order scheme (float64, CPU) ───────────────────────────────


@dataclass(frozen=True)
class TextbookResult:
    h: NDArray[np.float64]
    hu: NDArray[np.float64]
    hv: NDArray[np.float64]
    steps: int
    snapshots: list[tuple[float, NDArray[np.float64]]]


def _hll_x(
    hl: NDArray[np.float64],
    ul: NDArray[np.float64],
    vl: NDArray[np.float64],
    hr: NDArray[np.float64],
    ur: NDArray[np.float64],
    vr: NDArray[np.float64],
    g: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """HLL flux normal to x with Toro's two-rarefaction speeds and dry-bed speeds.

    Returns the three flux components and the largest wave speed at each face.
    """
    cl, cr = np.sqrt(g * hl), np.sqrt(g * hr)
    c_star = 0.5 * (cl + cr) + 0.25 * (ul - ur)
    u_star = 0.5 * (ul + ur) + cl - cr
    sl = np.where(hl > 0.0, np.minimum(ul - cl, u_star - c_star), ur - 2.0 * cr)
    sr = np.where(hr > 0.0, np.maximum(ur + cr, u_star + c_star), ul + 2.0 * cl)
    fl = (hl * ul, hl * ul * ul + 0.5 * g * hl * hl, hl * ul * vl)
    fr = (hr * ur, hr * ur * ur + 0.5 * g * hr * hr, hr * ur * vr)
    ql, qr = (hl, hl * ul, hl * vl), (hr, hr * ur, hr * vr)
    span = np.where(sr - sl > 0.0, sr - sl, 1.0)
    out: list[NDArray[np.float64]] = []
    for a, b, qa, qb in zip(fl, fr, ql, qr, strict=True):
        mid = (sr * a - sl * b + sl * sr * (qb - qa)) / span
        out.append(np.where(sl >= 0.0, a, np.where(sr <= 0.0, b, mid)))
    speed = np.maximum(np.abs(sl), np.abs(sr))
    return out[0], out[1], out[2], speed


def _velocity(h: NDArray[np.float64], q: NDArray[np.float64], dry: float) -> NDArray[np.float64]:
    return np.where(h > dry, q / np.where(h > dry, h, 1.0), 0.0)


def _face_flux_x(
    h: NDArray[np.float64],
    hu: NDArray[np.float64],
    hv: NDArray[np.float64],
    zb: NDArray[np.float64],
    g: float,
    dry: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Net flux divergence along axis 1 (x) with walls at both ends, times dx.

    Audusse hydrostatic reconstruction: face depths from max(zb_L, zb_R), plus the
    pressure correction that keeps a lake at rest.
    """
    u, v = _velocity(h, hu, dry), _velocity(h, hv, dry)
    # Wall ghosts: mirror depth, negate the normal velocity.
    hp = np.concatenate([h[:, :1], h, h[:, -1:]], axis=1)
    up = np.concatenate([-u[:, :1], u, -u[:, -1:]], axis=1)
    vp = np.concatenate([v[:, :1], v, v[:, -1:]], axis=1)
    zp = np.concatenate([zb[:, :1], zb, zb[:, -1:]], axis=1)
    zl, zr = zp[:, :-1], zp[:, 1:]
    zf = np.maximum(zl, zr)
    hl = np.maximum(hp[:, :-1] + zl - zf, 0.0)
    hr = np.maximum(hp[:, 1:] + zr - zf, 0.0)
    f0, f1, f2, speed = _hll_x(hl, up[:, :-1], vp[:, :-1], hr, up[:, 1:], vp[:, 1:], g)
    # Pressure correction per side: g/2 (h_cell^2 - h_face^2) for the cell's own face.
    hc_l, hc_r = hp[:, :-1], hp[:, 1:]
    corr_left = 0.5 * g * (hc_l * hc_l - hl * hl)  # adds to the left cell's face flux
    corr_right = 0.5 * g * (hc_r * hc_r - hr * hr)  # adds to the right cell's face flux
    d0 = f0[:, 1:] - f0[:, :-1]
    d1 = (f1[:, 1:] + corr_left[:, 1:]) - (f1[:, :-1] + corr_right[:, :-1])
    d2 = f2[:, 1:] - f2[:, :-1]
    return d0, d1, d2, speed


def textbook_run(
    h0: NDArray[np.float64],
    hu0: NDArray[np.float64],
    hv0: NDArray[np.float64],
    zb: NDArray[np.float64],
    dx: float,
    t_end: float,
    *,
    manning_n: float = 0.0,
    cfl: float = 0.45,
    g: float = GRAVITY_G,
    dry_tol: float = 1e-10,
    output_times: tuple[float, ...] = (),
) -> TextbookResult:
    """First-order HLL on an (ny, nx) grid of square cells with walls all round.

    ``ny`` = 1 is a 1D run (no y fluxes). Heun (SSP-RK2) in time; dt from
    ``cfl`` dx / (largest face speed), summed over both axes in 2D. Each stage is a
    full Euler step followed by hu / (1 + dt g n^2 |u| / h^(4/3)); the new state is
    the mean of the old state and the second stage.
    """
    h, hu, hv = (np.array(a, dtype=np.float64) for a in (h0, hu0, hv0))
    zb = np.asarray(zb, dtype=np.float64)
    two_d = h.shape[0] > 1
    pending = sorted(output_times)
    snaps: list[tuple[float, NDArray[np.float64]]] = []

    def rhs(
        hs: NDArray[np.float64], qx: NDArray[np.float64], qy: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]:
        d0, d1, d2, sx = _face_flux_x(hs, qx, qy, zb, g, dry_tol)
        r0, r1, r2 = -d0 / dx, -d1 / dx, -d2 / dx
        top = float(sx.max())
        if two_d:
            e0, e2, e1, sy = _face_flux_x(hs.T, qy.T, qx.T, zb.T, g, dry_tol)
            r0, r1, r2 = r0 - e0.T / dx, r1 - e1.T / dx, r2 - e2.T / dx
            top += float(sy.max())
        return r0, r1, r2, top

    def friction(
        hs: NDArray[np.float64], qx: NDArray[np.float64], qy: NDArray[np.float64], dt: float
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        hs = np.maximum(hs, 0.0)
        wet = hs > dry_tol
        safe = np.where(wet, hs, 1.0)
        if manning_n > 0.0:
            speed = np.hypot(qx, qy) / safe
            den = 1.0 + dt * g * manning_n**2 * speed / safe ** (4.0 / 3.0)
            qx, qy = qx / den, qy / den
        return hs, np.where(wet, qx, 0.0), np.where(wet, qy, 0.0)

    t, steps = 0.0, 0
    while t < t_end - 1e-12:
        r0, r1, r2, top = rhs(h, hu, hv)
        dt = min(cfl * dx / max(top, 1e-12), t_end - t)
        if pending and t + dt > pending[0]:
            dt = pending[0] - t
        h1, q1, p1 = friction(h + dt * r0, hu + dt * r1, hv + dt * r2, dt)
        s0, s1, s2, _ = rhs(h1, q1, p1)
        h2, q2, p2 = friction(h1 + dt * s0, q1 + dt * s1, p1 + dt * s2, dt)
        h, hu, hv = 0.5 * (h + h2), 0.5 * (hu + q2), 0.5 * (hv + p2)
        t += dt
        steps += 1
        if pending and t >= pending[0] - 1e-12:
            snaps.append((pending.pop(0), h.copy()))
    return TextbookResult(h=h, hu=hu, hv=hv, steps=steps, snapshots=snaps)
