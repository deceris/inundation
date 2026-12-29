# pyright: reportUnknownMemberType=false
"""Effort 67 references and gate logic, on the CPU.

The exact Riemann solver must conserve mass and momentum and reduce to Ritter;
Dressler's correction must be his closed form for Chézy and agree with SWASHES;
Thacker's radial paraboloid must solve the equations; the textbook scheme must
converge to them; and the gates must fail first order only on accuracy.
"""

from __future__ import annotations

import importlib.metadata
import json
import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from inundation.bench import exact_solutions
from inundation.bench.common import checks_summary, ritter_solution
from inundation.bench.exact_reference import (
    ThackerRadial,
    dressler_rates,
    dressler_solution,
    riemann_solution,
    star_state,
    textbook_run,
)
from inundation.bench.exact_solutions import (
    BENCHMARK,
    CASES,
    EXPLAINED_ORDER,
    ORDER_MIN_DRY,
    ORDER_MIN_WET,
    SKIPPED,
    TEXTBOOK_L1,
    TORO,
    TORO_WINDOW_M,
    CaseResult,
    GridRun,
    case_checks,
    case_spec,
    evaluate,
    exact_1d,
    layout_1d,
    toro_pad_m,
    window_l1,
)
from inundation.tuning import GRAVITY_G

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

G = GRAVITY_G


def _flux(h: float, u: float) -> tuple[float, float]:
    return h * u, h * u * u + 0.5 * G * h * h


@pytest.mark.parametrize("name", sorted(TORO))
def test_riemann_solution_conserves_mass_and_momentum(name: str) -> None:
    """d/dt of the totals over a wide window equals the flux through its constant ends."""
    problem, t_end, _ = TORO[name]
    x = np.linspace(problem.x0 - 200.0, problem.x0 + 200.0, 400_001)
    dx = x[1] - x[0]
    h, u = riemann_solution(problem, x, t_end)
    h0, u0 = problem.initial(x)
    mass_in = _flux(problem.h_left, problem.u_left)[0] - _flux(problem.h_right, problem.u_right)[0]
    mom_in = _flux(problem.h_left, problem.u_left)[1] - _flux(problem.h_right, problem.u_right)[1]
    assert (h * dx).sum() - (h0 * dx).sum() == pytest.approx(t_end * mass_in, abs=2e-3)
    assert (h * u * dx).sum() - (h0 * u0 * dx).sum() == pytest.approx(t_end * mom_in, abs=5e-3)


def test_star_state_of_toro1_is_a_shock_with_the_rankine_hugoniot_speed() -> None:
    problem = TORO["toro1"][0]
    h_s, u_s = star_state(problem)
    assert h_s > problem.h_right
    speed = (h_s * u_s - problem.h_right * problem.u_right) / (h_s - problem.h_right)
    mom = (_flux(h_s, u_s)[1] - _flux(problem.h_right, problem.u_right)[1]) / (h_s * u_s)
    assert speed == pytest.approx(mom, rel=1e-10)
    # The left wave is a rarefaction that straddles x0: Toro's "critical" rarefaction.
    assert problem.u_left - math.sqrt(G * problem.h_left) < 0.0 < u_s - math.sqrt(G * h_s)


def test_toro2_middle_is_wet_but_nearly_dry_and_toro5_is_dry() -> None:
    h_s, u_s = star_state(TORO["toro2"][0])
    assert 0.0 < h_s < 0.05  # 0.041 m against 1 m either side
    assert u_s == pytest.approx(0.0, abs=1e-12)
    problem, t_end, _ = TORO["toro5"]
    h, _ = riemann_solution(problem, np.array([problem.x0]), t_end)
    assert h[0] == 0.0
    with pytest.raises(ValueError, match="dry"):
        star_state(problem)


def test_dry_bed_tests_are_ritter_and_its_mirror() -> None:
    p3, t3, _ = TORO["toro3"]
    p4, t4, _ = TORO["toro4"]
    x = np.linspace(0.0, 50.0, 1001)
    h3, u3 = riemann_solution(p3, x, t3)
    hr, ur = ritter_solution(x, t3, h_up=1.0, dam_x=p3.x0, g=G)
    np.testing.assert_allclose(h3, hr, atol=1e-12)
    np.testing.assert_allclose(u3, ur, atol=1e-12)
    h4, u4 = riemann_solution(p4, p4.x0 + (p3.x0 - x), t4)
    np.testing.assert_allclose(h4, h3, atol=1e-12)
    np.testing.assert_allclose(u4, -u3, atol=1e-12)


@pytest.mark.parametrize("name", sorted(TORO))
def test_walls_beyond_the_pad_do_not_reach_the_window(name: str) -> None:
    """Twice the pad gives the same textbook solution inside the window, to rounding."""
    problem, t_end, _ = TORO[name]
    dx = 0.5
    results: list[NDArray[np.float64]] = []
    for pad in (toro_pad_m(problem, t_end), 2.0 * toro_pad_m(problem, t_end)):
        n_pad = round(pad / dx)
        x = -n_pad * dx + (np.arange(100 + 2 * n_pad) + 0.5) * dx
        h0, u0 = problem.initial(x)
        zero = np.zeros((1, x.size))
        run = textbook_run(h0[None], (h0 * u0)[None], zero, zero, dx, t_end, cfl=0.9)
        results.append(run.h[0][(x > 0.0) & (x < TORO_WINDOW_M)])
    np.testing.assert_allclose(results[0], results[1], atol=1e-12)


@pytest.mark.parametrize("name", ["toro1", "toro3"])
def test_textbook_scheme_converges_to_the_exact_riemann_solution(name: str) -> None:
    spec = case_spec(name)
    errors: list[float] = []
    for nx in (100, 400):
        lay = layout_1d(spec, nx)
        zero = np.zeros((1, lay.x.size))
        run = textbook_run(
            lay.h0[None], (lay.h0 * lay.u0)[None], zero, zero, lay.dx, spec.t_end_s, cfl=0.9
        )
        errors.append(window_l1(run.h[0], exact_1d(spec, lay.x)[0], lay.window))
    assert errors[1] < 0.6 * errors[0]


def test_textbook_scheme_keeps_a_lake_at_rest_over_a_bump() -> None:
    x = (np.arange(50) + 0.5) * 0.2
    zb = 0.3 * np.exp(-((x - 5.0) ** 2))
    h = np.maximum(0.5 - zb, 0.0)
    zero = np.zeros((1, 50))
    run = textbook_run(h[None], zero, zero, zb[None], 0.2, 2.0, cfl=0.9)
    np.testing.assert_allclose(run.h[0], h, atol=1e-13)
    np.testing.assert_allclose(run.hu[0], 0.0, atol=1e-13)


# ── Dressler ─────────────────────────────────────────────────────────────────


def _dressler_alphas(z: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Dressler's alpha_1 (depth) and alpha_2 (velocity) as SWASHES prints them (eq. 16)."""
    w = 2.0 - z
    a1 = 6.0 / (5.0 * w) - 2.0 / 3.0 + 4.0 * math.sqrt(3.0) / 135.0 * w**1.5
    a2 = 12.0 / w - 8.0 / 3.0 + 8.0 * math.sqrt(3.0) / 189.0 * w**1.5 - 108.0 / (7.0 * w * w)
    return a1, a2


def test_chezy_rates_are_dresslers_closed_form() -> None:
    chezy, h_up = 40.0, 6.0
    c_up = math.sqrt(G * h_up)
    xi = np.linspace(-0.99 * c_up, 1.9 * c_up, 50)
    rate_u, rate_c = dressler_rates(xi, c_up, "chezy", chezy, G)
    a1, a2 = _dressler_alphas(xi / c_up)
    np.testing.assert_allclose(rate_c, G * G / chezy**2 * a1, rtol=1e-9)
    np.testing.assert_allclose(rate_u, G * G / chezy**2 * a2, rtol=1e-9)


def test_manning_correction_vanishes_with_n_and_slows_the_flow() -> None:
    x = np.linspace(700.0, 1100.0, 81)
    ritter_h, ritter_u = ritter_solution(x, 40.0, h_up=6.0, dam_x=1000.0, g=G)
    small = dressler_solution(x, 40.0, h_up=6.0, dam_x=1000.0, law="manning", coefficient=1e-4)
    fan = (x > small.x_a) & (x < 1000.0)
    np.testing.assert_allclose(small.h[fan], ritter_h[fan], rtol=1e-6)
    np.testing.assert_allclose(small.u[fan], ritter_u[fan], rtol=1e-5, atol=1e-8)
    big = dressler_solution(x, 40.0, h_up=6.0, dam_x=1000.0, law="manning", coefficient=0.02)
    inside = (x > big.x_a) & (x <= big.x_t)
    assert (big.u[inside] < ritter_u[inside]).all()
    assert (big.h[inside] > ritter_h[inside]).all()
    assert big.x_a < 1000.0 < big.x_t < big.x_b


def _has_swashes() -> bool:
    try:
        importlib.metadata.distribution("swashes")
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


@pytest.mark.skipif(not _has_swashes(), reason="needs the swashes extra")
def test_chezy_profile_matches_swashes_in_the_corrected_region() -> None:
    from inundation.bench.swashes import parse_swashes, swashes_output

    rows, t = parse_swashes(swashes_output((1, 3, 1, 3, 400)))
    assert t == 40.0
    x, h_ref, u_ref = rows[:, 0], rows[:, 1], rows[:, 2]
    ours = dressler_solution(x, 40.0, h_up=6.0, dam_x=1000.0, law="chezy", coefficient=40.0)
    region = (x > ours.x_a) & (x <= ours.x_t)
    # SWASHES differs by up to 0.16 % in depth (its own evaluation of eq. 16).
    np.testing.assert_allclose(ours.h[region], h_ref[region], rtol=3e-3)
    np.testing.assert_allclose(ours.u[region], u_ref[region], rtol=3e-2, atol=2e-2)


# ── Thacker radial ───────────────────────────────────────────────────────────

THACKER = ThackerRadial()
D = 1e-4


@pytest.mark.parametrize("t", [0.0, 0.31, 0.9, 1.7])
def test_thacker_radial_solves_the_equations(t: float) -> None:
    r = np.linspace(0.0, 0.5, 6)
    th = np.linspace(0.0, 2.0 * np.pi, 7)
    x, y = np.outer(r, np.cos(th)).ravel(), np.outer(r, np.sin(th)).ravel()
    h, u, v = THACKER.exact(x, y, t)
    assert (h > 0.0).all()
    h_t = (THACKER.exact(x, y, t + D)[0] - THACKER.exact(x, y, t - D)[0]) / (2 * D)
    qx = (
        THACKER.exact(x + D, y, t)[0] * THACKER.exact(x + D, y, t)[1]
        - THACKER.exact(x - D, y, t)[0] * THACKER.exact(x - D, y, t)[1]
    ) / (2 * D)
    qy = (
        THACKER.exact(x, y + D, t)[0] * THACKER.exact(x, y + D, t)[2]
        - THACKER.exact(x, y - D, t)[0] * THACKER.exact(x, y - D, t)[2]
    ) / (2 * D)
    np.testing.assert_allclose(h_t + qx + qy, 0.0, atol=1e-6)

    def surface(px: NDArray[np.float64], py: NDArray[np.float64]) -> NDArray[np.float64]:
        return THACKER.exact(px, py, t)[0] + THACKER.bed(px, py)

    u_t = (THACKER.exact(x, y, t + D)[1] - THACKER.exact(x, y, t - D)[1]) / (2 * D)
    u_x = (THACKER.exact(x + D, y, t)[1] - THACKER.exact(x - D, y, t)[1]) / (2 * D)
    u_y = (THACKER.exact(x, y + D, t)[1] - THACKER.exact(x, y - D, t)[1]) / (2 * D)
    eta_x = (surface(x + D, y) - surface(x - D, y)) / (2 * D)
    np.testing.assert_allclose(u_t + u * u_x + v * u_y + G * eta_x, 0.0, atol=1e-6)


def test_thacker_radial_keeps_its_volume_and_starts_wet_to_sqrt_a_r0() -> None:
    c = (np.arange(800) + 0.5) * 0.005 - 2.0
    x, y = np.meshgrid(c, c, indexing="xy")
    volumes = [THACKER.exact(x, y, t)[0].sum() * 0.005**2 for t in np.linspace(0.0, 2.0, 9)]
    np.testing.assert_allclose(volumes, volumes[0], rtol=2e-4)
    # SWASHES' r0 is not the first shoreline: h vanishes at r^2 = a r0 when t = 0.
    edge = math.sqrt(THACKER.a * THACKER.r0)
    h0 = THACKER.exact(np.array([edge - 1e-3, edge + 1e-3]), np.zeros(2), 0.0)[0]
    assert h0[0] > 0.0
    assert h0[1] == 0.0


@pytest.mark.skipif(not _has_swashes(), reason="needs the swashes extra")
def test_thacker_radial_matches_swashes() -> None:
    from inundation.bench.swashes import parse_swashes, swashes_output

    rows, t = parse_swashes(swashes_output((2, 1, 1, 1, 40, 40)))
    assert t is not None
    x, y, h = rows[:, 0] - 2.0, rows[:, 1] - 2.0, rows[:, 2]
    np.testing.assert_allclose(THACKER.exact(x, y, t)[0], h, atol=1e-6)


# ── Checks ───────────────────────────────────────────────────────────────────


def test_case_list_order_classes_and_the_skipped_case() -> None:
    assert set(CASES) == {"toro1", "toro2", "toro3", "toro4", "toro5", "dressler", "thacker_radial"}
    assert case_spec("toro1").order_min == ORDER_MIN_WET
    for name in CASES[1:]:
        assert case_spec(name).order_min == ORDER_MIN_DRY
    assert "sampson" in SKIPPED


def _run(nx: int, l1: float, *, drift: float = 0.0) -> GridRun:
    empty = np.zeros(1, dtype=np.float32)
    return GridRun(nx, 50.0 / nx, l1, 10, 0.1, drift, 0.0, 0.0, True, empty, empty, empty)


def _runs(l1: list[float], **kwargs: float) -> list[GridRun]:
    return [_run(nx, e, **kwargs) for nx, e in zip((100, 200, 400, 800), l1, strict=True)]


def _failed(result: CaseResult) -> list[str]:
    block = checks_summary(BENCHMARK, case_checks(result))
    return [row["id"].split("/", 1)[1] for row in block["checks"] if not row["passed"]]


def test_first_order_passes_at_order_one_within_the_limit() -> None:
    result = evaluate(case_spec("toro1"), "fv1_heun", _runs([0.02, 0.01, 0.005, 0.0025]), True)
    assert _failed(result) == []
    assert result.order == pytest.approx(1.0)


def test_accuracy_fails_both_orders() -> None:
    slow = [0.02, 0.018, 0.016, 0.014]  # order 0.17, finest above 1.5 x textbook
    for scheme in ("fv1_heun", "muscl_heun"):
        result = evaluate(case_spec("toro1"), scheme, _runs(slow), True)
        assert _failed(result) == ["l1_finest", "order"]


def test_volume_and_determinism_fail_both_orders() -> None:
    good = [0.02, 0.01, 0.005, 0.0025]
    for scheme in ("fv1_heun", "muscl_heun"):
        drift = evaluate(case_spec("toro1"), scheme, _runs(good, drift=1e-5), True)
        repeat = evaluate(case_spec("toro1"), scheme, _runs(good), False)
        assert _failed(drift) == ["health/volume_balance"]
        assert _failed(repeat) == ["health/repeats"]


def test_the_repeat_is_not_checked_when_the_finest_grid_ran_once() -> None:
    result = evaluate(case_spec("toro1"), "fv1_heun", _runs([0.02, 0.01, 0.005, 0.0025]), None)
    block = checks_summary(BENCHMARK, case_checks(result))
    assert [row["id"] for row in block["not_checked"]] == ["toro1-fv1_heun/health/repeats"]
    assert block["passed"] is True


# The run of 2026-12-28 on the merged code, one run per case: L1 per grid, largest
# volume drift, smallest depth, Dressler's friction-effect error.
RECORDED: dict[tuple[str, str], tuple[list[float], float, float, float | None]] = {
    ("toro1", "fv1_heun"): ([0.019161, 0.011145, 0.0055282, 0.0029915], 8.0e-11, 0.1, None),
    ("toro1", "muscl_heun"): ([0.0087782, 0.0050156, 0.0023352, 0.0012422], 8.0e-11, 0.1, None),
    ("toro2", "fv1_heun"): ([0.088844, 0.061747, 0.039922, 0.024843], 3.0e-10, 0.00172, None),
    ("toro2", "muscl_heun"): ([0.025892, 0.013233, 0.0066534, 0.0033025], 2.8e-10, 0.00498, None),
    ("toro3", "fv1_heun"): ([0.033014, 0.021466, 0.013758, 0.0086138], 3.4e-11, 0.0, None),
    ("toro3", "muscl_heun"): ([0.012857, 0.0069532, 0.0036471, 0.0021306], 1.4e-10, 0.0, None),
    ("toro4", "fv1_heun"): ([0.033014, 0.021466, 0.013758, 0.0086139], 7.0e-11, 0.0, None),
    ("toro4", "muscl_heun"): ([0.012857, 0.0069532, 0.0036471, 0.0021306], 1.1e-10, 0.0, None),
    ("toro5", "fv1_heun"): ([0.117533, 0.084821, 0.061321, 0.041536], 3.6e-10, 0.000275, None),
    ("toro5", "muscl_heun"): ([0.040953, 0.025473, 0.013891, 0.0085533], 4.9e-10, 0.000279, None),
    ("dressler", "fv1_heun"): ([0.015428, 0.0099002, 0.0065119, 0.0042797], 3.2e-11, 0.0, 0.05346),
    ("dressler", "muscl_heun"): (
        [0.0021592, 0.0015448, 0.0012208, 0.0011418],
        2.2e-11,
        0.0,
        0.05664,
    ),
    ("thacker_radial", "fv1_heun"): ([0.118169, 0.09571, 0.063508, 0.035429], 2.2e-9, 0.0, None),
    ("thacker_radial", "muscl_heun"): (
        [0.087177, 0.045528, 0.018817, 0.0079247],
        1.5e-9,
        0.0,
        None,
    ),
}


def _recorded(case: str, scheme: str, l1: list[float] | None = None) -> CaseResult:
    errors, drift, min_depth, effect = RECORDED[(case, scheme)]
    spec = case_spec(case)
    empty = np.zeros(1, dtype=np.float32)
    runs = [
        GridRun(nx, 1.0 / nx, e, 10, 0.1, drift, 0.0, min_depth, True, empty, empty, empty)
        for nx, e in zip(spec.grids, l1 or errors, strict=True)
    ]
    runs[-1].friction_effect_error = effect
    return evaluate(spec, scheme, runs, None)


def _recorded_block(**changed: list[float]) -> dict[str, Any]:
    items = [
        item
        for case, scheme in RECORDED
        for item in case_checks(_recorded(case, scheme, changed.get(f"{case}-{scheme}")))
    ]
    return checks_summary(BENCHMARK, items)


def test_the_recorded_run_fails_two_order_checks_and_both_are_explained() -> None:
    block = _recorded_block()
    counts = block["counts"]
    # Per run: finite, depth, volume, L1, order; the friction effect of the two Dressler runs.
    assert counts["checks"] == 14 * 5 + 2
    assert (counts["context"], counts["not_checked"]) == (0, 14)
    failed = {row["id"]: row for row in block["checks"] if not row["passed"]}
    assert set(failed) == {"toro5-fv1_heun/order", "dressler-muscl_heun/order"}
    assert [row["state"] for row in failed.values()] == ["explained", "explained"]
    assert failed["toro5-fv1_heun/order"]["value"] == pytest.approx(0.497, abs=5e-4)
    assert failed["dressler-muscl_heun/order"]["value"] == pytest.approx(0.310, abs=5e-4)
    assert (counts["explained"], counts["moved"], counts["unexplained"]) == (2, 0, 0)
    assert counts["stale"] == 0
    assert block["passed"] is False


def test_second_order_is_judged_on_the_first_order_limits() -> None:
    block = _recorded_block()
    by_id = {row["id"]: row for row in block["checks"]}
    for case in CASES:
        first, second = by_id[f"{case}-fv1_heun/l1_finest"], by_id[f"{case}-muscl_heun/l1_finest"]
        assert first["high"] == second["high"] == pytest.approx(1.5 * TEXTBOOK_L1[case])
        assert second["passed"]
        assert "second-order" in second["basis"]
        assert by_id[f"{case}-muscl_heun/order"]["low"] == case_spec(case).order_min
    for scheme in ("fv1_heun", "muscl_heun"):
        effect = by_id[f"dressler-{scheme}/friction_effect_error"]
        assert (effect["high"], effect["passed"]) == (0.10, True)


def test_an_explained_order_that_changes_is_moved_and_one_that_passes_is_stale() -> None:
    worse = [0.117533, 0.09, 0.07, 0.05]  # order 0.41
    moved = _recorded_block(**{"toro5-fv1_heun": worse})
    row = next(r for r in moved["checks"] if r["id"] == "toro5-fv1_heun/order")
    assert (row["passed"], row["state"]) == (False, "moved")
    better = [0.117533, 0.08, 0.055, 0.037]  # order 0.56
    stale = _recorded_block(**{"toro5-fv1_heun": better})
    row = next(r for r in stale["checks"] if r["id"] == "toro5-fv1_heun/order")
    assert (row["passed"], row["stale_explanation"]) == (True, True)
    assert stale["counts"]["stale"] == 1


def test_the_explanations_belong_to_one_order_each() -> None:
    assert set(EXPLAINED_ORDER) == {("toro5", "fv1_heun"), ("dressler", "muscl_heun")}
    # Toro 5 at second order and Dressler at first order pass, without an explanation.
    block = _recorded_block()
    by_id = {row["id"]: row for row in block["checks"]}
    for run in ("toro5-muscl_heun", "dressler-fv1_heun"):
        assert by_id[f"{run}/order"]["passed"]
        assert by_id[f"{run}/order"]["explanation"] is None


def test_a_case_whose_process_dies_fails_its_finished_check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    commands: list[list[str]] = []

    def dies(command: list[str], *, check: bool) -> None:
        assert not check
        commands.append(command)

    monkeypatch.setattr("subprocess.run", dies)
    argv = ["exact_solutions", "--cases", "toro1", "--schemes", "fv1_heun"]
    monkeypatch.setattr("sys.argv", [*argv, "--output-dir", str(tmp_path)])
    assert exact_solutions.main() == 1
    assert len(commands) == 1
    checks = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))["checks"]
    failed = [c["id"] for c in checks["checks"] if not c["passed"]]
    assert failed == ["toro1-fv1_heun/health/finished"]
