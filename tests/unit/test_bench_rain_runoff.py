# pyright: reportUnknownMemberType=false
"""Kinematic-wave references of the rain harness (CPU only).

The solver runs live in ``inundation/bench/rain_runoff.py`` (GPU-required). These pin
the closed forms, the interval averaging and the scoring, so a harness number measures
the solver, not the reference; and the check list, built from recorded values.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from inundation.bench.common import build_channel_mesh, checks_summary, load_bands
from inundation.bench.rain_runoff import (
    BED_STEP_RECORDED,
    BED_STEP_WARNING,
    BENCHMARK,
    FALLBACK_RECORDED,
    MANNING_EXPONENT,
    MAXWELL_BANDS_FILE,
    PLANE_CASES,
    PLANE_GATES,
    V_BANDS,
    V_CASES,
    PlaneCase,
    equilibrium_time,
    inside_count,
    interval_means,
    kinematic_alpha,
    kinematic_channel_outflow,
    kinematic_numbers,
    last_rain_interval,
    maxwell_contexts,
    plane_checks,
    plane_context_reason,
    plane_metrics,
    plane_outflow,
    v_checks,
    v_reference,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

M = MANNING_EXPONENT
CASE = PlaneCase("t", 0.01, 100.0)


def test_kinematic_numbers_by_hand() -> None:
    # 100 mm/h on 100 m at S0 = 0.01, n = 0.03: q = 2.78e-3 m^2/s.
    q = 100.0 / 3.6e6 * 100.0
    h = (q * 0.03 / 0.1) ** 0.6
    f = (q / h) / math.sqrt(9.81 * h)
    nums = kinematic_numbers(100.0, 0.01, 0.03, 100.0 / 3.6e6)
    assert nums.depth_m == pytest.approx(h, rel=1e-12)
    assert nums.froude == pytest.approx(f, rel=1e-12)
    assert nums.k == pytest.approx(0.01 * 100.0 / (h * f * f), rel=1e-12)
    assert nums.k_froude2 == pytest.approx(1.0 / h, rel=1e-12)


def test_gated_planes_are_kinematic_and_the_edge_case_is_near_the_limit() -> None:
    for case in PLANE_CASES:
        nums = case.numbers
        if case.gated:
            assert nums.k > 10.0 and nums.k_froude2 >= 5.0, case.name
        assert case.rain_s >= case.t_c, case.name
    edge = next(c for c in PLANE_CASES if c.name == "plane_s02_i200")
    assert 5.0 <= edge.numbers.k_froude2 < 10.0


def test_rising_limb_meets_equilibrium_at_t_c() -> None:
    i, alpha = CASE.rain_m_per_s, CASE.alpha
    t_c = equilibrium_time(100.0, i, alpha)
    assert alpha * (i * t_c) ** M == pytest.approx(i * 100.0, rel=1e-12)
    t = np.array([0.0, 0.5 * t_c, t_c, 2.0 * t_c])
    q = plane_outflow(t, 100.0, alpha, i, 3.0 * t_c)
    assert q[0] == 0.0
    assert q[1] == pytest.approx(alpha * (0.5 * i * t_c) ** M, rel=1e-12)
    assert q[2:] == pytest.approx(i * 100.0, rel=1e-12)


def test_recession_follows_the_characteristic_from_the_equilibrium_profile() -> None:
    # Characteristic from x0 at the end of rain: depth h0 = (i x0 / alpha)^(1/m),
    # speed m alpha h0^(m-1); it reaches L = 100 m after (L - x0) / speed.
    i, alpha, rain_s = CASE.rain_m_per_s, CASE.alpha, CASE.rain_s
    x0 = np.array([90.0, 50.0, 10.0, 1.0])
    h0 = (i * x0 / alpha) ** (1.0 / M)
    arrive = rain_s + (100.0 - x0) / (M * alpha * h0 ** (M - 1.0))
    q = plane_outflow(arrive, 100.0, alpha, i, rain_s)
    assert q == pytest.approx(alpha * h0**M, rel=1e-10)
    assert plane_outflow(np.array([rain_s]), 100.0, alpha, i, rain_s)[0] == pytest.approx(i * 100)


def test_plane_outflow_returns_all_the_rain() -> None:
    # Everything that fell leaves; the tail after 1e5 t_c falls as t^-1.5.
    i, alpha, rain_s, t_c = CASE.rain_m_per_s, CASE.alpha, CASE.rain_s, CASE.t_c
    edges = np.concatenate(
        (np.linspace(0.0, rain_s, 61), rain_s + np.geomspace(1e-3, 1e5, 400) * t_c)
    )

    def rate(t: NDArray[np.float64]) -> NDArray[np.float64]:
        return plane_outflow(t, 100.0, alpha, i, rain_s)

    means = interval_means(rate, edges, (t_c, rain_s))
    volume = float((means * np.diff(edges)).sum())
    assert volume == pytest.approx(i * 100.0 * rain_s, rel=2e-3)


def test_plane_outflow_refuses_rain_shorter_than_t_c() -> None:
    with pytest.raises(ValueError, match="before equilibrium"):
        plane_outflow(np.array([1.0]), 100.0, CASE.alpha, CASE.rain_m_per_s, 0.5 * CASE.t_c)


def test_interval_means_is_exact_for_polynomials() -> None:
    edges = np.array([0.0, 3.0, 4.0])
    means = interval_means(lambda t: t**3, edges, (1.7,), samples=2)
    assert means == pytest.approx([3.0**3 / 4.0, (4.0**4 - 3.0**4) / 4.0], rel=1e-12)


def test_scoring_the_reference_against_itself_leaves_little_error() -> None:
    edges = np.arange(int(CASE.end_s / CASE.interval_s) + 1) * CASE.interval_s

    def rate(t: NDArray[np.float64]) -> NDArray[np.float64]:
        return plane_outflow(t, CASE.length_m, CASE.alpha, CASE.rain_m_per_s, CASE.rain_s)

    exact = interval_means(rate, edges, (CASE.t_c, CASE.rain_s))
    m = plane_metrics(CASE, edges, exact)
    assert m["hydrograph_l1_rel"] < 1e-12
    assert m["equilibrium_err_rel"] < 1e-12
    # Crossing times from interval means at midpoints: a bias well under the gates.
    assert m["t50_rise_err_rel"] < 0.1 * PLANE_GATES["t50_rise_err_rel"]
    assert m["t50_recession_err_rel"] < 0.1 * PLANE_GATES["t50_recession_err_rel"]
    late = plane_metrics(CASE, edges, np.concatenate(([0.0], exact[:-1])))
    assert late["t50_rise_err_rel"] == pytest.approx(1.0 / CASE.intervals_per_tc, rel=0.05)


def test_kinematic_channel_reaches_the_steady_discharge() -> None:
    def lateral(t: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.full_like(t, 1e-3)

    t = np.array([0.0, 2e4])
    q = kinematic_channel_outflow(t, lateral, 1000.0, 20.0, 0.02, 0.15, lambda _t: 1e-5, 200)
    assert q[0] == 0.0
    assert q[-1] == pytest.approx((2e-3 + 1e-5 * 20.0) * 1000.0, rel=1e-6)


def test_v_reference_converges_and_stays_below_equilibrium() -> None:
    case = V_CASES[0]
    edges = np.arange(int(case.end_s / case.interval_s) + 1) * case.interval_s
    q = v_reference(case, edges)
    equilibrium = case.rain_m_per_s * case.area_m2
    assert 0.0 <= q.min() and q.max() < equilibrium
    # All the rain leaves or is still on the catchment at the end; the
    # reference's outflow is below what fell.
    assert float((q * np.diff(edges)).sum()) < equilibrium * case.rain_s


def test_v_catchment_bed_and_roughness() -> None:
    case = V_CASES[0]
    assert (case.nx, case.ny) == (81, 50)
    verts, quads = build_channel_mesh(case.nx, case.ny, 1620.0, 1000.0)
    c = verts[quads].mean(axis=1).astype(np.float64)
    z, n = case.bed_and_roughness(c)
    channel = (c[:, 0] > 800.0) & (c[:, 0] < 820.0)
    assert channel.sum() == case.ny
    assert np.allclose(z[channel], 0.02 * c[channel, 1], atol=1e-4)
    assert np.allclose(n[channel], 0.15) and np.allclose(n[~channel], 0.015)
    # One cell out of the channel the bed rises by the hillslope over 20 m.
    left = int(
        np.flatnonzero((np.abs(c[:, 0] - 790.0) < 1e-6) & (np.abs(c[:, 1] - 10.0) < 1e-6))[0]
    )
    assert float(z[left]) == pytest.approx(0.05 * 10.0 + 0.02 * 10.0, abs=1e-5)


def test_alpha() -> None:
    assert kinematic_alpha(0.04, 0.02) == pytest.approx(10.0)


def test_last_rain_interval_ignores_a_phase_end_a_hair_off_the_grid() -> None:
    edges = np.array([0.0, 10.0, 20.0, 30.0 + 1e-9, 40.0])
    assert last_rain_interval(edges, 30.0) == 2
    edges[3] = 30.0 - 1e-9
    assert last_rain_interval(edges, 30.0) == 2


def test_gates_sit_at_dx_quarter_metre_where_results_md_measured_them_inside() -> None:
    # Decision 2026-12-22 (plan.md): gate only what passed at dx = 0.25 m, the three
    # S0 = 0.01 planes; S0 = 0.05 stays report-only at both cell sizes.
    gated = {c.name: c for c in PLANE_CASES if c.gated}
    assert set(gated) == {"plane_s1_i50", "plane_s1_i100", "plane_s1_i200"}
    for case in gated.values():
        assert case.dx_m == pytest.approx(0.25)
        assert case.slope == 0.01 and case.outlet == "normal" and not case.warning
        # results.md: first order is inside every band up to S0 dx / H0 = 0.35.
        assert case.bed_step_over_h0 <= 0.35, case.name
    for case in PLANE_CASES:
        if case.slope == 0.05:
            assert not case.gated, case.name


def test_every_gated_plane_keeps_a_one_metre_warning_twin() -> None:
    by_name = {c.name: c for c in PLANE_CASES}
    for case in PLANE_CASES:
        if case.gated or case.name == "plane_s5_i100":
            coarse = by_name[f"{case.name}_dx1"]
            assert not coarse.gated and coarse.warning == BED_STEP_WARNING
            assert coarse.dx_m == pytest.approx(1.0)
            assert (coarse.slope, coarse.rain_mm_h) == (case.slope, case.rain_mm_h)
    # The bands are unchanged by the decision.
    assert PLANE_GATES == {
        "hydrograph_l1_rel": 0.05,
        "equilibrium_err_rel": 0.01,
        "t50_rise_err_rel": 0.05,
        "t50_recession_err_rel": 0.10,
        "mass_err_rel": 5e-4,
    }


def test_maxwell_bands_hold_the_published_spread() -> None:
    bands = load_bands(MAXWELL_BANDS_FILE)
    peak = [b for b in bands if b.quantity == "peak_discharge_m3s"]
    assert len(peak) == 1
    # Table 4: 288.00 to 291.96 m3/min; the kinematic equilibrium is 291.6 m3/min.
    assert (peak[0].low, peak[0].high) == pytest.approx((4.8, 4.866))
    equilibrium = V_CASES[0].rain_m_per_s * V_CASES[0].area_m2
    assert peak[0].low < equilibrium < peak[0].high
    series = [b for b in bands if b.quantity == "discharge_m3s"]
    assert [b.t_s for b in series] == [300.0 * k for k in range(1, 36)]
    for b in series:
        assert 0.0 <= b.low <= b.high <= peak[0].high + b.uncertainty
        assert b.figure == "Figure 6" and b.page == "p. 1542"
    plateau = [b for b in series if 3600.0 <= b.t_s <= 5400.0]
    assert all(b.low <= equilibrium <= b.high + b.uncertainty for b in plateau)


def test_maxwell_contexts_place_each_case_apart() -> None:
    edges = np.arange(0.0, 10800.1, 60.0)
    mids = 0.5 * (edges[:-1] + edges[1:])
    q = np.interp(mids, [0.0, 3600.0, 5400.0, 10800.0], [0.0, 4.86, 4.86, 0.0])
    shown = maxwell_contexts("v_catchment_dx20", "muscl_heun", edges, q)
    assert len(shown) == len(load_bands(MAXWELL_BANDS_FILE))
    assert {c.run for c in shown} == {"v_catchment_dx20-muscl_heun"}
    assert all("seven published models" in c.reason and c.value is not None for c in shown)
    assert all(c.band is not None for c in shown)
    assert {c.band["point"] for c in shown if c.band} == {"v_catchment_dx20:maxwell2014"}
    peak = next(c for c in shown if c.id.endswith("peak_discharge_m3s"))
    assert peak.band is not None and peak.band["verdict"] == "inside"
    assert 0 < inside_count(shown) <= len(shown)
    surge = maxwell_contexts("v", "fv1_heun", edges, 6.5 / 4.86 * q)
    peak = next(c for c in surge if c.id == "v/v:maxwell2014/peak_discharge_m3s")
    assert peak.band is not None and peak.band["verdict"] == "above"


# ── The check list, from the full run of 2026-12-28 on the merged code ──
# Per run: hydrograph L1, equilibrium, rising t50, recession t50, mass.
PLANES_RECORDED: dict[tuple[str, str], tuple[float, float, float, float, float]] = {
    ("plane_s1_i50", "fv1_heun"): (0.03906, 1.272e-08, 0.0405, 0.05533, 3.319e-09),
    ("plane_s1_i50", "muscl_heun"): (0.0418, 3.626e-08, 0.02629, 0.003293, 1.118e-08),
    ("plane_s1_i100", "fv1_heun"): (0.02316, 7.88e-09, 0.01707, 0.03625, 5.35e-09),
    ("plane_s1_i100", "muscl_heun"): (0.02497, 5.802e-08, 0.01684, 0.002087, 2.425e-08),
    ("plane_s1_i200", "fv1_heun"): (0.01409, 6.101e-05, 0.004623, 0.02787, 3.918e-09),
    ("plane_s1_i200", "muscl_heun"): (0.01381, 9.71e-05, 0.01198, 0.008404, 1.635e-09),
    ("plane_s5_i100", "fv1_heun"): (0.05584, 0.0005064, 0.09003, 0.1556, 1.725e-08),
    ("plane_s5_i100", "muscl_heun"): (0.05584, 0.0005064, 0.09003, 0.1556, 1.715e-08),
    ("plane_s1_i50_dx1", "fv1_heun"): (0.09479, 1.336e-08, 0.1713, 0.204, 1.505e-08),
    ("plane_s1_i50_dx1", "muscl_heun"): (0.09479, 1.833e-08, 0.1713, 0.204, 1.497e-08),
    ("plane_s1_i100_dx1", "fv1_heun"): (0.07681, 2.284e-08, 0.1563, 0.05952, 1.24e-08),
    ("plane_s1_i100_dx1", "muscl_heun"): (0.08291, 1.894e-08, 0.1563, 0.4751, 1.309e-08),
    ("plane_s1_i200_dx1", "fv1_heun"): (0.04822, 0.0006239, 0.05616, 0.08974, 9.743e-09),
    ("plane_s1_i200_dx1", "muscl_heun"): (0.05216, 0.0003892, 0.02461, 0.006114, 7.719e-09),
    ("plane_s5_i100_dx1", "fv1_heun"): (0.09536, 0.0003522, 0.1477, 0.2938, 1.27e-08),
    ("plane_s5_i100_dx1", "muscl_heun"): (0.09536, 0.0003521, 0.1477, 0.2938, 1.277e-08),
    ("plane_s1_i100_free", "fv1_heun"): (0.07618, 3.349e-08, 0.1525, 0.04847, 1.125e-08),
    ("plane_s1_i100_free", "muscl_heun"): (0.07962, 2.808e-06, 0.1297, 0.4852, 1.193e-08),
    ("plane_s02_i200", "fv1_heun"): (0.03308, 0.0001519, 0.02397, 0.07662, 6.299e-09),
    ("plane_s02_i200", "muscl_heun"): (0.02557, 0.0002105, 0.01842, 0.05762, 9.001e-09),
}
# Per run: hydrograph L1, outflow at the end of rain, mass.
V_RECORDED: dict[tuple[str, str], tuple[float, float, float]] = {
    ("v_catchment_dx20", "fv1_heun"): (0.03789, 0.0001021, 3.461e-08),
    ("v_catchment_dx20", "muscl_heun"): (0.03759, 9.7e-05, 3.289e-08),
    ("v_catchment_dx10", "fv1_heun"): (0.04075, 6.914e-05, 3.683e-08),
    ("v_catchment_dx10", "muscl_heun"): (0.09397, 0.000179, 3.538e-08),
}
# Second-order checks that fail on the merged code and passed in effort 56: no cause is
# recorded in docs/, so they carry no explanation.
FAILING_SINCE_THE_FALLBACK = {
    "plane_s5_i100-muscl_heun/hydrograph_l1_rel",
    "plane_s5_i100-muscl_heun/t50_rise_err_rel",
    "plane_s5_i100-muscl_heun/t50_recession_err_rel",
    "plane_s1_i50_dx1-muscl_heun/t50_recession_err_rel",
    "plane_s1_i100_dx1-muscl_heun/hydrograph_l1_rel",
    "plane_s1_i100_dx1-muscl_heun/t50_recession_err_rel",
    "plane_s1_i200_dx1-muscl_heun/hydrograph_l1_rel",
    "plane_s5_i100_dx1-muscl_heun/t50_recession_err_rel",
}
HEALTH: dict[str, Any] = {"finite": True, "min_depth_m": 0.0}
PLANE_BY_NAME = {c.name: c for c in PLANE_CASES}
V_BY_NAME = {c.name: c for c in V_CASES}


def _plane_row(name: str, scheme: str, **changes: Any) -> dict[str, Any]:
    l1, equilibrium, rise, recession, mass = PLANES_RECORDED[name, scheme]
    return {
        "case": name,
        "scheme": scheme,
        "hydrograph_l1_rel": l1,
        "equilibrium_err_rel": equilibrium,
        "t50_rise_err_rel": rise,
        "t50_recession_err_rel": recession,
        "mass_err_rel": mass,
        **HEALTH,
        **changes,
    }


def _v_row(name: str, scheme: str, **changes: Any) -> dict[str, Any]:
    l1, q_end, mass = V_RECORDED[name, scheme]
    return {
        "case": name,
        "scheme": scheme,
        "hydrograph_l1_rel": l1,
        "q_end_rain_err_rel": q_end,
        "mass_err_rel": mass,
        **HEALTH,
        **changes,
    }


def _block(only: tuple[str, ...] | None = None, /, **changes: dict[str, Any]) -> dict[str, Any]:
    """The check list of the recorded run; ``changes`` by run label, ``only`` these cases."""
    items = [
        item
        for (name, scheme) in PLANES_RECORDED
        if only is None or name in only
        for item in plane_checks(
            PLANE_BY_NAME[name],
            _plane_row(name, scheme, **changes.get(f"{name}:{scheme}", {})),
        )
    ]
    items += [
        item
        for (name, scheme) in V_RECORDED
        if only is None or name in only
        for item in v_checks(
            V_BY_NAME[name], _v_row(name, scheme, **changes.get(f"{name}:{scheme}", {}))
        )
    ]
    return checks_summary(BENCHMARK, items)


def _failed(block: dict[str, Any]) -> dict[str, str]:
    return {row["id"]: row["state"] for row in block["checks"] if not row["passed"]}


STANDARD = tuple(c.name for c in PLANE_CASES if c.gated)


def test_the_standard_run_passes_every_check() -> None:
    block = _block(STANDARD)
    # Three planes at two orders: finite, depth and mass, the equilibrium outflow and
    # the three comparisons with the closed form.
    assert block["counts"]["checks"] == 6 * 7
    assert block["passed"] is True
    assert block["counts"]["context"] == 0
    assert block["counts"]["not_checked"] == 6


def test_the_full_run_fails_on_the_steep_and_the_one_metre_planes_only() -> None:
    block = _block()
    counts = block["counts"]
    failed = _failed(block)
    explained = {
        f"{name}{'' if scheme == 'fv1_heun' else '-' + scheme}/{metric}"
        for (name, scheme), metrics in (*BED_STEP_RECORDED.items(), *FALLBACK_RECORDED.items())
        for metric in metrics
    }
    # 12 at first order and 5 at second for the bed step; 8 at second order since the
    # gradient falls back to first order on thin films (commit 64d9f40).
    assert len(explained) == 12 + 5 + 8
    assert {key for key, state in failed.items() if state == "explained"} == explained
    assert {
        f"{name}-{scheme}/{metric}"
        for (name, scheme), metrics in FALLBACK_RECORDED.items()
        for metric in metrics
    } == FAILING_SINCE_THE_FALLBACK
    assert (counts["explained"], counts["moved"], counts["unexplained"]) == (25, 0, 0)
    assert counts["stale"] == 0
    assert block["passed"] is False
    # The V-catchment passes at both orders: the second-order surges of effort 56 are gone.
    assert not any(key.startswith("v_catchment") for key in failed)
    # 16 judged plane runs with seven checks, 4 context plane runs with four (health and
    # the equilibrium outflow), 4 V-catchment runs with five.
    assert counts["checks"] == 16 * 7 + 4 * 4 + 4 * 5
    assert counts["context"] == 4 * 3


def test_every_limit_is_the_one_fixed_before_the_first_run() -> None:
    by_id = {row["id"]: row for row in _block()["checks"]}
    for metric, limit in PLANE_GATES.items():
        key = "health/volume_balance" if metric == "mass_err_rel" else metric
        assert by_id[f"plane_s5_i100_dx1-muscl_heun/{key}"]["high"] == limit
    for metric, limit in V_BANDS.items():
        key = "health/volume_balance" if metric == "mass_err_rel" else metric
        assert by_id[f"v_catchment_dx10/{key}"]["high"] == limit


def test_the_planes_the_closed_form_cannot_judge_are_context_with_their_reason() -> None:
    reasons = {c.name: plane_context_reason(c) for c in PLANE_CASES}
    assert {name for name, reason in reasons.items() if reason} == {
        "plane_s1_i100_free",
        "plane_s02_i200",
    }
    assert "5.7" in str(reasons["plane_s02_i200"])
    block = _block(("plane_s1_i100_free",))
    assert block["passed"] is True
    shown = {row["id"]: row for row in block["context"]}
    assert shown["plane_s1_i100_free/t50_rise_err_rel"]["value"] == 0.1525
    assert "outlet condition" in shown["plane_s1_i100_free/t50_rise_err_rel"]["reason"]
    # They keep their health checks and the equilibrium outflow.
    broken = _block(
        ("plane_s02_i200",),
        **{"plane_s02_i200:fv1_heun": {"equilibrium_err_rel": 0.02, "mass_err_rel": 1e-3}},
    )
    assert _failed(broken) == {
        "plane_s02_i200/equilibrium_err_rel": "unexplained",
        "plane_s02_i200/health/volume_balance": "unexplained",
    }


def test_a_failure_without_a_recorded_cause_is_unexplained() -> None:
    worse = _block(STANDARD, **{"plane_s1_i50:fv1_heun": {"t50_recession_err_rel": 0.12}})
    assert _failed(worse) == {"plane_s1_i50/t50_recession_err_rel": "unexplained"}
    # Second order on the steep plane at 0.25 m was inside every limit in effort 56 and
    # fails since commit 64d9f40, with that explanation.
    steep = _block(("plane_s5_i100",))
    assert _failed(steep)["plane_s5_i100/t50_rise_err_rel"] == "explained"
    assert _failed(steep)["plane_s5_i100-muscl_heun/t50_rise_err_rel"] == "explained"
    second = next(
        row for row in steep["checks"] if row["id"] == "plane_s5_i100-muscl_heun/t50_rise_err_rel"
    )
    assert "64d9f40" in second["explanation"]["why"]
    broken = _block(("v_catchment_dx20",), **{"v_catchment_dx20:fv1_heun": {"finite": False}})
    assert _failed(broken)["v_catchment_dx20/health/finite"] == "unexplained"


def test_an_explained_value_that_moves_or_passes_is_reported() -> None:
    key = "plane_s1_i50_dx1-muscl_heun/hydrograph_l1_rel"
    # The value this check had in effort 56, before second order changed.
    moved = _block(
        ("plane_s1_i50_dx1",), **{"plane_s1_i50_dx1:muscl_heun": {"hydrograph_l1_rel": 0.07404}}
    )
    assert _failed(moved)[key] == "moved"
    passing = _block(
        ("plane_s1_i50_dx1",), **{"plane_s1_i50_dx1:muscl_heun": {"hydrograph_l1_rel": 0.04}}
    )
    assert key not in _failed(passing)
    assert passing["counts"]["stale"] == 1
    # The V-catchment's second-order surges of effort 56 would fail with no explanation.
    surge = _block(
        ("v_catchment_dx10",), **{"v_catchment_dx10:muscl_heun": {"hydrograph_l1_rel": 0.1617}}
    )
    assert _failed(surge) == {"v_catchment_dx10-muscl_heun/hydrograph_l1_rel": "unexplained"}


def test_the_published_spread_joins_the_v_catchment_as_context() -> None:
    edges = np.arange(0.0, 10800.1, 60.0)
    mids = 0.5 * (edges[:-1] + edges[1:])
    q = np.interp(mids, [0.0, 3600.0, 5400.0, 10800.0], [0.0, 6.5, 6.5, 0.0])
    case = V_BY_NAME["v_catchment_dx20"]
    published = maxwell_contexts(case.name, "fv1_heun", edges, q)
    block = checks_summary(BENCHMARK, v_checks(case, _v_row(case.name, "fv1_heun"), published))
    # A peak a third above every published one is shown, and decides nothing.
    assert block["passed"] is True
    assert block["counts"]["context"] == len(published) == 36
