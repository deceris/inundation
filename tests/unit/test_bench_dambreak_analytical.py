"""Tests for the Tier 1 analytical dam-break helpers in bench/common.py.

Pure-NumPy validation of the Ritter/Stoker closed-form solutions and the
synthetic channel-mesh builder, and of the harness's check list built from
recorded values — no GPU, no solver run. The run itself is bench/dambreak.py.
"""

# pyright: reportUnknownMemberType=false
# pytest.approx's own stub signature is partially generic/unresolved
# (`expected: Unknown`) regardless of caller annotations — a pytest
# packaging gap, not fixable from this file (same note as
# test_inundation_bringup_dtslack.py).

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

from inundation.bench import dambreak
from inundation.bench.common import (
    Check,
    Context,
    band_rows,
    build_channel_mesh,
    checks_summary,
    regression_band,
    ritter_contour_lag_rel,
    ritter_contour_x,
    ritter_solution,
    ritter_tip_volume_rel,
    stoker_middle_depth,
    stoker_solution,
    wet_front_x,
)
from inundation.bench.dambreak import BENCHMARK, case_checks, front_contexts
from inundation.bench.grid_convergence import order_gate_failures

G = 9.81
H_UP = 10.0
H_DOWN = 1.0
DAM_X = 500.0
T = 20.0

X = np.linspace(0.0, 1000.0, 2001)


class TestRitter:
    def test_upstream_undisturbed(self) -> None:
        h, u = ritter_solution(X, T, h_up=H_UP, dam_x=DAM_X, g=G)
        c0 = np.sqrt(G * H_UP)
        upstream = X < DAM_X - c0 * T - 1.0
        assert np.allclose(h[upstream], H_UP)
        assert np.allclose(u[upstream], 0.0)

    def test_dry_beyond_front(self) -> None:
        h, u = ritter_solution(X, T, h_up=H_UP, dam_x=DAM_X, g=G)
        c0 = np.sqrt(G * H_UP)
        beyond = X > DAM_X + 2.0 * c0 * T + 1.0
        assert np.all(h[beyond] == 0.0)
        assert np.all(u[beyond] == 0.0)

    def test_depth_at_dam_is_4_9_h0(self) -> None:
        # Classical Ritter property: h(dam_x, t) = (4/9) h0 for all t > 0.
        h, _u = ritter_solution(np.array([DAM_X]), T, h_up=H_UP, dam_x=DAM_X, g=G)
        assert h[0] == pytest.approx(4.0 / 9.0 * H_UP, rel=1e-12)

    def test_profile_continuous_and_monotonic(self) -> None:
        h, _u = ritter_solution(X, T, h_up=H_UP, dam_x=DAM_X, g=G)
        assert np.all(np.diff(h) <= 1e-9)
        assert np.all(np.abs(np.diff(h)) < 0.1)  # no jumps at region seams

    def test_rejects_nonpositive_time(self) -> None:
        with pytest.raises(ValueError, match="t must be positive"):
            ritter_solution(X, 0.0, h_up=H_UP, dam_x=DAM_X, g=G)


# Cell centres of the harness's default grid: dx 2 m over 1000 m.
CENTRES = (np.arange(500, dtype=np.float64) + 0.5) * 2.0
RITTER = {"h_up": H_UP, "dam_x": DAM_X, "g": G}


class TestRitterTipMetrics:
    def test_contour_position(self) -> None:
        # Effort 59: the exact 1 m contour is at 708.3 m, the 1 mm contour 5.9 m behind
        # the tip at 896.2 m.
        assert ritter_contour_x(1.0, T, **RITTER) == pytest.approx(708.3, abs=0.05)
        tip = DAM_X + 2.0 * np.sqrt(G * H_UP) * T
        assert tip - ritter_contour_x(1e-3, T, **RITTER) == pytest.approx(5.94, abs=0.01)
        h, _ = ritter_solution(np.array([ritter_contour_x(0.1, T, **RITTER)]), T, **RITTER)
        assert h[0] == pytest.approx(0.1, rel=1e-12)

    def test_contour_rejects_bad_depth(self) -> None:
        with pytest.raises(ValueError, match="need 0 < depth <= h_up"):
            ritter_contour_x(0.0, T, **RITTER)
        with pytest.raises(ValueError, match="need 0 < depth <= h_up"):
            ritter_contour_x(2.0 * H_UP, T, **RITTER)

    def test_wet_front_interpolates_and_handles_edges(self) -> None:
        x = np.array([0.0, 1.0, 2.0, 3.0])
        assert wet_front_x(x, np.array([1.0, 0.5, 0.0, 0.0]), 0.25) == pytest.approx(1.5)
        assert np.isnan(wet_front_x(x, np.zeros(4), 0.25))
        assert wet_front_x(x, np.ones(4), 0.25) == 3.0

    def test_exact_profile_has_no_lag(self) -> None:
        # The fan is a parabola in x: linear interpolation between centres puts the
        # contour within a small fraction of a cell of the exact one.
        h, _ = ritter_solution(CENTRES, T, **RITTER)
        lag = ritter_contour_lag_rel(CENTRES, h, T, depth=0.1, **RITTER)
        assert abs(lag) < 1e-3

    def test_shifted_profile_lags_by_the_shift(self) -> None:
        # The exact profile 20 m upstream: every contour lags by 20 m of 396.2 m travel.
        h, _ = ritter_solution(CENTRES + 20.0, T, **RITTER)
        lag = ritter_contour_lag_rel(CENTRES, h, T, depth=0.1, **RITTER)
        assert lag == pytest.approx(20.0 / (2.0 * np.sqrt(G * H_UP) * T), abs=1e-3)

    def test_tip_volume_of_exact_profile_is_zero(self) -> None:
        h, _ = ritter_solution(CENTRES, T, **RITTER)
        assert ritter_tip_volume_rel(CENTRES, h, T, **RITTER) == pytest.approx(0.0, abs=1e-12)

    def test_tip_volume_sees_missing_water_only_beyond_the_contour(self) -> None:
        h, _ = ritter_solution(CENTRES, T, **RITTER)
        x_c = ritter_contour_x(1.0, T, **RITTER)
        short = np.where(CENTRES > x_c, 0.9 * h, h)
        assert ritter_tip_volume_rel(CENTRES, short, T, **RITTER) == pytest.approx(-0.1)
        # Water moved upstream of the contour does not count.
        upstream = np.where(CENTRES <= x_c, 1.5 * h, h)
        assert ritter_tip_volume_rel(CENTRES, upstream, T, **RITTER) == pytest.approx(0.0)

    def test_tip_volume_sum_matches_the_closed_form(self) -> None:
        # Beyond the contour at depth d the exact volume per width is S^3 / (27 g t^2)
        # with S = 3 sqrt(g d) t; the cell sum converges to it.
        x = (np.arange(100_000, dtype=np.float64) + 0.5) * 0.01
        h, _ = ritter_solution(x, T, **RITTER)
        beyond = x > ritter_contour_x(1.0, T, **RITTER)
        s = 3.0 * np.sqrt(G * 1.0) * T
        assert float(h[beyond].sum()) * 0.01 == pytest.approx(s**3 / (27.0 * G * T**2), rel=1e-4)

    def test_tip_volume_converges_at_first_order_under_smearing(self) -> None:
        # A profile smeared over a few cells (a stand-in for numerical diffusion whose
        # width scales with dx) loses tip water in proportion to dx.
        errors: list[float] = []
        for nx in (250, 500, 1000, 2000):
            dx = 1000.0 / nx
            x = (np.arange(nx, dtype=np.float64) + 0.5) * dx
            h, _ = ritter_solution(x + 2.0 * dx, T, **RITTER)
            errors.append(abs(ritter_tip_volume_rel(x, h, T, **RITTER)))
        orders = np.diff(np.log(errors)) / np.diff(np.log([4.0, 2.0, 1.0, 0.5]))
        assert np.all(orders > 0.9)


def _metrics(
    recon: str, front: float, contour: float, case: str = "ritter", **changes: Any
) -> dambreak.CaseMetrics:
    ritter = case == "ritter"
    values: dict[str, Any] = {
        "case": case,
        "backend": "gpu_resident_batch",
        "scheme": recon,
        "l1_rel": 0.0086 if ritter else 0.0077,
        "l2_rel": 0.0119 if ritter else 0.0170,
        "tip_volume_rel": -0.049 if ritter else None,
        "tip_volume_err": 0.049 if ritter else None,
        "contour_lag_rel": contour if ritter else None,
        "front_rel_err": front if ritter else None,
        "volume_drift_rel": 1.5e-11,
        "min_depth_m": 0.0 if ritter else 1.0,
        "h_final_finite": True,
    }
    return dambreak.CaseMetrics(**(values | changes))


def _spec(name: str = "ritter", nx: int = dambreak.NX_DEFAULT) -> dambreak.CaseSpec:
    return dambreak.CaseSpec(
        name=name,
        nx=nx,
        ny=5,
        length_m=dambreak.CHANNEL_LENGTH_M,
        width_m=dambreak.CHANNEL_WIDTH_M,
        dam_x_m=DAM_X,
        h_up_m=H_UP,
        h_down_m=0.0 if name == "ritter" else H_DOWN,
        t_end_s=dambreak.T_END_S,
    )


class TestRegressionRows:
    def test_regression_band_is_centred(self) -> None:
        band = regression_band(
            "ritter", "front", 0.14, 0.005, "here", reference=0.12, reference_name="tb"
        )
        assert (band.low, band.high) == pytest.approx((0.135, 0.145))
        assert band.reference == 0.12
        with pytest.raises(ValueError, match="half_width"):
            regression_band("ritter", "front", 0.14, -1.0, "here")
        with pytest.raises(ValueError, match="reference_name"):
            regression_band("ritter", "front", 0.14, 0.005, "here", reference=0.1)

    def _rows(self, metrics: dambreak.CaseMetrics, **spec: Any) -> list[dict[str, Any]]:
        return band_rows(front_contexts(_spec(**spec), metrics))

    def test_documented_values_sit_inside(self) -> None:
        rows = self._rows(_metrics("fv1_heun", 0.1393, 0.0604))
        assert [r["verdict"] for r in rows] == ["inside", "inside"]
        assert all("passed" not in r for r in rows)
        assert rows[0]["reference"] == 0.1191

    def test_a_dry_treatment_change_is_shown_but_has_no_verdict(self) -> None:
        # Film damping off moved the 1 mm front from 0.1393 to 0.1292 (effort 59).
        items = front_contexts(_spec(), _metrics("fv1_heun", 0.1292, 0.0604))
        assert all(isinstance(item, Context) for item in items)
        assert [r["verdict"] for r in band_rows(items)] == ["below", "inside"]

    def test_muscl_uses_its_own_values(self) -> None:
        rows = self._rows(_metrics("muscl_heun", 0.1342, 0.0266))
        assert [r["verdict"] for r in rows] == ["inside", "inside"]

    def test_off_the_documented_grid_the_fronts_are_shown_without_a_range(self) -> None:
        metrics = _metrics("fv1_heun", 0.1393, 0.0604)
        items = front_contexts(_spec(nx=250), metrics)
        assert [type(item) for item in items] == [Context, Context]
        assert band_rows(items) == []
        assert all("off the documented grid" in cast("Context", i).reason for i in items)
        assert front_contexts(_spec(name="stoker"), metrics) == []
        assert band_rows(front_contexts(_spec(), metrics, flux="hll")) == []


class TestChecks:
    """The check list from the values recorded on 2026-12-28 (first order, one run)."""

    def _items(self, **ritter: Any) -> list[Any]:
        stoker = _metrics("fv1_heun", 0.0, 0.0, case="stoker")
        return [
            *case_checks(_spec("stoker"), stoker),
            *case_checks(_spec(), _metrics("fv1_heun", 0.1393, 0.0604, **ritter)),
        ]

    def test_the_recorded_run_passes_every_check(self) -> None:
        block = checks_summary(BENCHMARK, self._items())
        counts = block["counts"]
        # Per run: finite, depth, volume; L1; and the Ritter tip volume.
        assert (counts["checks"], counts["failed"], counts["stale"]) == (9, 0, 0)
        # L2 of both runs and the two Ritter fronts; the repeats of both runs.
        assert (counts["context"], counts["not_checked"]) == (4, 2)
        assert block["passed"] is True
        assert all(row["reason"] for row in block["context"])
        assert {row["id"] for row in block["not_checked"]} == {
            "stoker-fv1_heun/health/repeats",
            "ritter-fv1_heun/health/repeats",
        }

    @pytest.mark.parametrize(
        ("changes", "failed"),
        [
            ({"l1_rel": 0.06}, "ritter-fv1_heun/l1_rel"),
            ({"tip_volume_rel": -0.09}, "ritter-fv1_heun/tip_volume_rel"),
            ({"tip_volume_rel": 0.09}, "ritter-fv1_heun/tip_volume_rel"),
            ({"volume_drift_rel": 2e-5}, "ritter-fv1_heun/health/volume_balance"),
            ({"min_depth_m": -1e-6}, "ritter-fv1_heun/health/min_depth_m"),
            ({"h_final_finite": False}, "ritter-fv1_heun/health/finite"),
            ({"l1_rel": float("nan")}, "ritter-fv1_heun/l1_rel"),
        ],
    )
    def test_each_limit_fails_the_benchmark(self, changes: dict[str, Any], failed: str) -> None:
        block = checks_summary(BENCHMARK, self._items(**changes))
        assert block["passed"] is False
        assert [row["id"] for row in block["checks"] if not row["passed"]] == [failed]
        assert block["counts"]["unexplained"] == 1

    def test_a_front_outside_its_documented_range_does_not_fail(self) -> None:
        items = self._items(front_rel_err=0.25, contour_lag_rel=0.2)
        assert checks_summary(BENCHMARK, items)["passed"] is True

    def test_repeats_are_judged_within_the_tolerance_when_made(self) -> None:
        spec, metrics = _spec(), _metrics("fv1_heun", 0.1393, 0.0604)
        for diff, passed in ((0.0, True), (4e-7, True), (2e-5, False)):
            items = case_checks(spec, metrics, repeats=2, repeat_max_rel_diff=diff)
            (row,) = [i for i in items if i.id == "ritter-fv1_heun/health/repeats"]
            assert isinstance(row, Check)
            assert (row.kind, row.passed) == ("health", passed)

    def test_another_backend_gets_its_own_ids(self) -> None:
        metrics = _metrics("fv1_heun", 0.1393, 0.0604, backend="fixed_dt_batch_barrier")
        items = case_checks(_spec(), metrics)
        assert all(i.id.startswith("ritter-fv1_heun-fixed_dt_batch_barrier/") for i in items)


class TestOrderGate:
    @staticmethod
    def _fit(order: float | None, metric: str = "tip_volume_err") -> dict[str, object]:
        return {
            "case": "dambreak/ritter",
            "backend": "gpu_resident_batch",
            "metric": metric,
            "dx_m": [4.0, 2.0, 1.0],
            "error": [0.09, 0.049, 0.026],
            "order": order,
            "note": None if order is not None else "errors must be finite and positive",
        }

    def test_passes_at_first_order(self) -> None:
        assert order_gate_failures([self._fit(0.96)]) == []

    def test_fails_below_the_minimum_or_without_a_fit(self) -> None:
        assert len(order_gate_failures([self._fit(0.5)])) == 1
        assert len(order_gate_failures([self._fit(None)])) == 1

    def test_ungated_metrics_are_ignored(self) -> None:
        assert order_gate_failures([self._fit(-0.01, metric="front_rel_err")]) == []


class TestStoker:
    def test_middle_depth_bracketed(self) -> None:
        hm = stoker_middle_depth(H_UP, H_DOWN, G)
        assert H_DOWN < hm < H_UP

    def test_middle_depth_satisfies_matching_condition(self) -> None:
        hm = stoker_middle_depth(H_UP, H_DOWN, G)
        c0 = np.sqrt(G * H_UP)
        cm = np.sqrt(G * hm)
        u_rarefaction = 2.0 * (c0 - cm)
        u_shock = (hm - H_DOWN) * np.sqrt(G * (hm + H_DOWN) / (2.0 * hm * H_DOWN))
        assert u_rarefaction == pytest.approx(u_shock, rel=1e-9)

    def test_middle_depth_rejects_bad_inputs(self) -> None:
        with pytest.raises(ValueError, match="need 0 < h_down < h_up"):
            stoker_middle_depth(H_UP, 0.0, G)
        with pytest.raises(ValueError, match="need 0 < h_down < h_up"):
            stoker_middle_depth(H_UP, H_UP, G)

    def test_regions(self) -> None:
        h, u = stoker_solution(X, T, h_up=H_UP, h_down=H_DOWN, dam_x=DAM_X, g=G)
        c0 = np.sqrt(G * H_UP)
        hm = stoker_middle_depth(H_UP, H_DOWN, G)
        cm = np.sqrt(G * hm)
        um = 2.0 * (c0 - cm)
        s = um * hm / (hm - H_DOWN)

        upstream = X < DAM_X - c0 * T - 1.0
        assert np.allclose(h[upstream], H_UP)
        plateau = (X > DAM_X + (um - cm) * T + 1.0) & (X < DAM_X + s * T - 1.0)
        assert np.allclose(h[plateau], hm)
        assert np.allclose(u[plateau], um)
        downstream = X > DAM_X + s * T + 1.0
        assert np.allclose(h[downstream], H_DOWN)
        assert np.allclose(u[downstream], 0.0)

    def test_shock_satisfies_rankine_hugoniot(self) -> None:
        hm = stoker_middle_depth(H_UP, H_DOWN, G)
        cm = np.sqrt(G * hm)
        um = 2.0 * (np.sqrt(G * H_UP) - cm)
        s = um * hm / (hm - H_DOWN)
        # Mass: s (hm - hr) = hm um - hr*0
        assert s * (hm - H_DOWN) == pytest.approx(hm * um, rel=1e-9)
        # Momentum: s (hm um - 0) = hm um^2 + g/2 (hm^2 - hr^2)
        lhs = s * hm * um
        rhs = hm * um**2 + 0.5 * G * (hm**2 - H_DOWN**2)
        assert lhs == pytest.approx(rhs, rel=1e-9)

    def test_approaches_ritter_as_h_down_vanishes(self) -> None:
        # hm scales ~ h_down^(1/3): 1e-12 downstream depth puts the residual
        # plateau at ~4e-4 m, below the 1e-3 comparison tolerance.
        h_stoker, _ = stoker_solution(X, T, h_up=H_UP, h_down=1e-12, dam_x=DAM_X, g=G)
        h_ritter, _ = ritter_solution(X, T, h_up=H_UP, dam_x=DAM_X, g=G)
        assert float(np.max(np.abs(h_stoker - h_ritter))) < 1e-3


class TestChannelMesh:
    def test_shapes_and_extent(self) -> None:
        nx, ny, length, width = 50, 4, 1000.0, 10.0
        verts, quads = build_channel_mesh(nx, ny, length, width)
        assert verts.shape == ((nx + 1) * (ny + 1), 2)
        assert quads.shape == (nx * ny, 4)
        assert verts[:, 0].min() == 0.0
        assert verts[:, 0].max() == pytest.approx(length)
        assert verts[:, 1].max() == pytest.approx(width)

    def test_quads_are_ccw_with_uniform_area(self) -> None:
        nx, ny, length, width = 20, 3, 200.0, 6.0
        verts, quads = build_channel_mesh(nx, ny, length, width)
        expected_area = (length / nx) * (width / ny)
        pts = verts[quads]  # (N, 4, 2)
        x, y = pts[..., 0].astype(np.float64), pts[..., 1].astype(np.float64)
        signed = 0.5 * np.sum(x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y, axis=1)
        assert np.all(signed > 0.0)
        assert np.allclose(signed, expected_area, rtol=1e-4)
