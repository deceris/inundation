"""Tests for the radial (circular) dam-break reference in bench/common.py.

Pure-NumPy validation of the fine-grid axisymmetric finite-volume solver
that serves as the quasi-exact reference for the 2D circular dam-break, of
the harness's sector-front reading and of its check list built from recorded
values — no GPU, no solver run. The run itself is bench/radial_dambreak.py.
"""

# pyright: reportUnknownMemberType=false
# pytest.approx's own stub signature is partially generic/unresolved
# (`expected: Unknown`) regardless of caller annotations — a pytest
# packaging gap, not fixable from this file.

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from inundation.bench.common import (
    Check,
    checks_summary,
    radial_dambreak_reference,
    solve_radial_dambreak,
)
from inundation.bench.radial_dambreak import (
    BENCHMARK,
    CENTER_M,
    DOMAIN_L_M,
    GATE_ISOTROPY,
    N_SECTORS,
    NX_DEFAULT,
    CaseMetrics,
    RadialSpec,
    case_checks,
    isotropy_spread,
    sector_front_radii,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

G = 9.81
H_IN = 2.5
H_OUT = 0.5
R_DAM = 2.5
R_MAX = 20.0
T = 1.5


def _annular_volume(r_c: NDArray[np.float64], h: NDArray[np.float64]) -> float:
    """2*pi * integral r h dr over the fine radial grid."""
    dr = float(r_c[1] - r_c[0])
    return float(2.0 * np.pi * np.sum(r_c * h) * dr)


class TestRadialSolve:
    def test_positive_and_finite(self) -> None:
        _r, h, u = solve_radial_dambreak(
            T, h_in=H_IN, h_out=H_OUT, r_dam=R_DAM, g=G, r_max=R_MAX, n_cells=1000
        )
        assert np.all(h >= 0.0)
        assert np.all(np.isfinite(h))
        assert np.all(np.isfinite(u))

    def test_conserves_annular_volume(self) -> None:
        # r-weighted FV form conserves annular mass telescopically; the wave
        # never reaches r_max, so the transmissive outer flux is inert.
        r_c, h, _u = solve_radial_dambreak(
            T, h_in=H_IN, h_out=H_OUT, r_dam=R_DAM, g=G, r_max=R_MAX, n_cells=1000
        )
        h0 = np.where(r_c < R_DAM, H_IN, H_OUT)
        v0 = _annular_volume(r_c, h0)
        vt = _annular_volume(r_c, h)
        assert vt == pytest.approx(v0, rel=1e-4)

    def test_outer_region_undisturbed(self) -> None:
        r_c, h, _u = solve_radial_dambreak(
            T, h_in=H_IN, h_out=H_OUT, r_dam=R_DAM, g=G, r_max=R_MAX, n_cells=1000
        )
        far = r_c > 0.9 * R_MAX
        assert np.allclose(h[far], H_OUT, atol=1e-6)

    def test_inner_rarefaction_lowers_center_depth(self) -> None:
        r_c, h, _u = solve_radial_dambreak(
            T, h_in=H_IN, h_out=H_OUT, r_dam=R_DAM, g=G, r_max=R_MAX, n_cells=1000
        )
        center = h[r_c < 0.5]
        assert float(center.mean()) < H_IN

    def test_bore_moved_outward_but_inside_domain(self) -> None:
        r_c, h, _u = solve_radial_dambreak(
            T, h_in=H_IN, h_out=H_OUT, r_dam=R_DAM, g=G, r_max=R_MAX, n_cells=1000
        )
        threshold = 1.2 * H_OUT
        wet = r_c[h > threshold]
        front = float(wet.max())
        assert front > R_DAM
        assert front < R_MAX

    def test_front_speed_below_physical_bound(self) -> None:
        # The bore cannot outrun the fastest characteristic of the reservoir.
        r_c, h, _u = solve_radial_dambreak(
            T, h_in=H_IN, h_out=H_OUT, r_dam=R_DAM, g=G, r_max=R_MAX, n_cells=1000
        )
        front = float(r_c[h > 1.2 * H_OUT].max())
        max_speed = 2.0 * np.sqrt(G * H_IN)
        assert (front - R_DAM) / T < max_speed

    def test_grid_convergence_front(self) -> None:
        # Reference front is grid-independent to ~1% between 1000 and 2000 cells.
        r1, h1, _ = solve_radial_dambreak(
            T, h_in=H_IN, h_out=H_OUT, r_dam=R_DAM, g=G, r_max=R_MAX, n_cells=1000
        )
        r2, h2, _ = solve_radial_dambreak(
            T, h_in=H_IN, h_out=H_OUT, r_dam=R_DAM, g=G, r_max=R_MAX, n_cells=2000
        )
        front1 = float(r1[h1 > 1.2 * H_OUT].max())
        front2 = float(r2[h2 > 1.2 * H_OUT].max())
        assert abs(front1 - front2) / front2 < 0.01

    def test_deterministic(self) -> None:
        a = solve_radial_dambreak(
            T, h_in=H_IN, h_out=H_OUT, r_dam=R_DAM, g=G, r_max=R_MAX, n_cells=500
        )
        b = solve_radial_dambreak(
            T, h_in=H_IN, h_out=H_OUT, r_dam=R_DAM, g=G, r_max=R_MAX, n_cells=500
        )
        assert np.array_equal(a[1], b[1])

    def test_rejects_nonpositive_time(self) -> None:
        with pytest.raises(ValueError, match="t must be positive"):
            solve_radial_dambreak(0.0, h_in=H_IN, h_out=H_OUT, r_dam=R_DAM, g=G, r_max=R_MAX)

    def test_rejects_bad_radius(self) -> None:
        with pytest.raises(ValueError, match="need 0 < r_dam < r_max"):
            solve_radial_dambreak(T, h_in=H_IN, h_out=H_OUT, r_dam=R_MAX, g=G, r_max=R_MAX)


class TestRadialReferenceWrapper:
    def test_interpolates_onto_eval_radii(self) -> None:
        r_eval = np.linspace(0.1, R_MAX - 0.1, 100)
        h, u = radial_dambreak_reference(
            r_eval, T, h_in=H_IN, h_out=H_OUT, r_dam=R_DAM, g=G, r_max=R_MAX, n_cells=1000
        )
        assert h.shape == r_eval.shape
        assert u.shape == r_eval.shape
        assert np.all(h >= 0.0)
        # Outer sampled radii are still at the undisturbed layer.
        assert h[-1] == pytest.approx(H_OUT, abs=1e-3)


SPEC = RadialSpec("circular", NX_DEFAULT, NX_DEFAULT, DOMAIN_L_M, CENTER_M, R_DAM, H_IN, H_OUT, T)


def _field(ahead_m: float = 0.0) -> tuple[NDArray[np.float64], ...]:
    """Cell centres of the default grid and a bore of depth 1 m with its front at 8.555 m.

    Between 0 and 30 degrees (sector 6) the front is ``ahead_m`` further out. The depth
    falls from 1 m to the outer 0.5 m over 0.4 m, so the 0.6 m threshold is crossed
    0.32 m past the start of the ramp.
    """
    centres = (np.arange(NX_DEFAULT, dtype=np.float64) + 0.5) * SPEC.dx_m - CENTER_M
    cx, cy = (a.ravel() for a in np.meshgrid(centres, centres))
    r = np.hypot(cx, cy)
    theta = np.arctan2(cy, cx)
    front = np.where((theta > 0.0) & (theta < np.pi / 6.0), 8.555 + ahead_m, 8.555)
    h = np.clip(1.0 - (r - (front - 0.32)) / 0.4 * 0.5, H_OUT, 1.0)
    return cx, cy, h


class TestSectorFronts:
    def test_a_round_front_has_almost_no_spread(self) -> None:
        cx, cy, h = _field()
        fronts = sector_front_radii(cx, cy, h, SPEC)
        assert fronts.shape == (N_SECTORS,)
        assert np.allclose(fronts, 8.555, atol=0.03)
        assert isotropy_spread(fronts) < 0.005

    def test_one_sector_less_than_an_old_bin_off_is_seen(self) -> None:
        # The reading before effort 72 took the centre of the last wet 0.4 m bin, so a
        # sector 0.3 m ahead could read exactly 0.
        cx, cy, h = _field(0.3)
        fronts = sector_front_radii(cx, cy, h, SPEC)
        assert int(np.argmax(fronts)) == 6
        assert isotropy_spread(fronts) == pytest.approx(0.3 / 8.58, abs=0.005)

    def test_the_spread_grows_continuously_with_the_offset(self) -> None:
        spreads: list[float] = []
        for offset in (0.05, 0.1, 0.2, 0.4, 0.8):
            cx, cy, h = _field(offset)
            spreads.append(isotropy_spread(sector_front_radii(cx, cy, h, SPEC)))
        assert np.all(np.diff(spreads) > 0.0)
        # 0.8 m of 8.6 m is past the limit: the check can fail.
        assert spreads[-1] > GATE_ISOTROPY > spreads[-2]

    def test_a_sector_without_a_bore_has_its_front_at_the_dam(self) -> None:
        cx, cy, _ = _field()
        fronts = sector_front_radii(cx, cy, np.full(cx.shape, H_OUT), SPEC)
        assert np.array_equal(fronts, np.full(N_SECTORS, R_DAM))


def _metrics(**changes: Any) -> CaseMetrics:
    """The run recorded on 2026-12-28 (first order, one run).

    Its isotropy_spread of 0.0 is the binned reading's; the interpolated reading has
    not been run on a GPU yet.
    """
    values: dict[str, Any] = {
        "case": "circular",
        "backend": "gpu_resident_batch",
        "scheme": "fv1_heun",
        "l1_rel": 0.0511300583900137,
        "l2_rel": 0.08914028140778861,
        "front_rel_err": 0.01694915254237304,
        "isotropy_spread": 0.0,
        "volume_drift_rel": 1.9895738791325783e-11,
        "min_depth_m": 0.242864727973938,
        "h_final_finite": True,
    }
    return CaseMetrics(**(values | changes))


class TestChecks:
    def test_the_recorded_run_passes_every_check(self) -> None:
        block = checks_summary(BENCHMARK, case_checks(_metrics()))
        counts = block["counts"]
        # finite, depth, volume; L1, front radius, isotropy.
        assert (counts["checks"], counts["failed"], counts["stale"]) == (6, 0, 0)
        assert (counts["context"], counts["not_checked"]) == (1, 1)
        assert block["context"][0]["id"] == "circular-fv1_heun/l2_rel"
        assert block["not_checked"][0]["id"] == "circular-fv1_heun/health/repeats"
        assert block["passed"] is True

    @pytest.mark.parametrize(
        ("changes", "failed"),
        [
            ({"l1_rel": 0.11}, "l1_rel"),
            ({"front_rel_err": 0.06}, "front_rel_err"),
            ({"isotropy_spread": 0.09}, "isotropy_spread"),
            ({"isotropy_spread": float("nan")}, "isotropy_spread"),
            ({"volume_drift_rel": 2e-5}, "health/volume_balance"),
            ({"min_depth_m": -1e-6}, "health/min_depth_m"),
            ({"h_final_finite": False}, "health/finite"),
        ],
    )
    def test_each_limit_fails_the_benchmark(self, changes: dict[str, Any], failed: str) -> None:
        block = checks_summary(BENCHMARK, case_checks(_metrics(**changes)))
        assert block["passed"] is False
        assert [row["id"] for row in block["checks"] if not row["passed"]] == [
            f"circular-fv1_heun/{failed}"
        ]
        assert block["counts"]["unexplained"] == 1

    def test_repeats_are_judged_within_the_tolerance_when_made(self) -> None:
        for diff, passed in ((0.0, True), (1e-6, True), (2e-5, False)):
            items = case_checks(_metrics(), repeats=2, repeat_max_rel_diff=diff)
            (row,) = [i for i in items if i.id.endswith("/health/repeats")]
            assert isinstance(row, Check)
            assert (row.kind, row.passed) == ("health", passed)
