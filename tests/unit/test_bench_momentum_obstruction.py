"""Tests for the momentum-obstruction benchmark (EA Test 3, published dataset).

Pure-NumPy validation of the dataset loaders (DEM raster + inflow
hydrograph), the phase schedule, and the still-water control state — no GPU,
no solver run. The solver-facing invariant/qualitative gates live in
bench/momentum_obstruction.py (manual, GPU-required).
"""

# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownArgumentType=false
# The harness's helpers are module-private (leading underscore); exercising
# them here is intentional, so silence the private-usage warning.
# pytest.approx is loosely typed in pytest 9.0.2; see test_bench_gates.py.

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from inundation.bench.common import Check, NotChecked, checks_summary, load_bands
from inundation.bench.momentum_obstruction import (
    BENCHMARK,
    CREST_X_M,
    DEFAULT_DATASET_DIR,
    ENVELOPE_FILENAME,
    INFLOW_CENTERS_Y_M,
    INFLOW_PHASE_S,
    INFLOW_RADIUS_M,
    INFLOW_X_M,
    LOW_POND_BEHIND_THE_OBSTRUCTION,
    POINT1_X_M,
    POINT2_X_M,
    CaseMetrics,
    ObstructionSpec,
    _bed_original,
    _control_initial_state,
    _control_wse,
    _crest_z,
    _hydrograph_phases,
    _inflow_sources,
    _initial_state,
    _injected_volume,
    _load_dem_profile,
    _load_hydrograph,
    _original_cell_centroids,
    run_checks,
)

from ._fixtures import requires_ea_dataset


def _spec(**over: object) -> ObstructionSpec:
    base: dict[str, object] = {
        "name": "obstruction",
        "nx": 150,
        "ny": 50,
        "channel_len_m": 300.0,
        "channel_width_m": 100.0,
        "manning_n": 0.01,
        "t_end_s": 900.0,
        "dt_max": 2.0,
        "cfl_interval": 10,
        "dataset_dir": DEFAULT_DATASET_DIR,
    }
    base.update(over)
    return ObstructionSpec(**base)  # pyright: ignore[reportArgumentType]


@requires_ea_dataset
class TestDemProfile:
    def test_parses_and_is_finite(self) -> None:
        x, z = _load_dem_profile(_spec().dem_path)
        assert x.shape == z.shape == (186,)
        assert np.all(np.isfinite(z))
        assert np.all(np.diff(x) == 2.0)  # native 2 m raster

    def test_covers_modelled_area(self) -> None:
        # The raster apron extends beyond the spec's [0, 300] modelled area.
        x, _z = _load_dem_profile(_spec().dem_path)
        assert x[0] < 0.0 < 300.0 < x[-1]

    def test_published_landmarks(self) -> None:
        # Troughs at the gauges, obstruction crest ~10.0 between them, and
        # the 1:200 approach slope falling left to right.
        x, z = _load_dem_profile(_spec().dem_path)
        assert abs(float(np.interp(POINT1_X_M, x, z)) - 9.75) < 0.01
        assert abs(float(np.interp(POINT2_X_M, x, z)) - 9.75) < 0.01
        between = (x > POINT1_X_M) & (x < POINT2_X_M)
        assert abs(float(z[between].max()) - 10.0) < 0.01
        slope = (x >= 0.0) & (x <= 100.0)
        assert np.all(np.diff(z[slope]) < 0.0)

    def test_bed_original_matches_dem(self) -> None:
        spec = _spec()
        zb = _bed_original(spec)
        cx, _cy = _original_cell_centroids(spec)
        x, z = _load_dem_profile(spec.dem_path)
        assert zb.shape == (spec.nx * spec.ny,)
        assert np.allclose(zb, np.interp(cx, x, z))

    def test_crest_z(self) -> None:
        assert abs(_crest_z(_spec()) - 10.0) < 0.01


@requires_ea_dataset
class TestHydrograph:
    def test_parses_published_curve(self) -> None:
        t, q = _load_hydrograph(_spec().bc_path)
        assert t[0] == 0.0
        assert t[-1] == 900.0
        assert float(q.max()) == 65.5
        assert q[-1] == 0.0

    def test_total_volume_is_exact(self) -> None:
        # Midpoint sampling of the piecewise-linear curve on 1 s phases is
        # volume-exact: matches the trapezoidal integral of the CSV.
        spec = _spec()
        t, q = _load_hydrograph(spec.bc_path)
        expected = float((0.5 * (q[1:] + q[:-1]) * np.diff(t)).sum())
        assert abs(_injected_volume(spec) - expected) < 1e-9
        assert abs(expected - 1310.0) < 1e-9

    def test_phase_schedule_spans_t_end(self) -> None:
        spec = _spec()
        phases = _hydrograph_phases(spec)
        assert abs(sum(p.duration_s for p in phases) - spec.t_end_s) < 1e-9
        # Active phases are 1 s; the settle tail carries no sources.
        assert list(phases[-1].sources) == []
        assert all(p.duration_s == INFLOW_PHASE_S for p in phases[:-1])

    def test_sources_hug_the_upstream_boundary(self) -> None:
        sources = _inflow_sources(65.5)
        assert len(sources) == len(INFLOW_CENTERS_Y_M)
        assert abs(sum(s.discharge_m3s for s in sources) - 65.5) < 1e-12
        for s in sources:
            assert s.center_xy[0] == INFLOW_X_M
            assert s.radius_m == INFLOW_RADIUS_M
            # Footprint stays on the upstream slope, far from Point 1.
            assert s.center_xy[0] + s.radius_m < POINT1_X_M / 2.0

    def test_rejects_short_t_end(self) -> None:
        try:
            _hydrograph_phases(_spec(t_end_s=10.0))
        except ValueError:
            return
        raise AssertionError("expected ValueError for t_end shorter than the hydrograph")


class TestInitialState:
    def test_dry_bed(self) -> None:
        spec = _spec()
        state = _initial_state(spec)
        for key in ("h", "hu", "hv"):
            arr = np.asarray(state[key], dtype=np.float32)
            assert arr.shape == (spec.nx * spec.ny,)
            assert not arr.any()


@requires_ea_dataset
class TestStillWaterControl:
    def test_dataset_fills_depression_to_the_brim(self) -> None:
        # The published design: inflow volume ~= Point 1 capacity below the
        # crest, so the control surface tops out at the crest itself.
        spec = _spec()
        assert abs(_control_wse(spec) - _crest_z(spec)) < 0.01

    def test_control_volume_capped_at_capacity(self) -> None:
        spec = _spec()
        state = _control_initial_state(spec)
        h = np.asarray(state["h"], dtype=np.float64)
        volume = float(h.sum()) * spec.dx_m * spec.dy_m
        injected = _injected_volume(spec)
        # Never exceeds the injected volume; close to it (brim-full design).
        assert volume <= injected + 1e-6
        assert volume > 0.9 * injected

    def test_control_is_still_level_point1_pond(self) -> None:
        spec = _spec()
        state = _control_initial_state(spec)
        h = np.asarray(state["h"], dtype=np.float64)
        hu = np.asarray(state["hu"], dtype=np.float32)
        hv = np.asarray(state["hv"], dtype=np.float32)
        assert not hu.any()
        assert not hv.any()
        cx, _cy = _original_cell_centroids(spec)
        zb = _bed_original(spec)
        wet = h > 0.0
        # Water only in the first depression (left of the crest, below it).
        assert np.all(cx[wet] < CREST_X_M)
        assert np.all(zb[wet] < _crest_z(spec))
        # Level surface: h + zb is constant across wet cells.
        wse = h[wet] + zb[wet]
        assert float(wse.max() - wse.min()) < 1e-6


# ── Checks on the recorded values ────────────────────────────────────────────

RECORDED = Path(__file__).parent / "assets" / "momentum_obstruction_recorded.json"
RUN = "gpu_resident_batch"
P2_PEAK = f"{RUN}/P2/peak_level_m@600s"
# The recorded run did not store the health numbers of its control and series runs.
HEALTHY = {"finite": True, "min_depth_m": 0.0, "volume_drift_rel": 0.0}


def _recorded_block(
    *,
    scheme: str = "fv1_heun",
    repeat_diff_rel: float | None = None,
    control: dict[str, Any] | None = None,
    series: dict[str, Any] | None = None,
    bands: dict[tuple[str, str], float] | None = None,
    **changes: Any,
) -> dict[str, Any]:
    run = json.loads(RECORDED.read_text(encoding="utf-8"))["runs"][RUN]
    envelope = load_bands(DEFAULT_DATASET_DIR / ENVELOPE_FILENAME)
    assert [(b.point, b.quantity) for b in envelope] == [(p, q) for p, q, _ in run["bands"]]
    moved = bands or {}
    values = [moved.get((p, q), float(value)) for p, q, value in run["bands"]]
    items = run_checks(
        RUN,
        scheme,
        replace(CaseMetrics(**run["metrics"]), **changes),
        envelope,
        values,
        control or HEALTHY,
        series or HEALTHY,
        repeats=1 if repeat_diff_rel is None else 2,
        repeat_diff_rel=repeat_diff_rel,
    )
    assert all(isinstance(i, (Check, NotChecked)) for i in items)  # nothing is context
    return checks_summary(BENCHMARK, items)


def _failed(block: dict[str, Any]) -> dict[str, str]:
    return {row["id"]: row["state"] for row in block["checks"] if not row["passed"]}


@requires_ea_dataset
def test_the_recorded_run_fails_on_the_pond_behind_the_obstruction_and_says_why() -> None:
    block = _recorded_block()
    assert _failed(block) == {P2_PEAK: "explained"}
    assert block["passed"] is False
    # timed run: 3 health and 3 ponds; control: 3 health and Point 2; series: 3 health, 7 bands
    assert block["counts"] == {
        "checks": 20,
        "passed": 19,
        "failed": 1,
        "explained": 1,
        "moved": 0,
        "unexplained": 0,
        "stale": 0,
        "context": 0,
        "not_checked": 3,
    }
    row = next(r for r in block["checks"] if r["id"] == P2_PEAK)
    assert (row["low"], row["high"]) == pytest.approx((9.802, 9.839))
    assert row["value"] == pytest.approx(9.7975, abs=1e-4)
    assert row["explanation"]["documented_in"].startswith("docs/implementation/57-ea-envelopes/")
    assert row["explanation"]["value_when_written"] == pytest.approx(row["value"], abs=1e-4)
    assert LOW_POND_BEHIND_THE_OBSTRUCTION.tolerance == 0.001


@requires_ea_dataset
def test_the_explained_failure_shows_when_its_value_moves_and_when_it_passes() -> None:
    lower = _recorded_block(bands={("P2", "peak_level_m"): 9.790})
    assert _failed(lower) == {P2_PEAK: "moved"}
    inside = _recorded_block(bands={("P2", "peak_level_m"): 9.808})
    assert inside["passed"] is True
    assert inside["counts"]["stale"] == 1


@requires_ea_dataset
def test_a_second_order_run_is_judged_without_the_explanation() -> None:
    # The explanation was written for first order: the same value at second order
    # would be a failure nobody has explained.
    assert _failed(_recorded_block(scheme="muscl_heun")) == {P2_PEAK: "unexplained"}


@requires_ea_dataset
@pytest.mark.parametrize(
    ("changes", "check"),
    [
        ({"volume_drift_rel": 6e-5}, f"{RUN}/health/volume_balance"),
        ({"h_final_finite": False}, f"{RUN}/health/finite"),
        ({"min_depth_m": -1e-3}, f"{RUN}/health/min_depth_m"),
        ({"point1_depth_m": 0.01}, f"{RUN}/P1/final_depth_m"),
        ({"point1_wse_m": 9.9990}, f"{RUN}/ponds_above_crest_m"),
        ({"point2_depth_m": 0.0}, f"{RUN}/P2/final_depth_m"),
        ({"control_point2_depth_m": 0.03}, f"{RUN}-control/P2/final_depth_m"),
        ({"control": HEALTHY | {"volume_drift_rel": 1e-3}}, f"{RUN}-control/health/volume_balance"),
        ({"series": HEALTHY | {"finite": False}}, f"{RUN}-series/health/finite"),
        ({"repeat_diff_rel": 5e-3}, f"{RUN}/health/repeats"),
    ],
)
def test_each_limit_fails_the_benchmark(changes: dict[str, Any], check: str) -> None:
    assert _failed(_recorded_block(**changes)) == {P2_PEAK: "explained", check: "unexplained"}
