# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pytest.approx is loosely typed in pytest 9.0.2; see test_bench_gates.py.
"""Tests for the A Coruña rain-street benchmark.

No GPU and no solver run: the assets, the mesh and its holes, the phases, and the
response timings on made-up series. The run itself is bench/coruna.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from inundation.bench.common import Check, Context, NotChecked, checks_summary
from inundation.bench.coruna import (
    BENCHMARK,
    DEFAULT_ASSET,
    EXPLAINED_RISE,
    EXPLAINED_SHARE,
    EXPLAINED_TOTAL,
    RAIN_OFF_S,
    RAIN_ON_S,
    SINK_RESIDUAL_M3,
    TESTS,
    VARIANTS,
    aborted_run_checks,
    build_mesh,
    load_assets,
    phases,
    response,
    run_checks,
    run_label,
)

# The series of two runs of the harness (free inlets, n 0.016): T01 from the validation
# run of 2026-12-28, T08 from the full run of 2026-12-22, as float32.
RECORDED = Path(__file__).parent / "assets" / "coruna_recorded.npz"


def test_the_assets_give_the_street_and_its_inlets() -> None:
    assets = load_assets(DEFAULT_ASSET)
    prescribed = build_mesh(assets, "prescribed")
    free = build_mesh(assets, "free")
    # the street polygon cut at the grate: about 49 m² of 5 cm cells
    assert 48.0 < prescribed.keep.sum() * prescribed.cell**2 < 50.0
    # each free inlet is a hole of 10 by 4 cells, the 0.5 m by 0.2 m grating
    assert prescribed.keep.sum() - free.keep.sum() == 4 * 40
    assert len(free.inlet_rings) == 4


def test_phases_rain_for_240_s_and_take_the_measured_inlet_flow() -> None:
    assets = load_assets(DEFAULT_ASSET)
    schedule = phases(assets, TESTS["T03"], "prescribed")
    starts = np.cumsum([0.0] + [p.duration_s for p in schedule[:-1]])
    raining = [s for s, p in zip(starts, schedule, strict=True) if p.rain_m_per_s > 0.0]
    assert (raining[0], raining[-1] + 5.0) == (RAIN_ON_S, RAIN_OFF_S)
    assert schedule[60].rain_m_per_s == 80.0 / 3.6e6
    # at steady rain the sinks take the measured inlets and manholes, about 1 L/s
    taken = -sum(s.discharge_m3s for s in schedule[60].sources)
    assert 0.9e-3 < taken < 1.1e-3
    # the free inlets take no prescribed flow: only the manhole covers are sinks
    assert len(phases(assets, TESTS["T03"], "free")[60].sources) == 4
    # Set 2 starts with a spin-up and has no manhole data
    spun = phases(assets, TESTS["T09"], "free")
    assert spun[0].duration_s == 600.0
    assert not spun[60].sources


def test_response_times_half_rise_and_half_fall() -> None:
    t = np.arange(600.0)
    y = np.where((t >= 150.0) & (t < 400.0), 2.0, 0.0)[:, None]
    r = response(y)
    assert r.rise[0] == 2.0
    assert (r.t_rise_s[0], r.t_fall_s[0]) == (150.0, 400.0)


# ── Checks ───────────────────────────────────────────────────────────────────


def _recorded_run(test: str, **changes: Any) -> dict[str, Any]:
    with np.load(RECORDED) as npz:
        data = {k: npz[k].astype(np.float64) for k in npz.files if k.startswith(test)}
    rain, residual, inflow = data[f"{test}_scalars"]
    run: dict[str, Any] = {
        "test": test,
        "variant": "free",
        "manning_n": 0.016,
        "times_s": data[f"{test}_times_s"],
        "depth_m": data[f"{test}_depth_m"],
        "flows_m3s": {
            k.removeprefix(f"{test}_q_"): v for k, v in data.items() if k.startswith(f"{test}_q_")
        },
        "rain_on_street_m3s": float(rain),
        "sink_shortfall_m3": float(residual),
        "inflow_m3": float(inflow),
        "finite": True,
        "h_min_m": 0.0,
    }
    return run | changes


def _block(run: dict[str, Any], repeats: int = 1) -> dict[str, Any]:
    items = run_checks(
        load_assets(DEFAULT_ASSET),
        run,
        repeats=repeats,
        repeats_identical=True if repeats > 1 else None,
    )
    return checks_summary(BENCHMARK, items)


def _failed(block: dict[str, Any]) -> dict[str, str]:
    return {row["id"]: row["state"] for row in block["checks"] if not row["passed"]}


def test_the_recorded_t01_run_fails_on_its_four_explained_checks() -> None:
    block = _block(_recorded_run("T01"))
    assert _failed(block) == {
        "T01-free-n0.016/health/volume_balance": "explained",
        "T01-free-n0.016/inlet3/rise_time_s": "explained",
        "T01-free-n0.016/inlet4/rise_time_s": "explained",
        "T01-free-n0.016/inlet4/share": "explained",
    }
    assert block["passed"] is False
    # 4 inlets x (rise, fall, share), total inlet flow, grate, and three health checks.
    assert block["counts"]["checks"] == 17
    assert block["counts"]["stale"] == 0
    by_id = {row["id"]: row for row in block["checks"]}
    total = by_id["T01-free-n0.016/inlets/total_flow_ratio"]
    assert total["passed"] and total["value"] == pytest.approx(1.058, abs=1e-3)
    assert total["high"] - 1.0 == pytest.approx(0.0436 + 0.05, abs=1e-4)
    grate = by_id["T01-free-n0.016/grate/flow_ratio"]
    assert grate["passed"] and "effort 61" in grate["basis"]
    rise = by_id["T01-free-n0.016/inlet3/rise_time_s"]
    assert (rise["value"], rise["low"], rise["high"], rise["reference"]) == (175, 184, 214, 199)
    assert rise["explanation"]["documented_in"].startswith("docs/implementation/61-")
    # One run: the repeat row is not a check.
    assert [row["id"] for row in block["not_checked"]] == ["T01-free-n0.016/health/repeats"]
    # The gauge depths are context, with the reason.
    assert [row["id"].rsplit("/", 1)[1] for row in block["context"]] == [
        "median_rise_ratio",
        "median_rise_time_diff_s",
        "median_fall_time_diff_s",
    ]
    assert all("below the lidar DEM's accuracy" in row["reason"] for row in block["context"])


def test_the_recorded_t08_run_is_judged_on_its_inlets_and_fails_without_explanation() -> None:
    block = _block(_recorded_run("T08"), repeats=2)
    assert _failed(block) == {"T08-free-n0.016/inlet3/rise_time_s": "unexplained"}
    # No closure error in Set 2: the share margin is the 5 points alone, and there is
    # neither a grate nor a total-flow check.
    by_id = {row["id"]: row for row in block["checks"]}
    share = by_id["T08-free-n0.016/inlet1/share"]
    assert share["high"] - share["reference"] == pytest.approx(0.05)
    assert "T08-free-n0.016/grate/flow_ratio" not in by_id
    assert by_id["T08-free-n0.016/health/volume_balance"]["passed"]
    assert by_id["T08-free-n0.016/health/repeats"]["passed"]
    total = next(r for r in block["context"] if r["id"].endswith("inlets/total_flow_ratio"))
    assert total["value"] == pytest.approx(1.598, abs=1e-3)
    assert "no manhole-cover measurement" in total["reason"]


def test_a_health_failure_fails_a_run_that_is_not_judged_against_the_laboratory() -> None:
    run = _recorded_run("T08", manning_n=0.02, finite=False)
    items = run_checks(load_assets(DEFAULT_ASSET), run, repeats=1, repeats_identical=None)
    checks = [i for i in items if isinstance(i, Check)]
    assert {c.kind for c in checks} == {"health"}
    assert [c.id for c in checks if not c.passed] == ["T08-free-n0.02/health/finite"]
    assert checks_summary(BENCHMARK, items)["passed"] is False
    # Its inlet comparisons are context, with the reason.
    shown = [i for i in items if isinstance(i, Context) and "/inlets/" in i.id]
    assert len(shown) == 3 and all("roughness other than" in i.reason for i in shown)


def test_the_prescribed_variant_carries_health_checks_and_its_grate_as_context() -> None:
    run = _recorded_run("T01", variant="prescribed", sink_shortfall_m3=0.010651)
    run["flows_m3s"] = {"grate": run["flows_m3s"]["grate"]}
    items = run_checks(load_assets(DEFAULT_ASSET), run, repeats=1, repeats_identical=None)
    checks = [i for i in items if isinstance(i, Check)]
    assert [(c.id, c.state) for c in checks if not c.passed] == [
        ("T01-prescribed-n0.016/health/volume_balance", "explained")
    ]
    assert {c.kind for c in checks} == {"health"}
    grate = next(i for i in items if isinstance(i, Context) and i.id.endswith("grate/flow_ratio"))
    assert "tests that sink, not the surface flow" in grate.reason
    assert sum(isinstance(i, NotChecked) for i in items) == 1


def test_a_residual_that_moved_shows_as_moved_and_a_closed_balance_as_stale() -> None:
    moved = _block(_recorded_run("T01", sink_shortfall_m3=0.0080))
    assert _failed(moved)["T01-free-n0.016/health/volume_balance"] == "moved"
    closed = _block(_recorded_run("T01", sink_shortfall_m3=0.0))
    assert "T01-free-n0.016/health/volume_balance" not in _failed(closed)
    assert closed["counts"]["stale"] == 1


def test_every_explanation_names_a_run_and_an_inlet_the_harness_has() -> None:
    # The explanations are checked when the module is imported (their fields, the path).
    labels = {run_label(t, v, n) for t in TESTS for v in VARIANTS for n in (0.016, 0.012, 0.02)}
    assert set(SINK_RESIDUAL_M3) <= labels
    # Exactly the runs with a prescribed sink: every prescribed run, and Set 1 when free.
    assert set(SINK_RESIDUAL_M3) == {
        label for label in labels if "prescribed" in label or label[:3] in ("T01", "T02", "T03")
    }
    for test, inlet in (*EXPLAINED_RISE, *EXPLAINED_SHARE):
        assert test in TESTS and 1 <= inlet <= 4
    assert set(EXPLAINED_TOTAL) <= set(TESTS)


def test_a_test_that_aborts_fails_the_benchmark() -> None:
    block = checks_summary(BENCHMARK, aborted_run_checks("T03"))
    assert block["passed"] is False
    assert _failed(block) == {"T03/health/finished": "unexplained"}
