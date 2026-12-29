# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false, reportPrivateUsage=false
# pytest.approx is loosely typed in pytest 9.0.2; see test_bench_gates.py.
"""CPU checks of the Liège harness: data, mesh outline, roughness and checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from inundation.bench.common import Check, CheckItem, Context, checks_summary
from inundation.bench.liege import (
    BENCHMARK,
    DEPTH_SCOPE_REASON,
    DISTRICT_SHARE_WHEN_WRITTEN,
    GATE_MASS_BALANCE_PCT,
    LAYOUTS,
    MASS_BALANCE_REASON,
    NO_MIXING,
    OTHER_SETUP_REASON,
    _jobs,
    build_parser,
    colebrook_friction,
    covered_tests,
    edge_cells,
    evaluate,
    failed_ids,
    is_judged_setup,
    is_later_measurement,
    load_data,
    manning_n,
    outlet_profile,
    parse_tests,
    rating_converged,
    rating_step,
    run_checks,
    run_label,
    street_mesh,
)

# Street area of each published outline [m²]: total street length times 0.2 m.
AREAS = {
    "district": 0.2 * (3.36 + 2.28 + 2.6 + 2.0) - 4 * 0.04,
    "junction": 0.2 * (2.08 + 0.8) - 0.04,
    "bifurcation": 0.2 * (2.08 + 2.08 - 0.6) - 0.04,
}


def test_data_holds_every_layout() -> None:
    runs = load_data()["runs"]
    assert {name: len(runs[name]) for name in LAYOUTS} == {
        "district": 42,
        "junction": 21,
        "bifurcation": 65,
    }


def _indices(*argv: str) -> dict[str, list[int]]:
    jobs = _jobs(build_parser().parse_args(argv), load_data())
    return {name: [job.index for job in jobs if job.layout == name] for name in LAYOUTS}


def test_by_default_every_test_of_the_district_runs() -> None:
    assert _indices() == {"district": list(range(42)), "junction": [], "bifurcation": []}


def test_first_measurements_only_leaves_out_the_second_measurements() -> None:
    data = load_data()
    chosen = _indices("--layouts", ",".join(LAYOUTS), "--first-measurements-only")

    assert {name: len(indices) for name, indices in chosen.items()} == {
        "district": 22,
        "junction": 19,
        "bifurcation": 51,
    }
    for name, indices in chosen.items():
        runs = data["runs"][name]
        kept = {(runs[i]["series"], runs[i]["test"]) for i in indices}
        assert len(kept) == len(indices)
        left_out = [run for i, run in enumerate(runs) if i not in indices]
        assert all(run["test"].endswith(" (P2)") for run in left_out)
        # Each one left out is the second measurement of a condition that still runs.
        for run in left_out:
            assert (run["series"], run["test"].removesuffix(" (P2)")) in kept
        assert not any(is_later_measurement(runs[i]) for i in indices)
    # The repeat for determinism is the first job, which stays the same test.
    assert chosen["district"][0] == 0
    # The laboratory judges 21 of the 22 district tests that remain (mass balance
    # within 2.5 %).
    district = [data["runs"]["district"][i] for i in chosen["district"]]
    assert sum(abs(t["Diff_Q"]) <= GATE_MASS_BALANCE_PCT for t in district) == 21
    assert sum(abs(t["Diff_Q"]) <= GATE_MASS_BALANCE_PCT for t in data["runs"]["district"]) == 40


def test_first_measurements_only_applies_after_tests_and_limit() -> None:
    assert _indices("--first-measurements-only", "--limit", "4")["district"] == [0, 2]
    picked = _indices("--first-measurements-only", "--tests", "district:1,2,14,30")
    assert picked["district"] == [2, 14]


def test_the_summary_counts_the_tests_run_against_the_data() -> None:
    data = load_data()
    args = build_parser().parse_args(["--first-measurements-only", "--grids", "0.01,0.02"])
    assert covered_tests(_jobs(args, data), data) == {"district": {"run": 22, "in_data": 42}}


@pytest.mark.parametrize("name", sorted(LAYOUTS))
@pytest.mark.parametrize("dx", [0.01, 0.02])
def test_mesh_covers_the_outline(name: str, dx: float) -> None:
    outline = load_data()["geometry"][LAYOUTS[name].geometry]
    verts, quads = street_mesh(outline, dx)
    assert len(quads) * dx * dx == pytest.approx(AREAS[name], rel=1e-9)
    centres = verts[quads].mean(axis=1)
    for line in (*LAYOUTS[name].inlets.values(), *LAYOUTS[name].outlets.values()):
        assert edge_cells(centres, line, dx).sum() == round(0.2 / dx)


def test_colebrook_matches_smooth_pipe() -> None:
    # Smooth pipe at Re 1e5: f = 0.0180 (Moody chart).
    assert colebrook_friction(1e5, 0.0) == pytest.approx(0.0180, abs=2e-4)


def test_walls_raise_n_and_bed_only_is_strickler_like() -> None:
    bed = manning_n(15.0 / 3600.0, 0.05, walls=False)
    walls = manning_n(15.0 / 3600.0, 0.05, walls=True)
    assert 0.008 < bed < 0.012
    assert walls > bed


def _row(
    layout: str, depth: dict[str, float], split: dict[str, float], **more: Any
) -> dict[str, Any]:
    """What a healthy, steady run of the judged setup returns, with these depths and shares."""
    return {
        "layout": layout,
        "index": 0,
        "case": "",
        "series": "S",
        "test": "T",
        "dx_m": 0.01,
        "variant": "walls",
        "depth_m": depth,
        "split_pct": split,
        "steady_rel": 0.0,
        "balance_rel": 0.0,
        "finite": True,
        "min_depth_m": 0.04,
    } | more


def _failed(block: dict[str, Any]) -> dict[str, str]:
    return {row["id"]: row["state"] for row in block["checks"] if not row["passed"]}


def test_the_limits_of_depth_and_share() -> None:
    layout = LAYOUTS["bifurcation"]
    test = {"hB": 0.049, "h1": 0.039, "h3": 0.039, "QR1": 40.0, "QR3": 60.0, "Q1": 4.0, "Q3": 6.0}
    test["Diff_Q"] = 1.0
    depth_limit = 1.5e-3 + 0.15 * 0.01
    row = _row(
        "bifurcation",
        {"B": 0.049 + depth_limit - 1e-5},
        {"1": 40.0 + 0.4 + 1.0 + 2.0 + 0.1, "3": 60.0},
    )
    judged = evaluate(layout, test, row)
    assert "gated" not in judged and "fail_reasons" not in judged
    assert np.isclose(judged["split_error_pt"]["1"], 3.5)
    assert np.isclose(judged["split_allowed_pt"]["1"], 3.4)
    assert np.isclose(judged["depth_allowed_m"]["B"], depth_limit)
    block = checks_summary(BENCHMARK, run_checks(judged))
    # outside the bifurcation's limit; only the district's failure is written up
    assert _failed(block) == {"bifurcation-0/share_1_pct": "unexplained"}
    by_id = {r["id"]: r for r in block["checks"]}
    assert by_id["bifurcation-0/depth_B_m"]["passed"]
    assert by_id["bifurcation-0/depth_B_m"]["high"] == pytest.approx(0.049 + depth_limit)
    assert by_id["bifurcation-0/share_3_pct"]["low"] == pytest.approx(60.0 - 0.6 - 1.0 - 2.0)
    assert all(r["basis"] for r in block["checks"])


def test_a_depth_above_a_quarter_of_the_street_is_context() -> None:
    layout = LAYOUTS["junction"]
    row = _row("junction", {"A": 0.0, "B": 0.0}, {})
    shallow = {"hA": 0.049, "hB": 0.049, "h3": 0.04, "Diff_Q": 0.0}
    deep = {"hA": 0.051, "hB": 0.051, "h3": 0.04, "Diff_Q": 0.0}
    block = checks_summary(BENCHMARK, run_checks(evaluate(layout, shallow, row)))
    assert set(_failed(block)) == {"junction-0/depth_A_m", "junction-0/depth_B_m"}
    judged = evaluate(layout, deep, row)
    assert np.isclose(judged["depth_error_m"]["A"], -0.051)
    items = run_checks(judged)
    assert failed_ids(items) == []
    shown = [item for item in items if isinstance(item, Context)]
    assert [item.id for item in shown] == ["junction-0/depth_A_m", "junction-0/depth_B_m"]
    assert all(item.reason == DEPTH_SCOPE_REASON for item in shown)
    assert shown[0].reference == pytest.approx(0.051)


@pytest.mark.parametrize(
    ("changes", "failed"),
    [
        ({"finite": False}, "health/finite"),
        ({"min_depth_m": -1e-9}, "health/min_depth_m"),
        ({"balance_rel": 2e-6}, "health/volume_balance"),
        ({"steady_rel": 2e-3}, "health/steady_rel"),
    ],
)
def test_health_and_steadiness_fail_a_test_the_laboratory_does_not_judge(
    changes: dict[str, Any], failed: str
) -> None:
    # Diff_Q above 2.5 %: depths and shares are context, the run itself is still checked.
    layout = LAYOUTS["bifurcation"]
    test = {"hB": 0.045, "h1": 0.04, "h3": 0.04, "QR1": 40.0, "QR3": 60.0, "Q1": 4.0, "Q3": 6.0}
    test["Diff_Q"] = -2.6
    good = _row("bifurcation", {"B": 0.3}, {"1": 90.0, "3": 10.0})
    items = run_checks(evaluate(layout, test, good))
    assert failed_ids(items) == []
    shown = {item.id: item.reason for item in items if isinstance(item, Context)}
    assert shown == dict.fromkeys(
        ("bifurcation-0/depth_B_m", "bifurcation-0/share_1_pct", "bifurcation-0/share_3_pct"),
        MASS_BALANCE_REASON,
    )
    block = checks_summary(BENCHMARK, run_checks(evaluate(layout, test, good | changes)))
    assert _failed(block) == {f"bifurcation-0/{failed}": "unexplained"}


def test_a_run_of_another_setup_is_context_with_health_checks() -> None:
    layout = LAYOUTS["bifurcation"]
    test = {"hB": 0.045, "h1": 0.04, "h3": 0.04, "QR1": 40.0, "QR3": 60.0, "Q1": 4.0, "Q3": 6.0}
    test["Diff_Q"] = 0.0
    changed: tuple[tuple[dict[str, Any], str], ...] = (
        ({"dx_m": 0.02}, "bifurcation-0-2cm"),
        ({"variant": "bed_only"}, "bifurcation-0-bed_only"),
        ({"case": "rating2"}, "bifurcation-0-rating2"),
    )
    for changes, label in changed:
        row = evaluate(
            layout,
            test,
            _row("bifurcation", {"B": 0.3}, {"1": 90.0, "3": 10.0}, steady_rel=0.5, **changes),
        )
        assert not is_judged_setup(row) and run_label(row) == label
        items = run_checks(row)
        assert failed_ids(items) == []
        assert {c.kind for c in items if isinstance(c, Check)} == {"health"}
        shown = [item for item in items if isinstance(item, Context)]
        assert len(shown) == 4 and all(item.reason == OTHER_SETUP_REASON for item in shown)
        assert failed_ids(run_checks(row | {"balance_rel": 1.0})) == [
            f"{label}/health/volume_balance"
        ]


def test_a_second_order_run_of_the_judged_setup_is_judged_without_explanations() -> None:
    layout = LAYOUTS["bifurcation"]
    test = {"hB": 0.045, "h1": 0.04, "h3": 0.04, "QR1": 40.0, "QR3": 60.0, "Q1": 4.0, "Q3": 6.0}
    test["Diff_Q"] = 0.0
    row = evaluate(
        layout,
        test,
        _row("bifurcation", {"B": 0.3}, {"1": 90.0, "3": 10.0}, steady_rel=0.5, case="muscl_heun"),
    )
    assert is_judged_setup(row) and run_label(row) == "bifurcation-0-muscl_heun"
    failed = [c for c in run_checks(row) if isinstance(c, Check) and not c.passed]
    assert "bifurcation-0-muscl_heun/health/steady_rel" in {c.id for c in failed}
    assert len(failed) > 1 and all(c.explained is None for c in failed)


# What the 42 district runs of the full run of December 2026 computed. Those rows predate
# the two health numbers, which are supplied here: finite, and the smallest inlet depth
# standing in for the smallest depth (every street is under water).
RECORDED = Path(__file__).parent / "assets" / "liege_recorded.json"


def _recorded_items(*, first_measurements_only: bool) -> list[CheckItem]:
    recorded = json.loads(RECORDED.read_text(encoding="utf-8"))
    tests = load_data()["runs"]["district"]
    items: list[CheckItem] = []
    for k, row in enumerate(recorded["rows"]):
        test = tests[row["index"]]
        if first_measurements_only and is_later_measurement(test):
            continue
        row |= {"finite": True, "min_depth_m": min(row["depth_m"].values())}
        judged = evaluate(LAYOUTS["district"], test, row)
        if k == 0:
            items += run_checks(judged, repeats=2, repeats_identical=recorded["deterministic"])
        else:
            items += run_checks(judged)
    return items


@pytest.mark.parametrize(
    ("first_only", "tests", "depth_checks", "failed", "not_steady"),
    [
        (False, 42, 33, 41, ["district-33", "district-35"]),
        # standard depth of the validation report: the first measurements
        (True, 22, 18, 22, ["district-33"]),
    ],
)
def test_the_recorded_district_fails_on_the_shares_and_each_is_explained(
    first_only: bool, tests: int, depth_checks: int, failed: int, not_steady: list[str]
) -> None:
    items = _recorded_items(first_measurements_only=first_only)
    block = checks_summary(BENCHMARK, items)
    assert block["passed"] is False
    states = _failed(block)
    shares = {i: s for i, s in states.items() if "/share_" in i}
    # every share outside its limit is the documented one, at the value written for it
    assert len(shares) == failed and set(shares.values()) == {"explained"}
    assert all(i.split("/")[1] in {"share_2_pct", "share_3_pct"} for i in shares)
    # the runs that are not steady have no recorded cause: they fail without explanation
    assert {i: s for i, s in states.items() if i not in shares} == {
        f"{run}/health/steady_rel": "unexplained" for run in not_steady
    }
    ungated = tests - (40 if not first_only else 21)
    counts = block["counts"]
    # per test: finite, depth, volume, steadiness; the repeat once; 3 shares and the
    # shallow depths of each test the laboratory judges
    assert counts["checks"] == 4 * tests + 1 + 3 * (tests - ungated) + depth_checks
    assert counts["stale"] == 0
    assert counts["not_checked"] == tests - 1
    reasons = [item.reason for item in items if isinstance(item, Context)]
    assert reasons.count(MASS_BALANCE_REASON) == 6 * ungated
    assert reasons.count(DEPTH_SCOPE_REASON) == 3 * (tests - ungated) - depth_checks
    assert len(reasons) == len(block["context"])


def test_every_written_share_is_a_failure_of_the_recorded_run() -> None:
    items = _recorded_items(first_measurements_only=False)
    explained = {c.id for c in items if isinstance(c, Check) and c.explained is not None}
    assert explained == {
        f"district-{index}/share_{outlet}_pct" for index, outlet in DISTRICT_SHARE_WHEN_WRITTEN
    }
    assert set(failed_ids(items)) >= explained
    assert NO_MIXING.documented_in.startswith("docs/implementation/60-liege-flow-split/")


def test_a_share_that_leaves_its_written_value_is_flagged() -> None:
    recorded = json.loads(RECORDED.read_text(encoding="utf-8"))
    row = recorded["rows"][17] | {"finite": True, "min_depth_m": 0.1}
    test = load_data()["runs"]["district"][17]
    worse = dict(row["split_pct"]) | {"2": row["split_pct"]["2"] - 1.0}
    block = checks_summary(
        BENCHMARK, run_checks(evaluate(LAYOUTS["district"], test, row | {"split_pct": worse}))
    )
    assert _failed(block) == {
        "district-17/share_2_pct": "moved",
        "district-17/share_3_pct": "explained",
    }
    measured = {k: float(test[f"QR{k}"]) for k in "123"}
    block = checks_summary(
        BENCHMARK, run_checks(evaluate(LAYOUTS["district"], test, row | {"split_pct": measured}))
    )
    assert block["passed"] and block["counts"]["stale"] == 2


def test_outlet_profile_reads_rows_inward_from_the_end() -> None:
    # Bifurcation outlet 3 (x = 2.08): depth falls by 1 mm per cell towards the end.
    layout = LAYOUTS["bifurcation"]
    dx = 0.02
    verts, quads = street_mesh(load_data()["geometry"][layout.geometry], dx)
    centres = verts[quads].mean(axis=1)
    h = 0.05 + 1e-3 * (2.08 - centres[:, 0]) / dx - 0.5e-3
    hu = np.where(centres[:, 0] > 2.06, 0.5 * h * np.sqrt(9.81 * h), 0.0)
    window = np.stack([h, h])
    profile = outlet_profile(centres, layout.outlets["3"], dx, window, h, hu, hu * 0.0, 0.05)
    assert profile["row_minus_target_m"][0] == pytest.approx(0.0, abs=1e-9)
    assert profile["row_minus_target_m"][1] == pytest.approx(1e-3, abs=1e-9)
    assert profile["end_minus_target_m"] == pytest.approx(-0.5e-3, abs=1e-9)
    assert profile["row0_froude_mean"] == pytest.approx(0.5, rel=1e-6)
    assert profile["row0_supercritical"] == 0


def testparse_tests_reads_indices_per_layout() -> None:
    assert parse_tests("bifurcation:2,22;district:17") == {
        "bifurcation": [2, 22],
        "district": [17],
    }


def test_rating_step_passes_the_outflow_at_the_prescribed_depth() -> None:
    layout = LAYOUTS["bifurcation"]
    test = {"h1": 0.04, "h3": 0.05}
    row = {"outflow_m3h": {"1": 7.2, "3": 3.6}}
    k = rating_step(layout, test, [row])
    assert k["1"] * 0.2 * 0.04 ** (5 / 3) == pytest.approx(7.2 / 3600)
    assert k["3"] * 0.2 * 0.05 ** (5 / 3) == pytest.approx(3.6 / 3600)


def test_rating_search_converges_on_coupled_outlets() -> None:
    # Depth errors linear in log K with strong coupling, as when the inflow is fixed.
    layout = LAYOUTS["district"]
    best = np.log([2.0, 1.0, 3.0])
    jac = -1e-3 * np.array([[3.0, 2.0, 2.0], [2.0, 3.0, 2.0], [2.0, 2.0, 3.0]])

    def run(rating: dict[str, float]) -> dict[str, object]:
        err = jac @ (np.log([rating[k] for k in "123"]) - best)
        profile = {k: {"row_minus_target_m": [float(e)]} for k, e in zip("123", err, strict=True)}
        return {"outlet_rating": rating, "outlet_profile": profile}

    history: list[dict[str, object]] = [{"outflow_m3h": {"1": 1.0, "2": 1.0, "3": 1.0}}]
    test = {"h1": 0.05, "h2": 0.05, "h3": 0.05}
    for _ in range(9):
        history.append(run(rating_step(layout, test, history)))
    assert rating_converged(history[-1])
