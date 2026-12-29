# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pytest.approx is loosely typed in pytest 9.0.2; see test_bench_gates.py.
"""Tests for the drainage network stress harness.

No GPU and no SWMM: the SWMM input reader and its conversion to a network, the options
rewrite, the SWMM 4.4h result reader, the error and swing measures, the exact solution of
the Kerger case, the Trajkovic pipe and its digitised curves. The runs are
bench/network_stress.py.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from inundation.bench import network_stress as ns
from inundation.bench.common import Check, CheckItem, Context, NotChecked, checks_summary
from inundation.bench.external_data import MissingDataError, require
from inundation.bench.network_stress import BENCHMARK
from inundation.network import NODE_OUTFALL, OUTFALL_STAGE
from inundation.tuning import NETWORK_NODE_AREA_M2, NETWORK_SLOT_FRACTION

INP = """
[TITLE]
a small test

[OPTIONS]
 FLOW_UNITS            CFS
 FLOW_ROUTING          DYNWAVE
 START_DATE            02/22/2002
 START_TIME            00:00:00
 END_DATE              02/22/2002
 END_TIME              05:00:00
 REPORT_STEP           00:00:30
 ROUTING_STEP          0:00:05
 INERTIAL_DAMPING      NONE

[JUNCTIONS]
;;Name Invert MaxDepth Init Sur Pond
  0    80.00  10.00    0.5  0   0
  1    10.00  80.00    .00  0   0

[OUTFALLS]
  2    80.0   FREE     NO

[CONDUITS]
;#PRINT
  a    0      1        100.0  0.011  3.0  0.0  0  0
  b    2      1        100.0  0.013  0.0  0.0  0  0

[XSECTIONS]
  a    CIRCULAR 4.0 0 0 0 1
  b    CIRCULAR 2.0 0 0 0 1

[INFLOWS]
  0    FLOW     S1

[TIMESERIES]
  S1   02/22/2002 00:00 0.0
  S1              0:15  100.0
  S1              3     100.0
  S1   02/23/2002 1:00  0.0
"""


def test_an_input_is_read_into_the_network_in_metres() -> None:
    inp = ns.parse_inp(INP)
    assert inp.node_names == ["0", "1", "2"]
    assert inp.conduit_names == ["a", "b"]
    assert inp.duration_s == 5 * 3600
    assert inp.report_s == 30
    # times run from the start; a dated row moves the series to that day
    assert inp.inflows["0"] == [(0.0, 0.0), (900.0, 100.0), (10800.0, 100.0), (90000.0, 0.0)]
    table = ns.qa_table(inp)
    ft = ns.FT
    np.testing.assert_allclose(table.invert, np.array([80.0, 10.0, 80.0]) * ft)
    np.testing.assert_allclose(table.rim[:2], np.array([90.0, 90.0]) * ft)
    # an outfall's rim is its crown
    assert table.rim[2] == pytest.approx(82.0 * ft)
    assert table.kind[2] == NODE_OUTFALL
    # the inlet offset raises the conduit's end above its node
    assert table.z_from[0] == pytest.approx(83.0 * ft)
    assert table.z_to[0] == pytest.approx(10.0 * ft)
    # a conduit drawn uphill stays as drawn
    assert (table.node_from[1], table.node_to[1]) == (2, 1)
    np.testing.assert_allclose(table.rise, np.array([4.0, 2.0]) * ft)
    np.testing.assert_allclose(table.area, NETWORK_NODE_AREA_M2)
    np.testing.assert_allclose(ns.qa_initial_depth(inp), [0.5 * ft, 0.0, 0.0])
    inflow = ns.qa_inflow(inp)
    assert inflow(450.0)[0] == pytest.approx(50.0 * ns.CFS)
    assert inflow(450.0)[1:].sum() == 0.0


def test_an_input_with_an_element_the_network_lacks_is_refused() -> None:
    with pytest.raises(ValueError, match="WEIRS"):
        ns.parse_inp(INP + "\n[WEIRS]\n w 0 1 TRANSVERSE 0 3.3\n")
    with pytest.raises(ValueError, match="only CIRCULAR"):
        ns.parse_inp(INP.replace("b    CIRCULAR 2.0", "b    TRAPEZOIDAL 2.0"))


def test_options_are_set_and_added_and_nothing_else_moves() -> None:
    text = ns.with_options(INP, {"INERTIAL_DAMPING": "PARTIAL", "SURCHARGE_METHOD": "SLOT"})
    options = ns.parse_inp(text).options
    assert options["INERTIAL_DAMPING"] == "PARTIAL"
    assert options["SURCHARGE_METHOD"] == "SLOT"
    assert options["ROUTING_STEP"] == "0:00:05"
    before = INP.split("[JUNCTIONS]", 1)[1]
    assert text.split("[JUNCTIONS]", 1)[1].strip() == before.strip()


def test_swmm4_results_are_read_per_object() -> None:
    text = "a\n 0 00:00:30 1.0\n 0 00:01:00 2.0\nb\n 0 00:00:30 3.0\n 0 00:01:00 4.0\n"
    got = ns.parse_swmm4(text, ["b", "a"], 2.0)
    assert got is not None
    np.testing.assert_allclose(got, [[30.0, 60.0], [6.0, 8.0], [2.0, 4.0]])
    assert ns.parse_swmm4(text, ["c"], 1.0) is None


def test_errors_are_shares_of_the_other_series_largest_value() -> None:
    times = np.array([0.0, 10.0, 20.0])
    other = np.array([[0.0, 0.0], [2.0, 1.0], [1.0, 0.0]])
    ref = np.array([[0.0, 0.0], [1.5, 1.0], [1.5, 0.0]])
    got = ns.errors(times, ref, other)
    assert got["scale"] == 2.0
    assert got["worst"] == [0.25, 0.0]
    assert got["peak"] == [0.25, 0.0]
    assert got["peak_abs"] == [-0.5, 0.0]
    assert got["peak_lag_s"] == [0.0, 0.0]


def test_one_rise_and_fall_swings_once_and_a_sawtooth_more() -> None:
    hump = np.concatenate([np.linspace(0.0, 1.0, 11), np.linspace(0.9, 0.0, 10)])
    assert ns.swing(hump) == (pytest.approx(1.0), 1)
    saw = hump + 0.3 * (np.arange(hump.size) % 2)
    tv, reversals = ns.swing(saw)
    assert tv > 1.5
    assert reversals > 10
    assert ns.swing(np.zeros(5)) == (0.0, 0)


def _volume(
    case: ns.KergerCase, slot: float, h: np.ndarray[tuple[int], np.dtype[np.float64]], dx: float
) -> float:
    return float(sum(ns.box_area_force(float(v), case.width, case.height, slot)[0] for v in h) * dx)


def test_the_exact_kerger_solution_holds_what_was_put_in() -> None:
    case = ns.KERGER
    slot = NETWORK_SLOT_FRACTION * case.width
    stages = ns.kerger_stages(case, slot, 8.0)
    assert [s.inward for s in stages[:4]] == [True, False, True, False]
    assert all(b.t0 == pytest.approx(a.t1) for a, b in itertools.pairwise(stages))
    assert stages[0].after > case.height  # the first bore already pressurises
    dx = 0.001
    x = np.arange(0.5 * dx, case.length, dx)
    start = _volume(case, slot, ns.kerger_exact(case, stages, x, 0.0), dx)
    for t in (1.0, 3.0, 4.6, 6.0, 7.5):
        held = _volume(case, slot, ns.kerger_exact(case, stages, x, t), dx)
        assert held == pytest.approx(start + 2.0 * case.inflow * t, rel=2e-4)


def test_each_jump_meets_continuity_and_momentum() -> None:
    case = ns.KERGER
    slot = NETWORK_SLOT_FRACTION * case.width
    q = case.inflow
    h1, s1 = ns.bore_into_still(case, case.depth0, slot)
    a0, p0 = ns.box_area_force(case.depth0, case.width, case.height, slot)
    a1, p1 = ns.box_area_force(h1, case.width, case.height, slot)
    assert s1 * (a1 - a0) == pytest.approx(q)
    assert s1 * q == pytest.approx(q * q / a1 + p1 - p0)
    h2, s2 = ns.collision(case, h1, slot)
    a2, p2 = ns.box_area_force(h2, case.width, case.height, slot)
    assert s2 * (a2 - a1) == pytest.approx(q)
    assert s2 * q == pytest.approx(p2 - p1 - q * q / a1)
    # the water hammer runs near the slot's wave speed, and Joukowsky gives its jump
    c = np.sqrt(ns.GRAVITY_G * case.width * case.height / slot)
    assert s2 == pytest.approx(c, rel=0.05)
    assert h2 - h1 == pytest.approx(c * q / a1 / ns.GRAVITY_G, rel=0.05)


def test_the_paper_slot_gives_the_papers_celerity() -> None:
    case = ns.KERGER
    slot = case.paper_slot_fraction * case.width
    assert np.sqrt(ns.GRAVITY_G * case.width * case.height / slot) == pytest.approx(50.0)


def test_the_slot_diagnostic_restores_the_networks_slot() -> None:
    from inundation import network

    with ns.slot_fraction(0.002):
        assert network.NETWORK_SLOT_FRACTION == 0.002
    assert network.NETWORK_SLOT_FRACTION == NETWORK_SLOT_FRACTION


def test_a_front_is_found_between_samples() -> None:
    x = np.array([0.0, 1.0, 2.0, 3.0])
    h = np.array([1.0, 1.0, 0.4, 0.4])
    assert ns.left_front(x, h, 0.7) == pytest.approx(1.5)
    assert np.isnan(ns.left_front(x, np.full(4, 0.4), 0.7))


def test_a_short_pipe_run_closes_its_volume() -> None:
    table = ns.kerger_table(ns.KERGER, 5.0)
    lateral = np.zeros(table.n_nodes)
    lateral[0] = 0.1
    run = ns.run_pipe(table, lateral, 2.0, watch=[0], out_every=0.5)
    assert run.finite
    assert run.out_t.tolist() == [0.0, 0.5, 1.0, 1.5, 2.0]
    assert abs(run.closure_m3) <= 1e-12 * run.inflow_m3
    assert run.inflow_m3 == pytest.approx(0.2)


@pytest.mark.parametrize("dx", [*ns.TRAJ_DX, None])
def test_the_trajkovic_pipe_has_a_node_at_every_tap(dx: float | None) -> None:
    case = ns.TrajkovicCase(slope=0.027)
    table, x = ns.trajkovic_table(case, dx)
    for pos in ns.TAPS_M.values():
        assert np.isclose(x, pos).any()
    assert x[-2] == pytest.approx(case.gate_m)
    assert table.kind[-1] == NODE_OUTFALL
    # inverts fall with the slope from G1
    np.testing.assert_allclose(table.invert, 1.0 - 0.027 * x)
    if dx is None:
        # the workflow lengthens every conduit shorter than its 0.2 s step needs
        assert table.length.min() > 1.0
    else:
        np.testing.assert_allclose(np.diff(x)[:-1], dx)
    gate = ns.shut(table)
    assert gate.flap[-1]
    assert not gate.flap[:-1].any()
    assert gate.outfall[-1] == OUTFALL_STAGE
    assert gate.stage[-1] > gate.invert[-1] + 10.0


@pytest.mark.parametrize(("figure", "tap"), [("fig3", "P7"), ("fig3", "P5"), ("fig4", "P3")])
def test_the_digitised_curves_start_at_the_steady_depth_and_rise(figure: str, tap: str) -> None:
    name = ns.TRAJ_FIGURES[figure].files[tap]
    t, h = ns.load_digitised(ns.ASSET_DIR / name, tap)
    assert np.all(np.diff(t) >= 0.0)
    assert t[0] < 0.5
    assert 0.010 < h[0] < 0.025
    assert h.max() > 0.07


def test_tap_scores_on_a_shifted_copy() -> None:
    t = np.linspace(0.0, 30.0, 601)
    measured = np.clip(0.015 + 0.01 * (t - 5.0), 0.015, None)
    model = np.clip(0.015 + 0.01 * (t - 4.0), 0.015, None)
    got = ns.tap_scores(t, model, t, measured, 0.1)
    assert got["arrival_diff_s"] == pytest.approx(-1.0, abs=1e-6)
    assert got["crown_diff_s"] == pytest.approx(-1.0, abs=1e-6)
    assert got["head_diff_m"] == pytest.approx(0.01, abs=1e-9)
    assert got["rms_m"] == pytest.approx(0.01, abs=1e-3)


def test_the_qa_networks_read_into_the_network() -> None:
    try:
        qa_zip = require(ns.QA_KEY, ns.QA_ZIP)
    except MissingDataError:
        pytest.skip("SWMM QA inputs not fetched (just benchmark-data swmm-qa)")
    sizes = {"test1": 11, "test2": 6, "test3": 13, "test4": 11, "test5": 11}
    for case in ns.QA_CASES:
        inp_text, q4, y4 = ns.read_qa_case(qa_zip, case)
        inp = ns.parse_inp(inp_text)
        table = ns.qa_table(inp)
        assert table.n_nodes == sizes[case]
        assert table.n_conduits == sizes[case] - 1
        assert q4 is not None
        assert y4 is not None
        old = ns.parse_swmm4(q4, inp.conduit_names, ns.CFS)
        assert old is not None
        assert old.shape[0] == table.n_conduits + 1


# ── Checks ───────────────────────────────────────────────────────────────────

# The rows of numbers of the validation run of 2026-12-28: no SWMM interpreter, one run
# per QA network. A JSON null is a value that was not finite (no front, no crossing).
RECORDED = Path(__file__).parent / "assets" / "network_stress_recorded.json"


def _recorded() -> dict[str, Any]:
    return json.loads(RECORDED.read_text(encoding="utf-8"))


def _recorded_items() -> list[CheckItem]:
    recorded = _recorded()
    return [
        *(item for row in recorded["qa"] for item in ns.qa_checks(row)),
        *(item for row in recorded["kerger"] for item in ns.kerger_checks(row)),
        *(item for row in recorded["trajkovic"] for item in ns.trajkovic_checks(row)),
    ]


def _failed(block: dict[str, Any]) -> dict[str, str]:
    return {row["id"]: row["state"] for row in block["checks"] if not row["passed"]}


def test_the_recorded_run_fails_on_the_mixed_flow_checks_and_each_is_explained() -> None:
    block = checks_summary(BENCHMARK, _recorded_items())
    assert block["passed"] is False
    failed = _failed(block)
    # every failure is one the constant slot explains, with the value it was written for
    assert failed == dict.fromkeys(ns.MIXED_FLOW_VALUES, "explained")
    counts = block["counts"]
    # health: 3 for each of 5 + 7 + 6 runs; Kerger: 5 for each of the 2 planned runs;
    # Trajkovic Figure 3: 2 taps x 4 for each of the 2 planned runs
    assert (counts["checks"], counts["failed"], counts["stale"]) == (3 * 18 + 10 + 16, 25, 0)
    # one run each, so no repeat check; and SWMM was not run for the 5 networks
    assert counts["not_checked"] == 18 + 5
    by_id = {row["id"]: row for row in block["checks"]}
    assert by_id["trajkovic-fig3-dx0.1/P7/arrival_s"]["passed"]
    front = by_id["kerger-slot-dx0.5/front_at_2s_m"]
    assert front["value"] is None and front["reference"] == pytest.approx(11.56, abs=0.01)
    assert front["explanation"]["documented_in"].startswith("docs/implementation/64-")
    assert all(row["basis"] for row in block["checks"])
    assert all(row["reason"] for row in (*block["context"], *block["not_checked"]))


def test_what_is_context_and_why() -> None:
    shown = [item for item in _recorded_items() if isinstance(item, Context)]
    by_id = {item.id: item for item in shown}
    # the five diagnostic Kerger runs and the two lengthened Trajkovic runs, as a whole
    assert "diagnostic run" in by_id["kerger-paper-slot-dx0.5/profile_l1_max_m"].reason
    assert "diagnostic run" in by_id["trajkovic-fig3-workflow/P7/arrival_s"].reason
    # Figure 4: its setup is inferred
    assert "not in the source" in by_id["trajkovic-fig4-dx0.1/P5/head_m"].reason
    # numbers without a limit in the plan
    head = by_id["kerger-slot-dx0.5/max_head_m"]
    assert head.value == pytest.approx(100.5) and head.reference == pytest.approx(11.35, abs=0.01)
    assert "no limit" in head.reason
    assert by_id["trajkovic-fig3-dx0.05/steady_outflow_ratio"].value == pytest.approx(
        0.321, abs=1e-3
    )
    # SWMM 4.4h, where the zip has its results
    assert "SWMM 4.4h" in by_id["qa-test2/swmm4/flow_worst"].reason
    assert "qa-test1/swmm4/depth_worst" not in by_id
    runs = {item.run for item in shown}
    assert {"kerger-slot-dx5", "trajkovic-fig4-dx0.05", "trajkovic-fig4-workflow"} <= runs
    # no check sits on a run that is context as a whole, apart from its health
    judged = {c.run for c in _recorded_items() if isinstance(c, Check) and c.kind == "reference"}
    assert judged == {
        "kerger-slot-dx0.5",
        "kerger-slot-dx0.25",
        "trajkovic-fig3-dx0.1",
        "trajkovic-fig3-dx0.05",
    }


def test_without_swmm_the_comparison_is_listed_as_not_checked() -> None:
    row = _recorded()["qa"][1]
    items = ns.qa_checks(row)
    missing = [item for item in items if isinstance(item, NotChecked)]
    assert [item.id for item in missing] == ["qa-test2/health/repeats", "qa-test2/swmm"]
    assert "--swmm-python" in missing[1].reason
    checks = [item for item in items if isinstance(item, Check)]
    assert {c.kind for c in checks} == {"health"} and all(c.passed for c in checks)


def _with_swmm(case: str, **values: float) -> dict[str, Any]:
    """A recorded QA row with a SWMM comparison of the given values, run twice."""
    row = next(r for r in _recorded()["qa"] if r["case"] == case)
    numbers = {"flow_worst": 0.01, "depth_worst": 0.01, "flow_peak": 0.01, "depth_peak": 0.01}
    numbers |= {k: v for k, v in values.items() if k != "swing_ratio"}
    row["digests"] = row["digests"] * 2
    row["deterministic"] = True
    row["vs_swmm_matched"] = {
        what: {"worst_all": numbers[f"{what}_worst"], "peak_all": numbers[f"{what}_peak"]}
        for what in ("flow", "depth")
    }
    row["vs_swmm_published"] = {"flow": {"worst_all": 0.34, "peak_all": 0.1}, "depth": None}
    row["swing_ratio"] = [1.0, values.get("swing_ratio", 1.0)]
    return row


def test_with_swmm_the_bands_of_the_plan_are_checks() -> None:
    # TEST2 as in the run of 2026-12-22 (results of effort 64): all five rows outside
    documented = _with_swmm(
        "test2",
        flow_worst=0.204,
        depth_worst=0.188,
        flow_peak=0.104,
        depth_peak=0.106,
        swing_ratio=2.27,
    )
    block = checks_summary(BENCHMARK, ns.qa_checks(documented))
    assert _failed(block) == {
        "qa-test2/swmm/flow_worst": "explained",
        "qa-test2/swmm/depth_worst": "explained",
        "qa-test2/swmm/flow_peak": "explained",
        "qa-test2/swmm/depth_peak": "explained",
        "qa-test2/swmm/swing_ratio": "explained",
    }
    by_id = {row["id"]: row for row in block["checks"]}
    assert by_id["qa-test2/swmm/flow_worst"]["high"] == ns.QA_WORST
    assert by_id["qa-test2/swmm/depth_peak"]["high"] == ns.QA_PEAK
    assert by_id["qa-test2/swmm/swing_ratio"]["high"] == ns.QA_SWING_RATIO
    assert by_id["qa-test2/health/repeats"]["passed"]
    assert block["counts"]["not_checked"] == 0
    assert {row["id"] for row in block["context"]} >= {"qa-test2/swmm_published/flow_worst"}
    # a value that left the documented one is flagged; a row the results do not list
    # as outside has no explanation
    worse = checks_summary(BENCHMARK, ns.qa_checks(_with_swmm("test2", flow_worst=0.30)))
    assert _failed(worse)["qa-test2/swmm/flow_worst"] == "moved"
    new = checks_summary(BENCHMARK, ns.qa_checks(_with_swmm("test1", depth_peak=0.2)))
    assert _failed(new) == {"qa-test1/swmm/depth_peak": "unexplained"}
    # inside the band: the explanation is stale
    good = checks_summary(BENCHMARK, ns.qa_checks(_with_swmm("test5")))
    assert good["passed"] and good["counts"]["stale"] == 2


def test_swmm_that_was_asked_for_and_failed_fails_the_network() -> None:
    row = _recorded()["qa"][0]
    row["vs_swmm_matched"] = {"error": "SWMM failed (1)"}
    assert _failed(checks_summary(BENCHMARK, ns.qa_checks(row))) == {
        "qa-test1/swmm/ran": "unexplained"
    }


def test_every_documented_qa_failure_is_one_of_the_fifteen() -> None:
    assert len(ns.EXPLAINED_QA) == 15
    assert {case for case, _ in ns.EXPLAINED_QA} == set(ns.QA_CASES)


@pytest.mark.parametrize(
    ("changes", "failed"),
    [
        ({"finite": False}, "kerger-slot-manhole-dx5/health/finite"),
        ({"min_depth_m": -1e-12}, "kerger-slot-manhole-dx5/health/min_depth_m"),
        ({"closure_rel": 1e-9}, "kerger-slot-manhole-dx5/health/volume_balance"),
    ],
)
def test_a_health_failure_fails_a_diagnostic_run_too(changes: dict[str, Any], failed: str) -> None:
    row = _recorded()["kerger"][-1] | changes
    assert _failed(checks_summary(BENCHMARK, ns.kerger_checks(row))) == {failed: "unexplained"}


def test_a_bore_that_forms_makes_the_explanations_stale_or_moved() -> None:
    row = _recorded()["kerger"][0]
    row["fronts"]["2"]["model_m"] = row["fronts"]["2"]["exact_m"] + 0.2
    row["plateau_err_rel"] = 0.5
    block = checks_summary(BENCHMARK, ns.kerger_checks(row))
    by_id = {r["id"]: r for r in block["checks"]}
    assert by_id["kerger-slot-dx0.5/front_at_2s_m"]["stale_explanation"]
    assert by_id["kerger-slot-dx0.5/plateau_err_rel"]["state"] == "moved"
    assert by_id["kerger-slot-dx0.5/hammer_err_rel"]["state"] == "explained"


def test_without_the_inputs_the_networks_are_listed_as_not_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def require_nothing(key: str, *relative: str) -> Path:
        return require(key, *relative, root=tmp_path / "external")

    monkeypatch.setattr(ns, "require", require_nothing)
    part, items = ns.part_qa(tmp_path, 1, ns.QA_CASES, None)
    assert part["cases"] == [] and "passed" not in part
    assert [item.id for item in items] == [f"qa-{case}/run" for case in ns.QA_CASES]
    assert all(isinstance(item, NotChecked) and "swmm-qa" in item.reason for item in items)
    # the QA part alone then has nothing to judge: no verdict, exit code 2
    assert ns.main(["--parts", "qa", "--output-dir", str(tmp_path / "out")]) == 2
    assert "no check was made" in capsys.readouterr().err
    assert "checks" not in json.loads((tmp_path / "out" / "summary.json").read_text())
