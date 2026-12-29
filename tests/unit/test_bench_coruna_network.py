# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pytest.approx is loosely typed in pytest 9.0.2; see test_bench_gates.py.
"""Tests for the A Coruña street with its drainage network.

No GPU and no solver run: the asset's sewer, the merged inlet cells, the node and conduit
rows, the roof reconstruction, the lateral inflow, and the checks built from the recorded
series of the last validation run. The run is bench/coruna_network.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from inundation.bench import coruna
from inundation.bench import coruna_network as cn
from inundation.bench.common import Check, Context, checks_summary
from inundation.bench.coruna_network import BENCHMARK

if TYPE_CHECKING:
    from numpy.typing import NDArray


def _assets() -> tuple[coruna.Assets, coruna.Assets]:
    return coruna.load_assets(coruna.DEFAULT_ASSET), coruna.load_assets(cn.DEFAULT_ASSET)


def test_each_inlet_becomes_one_cell_that_meets_its_neighbours() -> None:
    assets, _ = _assets()
    mesh = coruna.build_mesh(assets, "network")
    verts, faces, beds = cn.network_mesh(mesh)
    # 40 cells of each 0.5 m by 0.2 m grating become one
    assert len(faces) == mesh.keep.sum() - 4 * 39
    inlets = faces[-4:]
    # every 5 cm vertex of its outline: 2 * (10 + 4)
    assert [len(f) for f in inlets] == [28] * 4
    for face, box in zip(inlets, assets["inlet_boxes"], strict=True):
        x, y = verts[face, 0], verts[face, 1]
        area = 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
        assert np.isclose(area, 0.1)  # counter-clockwise, the grating's area
        assert box[0] - 0.05 < x.mean() < box[2] + 0.05
    # an inlet's bed is the mean of its DEM pixels, within the street's range
    assert beds.size == len(faces)
    assert float(beds[-4:].min()) > float(beds.min())


def test_the_sewer_is_the_dataset_s() -> None:
    assets, net = _assets()
    mesh = coruna.build_mesh(assets, "network")
    nodes, conduits = cn.network_rows(net, mesh)
    by_name = dict(zip([str(n) for n in net["node_name"]], nodes, strict=True))
    # Table 3 of the facility's description
    assert by_name["MH_1"]["invert"] == 1.596
    assert by_name["OUT"]["kind"] == "outfall"
    inlets = [n for n in nodes if "inlet_perimeter_m" in n]
    assert len(inlets) == 4
    assert all(n["inlet_perimeter_m"] == 0.9 and n["inlet_area_m2"] == 0.1 for n in inlets)
    # manhole k sits on inlet k's cell
    for k, box in enumerate(assets["inlet_boxes"]):
        node = by_name[f"MH_{k + 1}"]
        assert box[0] < node["x"] < box[2]
        assert box[1] < node["y"] < box[3]
    assert len(conduits) == 6
    assert sorted({c["diameter_m"] for c in conduits}) == [0.194, 0.24]
    assert {c["manning_n"] for c in conduits} == {0.005}
    assert sum(c["offset_out"] for c in conduits) == 0.082


def test_roofs_hold_their_plateau_through_the_rain_then_fall() -> None:
    _, net = _assets()
    times, roofs = cn.roof_inflow(net, "T03")
    measured = net["T03_roofs"]
    early = times < cn.ROOF_CUT_S
    np.testing.assert_array_equal(roofs[early], np.clip(np.nan_to_num(measured[early]), 0, None))
    plateau = coruna.window_mean(times, roofs, *cn.ROOF_PLATEAU_S)
    steady = coruna.window_mean(times, roofs, *coruna.STEADY_WINDOW_S)
    # through the rain the roofs stay at their plateau (the record itself falls to zero)
    np.testing.assert_allclose(steady, plateau, rtol=0.03)
    assert float(np.nanmean(measured[(times >= 300.0) & (times < 350.0)])) < 0.1 * plateau.min()
    # and drain within a minute of the rain's end
    after = coruna.window_mean(times, roofs, coruna.RAIN_OFF_S + 60.0, coruna.T_END_S)
    assert (after < 0.05 * plateau).all()


def test_lateral_inflow_is_roofs_and_covers() -> None:
    assets, net = _assets()
    names = [str(n) for n in net["node_name"]]
    phases, lateral = cn.schedule(assets, net, "T02", "network", names)
    balance, lateral_b = cn.schedule(assets, net, "T02", "balance", names)
    k = 64  # 320 s, steady rain
    covers = -sum(s.discharge_m3s for s in phases[k].sources)
    assert np.isclose(float(lateral[k].sum() - lateral_b[k].sum()), covers, rtol=1e-6)
    assert not balance[k].sources
    # roofs: 1 to MH1, 2 to MH4, 3 to MH3, 4 to MH2; no inflow at the heads or the outfall
    for name in ("PI_1", "PI_2", "OUT"):
        assert (lateral[:, names.index(name)] == 0.0).all()
    _, roofs = cn.roof_inflow(net, "T02")
    roof_mean = coruna.window_mean(net["T02_time"], roofs, 320.0, 325.0)
    assert np.isclose(lateral_b[k, names.index("MH_4")], roof_mean[1], rtol=1e-6)
    # before the rain only sensor noise flows in (clipped at zero), after the records'
    # first 10 s of start-up transient
    assert float(lateral[2:20].sum(axis=1).max()) < 0.02 * float(lateral[k].sum())


@dataclass(frozen=True)
class _Readout:
    value: float

    def totals(self) -> NDArray[np.float64]:
        return np.full(5, self.value)


def test_snapshot_readouts_skip_the_bound_reads_and_the_last_one() -> None:
    # phase 1: bound read, snapshots 0, 1, 2; phase 2: bound read at 2, snapshots 2, 3;
    # then the workflow's final read
    reads = [_Readout(v) for v in (0.0, 0.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0)]
    totals = np.array([np.full(5, v) for v in (0.0, 1.0, 2.0, 2.0, 3.0)])
    picked = cn.snapshot_readouts(cast("list[Any]", reads), totals)
    assert [cast("_Readout", r).value for r in picked] == [0.0, 1.0, 2.0, 2.0, 3.0]
    with pytest.raises(RuntimeError):
        cn.snapshot_readouts(cast("list[Any]", reads[:3]), totals)


# ── Checks ───────────────────────────────────────────────────────────────────

# The series of the three network runs of the validation run of 2026-12-28
# (.tmp/validate/coruna_network), as float32, with each run's rain volume and balance
# residual.
RECORDED = Path(__file__).parent / "assets" / "coruna_network_recorded.npz"


def _recorded_run(test: str, **changes: Any) -> dict[str, Any]:
    prefix = f"{test}_network_"
    with np.load(RECORDED) as npz:
        data = {
            k.removeprefix(prefix): npz[k].astype(np.float64)
            for k in npz.files
            if k.startswith(prefix)
        }
    rain_volume, residual = data["scalars"]
    run: dict[str, Any] = {
        "test": test,
        "variant": "network",
        "times_s": data["times_s"],
        "depth_m": data["depth_m"],
        "inlet_depth_m": data["inlet_depth_m"],
        "flows_m3s": {k.removeprefix("q_"): v for k, v in data.items() if k.startswith("q_")},
        "rain_volume_m3": float(rain_volume),
        "rain_on_street_m3s": float(rain_volume) / (coruna.RAIN_OFF_S - coruna.RAIN_ON_S),
        "balance_residual_m3": float(residual),
        "tally_ok": True,
        "finite": True,
        "h_min_m": 0.0,
    }
    return run | changes


def _block(runs: list[dict[str, Any]], repeats: int = 1) -> dict[str, Any]:
    assets, net = _assets()
    items = [
        item
        for run in runs
        for item in cn.run_checks(
            assets, net, run, repeats=repeats, repeats_identical=True if repeats > 1 else None
        )
    ]
    return checks_summary(BENCHMARK, items)


def _failed(block: dict[str, Any]) -> dict[str, str]:
    return {row["id"]: row["state"] for row in block["checks"] if not row["passed"]}


def test_the_recorded_network_runs_fail_on_their_explained_checks() -> None:
    block = _block([_recorded_run(test) for test in cn.TESTS])
    assert block["passed"] is False
    assert _failed(block) == {
        "T01-network/health/volume_balance": "explained",
        "T01-network/inlet3/rise_time_s": "explained",
        "T01-network/inlet4/share": "explained",
        "T01-network/grate/flow_ratio": "explained",
        "T01-network/outfall/rise_time_s": "explained",
        "T01-network/outfall/fall_time_s": "explained",
        "T02-network/health/volume_balance": "explained",
        "T02-network/inlet4/share": "explained",
        "T02-network/grate/flow_ratio": "explained",
        "T02-network/outfall/rise_time_s": "explained",
        "T02-network/outfall/fall_time_s": "explained",
        "T03-network/health/volume_balance": "explained",
        "T03-network/inlet4/share": "explained",
        "T03-network/grate/flow_ratio": "explained",
        "T03-network/outfall/fall_time_s": "explained",
    }
    counts = block["counts"]
    # per run: 4 inlets x (rise, fall, share), inlet total, grate, 4 on the outfall, and
    # finite, depth, balance, tally
    assert (counts["checks"], counts["failed"], counts["stale"]) == (3 * 22, 15, 0)
    # per run: 3 on the gauges and 4 weir coefficients; one run, so no repeat check
    assert (counts["context"], counts["not_checked"]) == (3 * 7, 3)
    by_id = {row["id"]: row for row in block["checks"]}
    rise = by_id["T01-network/outfall/rise_time_s"]
    assert (rise["value"], rise["low"], rise["high"], rise["reference"]) == (202, 214, 244, 229)
    steady = by_id["T01-network/outfall/steady_flow_ratio"]
    assert steady["passed"] and steady["value"] == pytest.approx(1.012, abs=1e-3)
    assert steady["high"] - 1.0 == pytest.approx(0.0356 + 0.05, abs=1e-4)
    total = by_id["T03-network/inlets/total_flow_ratio"]
    assert total["passed"] and total["value"] == pytest.approx(1.045, abs=1e-3)
    assert all("effort 61" in row["basis"] for row in block["checks"] if row["kind"] != "health")
    for row in block["checks"]:
        if row["explanation"] is not None:
            assert row["explanation"]["documented_in"].startswith("docs/implementation/61-")


def test_the_balance_run_is_health_checked_and_its_comparisons_are_context() -> None:
    assets, net = _assets()
    run = _recorded_run("T01", variant="balance", balance_residual_m3=2.4e-10)
    items = cn.run_checks(assets, net, run, repeats=1, repeats_identical=None)
    checks = [i for i in items if isinstance(i, Check)]
    assert {c.kind for c in checks} == {"health"}
    assert all(c.passed for c in checks)
    shown = [i for i in items if isinstance(i, Context) and "/gauges/" not in i.id]
    assert len(shown) == 9
    assert all("no manhole-cover sinks" in i.reason for i in shown)
    # the balance must close in this variant: nothing explains a residual here
    open_run = _recorded_run("T01", variant="balance")
    assert _failed(_block([open_run])) == {"T01-balance/health/volume_balance": "unexplained"}


@pytest.mark.parametrize(
    ("changes", "failed"),
    [
        ({"finite": False}, "T02-network/health/finite"),
        ({"h_min_m": -1e-7}, "T02-network/health/min_depth_m"),
        ({"tally_ok": False}, "T02-network/health/network_tally"),
    ],
)
def test_each_health_failure_reaches_the_verdict(changes: dict[str, Any], failed: str) -> None:
    assert _failed(_block([_recorded_run("T02", **changes)]))[failed] == "unexplained"


def test_a_residual_that_moved_shows_as_moved_and_lost_water_has_no_explanation() -> None:
    moved = _block([_recorded_run("T01", balance_residual_m3=0.0080)])
    assert _failed(moved)["T01-network/health/volume_balance"] == "moved"
    closed = _block([_recorded_run("T01", balance_residual_m3=0.0)], repeats=2)
    assert "T01-network/health/volume_balance" not in _failed(closed)
    assert closed["counts"]["stale"] == 1
    assert closed["counts"]["not_checked"] == 0


def test_every_explanation_names_a_test_the_harness_runs() -> None:
    assert set(cn.SINK_RESIDUAL_M3) == set(cn.TESTS)
    for test, inlet in (*cn.EXPLAINED_RISE, *cn.EXPLAINED_SHARE):
        assert test in cn.TESTS and 1 <= inlet <= 4
    assert set(cn.EXPLAINED_GRATE) <= set(cn.TESTS)
    assert {test for test, _ in cn.EXPLAINED_OUTFALL} <= set(cn.TESTS)
