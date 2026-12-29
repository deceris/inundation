# pyright: reportUnknownMemberType=false
"""SWASHES reference layer and the harness's check list (CPU only).

The reference tests need the ``swashes`` extra: they check the binary is called as the
harness assumes and its output lands on the mesh's cell centres in mesh order. The
check list is built from recorded values and needs neither the binary nor a GPU. The
run itself is ``inundation/bench/swashes.py``.
"""

from __future__ import annotations

import importlib.metadata
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from inundation.bench.common import Check, Context, NotChecked, build_channel_mesh, checks_summary
from inundation.bench.swashes import (
    BENCHMARK,
    CASES,
    EXPLAINED,
    Case,
    case_checks,
    parse_swashes,
    reference,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray


def _has_swashes() -> bool:
    try:
        importlib.metadata.distribution("swashes")
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


needs_swashes = pytest.mark.skipif(not _has_swashes(), reason="needs the swashes extra")

G = 9.81


def _case(name: str) -> Case:
    return next(c for c in CASES if c.name == name)


def _centroids(case: Case) -> NDArray[np.float32]:
    verts, quads = build_channel_mesh(case.nx, case.ny, case.length_m, case.width_m)
    return verts[quads].mean(axis=1)


@needs_swashes
def test_parse_reads_rows_and_time() -> None:
    text = "# Time value: 1.5 seconds\n# header\n 1 2 3\n\n 4 5 6\n"
    rows, t = parse_swashes(text)
    assert t == 1.5
    assert rows.tolist() == [[1, 2, 3], [4, 5, 6]]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
@needs_swashes
def test_reference_sits_on_mesh_cell_centres(case: Case) -> None:
    ref = reference(case)
    c = _centroids(case)
    assert ref.h.shape == (case.nx * case.ny,)
    assert np.allclose(ref.x, c[:, 0], atol=1e-4 * case.length_m)
    assert (ref.h >= 0.0).all()


@needs_swashes
def test_2d_reference_matches_its_own_bed_formula() -> None:
    # z = h0 (r^2 / a^2 - 1), h0 = 0.1, a = 1, centred on (2, 2): checks the
    # x-outer -> y-outer transpose, which a symmetric field would not catch.
    case = _case("thacker_2d_planar")
    ref = reference(case)
    c = _centroids(case)
    r2 = (c[:, 0] - 2.0) ** 2 + (c[:, 1] - 2.0) ** 2
    assert np.allclose(ref.z, 0.1 * (r2 - 1.0), atol=1e-5)
    # At whole periods the planar surface is at its x-extreme: u = 0, v != 0.
    assert np.allclose(ref.hu, 0.0, atol=1e-6) and np.abs(ref.hv).max() > 0.05


@pytest.mark.parametrize("name", ["bump_subcritical", "bump_transcritical", "bump_shock"])
@needs_swashes
def test_bump_reference_carries_the_inflow_discharge(name: str) -> None:
    case = _case(name)
    assert case.west is not None
    ref = reference(case)
    assert np.allclose(ref.hu, case.west[1], rtol=1e-5)


@needs_swashes
def test_transcritical_bump_turns_supercritical_at_the_crest() -> None:
    ref = reference(_case("bump_transcritical"))
    froude = (ref.hu / ref.h) / np.sqrt(G * ref.h)
    upstream, downstream = ref.x < 9.0, ref.x > 11.0
    assert (froude[upstream] < 1.0).all()
    assert (froude[downstream] > 1.0).all()  # why the east edge is a free outflow


@pytest.mark.parametrize("name", ["macdonald_rain_subcritical", "macdonald_rain_supercritical"])
@needs_swashes
def test_rain_reference_gains_the_case_rain_along_the_channel(name: str) -> None:
    # Steady flow under rain: dq/dx is the rain rate, and q at the inlet is the
    # discharge the harness imposes.
    case = _case(name)
    assert case.west is not None
    ref = reference(case)
    row = slice(0, case.nx)
    slope = np.diff(ref.hu[row]) / np.diff(ref.x[row])
    assert np.allclose(slope, case.rain_m_per_s, rtol=1e-3)
    inlet_q = ref.hu[0] - case.rain_m_per_s * ref.x[0]
    assert inlet_q == pytest.approx(case.west[1], rel=1e-4)


# ── The check list, from the run of 2026-12-28 (first order, one run per case) ──
# depth L1, largest depth difference [m], discharge error, mass error. The discharge
# left in the two Thacker cases was not recorded then (the harness wrote 0); 0.01
# stands in for it.
RECORDED: dict[str, tuple[float, float, float | None, float]] = {
    "bump_subcritical": (0.000737, 0.01214, 0.0005357, 2.789e-08),
    "bump_transcritical": (0.003858, 0.0109, 0.0005561, 3.211e-09),
    "bump_shock": (0.004873, 0.09954, 0.003423, 1.893e-08),
    "lake_emerged_bump": (1.68e-08, 8.941e-09, 5.881e-09, 1.4e-08),
    "macdonald_long_subcritical": (0.006112, 0.1033, 0.004819, 1.949e-09),
    "macdonald_short_shock": (0.003037, 0.04121, 0.0028, 4.492e-08),
    "macdonald_rain_subcritical": (0.00333, 0.01622, 0.00615, 1.796e-08),
    "macdonald_rain_supercritical": (0.06727, 0.216, 0.001001, 1.037e-08),
    "thacker_1d": (0.03546, 0.02397, None, 1.596e-08),
    "thacker_2d_planar": (0.2347, 0.02616, None, 4.949e-09),
}


def _row(case: Case, **changes: Any) -> dict[str, Any]:
    depth, depth_max, q, mass = RECORDED[case.name]
    row: dict[str, Any] = {
        "case": case.name,
        "solver_impl": "gpu_resident_batch",
        "depth_l1_rel": depth,
        "depth_max_abs_m": depth_max,
        "q_l1_rel": q,
        "mass_err_rel": mass,
        "q_left_max_m2s": 0.01 if q is None else None,
        "volume_injected_m3": 12000.0 if case.rain_m_per_s > 0.0 else 0.0,
        "finite": True,
        "min_depth_m": 0.0,
    }
    return row | changes


def _block(scheme: str = "fv1_heun", /, **changes: dict[str, Any]) -> dict[str, Any]:
    items = [
        item
        for case in CASES
        for item in case_checks(case, _row(case, **changes.get(case.name, {})), scheme=scheme)
    ]
    return checks_summary(BENCHMARK, items)


def _failed(block: dict[str, Any]) -> dict[str, str]:
    return {row["id"]: row["state"] for row in block["checks"] if not row["passed"]}


def test_the_recorded_run_fails_one_depth_check_and_it_is_explained() -> None:
    block = _block()
    counts = block["counts"]
    # Ten cases: finite, depth and mass each; no injected volume in the eight without
    # rain; the depth error each; the discharge of the eight that have one.
    assert counts["checks"] == 10 * 3 + 8 + 10 + 8
    assert _failed(block) == {"macdonald_rain_supercritical/depth_l1_rel": "explained"}
    assert (counts["explained"], counts["moved"], counts["unexplained"]) == (1, 0, 0)
    assert counts["stale"] == 0
    assert block["passed"] is False
    # The largest depth difference of each case, and the discharge left in Thacker's two.
    assert counts["context"] == 10 + 2
    assert counts["not_checked"] == 10


def test_the_case_that_was_report_only_is_judged_on_everything() -> None:
    by_id = {row["id"]: row for row in _block()["checks"]}
    run = "macdonald_rain_supercritical"
    assert by_id[f"{run}/q_l1_rel"]["passed"] and by_id[f"{run}/q_l1_rel"]["high"] == 0.015
    assert by_id[f"{run}/health/volume_balance"]["passed"]
    assert by_id[f"{run}/health/volume_balance"]["high"] == 5e-4
    broken = _block(macdonald_rain_supercritical={"finite": False, "mass_err_rel": 1e-3})
    assert _failed(broken) == {
        f"{run}/health/finite": "unexplained",
        f"{run}/health/volume_balance": "unexplained",
        f"{run}/depth_l1_rel": "explained",
    }


def test_the_explained_depth_error_moves_and_goes_stale() -> None:
    assert set(EXPLAINED) == {("macdonald_rain_supercritical", "depth_l1_rel", "fv1_heun")}
    run = "macdonald_rain_supercritical/depth_l1_rel"
    assert _failed(_block(macdonald_rain_supercritical={"depth_l1_rel": 0.09}))[run] == "moved"
    fixed = _block(macdonald_rain_supercritical={"depth_l1_rel": 0.004})
    assert (fixed["passed"], fixed["counts"]["stale"]) == (True, 1)
    second = _block("muscl_heun")
    assert _failed(second) == {
        f"macdonald_rain_supercritical-muscl_heun/{run.split('/')[1]}": "unexplained"
    }


def test_thackers_discharge_is_context_and_no_longer_a_check_that_cannot_fail() -> None:
    block = _block()
    ids = {row["id"] for row in block["checks"]}
    for name in ("thacker_1d", "thacker_2d_planar"):
        assert f"{name}/q_l1_rel" not in ids
        (shown,) = [row for row in block["context"] if row["id"] == f"{name}/q_left_max_m2s"]
        assert shown["value"] == 0.01
        assert "could not fail" in shown["reason"]


@pytest.mark.parametrize(
    ("case", "change", "failed"),
    [
        ("bump_subcritical", {"depth_l1_rel": 3e-3}, "depth_l1_rel"),
        ("bump_shock", {"q_l1_rel": 2e-2}, "q_l1_rel"),
        ("lake_emerged_bump", {"q_l1_rel": 2e-5}, "q_max_abs_m2s"),
        ("lake_emerged_bump", {"depth_l1_rel": 2e-5}, "depth_l1_rel"),
        ("thacker_2d_planar", {"depth_l1_rel": 0.36}, "depth_l1_rel"),
        ("thacker_1d", {"mass_err_rel": 2e-5}, "health/volume_balance"),
        ("macdonald_long_subcritical", {"mass_err_rel": 6e-4}, "health/volume_balance"),
        ("macdonald_short_shock", {"volume_injected_m3": 1.0}, "health/volume_injected_m3"),
        ("bump_transcritical", {"min_depth_m": -1e-6}, "health/min_depth_m"),
        ("macdonald_rain_subcritical", {"depth_l1_rel": float("nan")}, "depth_l1_rel"),
    ],
)
def test_each_limit_fails_the_benchmark(case: str, change: dict[str, Any], failed: str) -> None:
    failures = _failed(_block(**{case: change}))
    assert failures.pop("macdonald_rain_supercritical/depth_l1_rel") == "explained"
    assert failures == {f"{case}/{failed}": "unexplained"}


def test_a_case_with_rain_is_not_checked_on_injected_volume() -> None:
    ids = {row["id"] for row in _block()["checks"]}
    assert "macdonald_rain_subcritical/health/volume_injected_m3" not in ids
    assert "macdonald_long_subcritical/health/volume_injected_m3" in ids


def test_repeats_are_judged_on_the_resident_backend_only() -> None:
    case = CASES[0]
    items = case_checks(case, _row(case), repeats=2, repeats_identical=False)
    (repeat,) = [i for i in items if i.id == "bump_subcritical/health/repeats"]
    assert isinstance(repeat, Check)
    assert repeat.passed is False
    baseline = case_checks(case, _row(case, solver_impl="baseline"), repeats=2)
    (repeat,) = [i for i in baseline if i.id.endswith("/health/repeats")]
    assert isinstance(repeat, NotChecked)
    assert repeat.id == "bump_subcritical-baseline/health/repeats"
    assert "float atomics" in repeat.reason
    assert not any(isinstance(i, Context) and not i.reason for i in baseline)
