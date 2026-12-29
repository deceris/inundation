# pyright: reportPrivateUsage=false

from __future__ import annotations

import ast
import importlib
import json
import os
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest

from inundation.bench import common, external_data, report
from inundation.bench.report import (
    DEFAULT_TIERS,
    NO_GPU_PATH,
    PYTEST_LEVELS,
    SUITES,
    TIERS,
    Expected,
    Invocation,
    Lanes,
    RunOptions,
    RunRecord,
    Schedule,
    SuiteResult,
    SuiteSpec,
    Task,
    _local_now,
    absent_datasets,
    checks_block,
    classify_suite,
    expected_durations,
    list_text,
    load_suite,
    main,
    parse_until,
    plan_runs,
    plan_text,
    pytest_command,
    read_invocations,
    render_html,
    render_results,
    run_lanes,
    select,
    split_lanes,
    suite_command,
    write_invocation,
)
from inundation.bench.report_view import _suite_section  # pyright: ignore[reportPrivateUsage]

from ._fixtures import (
    COLLECTED_IDS,
    SLOW_IDS,
    mark_gpu_tests,
    requires_vulkan,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

BY_NAME = {spec.name: spec for spec in SUITES}


@pytest.fixture(autouse=True)
def _every_dataset_on_disk(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:  # pyright: ignore[reportUnusedFunction]
    """The runner's tests stub the harnesses, so they pass on a machine without datasets."""
    if "real_datasets" not in request.fixturenames:

        def none_missing(_chosen: Sequence[SuiteSpec]) -> dict[str, list[str]]:
            return {}

        monkeypatch.setattr(report, "missing_datasets", none_missing)


@pytest.fixture
def real_datasets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty dataset folder, looked at for real."""
    root = tmp_path / "_external"
    root.mkdir()
    monkeypatch.setattr(external_data, "EXTERNAL_ROOT", root)
    return root


def _put_dataset(root: Path, key: str) -> None:
    for f in external_data.load_manifest()[key].files:
        path = root / key / f.name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as out:
            out.truncate(f.size)


TIER_OF = {
    "dambreak": "analytical",
    "radial_dambreak": "analytical",
    "parabolic_bowl": "analytical",
    "exact_solutions": "analytical",
    "open_boundary": "analytical",
    "swashes": "analytical",
    "rain_runoff": "analytical",
    "disconnected_water_body": "synthetic",
    "floodplain_depressions": "synthetic",
    "momentum_obstruction": "synthetic",
    "flood_propagation": "synthetic",
    "valley_flooding": "synthetic",
    "urban_rain_source": "synthetic",
    "urban_surcharge": "synthetic",
    "river_floodplain": "synthetic",
    "network_stress": "synthetic",
    "dambreak_building": "lab",
    "coruna": "lab",
    "coruna_network": "lab",
    "liege": "lab",
    "merewether": "field",
    "malpasset": "field",
}


def _record(name: str, **changes: Any) -> RunRecord:
    spec = BY_NAME[name]
    base: dict[str, Any] = {
        "name": name,
        "kind": "suite",
        "tier": spec.tier,
        "depth": "standard",
        "argv": ["python", "-m", spec.module],
        "started_utc": "2026-12-28T10:00:00Z",
        "git_sha": "a" * 40,
        "git_dirty": False,
        "platform": "test-platform",
        "python": "3.12.0",
        "status": "PASS",
        "exit_code": 0,
        "wall_s": 12.5,
        "skip_reason": None,
        "datasets": None,
    }
    return RunRecord(**{**base, **changes})


def _write_run(root: Path, name: str, *, summary: object = None, **changes: Any) -> None:
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    _record(name, **changes).write(folder)
    (folder / "run.log").write_text(f"log of {name}\n", encoding="utf-8")
    if summary is not None:
        (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


def _stub_execute(
    monkeypatch: pytest.MonkeyPatch,
    outcome: Callable[[Sequence[str], Path], int],
) -> list[list[str]]:
    """Replace the subprocess call; ``outcome(cmd, folder)`` plays the harness."""
    calls: list[list[str]] = []

    def fake(
        cmd: Sequence[str], log_path: Path, cwd: Path | None, lanes: Lanes, *, needs_gpu: bool
    ) -> int:
        del cwd, lanes, needs_gpu
        calls.append(list(cmd))
        log_path.write_text("stub log\n", encoding="utf-8")
        return outcome(cmd, log_path.parent)

    monkeypatch.setattr(report, "_execute", fake)
    return calls


def _passing(_cmd: Sequence[str], folder: Path) -> int:
    (folder / "summary.json").write_text(
        json.dumps({"correctness": [{"case": "a", "passed": True}]}), encoding="utf-8"
    )
    return 0


# ── Registry and tiers ───────────────────────────────────────────────────────


def test_the_wetting_and_drying_case_is_a_gate() -> None:
    assert "parabolic_bowl" in BY_NAME


def test_open_boundaries_are_a_gate() -> None:
    assert "open_boundary" in BY_NAME


def test_the_ea_test8_suites_are_registered() -> None:
    assert {"rain_runoff", "coruna_network", "urban_rain_source", "urban_surcharge"} <= set(BY_NAME)


def test_the_network_stress_suite_is_registered() -> None:
    assert "network_stress" in BY_NAME


def test_every_suite_has_its_tier() -> None:
    assert {spec.name: spec.tier for spec in SUITES} == TIER_OF
    assert set(TIER_OF.values()) == set(TIERS)


# ── Selection ────────────────────────────────────────────────────────────────


def _names(tiers: str | None, suites: str | None, **kwargs: bool) -> tuple[list[str], list[str]]:
    levels, chosen = select(tiers, suites, **kwargs)
    return [level.name for level in levels], [spec.name for spec in chosen]


def test_with_no_selection_every_tier_runs_and_smoke_stands_in_for_unit() -> None:
    assert DEFAULT_TIERS == ("smoke", *TIERS)
    assert _names(None, None) == (["smoke"], [spec.name for spec in SUITES])


def test_tiers_and_suites_select_their_union() -> None:
    assert _names("field", None) == ([], ["merewether", "malpasset"])
    assert _names(None, "liege") == ([], ["liege"])
    assert _names("field,smoke", "liege") == (["smoke"], ["liege", "merewether", "malpasset"])


def test_unit_covers_smoke_and_all_is_every_tier_with_unit() -> None:
    assert _names("smoke,unit", None) == (["unit"], [])
    assert _names("all", None) == (["unit"], [spec.name for spec in SUITES])


def test_skip_unit_tests_still_drops_the_pytest_levels() -> None:
    assert _names(None, None, skip_unit_tests=True) == ([], [spec.name for spec in SUITES])
    assert _names("unit,field", None, skip_unit_tests=True) == ([], ["merewether", "malpasset"])


def test_an_unknown_tier_or_suite_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(ValueError, match="unknown tier"):
        select("analytic", None)
    with pytest.raises(ValueError, match="unknown suite"):
        select(None, "dambrek")
    assert main(["--suites", "dambrek", "--list"]) == 2
    assert "unknown suite" in capsys.readouterr().out


# ── Commands per depth ───────────────────────────────────────────────────────


def _args(spec: SuiteSpec, **options: Any) -> list[str]:
    cmd = suite_command(spec, Path("out") / spec.name, RunOptions(**options))
    assert cmd[1:5] == ["-m", spec.module, "--output-dir", f"out/{spec.name}"]
    return cmd[5:]


def _has(args: list[str], *run: str) -> bool:
    return any(tuple(args[i : i + len(run)]) == run for i in range(len(args)))


@pytest.mark.parametrize("spec", SUITES, ids=lambda spec: spec.name)
def test_standard_depth_runs_each_case_once_and_draws_everything(spec: SuiteSpec) -> None:
    args = _args(spec, depth="standard")
    assert _has(args, "--repeats", "1") and _has(args, "--warmup", "0")
    assert _has(args, "--flux", "hllc")
    # The depth says which simulations run, not what is drawn from them.
    assert _has(args, *spec.gif_args)
    without = _args(spec, depth="standard", gif=False)
    assert "--gif" not in without and "--gif-2d" not in without
    assert _has(args, *spec.standard_args)
    assert spec.compares_orders or _has(args, "--scheme", "fv1_heun")


@pytest.mark.parametrize("spec", SUITES, ids=lambda spec: spec.name)
def test_full_depth_repeats_warms_up_and_animates(spec: SuiteSpec) -> None:
    args = _args(spec, depth="full")
    assert _has(args, "--repeats", "2") and _has(args, "--warmup", "1")
    assert _has(args, *spec.gif_args) and _has(args, *spec.full_args)
    # A suite kept to its gated cases at standard depth runs all of them at full depth.
    assert not spec.standard_args or not _has(args, *spec.standard_args)


def test_the_suites_with_their_own_depth_arguments() -> None:
    with_args = {s.name for s in SUITES if s.standard_args or s.full_args}
    assert with_args == {"coruna", "rain_runoff", "river_floodplain", "liege"}
    assert _args(BY_NAME["liege"]) == [
        *("--repeats", "1", "--warmup", "0", "--flux", "hllc"),
        *("--first-measurements-only", "--scheme", "fv1_heun"),
    ]
    assert "--first-measurements-only" not in _args(BY_NAME["liege"], depth="full")
    assert _args(BY_NAME["coruna"]) == [
        *("--repeats", "1", "--warmup", "0", "--flux", "hllc"),
        *("--variants", "free", "--manning", "0.016"),
        *("--scheme", "fv1_heun"),
    ]
    assert _args(BY_NAME["river_floodplain"])[:3] == ["--gif", "--repeats", "1"]
    assert _args(BY_NAME["rain_runoff"]) == [
        *("--repeats", "1", "--warmup", "0", "--flux", "hllc"),
        *("--cases", "plane_s1_i50,plane_s1_i100,plane_s1_i200"),
    ]
    assert _args(BY_NAME["river_floodplain"], depth="full") == [
        *("--gif", "--repeats", "2", "--warmup", "1", "--flux", "hllc"),
        *("--dx", "20,10", "--schemes", "fv1_heun,muscl_heun"),
    ]


def test_the_standard_arguments_name_exactly_the_gated_cases() -> None:
    from inundation.bench import coruna, liege, rain_runoff, river_floodplain

    # liege: one run per measured condition, by the harness's own option.
    data = liege.load_data()
    parsed = liege.build_parser().parse_args(list(BY_NAME["liege"].standard_args))
    jobs = liege._jobs(parsed, data)
    assert len(jobs) == 22
    assert not any(liege.is_later_measurement(data["runs"][j.layout][j.index]) for j in jobs)
    assert len(liege._jobs(liege.build_parser().parse_args([]), data)) == 42
    rain = BY_NAME["rain_runoff"].standard_args
    assert rain[1].split(",") == [c.name for c in rain_runoff.PLANE_CASES if c.gated]
    # coruna: the runs judged against the laboratory, in all six tests.
    variants, manning = BY_NAME["coruna"].standard_args[1::2]
    assert "--tests" not in BY_NAME["coruna"].standard_args
    assert variants == coruna.JUDGED_VARIANT
    assert float(manning) == coruna.MANNING_N
    # The three runs the EA Test 7 figures use.
    labels = [
        s.label for s in river_floodplain.run_specs([20.0, 10.0], ["fv1_heun", "muscl_heun"], 300.0)
    ]
    assert len(labels) == 3 and len(set(labels)) == 3


def test_explicit_repeats_and_warmup_override_the_depth_and_no_gif_drops_the_animations() -> None:
    spec = BY_NAME["dambreak"]
    args = _args(spec, depth="standard", repeats=3, warmup=2, gif=True)
    assert _has(args, "--repeats", "3") and _has(args, "--warmup", "2") and "--gif" in args
    args = _args(spec, depth="full", repeats=1, gif=False)
    assert _has(args, "--repeats", "1") and _has(args, "--warmup", "1") and "--gif" not in args


def test_a_chosen_scheme_replaces_the_schemes_of_the_depth() -> None:
    args = _args(BY_NAME["river_floodplain"], depth="full", scheme="muscl_hancock", cfl=0.4)
    assert _has(args, "--cfl", "0.4")
    # argparse keeps the last --schemes.
    assert args[-2:] == ["--schemes", "fv1_heun,muscl_hancock"]
    assert _args(BY_NAME["coruna"], scheme="muscl_heun")[-2:] == ["--scheme", "muscl_heun"]


@pytest.mark.parametrize("depth", ["standard", "full"])
@pytest.mark.parametrize("spec", SUITES, ids=lambda spec: spec.name)
def test_every_suite_accepts_the_arguments_the_report_passes(
    spec: SuiteSpec, depth: str, tmp_path: Path
) -> None:
    options = RunOptions(depth=depth, cfl=0.5, scheme="muscl_heun", flux="hll")
    command = suite_command(spec, tmp_path / spec.name, options)
    assert "--flux" in command
    assert ("--schemes" if spec.compares_orders else "--scheme") in command
    # argparse names every unknown argument and exits before any suite starts.
    done = subprocess.run(  # noqa: S603
        [*command, "--not-an-argument"], capture_output=True, text=True, check=False
    )
    assert done.returncode == 2
    assert "unrecognized arguments: --not-an-argument" in done.stderr


def test_the_pytest_levels() -> None:
    smoke, unit = PYTEST_LEVELS
    assert (smoke.name, unit.name) == ("smoke", "unit")
    assert pytest_command(smoke)[-2:] == ["-m", "not gpu"]
    assert "-m" not in pytest_command(unit)[3:]


# ── Status ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", ["urban_rain_source", "urban_surcharge"])
def test_a_suite_without_its_external_data_is_skipped_not_failed(
    name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from inundation.bench import external_data, urban_rain_source

    # Both harnesses look their dataset up through urban_rain_source.require.
    def absent(key: str, *relative: str) -> Path:
        return external_data.require(key, *relative, root=tmp_path / "_external")

    monkeypatch.setattr(urban_rain_source, "require", absent)
    module = importlib.import_module(f"inundation.bench.{name}")
    code = module.main(["--output-dir", str(tmp_path / "out"), "--repeats", "1", "--warmup", "0"])
    captured = capsys.readouterr()

    assert code != 0
    assert not (tmp_path / "out" / "summary.json").exists()
    status, reason = classify_suite(code, False, captured.out + captured.err)
    assert status == "SKIP"
    assert reason is not None and "just benchmark-data ea-test8" in reason
    # The reason is data in run.json, and a skipped suite leaves the verdict at PASS.
    result = SuiteResult(
        spec=BY_NAME[name], record=_record(name, status=status, exit_code=code, skip_reason=reason)
    )
    assert "just benchmark-data ea-test8" in _suite_section(result)
    assert 'Validation report <span class="badge pass">PASS</span>' in render_results([], [result])


def test_a_suite_that_errors_without_the_hint_is_still_an_error() -> None:
    assert classify_suite(2, False, "Traceback ...") == ("ERROR", None)
    assert classify_suite(1, False, "Traceback ...") == ("ERROR", None)
    assert classify_suite(0, False, "") == ("ERROR", None)
    assert classify_suite(-6, True, "") == ("ERROR", None)
    assert classify_suite(1, True, "") == ("FAIL", None)
    assert classify_suite(0, True, "") == ("PASS", None)


# ── run.json ─────────────────────────────────────────────────────────────────


def test_run_json_round_trips(tmp_path: Path) -> None:
    record = _record("coruna", status="SKIP", exit_code=2, skip_reason="just benchmark-data x")
    record.write(tmp_path)

    assert RunRecord.read(tmp_path) == record
    raw = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert set(raw) == {
        *("name", "kind", "tier", "depth", "argv", "started_utc", "git_sha", "git_dirty"),
        *("platform", "python", "status", "exit_code", "wall_s", "skip_reason", "datasets"),
        *("needs_gpu", "beside", "invocation", "checks", "attempts"),
    }
    # A later version's extra key does not stop an older reader.
    raw["gpu"] = "Apple M1 Max"
    (tmp_path / "run.json").write_text(json.dumps(raw), encoding="utf-8")
    assert RunRecord.read(tmp_path) == record
    assert RunRecord.read(tmp_path / "absent") is None
    # A record from before the datasets were written reads as "not recorded".
    del raw["datasets"]
    (tmp_path / "run.json").write_text(json.dumps(raw), encoding="utf-8")
    assert RunRecord.read(tmp_path) == record
    assert record.datasets is None


def test_the_log_takes_stdout_and_stderr_and_the_exit_code_comes_back(tmp_path: Path) -> None:
    script = "import sys; print('to stdout'); print('to stderr', file=sys.stderr); sys.exit(3)"
    log = tmp_path / "run.log"

    assert report._execute([sys.executable, "-c", script], log, None, Lanes()) == 3

    assert log.read_text(encoding="utf-8").splitlines() == ["to stdout", "to stderr"]


def test_a_run_writes_its_record_and_log_and_the_report_lists_every_suite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_execute(monkeypatch, _passing)

    code = main(["--suites", "dambreak,liege", "--depth", "full", "--output-dir", str(tmp_path)])

    assert code == 0
    assert [cmd[2] for cmd in calls] == ["inundation.bench.dambreak", "inundation.bench.liege"]
    record = RunRecord.read(tmp_path / "liege")
    assert record is not None
    assert (record.kind, record.tier, record.depth) == ("suite", "lab", "full")
    assert (record.status, record.exit_code) == ("PASS", 0)
    assert record.argv == calls[1]
    assert record.wall_s is not None and record.wall_s >= 0.0
    assert record.started_utc.endswith("Z") and record.platform and record.python
    assert (tmp_path / "liege" / "run.log").read_text(encoding="utf-8") == "stub log\n"
    rendered = (tmp_path / "report.html").read_text(encoding="utf-8")
    for spec in SUITES:
        assert f"<section class='page' id='{spec.name}'>" in rendered
    assert rendered.count('<span class="badge not-run">NOT RUN</span>') == 2 * (len(SUITES) - 2 + 2)
    assert not (tmp_path / "pytest-smoke").exists()


def test_a_pytest_level_is_run_and_recorded_like_a_suite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _stub_execute(monkeypatch, lambda _cmd, _folder: 1)

    assert main(["--tiers", "smoke", "--output-dir", str(tmp_path)]) == 1

    assert calls == [pytest_command(PYTEST_LEVELS[0])]
    record = RunRecord.read(tmp_path / "pytest-smoke")
    assert record is not None
    assert (record.kind, record.tier, record.status, record.exit_code) == (
        "pytest",
        "smoke",
        "FAIL",
        1,
    )
    rendered = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "<section class='page' id='pytest-smoke'>" in rendered
    assert "<section class='page' id='pytest-unit'>" in rendered
    assert 'Validation report <span class="badge fail">FAIL</span>' in rendered


def test_a_crashed_run_is_an_error_whatever_the_folder_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = tmp_path / "liege"
    (old / "meshes").mkdir(parents=True)
    (old / "summary.json").write_text('{"correctness": [{"passed": true}]}', encoding="utf-8")
    (old / "old.png").write_bytes(b"png")
    (old / "meshes" / "district-0-0.01-plain.json").write_text("{}", encoding="utf-8")
    _stub_execute(monkeypatch, lambda _cmd, _folder: 1)

    assert main(["--suites", "liege", "--output-dir", str(tmp_path)]) == 1

    assert sorted(p.name for p in old.iterdir()) == ["run.json", "run.log"]
    result = load_suite(BY_NAME["liege"], tmp_path)
    assert result.status == "ERROR"
    assert result.summary is None and result.graph_paths == []


def test_a_run_that_never_wrote_its_end_is_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def killed(_cmd: Sequence[str], _folder: Path) -> int:
        raise KeyboardInterrupt

    _stub_execute(monkeypatch, killed)
    with pytest.raises(KeyboardInterrupt):
        main(["--suites", "dambreak", "--output-dir", str(tmp_path)])

    result = load_suite(BY_NAME["dambreak"], tmp_path)
    assert result.record is not None and result.record.status == "RUNNING"
    assert result.status == "INTERRUPTED"
    rendered = render_html(tmp_path)
    assert 'Validation report <span class="badge fail">FAIL</span>' in rendered
    assert "never wrote its end" in rendered


# ── Rendering from the directory ─────────────────────────────────────────────


def _mixed_directory(root: Path) -> None:
    gated = {"correctness": [{"case": "a", "passed": True}]}
    _write_run(root, "dambreak", summary=gated, wall_s=30.0)
    _write_run(root, "parabolic_bowl", summary=gated, wall_s=6.5, git_dirty=True)
    # A later run on another commit: dambreak and parabolic_bowl are now behind it.
    _write_run(
        root,
        "merewether",
        summary=gated,
        git_sha="b" * 40,
        started_utc="2026-12-28T12:00:00Z",
        depth="full",
    )
    # From before run.json: summary and images only.
    (root / "coruna").mkdir()
    (root / "coruna" / "summary.json").write_text(
        json.dumps({"correctness": [{"case": "T01", "gated": True, "passed": False}]}),
        encoding="utf-8",
    )
    (root / "coruna" / "depth.png").write_bytes(b"png")


def _tree(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


def test_render_only_runs_nothing_and_deletes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _mixed_directory(tmp_path)
    before = _tree(tmp_path)
    calls = _stub_execute(monkeypatch, _passing)

    assert main(["--render-only", "--output-dir", str(tmp_path)]) == 0

    assert calls == []
    after = _tree(tmp_path)
    assert set(after) == {*before, "report.html"}
    assert all(after[name] == content for name, content in before.items())
    # One page per suite and pytest level, and the overview.
    pages = after["report.html"].decode("utf-8").count("<section class='page' id=")
    assert pages == len(SUITES) + len(PYTEST_LEVELS) + 1
    out = capsys.readouterr().out
    assert "coruna                   RECORDED" in out and "liege                    NOT RUN" in out


def test_running_one_suite_refreshes_it_and_leaves_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mixed_directory(tmp_path)
    before = _tree(tmp_path)
    _stub_execute(monkeypatch, _passing)

    assert main(["--suites", "dambreak", "--output-dir", str(tmp_path)]) == 0

    after = _tree(tmp_path)
    untouched = [name for name in before if not name.startswith("dambreak/")]
    assert all(after[name] == before[name] for name in untouched)
    assert after["dambreak/run.log"] == b"stub log\n"
    rendered = after["report.html"].decode("utf-8")
    assert '<span class="badge recorded">RECORDED</span>' in rendered
    assert "log of merewether" in rendered


def test_list_shows_commands_and_last_costs_and_runs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = _stub_execute(monkeypatch, _passing)
    absent = tmp_path / "never-made"

    assert main(["--list", "--tiers", "field", "--output-dir", str(absent)]) == 0

    assert calls == [] and not absent.exists()
    out = capsys.readouterr().out
    assert "tier smoke" in out and "tier unit" in out
    assert all(f"tier {tier}" in out for tier in TIERS)
    assert all(f" {spec.name} " in out for spec in SUITES)
    assert "  * malpasset " in out and "    liege " in out

    _mixed_directory(tmp_path)
    levels, chosen = select(None, None)
    text = list_text(tmp_path, RunOptions(depth="full"), levels, chosen)
    assert "depth full" in text
    assert (
        "* dambreak                 last run: 30.0 s, PASS, standard, 2026-12-28, aaaaaaa" in text
    )
    assert "* coruna                   last run: recorded before provenance, time unknown" in text
    assert "* liege                    last run: no run" in text
    assert "  pytest-unit              last run: no run" in text
    assert "python -m inundation.bench.dambreak --output-dir" in text
    assert "--gif --repeats 2 --warmup 1" in text
    assert "total of last runs: 36.5 s (2 of 7 with a recorded time)" in text


# ── The gpu marker ───────────────────────────────────────────────────────────


def test_the_gpu_marker_goes_on_a_requires_vulkan_test_only(request: pytest.FixtureRequest) -> None:
    @requires_vulkan
    def needs_device() -> None:
        pass

    @pytest.mark.skipif(False, reason="something else")
    def other_skip() -> None:
        pass

    def plain() -> None:
        pass

    this = cast("pytest.Function", request.node)  # pyright: ignore[reportUnknownMemberType]
    assert this.parent is not None
    items = [
        pytest.Function.from_parent(  # pyright: ignore[reportUnknownMemberType]
            this.parent, name=body.__name__, callobj=body
        )
        for body in (needs_device, other_skip, plain)
    ]

    mark_gpu_tests(items)

    assert [item.get_closest_marker("gpu") is not None for item in items] == [True, False, False]
    # This test itself was collected through the same hook.
    assert this.get_closest_marker("gpu") is None


# ── The slow marker ──────────────────────────────────────────────────────────


def test_every_test_file_keeps_a_test_that_is_not_slow() -> None:
    files = {test_id.split("::")[0] for test_id in COLLECTED_IDS}
    left = {test_id.split("::")[0] for test_id in COLLECTED_IDS - SLOW_IDS}
    assert files == left


# ── External datasets ────────────────────────────────────────────────────────


def test_every_suite_declares_the_datasets_its_harness_names() -> None:
    from inundation.bench.external_data import load_manifest

    manifest = load_manifest()
    for spec in SUITES:
        source = Path(importlib.import_module(spec.module).__file__ or "").read_text("utf-8")
        assert set(spec.datasets) == {key for key in manifest if key in source}, spec.name
    assert BY_NAME["river_floodplain"].datasets == ("ea-test7", "ea-test6a-lab")
    assert BY_NAME["dambreak"].datasets == ()


def test_a_run_records_which_datasets_were_on_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, real_datasets: Path
) -> None:
    _put_dataset(real_datasets, "swmm-qa")
    # One of its two files: a download that was cut off is not a dataset.
    _put_dataset(real_datasets, "ea-test8")
    (real_datasets / "ea-test8" / "Test8B_dataset_2010.zip").unlink()
    _stub_execute(monkeypatch, _passing)

    assert main(["--suites", "network_stress", "--output-dir", str(tmp_path / "out")]) == 0

    record = RunRecord.read(tmp_path / "out" / "network_stress")
    assert record is not None and record.datasets is not None
    assert set(record.datasets) == set(external_data.load_manifest())
    assert [key for key, present in record.datasets.items() if present] == ["swmm-qa"]
    assert absent_datasets(BY_NAME["network_stress"], record) == []
    assert absent_datasets(BY_NAME["river_floodplain"], record) == ["ea-test7", "ea-test6a-lab"]


def test_a_missing_dataset_stops_the_invocation_before_any_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    real_datasets: Path,
) -> None:
    _stub_execute(monkeypatch, _passing)
    out = tmp_path / "out"
    argv = ["--suites", "dambreak,network_stress,river_floodplain", "--output-dir", str(out)]
    _put_dataset(real_datasets, "ea-test7")

    assert main(argv) == 2
    said = capsys.readouterr().out
    assert "swmm-qa: read by network_stress" in said
    assert "ea-test6a-lab: read by river_floodplain" in said
    assert "fetch: just benchmark-data swmm-qa ea-test6a-lab" in said
    assert "--allow-missing-data" in said
    assert not out.exists()

    # The plan names them too, and a selection that reads none of them is not stopped.
    assert main([*argv, "--list"]) == 0
    assert "fetch: just benchmark-data swmm-qa ea-test6a-lab" in capsys.readouterr().out
    assert main(["--suites", "dambreak", "--output-dir", str(out)]) == 0
    assert main(["--render-only", "--output-dir", str(out)]) == 0
    assert "datasets missing" not in capsys.readouterr().out

    assert main([*argv, "--allow-missing-data"]) == 0
    assert "datasets missing" in capsys.readouterr().out
    record = RunRecord.read(out / "network_stress")
    assert absent_datasets(BY_NAME["network_stress"], record) == ["swmm-qa"]


def test_a_run_without_a_dataset_its_suite_reads_is_flagged(tmp_path: Path) -> None:
    here = dict.fromkeys(("ea-test8", "ea-test7", "merewether", "malpasset"), True)
    thin = {**here, "swmm-qa": False, "ea-test6a-lab": False}
    gated = {"correctness": [{"case": "a", "passed": True}]}
    _write_run(tmp_path, "network_stress", summary=gated, datasets=thin)
    _write_run(tmp_path, "river_floodplain", summary=gated, datasets=thin)
    _write_run(tmp_path, "merewether", summary=gated, datasets=thin)
    _write_run(tmp_path, "dambreak", summary=gated, datasets=thin)
    _write_run(tmp_path, "malpasset", summary=gated)  # recorded before the field existed

    rendered = render_html(tmp_path)

    def section(name: str) -> str:
        start = rendered.index(f"<section class='page' id='{name}'>")
        return rendered[start : rendered.index("</section>", start)]

    flag = "<span class='flag'>without swmm-qa</span>"
    assert flag in section("network_stress")
    assert "ran without swmm-qa" in section("network_stress")
    assert "`just benchmark-data swmm-qa`" in section("network_stress")
    assert "without ea-test6a-lab</span>" in section("river_floodplain")
    assert "class='flag'>without" not in section("merewether")
    assert "datasets present: merewether" in section("merewether")
    assert "dataset" not in section("dambreak")
    assert "did not record which were present" in section("malpasset")
    # Overview row and section heading both carry the flag; the verdict does not change.
    assert rendered.count(flag) == 2
    assert 'Validation report <span class="badge pass">PASS</span>' in rendered
    levels, chosen = select(None, None)
    text = list_text(tmp_path, RunOptions(), levels, chosen)
    assert "12.5 s, PASS, standard, 2026-12-28, aaaaaaa, without swmm-qa" in text


# ── Which suites need the GPU ────────────────────────────────────────────────

SOLVER_PACKAGES = ("inundation.workflow", "inundation.vulkan")


def _imports_the_solver(module: str) -> bool:
    """Whether the module's own source imports the workflow or a Vulkan solver module.

    Every import statement counts, also one inside a function: the harnesses import the
    solver classes where they use them.
    """
    path = Path(importlib.import_module(module).__file__ or "")
    package = module.rsplit(".", 1)[0]
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = package.rsplit(".", node.level - 1)[0] if node.level else ""
            source = ".".join(filter(None, [base, node.module]))
            names = [source, *(f"{source}.{alias.name}" for alias in node.names)]
        else:
            continue
        if any(name == p or name.startswith(p + ".") for name in names for p in SOLVER_PACKAGES):
            return True
    return False


def test_a_suite_needs_the_gpu_exactly_when_its_harness_imports_the_solver() -> None:
    assert {s.name: s.needs_gpu for s in SUITES} == {
        s.name: _imports_the_solver(s.module) for s in SUITES
    }
    assert [s.name for s in SUITES if not s.needs_gpu] == ["network_stress"]
    # The check sees relative imports and imports inside functions.
    assert _imports_the_solver("inundation.bench.common")
    assert _imports_the_solver("inundation.bench.exact_solutions")
    assert not _imports_the_solver("inundation.bench.external_data")


def test_a_pytest_level_holds_the_gpu_lane() -> None:
    # Collection opens a device once, and the test files import the solver modules.
    assert [level.needs_gpu for level in PYTEST_LEVELS] == [True, True]


def test_a_run_without_the_gpu_cannot_import_the_vulkan_binding(tmp_path: Path) -> None:
    assert (NO_GPU_PATH / "kp.py").is_file()
    assert report.child_environment(needs_gpu=True).get("PYTHONPATH") == os.environ.get(
        "PYTHONPATH"
    )
    # The block also holds in a process the harness starts itself.
    script = (
        "import subprocess, sys\n"
        "import inundation.workflow, inundation.network\n"
        "sys.exit(subprocess.run([sys.executable, '-c', 'import kp']).returncode)\n"
    )
    log = tmp_path / "run.log"

    code = report._execute([sys.executable, "-c", script], log, None, Lanes(), needs_gpu=False)

    assert code == 1
    assert "declared to need no GPU" in log.read_text(encoding="utf-8")


def test_the_no_gpu_run_is_given_the_blocked_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, bool] = {}

    def fake(
        cmd: Sequence[str], log_path: Path, cwd: Path | None, lanes: Lanes, *, needs_gpu: bool
    ) -> int:
        del cwd, lanes
        seen[cmd[2].rsplit(".", 1)[1]] = needs_gpu
        log_path.write_text("stub log\n", encoding="utf-8")
        return _passing(cmd, log_path.parent)

    monkeypatch.setattr(report, "_execute", fake)

    assert main(["--suites", "dambreak,network_stress", "--output-dir", str(tmp_path)]) == 0

    assert seen == {"dambreak": True, "network_stress": False}
    record = RunRecord.read(tmp_path / "network_stress")
    assert record is not None and record.needs_gpu is False


# ── Lanes: scheduling with stubbed tasks ─────────────────────────────────────

WAIT_S = 10.0


class _Trace:
    """Stub tasks that note when they start and end and how many were live at once."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.most_live: dict[bool, int] = {True: 0, False: 0}
        self._live: dict[bool, int] = {True: 0, False: 0}
        self._lock = threading.Lock()

    def task(
        self, name: str, *, needs_gpu: bool, body: Callable[[], None] = lambda: time.sleep(0.02)
    ) -> Task:
        def run() -> None:
            with self._lock:
                self.events.append(f"start {name}")
                self._live[needs_gpu] += 1
                self.most_live[needs_gpu] = max(self.most_live[needs_gpu], self._live[needs_gpu])
            try:
                body()
            finally:
                with self._lock:
                    self._live[needs_gpu] -= 1
                    self.events.append(f"end {name}")

        return Task(name, needs_gpu, run)

    def started(self) -> list[str]:
        return [e.removeprefix("start ") for e in self.events if e.startswith("start ")]


def test_gpu_tasks_run_one_at_a_time_in_order_and_cpu_tasks_beside_them() -> None:
    trace = _Trace()
    cpu_live = threading.Event()
    gpu_done = threading.Event()

    def cpu_body() -> None:
        cpu_live.set()
        assert gpu_done.wait(WAIT_S)

    def last_gpu_body() -> None:
        # The CPU task is live while the GPU lane works through its tasks.
        assert cpu_live.wait(WAIT_S)
        gpu_done.set()

    tasks = [
        trace.task("g1", needs_gpu=True),
        trace.task("c1", needs_gpu=False, body=cpu_body),
        trace.task("g2", needs_gpu=True),
        trace.task("g3", needs_gpu=True, body=last_gpu_body),
    ]

    assert run_lanes(tasks, 1, Lanes()) == []

    gpu_events = [e for e in trace.events if e[-2] == "g"]
    assert gpu_events == ["start g1", "end g1", "start g2", "end g2", "start g3", "end g3"]
    assert trace.most_live == {True: 1, False: 1}
    assert trace.events.index("start c1") < trace.events.index("end g3")
    assert trace.events.index("end c1") > trace.events.index("start g3")


@pytest.mark.parametrize("cpu_jobs", [1, 2, 3])
def test_no_more_cpu_tasks_are_live_than_cpu_jobs(cpu_jobs: int) -> None:
    trace = _Trace()
    # Each of the first cpu_jobs tasks waits until that many are live at once.
    together = threading.Barrier(cpu_jobs)
    waited: list[str] = []

    def body() -> None:
        with trace._lock:
            first = len(waited) < cpu_jobs
            waited.append("x")
        if first:
            together.wait(WAIT_S)
        time.sleep(0.02)

    names = ["c1", "c2", "c3", "c4", "c5"]
    tasks = [trace.task("g1", needs_gpu=True)]
    tasks += [trace.task(name, needs_gpu=False, body=body) for name in names]

    assert run_lanes(tasks, cpu_jobs, Lanes()) == []

    assert trace.most_live == {True: 1, False: cpu_jobs}
    assert sorted(trace.started()) == ["c1", "c2", "c3", "c4", "c5", "g1"]
    if cpu_jobs == 1:
        assert [n for n in trace.started() if n != "g1"] == names


def test_cpu_jobs_zero_runs_everything_one_after_another_in_the_given_order() -> None:
    trace = _Trace()
    tasks = [
        trace.task("g1", needs_gpu=True),
        trace.task("c1", needs_gpu=False),
        trace.task("g2", needs_gpu=True),
        trace.task("c2", needs_gpu=False),
    ]
    assert split_lanes(tasks, 0) == (tasks, [])
    assert split_lanes(tasks, 1) == ([tasks[0], tasks[2]], [tasks[1], tasks[3]])

    assert run_lanes(tasks, 0, Lanes()) == []

    assert trace.events == [
        f"{what} {name}" for name in ("g1", "c1", "g2", "c2") for what in ("start", "end")
    ]


def test_cpu_tasks_alone_still_keep_to_cpu_jobs() -> None:
    trace = _Trace()
    tasks = [trace.task(name, needs_gpu=False) for name in ("c1", "c2", "c3")]

    assert run_lanes(tasks, 1, Lanes()) == []

    assert trace.most_live[False] == 1
    assert trace.started() == ["c1", "c2", "c3"]


@pytest.mark.parametrize("failing", ["g1", "c1"])
def test_a_runner_that_raises_in_one_lane_leaves_the_rest_of_both_lanes_running(
    failing: str, capsys: pytest.CaptureFixture[str]
) -> None:
    trace = _Trace()

    def broken() -> None:
        raise OSError("disk full")

    def body(name: str) -> Callable[[], None]:
        return broken if name == failing else (lambda: time.sleep(0.02))

    tasks = [
        trace.task(name, needs_gpu=name.startswith("g"), body=body(name))
        for name in ("g1", "c1", "g2", "c2")
    ]

    assert run_lanes(tasks, 1, Lanes()) == [failing]

    assert sorted(trace.started()) == ["c1", "c2", "g1", "g2"]
    assert f"[{failing}] the runner failed" in capsys.readouterr().out


def test_ctrl_c_stops_the_other_lane_and_starts_nothing_more() -> None:
    trace = _Trace()
    lanes = Lanes()
    cpu_live = threading.Event()
    saw_stop: list[bool] = []

    def interrupted() -> None:
        assert cpu_live.wait(WAIT_S)
        raise KeyboardInterrupt

    def cpu_body() -> None:
        cpu_live.set()
        # A real run returns when its child is stopped; the stub waits for the same sign.
        saw_stop.append(lanes.stop.wait(WAIT_S))

    tasks = [
        trace.task("g1", needs_gpu=True, body=interrupted),
        trace.task("c1", needs_gpu=False, body=cpu_body),
        trace.task("g2", needs_gpu=True),
        trace.task("c2", needs_gpu=False),
    ]

    with pytest.raises(KeyboardInterrupt):
        run_lanes(tasks, 1, lanes)

    assert lanes.stop.is_set() and saw_stop == [True]
    assert sorted(trace.started()) == ["c1", "g1"]
    # The worker had returned before the interrupt came out of run_lanes.
    assert "end c1" in trace.events


def test_ctrl_c_ends_the_live_child_of_the_other_lane(tmp_path: Path) -> None:
    lanes = Lanes()
    codes: list[int] = []
    child = [sys.executable, "-c", "import time; print('live', flush=True); time.sleep(120)"]

    def cpu_run() -> None:
        codes.append(report._execute(child, tmp_path / "run.log", None, lanes, needs_gpu=False))

    def interrupted() -> None:
        deadline = time.monotonic() + WAIT_S
        while not lanes.has_live_process() and time.monotonic() < deadline:
            time.sleep(0.01)
        raise KeyboardInterrupt

    t0 = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        run_lanes([Task("g1", True, interrupted), Task("c1", False, cpu_run)], 1, lanes)

    assert time.monotonic() - t0 < 60.0
    assert len(codes) == 1 and codes[0] != 0
    assert not lanes.has_live_process()


# ── Lanes: records, console, list and report ─────────────────────────────────


def _lane_stub(monkeypatch: pytest.MonkeyPatch, play: Callable[[str, Path, Lanes], int]) -> None:
    """Replace the subprocess call; ``play(suite, folder, lanes)`` is the harness."""

    def fake(
        cmd: Sequence[str], log_path: Path, cwd: Path | None, lanes: Lanes, *, needs_gpu: bool
    ) -> int:
        del cwd, needs_gpu
        log_path.write_text("stub log\n", encoding="utf-8")
        return play(cmd[2].rsplit(".", 1)[1], log_path.parent, lanes)

    monkeypatch.setattr(report, "_execute", fake)


def _overlapping(
    outcome: Callable[[str, Path], int],
) -> Callable[[str, Path, Lanes], int]:
    """liege and network_stress live at the same time; ``outcome`` ends each."""
    cpu_live = threading.Event()
    gpu_ending = threading.Event()

    def play(suite: str, folder: Path, lanes: Lanes) -> int:
        del lanes
        if suite == "network_stress":
            cpu_live.set()
            assert gpu_ending.wait(WAIT_S)
        elif suite == "liege":
            assert cpu_live.wait(WAIT_S)
            gpu_ending.set()
        return outcome(suite, folder)

    return play


def test_runs_that_overlap_name_each_other_and_the_invocation_keeps_its_elapsed_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _lane_stub(monkeypatch, _overlapping(lambda suite, folder: _passing([suite], folder)))

    code = main(["--suites", "dambreak,liege,network_stress", "--output-dir", str(tmp_path)])

    assert code == 0
    records = {
        name: RunRecord.read(tmp_path / name) for name in ("dambreak", "liege", "network_stress")
    }
    liege, stress, dambreak = records["liege"], records["network_stress"], records["dambreak"]
    assert liege is not None and stress is not None and dambreak is not None
    assert liege.beside == ["network_stress"]
    assert stress.beside is not None and "liege" in stress.beside
    assert (liege.needs_gpu, stress.needs_gpu) == (True, False)
    assert (liege.status, stress.status, dambreak.status) == ("PASS", "PASS", "PASS")
    [invocation] = read_invocations(tmp_path)
    assert liege.invocation == stress.invocation == invocation.started_utc
    assert invocation.cpu_jobs == 1 and invocation.elapsed_s is not None
    assert invocation.runs == {
        "dambreak": dambreak.wall_s,
        "liege": liege.wall_s,
        "network_stress": stress.wall_s,
    }
    out = capsys.readouterr().out
    assert (
        "[lanes] one at a time: dambreak, liege; beside them, 1 at a time (no GPU): "
        "network_stress" in out
    )
    assert "[network_stress] running (no GPU" in out
    assert "[liege] PASS in " in out and "beside network_stress)" in out
    assert "elapsed " in out and "; sum of run times " in out
    # Every console line of a run carries its name.
    lines = [line for line in out.splitlines() if "running" in line or " in " in line]
    assert all(line.startswith(("[dambreak]", "[liege]", "[network_stress]")) for line in lines)

    rendered = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "title='measured beside network_stress'>under load</span>" in rendered
    assert ", measured beside network_stress</dd>" in rendered
    assert "not used: the Vulkan binding was blocked for this run" in rendered
    assert "3, 3 still shown: dambreak, network_stress, liege" in rendered
    assert rendered.count("Undocumented benchmark field") == 0
    levels, chosen = select(None, None)
    text = list_text(tmp_path, RunOptions(), levels, chosen)
    assert ", beside network_stress" in text
    assert "      no GPU: python -m inundation.bench.network_stress" in text
    assert "a suite marked 'no GPU' runs beside them, 1 at a time" in text
    assert "3 run(s), 3 still shown; elapsed " in text and "--cpu-jobs 1" in text


def test_with_cpu_jobs_zero_no_run_is_beside_another(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    order: list[str] = []

    def play(suite: str, folder: Path, lanes: Lanes) -> int:
        del lanes
        order.append(suite)
        return _passing([suite], folder)

    _lane_stub(monkeypatch, play)
    argv = ["--suites", "liege,network_stress,dambreak", "--output-dir", str(tmp_path)]

    assert main([*argv, "--cpu-jobs", "0"]) == 0

    # Registry order, network_stress at its own place.
    assert order == ["dambreak", "network_stress", "liege"]
    for name in order:
        record = RunRecord.read(tmp_path / name)
        assert record is not None and record.beside == []
    assert "[lanes]" not in capsys.readouterr().out
    assert read_invocations(tmp_path)[0].cpu_jobs == 0
    assert "beside" not in (tmp_path / "report.html").read_text(encoding="utf-8").split("<h2")[1]
    assert main([*argv, "--cpu-jobs", "-1"]) == 2


@pytest.mark.parametrize(
    ("failing", "other"), [("network_stress", "liege"), ("liege", "network_stress")]
)
def test_a_crash_in_one_lane_leaves_the_other_lanes_record_correct(
    failing: str, other: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def outcome(suite: str, folder: Path) -> int:
        return -6 if suite == failing else _passing([suite], folder)

    _lane_stub(monkeypatch, _overlapping(outcome))

    assert main(["--suites", "liege,network_stress", "--output-dir", str(tmp_path)]) == 1

    crashed, fine = RunRecord.read(tmp_path / failing), RunRecord.read(tmp_path / other)
    assert crashed is not None and fine is not None
    assert (crashed.status, crashed.exit_code) == ("ERROR", -6)
    assert (fine.status, fine.exit_code) == ("PASS", 0)
    assert fine.wall_s is not None and fine.beside == [failing]


def test_a_runner_failure_in_the_cpu_lane_fails_the_invocation_and_spares_the_gpu_lane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def play(suite: str, folder: Path, lanes: Lanes) -> int:
        del lanes
        if suite == "network_stress":
            raise OSError("cannot start")
        return _passing([suite], folder)

    _lane_stub(monkeypatch, play)

    assert main(["--suites", "liege,network_stress", "--output-dir", str(tmp_path)]) == 1

    liege = RunRecord.read(tmp_path / "liege")
    assert liege is not None and liege.status == "PASS"
    assert load_suite(BY_NAME["network_stress"], tmp_path).status == "INTERRUPTED"
    out = capsys.readouterr().out
    assert "network_stress           INTERRUPTED (the runner failed)" in out
    assert "RESULT: FAIL" in out
    [invocation] = read_invocations(tmp_path)
    assert invocation.runs == {"liege": liege.wall_s, "network_stress": None}


def test_ctrl_c_leaves_both_live_runs_interrupted_and_a_finished_one_as_it_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cpu_live = threading.Event()

    def play(suite: str, folder: Path, lanes: Lanes) -> int:
        if suite == "dambreak":
            return _passing([suite], folder)
        if suite == "network_stress":
            cpu_live.set()
            # Its child is stopped by the runner and ends on the signal.
            assert lanes.stop.wait(WAIT_S)
            return -15
        assert cpu_live.wait(WAIT_S)
        raise KeyboardInterrupt

    _lane_stub(monkeypatch, play)
    gated = {"correctness": [{"case": "a", "passed": True}]}
    _write_run(tmp_path, "malpasset", summary=gated)
    before = _tree(tmp_path)

    with pytest.raises(KeyboardInterrupt):
        main(["--suites", "dambreak,liege,network_stress,malpasset", "--output-dir", str(tmp_path)])

    assert load_suite(BY_NAME["dambreak"], tmp_path).status == "PASS"
    for name in ("liege", "network_stress"):
        result = load_suite(BY_NAME[name], tmp_path)
        assert result.record is not None and result.record.status == "RUNNING"
        assert result.record.exit_code is None and result.status == "INTERRUPTED"
    # malpasset was queued behind liege: never started, its earlier result untouched.
    after = _tree(tmp_path)
    assert all(after[name] == content for name, content in before.items())
    [invocation] = read_invocations(tmp_path)
    assert invocation.elapsed_s is None
    rendered = render_html(tmp_path)
    assert "<td class='num'>did not finish</td>" in rendered


def test_a_child_that_dies_of_the_ctrl_c_before_the_stop_is_set_is_not_recorded_as_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lanes = Lanes()

    def play(suite: str, folder: Path, lanes: Lanes) -> int:
        del suite, folder
        # The terminal's Ctrl-C reached the child first; the stop follows at once.
        threading.Timer(0.05, lanes.stop.set).start()
        return -2

    _lane_stub(monkeypatch, play)

    assert report.run_suite(BY_NAME["network_stress"], tmp_path, RunOptions(), lanes) is None

    record = RunRecord.read(tmp_path / "network_stress")
    assert record is not None and record.status == "RUNNING"


def test_only_invocations_with_a_run_still_in_the_directory_are_shown(tmp_path: Path) -> None:
    gated = {"correctness": [{"case": "a", "passed": True}]}
    first, second = "2026-12-28T10:00:00.000000Z", "2026-12-28T12:00:00.000000Z"
    write_invocation(
        tmp_path, Invocation(first, 1, {"dambreak": 30.0, "network_stress": 800.0}, 810.0)
    )
    write_invocation(tmp_path, Invocation("2026-12-27T09:00:00.000000Z", 0, {"liege": 5.0}, 5.0))
    write_invocation(tmp_path, Invocation(second, 1, {"dambreak": 20.0}))
    write_invocation(tmp_path, Invocation(second, 1, {"dambreak": 20.0}, 21.0))
    _write_run(tmp_path, "dambreak", summary=gated, invocation=second, wall_s=20.0)
    _write_run(
        tmp_path,
        "network_stress",
        summary=gated,
        invocation=first,
        wall_s=800.0,
        beside=["dambreak"],
    )
    _write_run(tmp_path, "merewether", summary=gated)  # from before invocations were kept

    assert [i.started_utc for i in read_invocations(tmp_path)] == [
        first,
        "2026-12-27T09:00:00.000000Z",
        second,
    ]
    levels, chosen = select(None, None)
    text = list_text(tmp_path, RunOptions(), levels, chosen, cpu_jobs=0)
    tail = text[text.index("invocations that made the runs above") :].splitlines()
    assert tail[1:] == [
        "  2026-12-28 12:00 UTC: 1 run(s), 1 still shown; elapsed 21.0 s, "
        "sum of run times 20.0 s; --cpu-jobs 1",
        "  2026-12-28 10:00 UTC: 2 run(s), 1 still shown; elapsed 810.0 s, "
        "sum of run times 830.0 s; --cpu-jobs 1",
    ]
    assert "also the suites marked 'no GPU' (--cpu-jobs 0)" in text
    rendered = render_html(tmp_path)
    assert "<td>2, 1 still shown: network_stress</td>" in rendered
    assert "<td class='num'>810.0</td><td class='num'>830.0</td>" in rendered
    assert "2026-12-27 09:00" not in rendered


# ── Checks ───────────────────────────────────────────────────────────────────

_PLAN = "docs/implementation/72-checks-and-explanations/plan.md"


def _checks_summary(benchmark: str = "malpasset") -> dict[str, Any]:
    """A summary.json with one check in each state, a stale explanation, context, not checked."""

    def written(value: float) -> common.Explanation:
        return common.Explanation(
            what="the wave is late at the gauge <S8>",
            why="one roughness cannot fit both data sets",
            documented_in=_PLAN,
            value_when_written=value,
            written_on="2026-12-28",
        )

    def arrival(name: str, value: float, explained: common.Explanation | None = None) -> Any:
        return common.check_near(
            f"dx20/{name}/arrival_s", f"arrival at {name}", value, 100.0, 10.0,
            basis="worst published model", reference_name="measured", run="dx20", unit="s",
            explained=explained,
        )  # fmt: skip

    items = [
        arrival("A", 101.0),
        arrival("S8", 125.0, written(125.0)),
        arrival("S9", 140.0, written(125.0)),
        arrival("S10", 150.0),
        arrival("B", 99.0, written(125.0)),
        common.context("dx20/P13/peak", "peak at P13", 21.0, run="dx20",
                       reason="the mark lies below the ground of the 1931 map"),
        *common.health_checks("dx20", finite=True, min_depth_m=0.0, repeats=1,
                              repeats_identical=None, volume_error=1e-9, volume_limit=1e-5,
                              volume_basis="the plan"),
    ]  # fmt: skip
    return {"checks": common.checks_summary(benchmark, items), "correctness": [{"case": "dx20"}]}


def test_the_checks_block_is_read_and_anything_else_is_no_check_list() -> None:
    summary = _checks_summary()
    assert checks_block(summary) is summary["checks"]
    assert checks_block(None) is None
    assert checks_block({"correctness": [{"case": "a", "passed": True}]}) is None
    # another harness's own "checks" key is not the block
    assert checks_block({"checks": [1, 2]}) is None
    assert checks_block({"checks": {"version": 0, "counts": {}}}) is None


def test_the_listing_and_the_final_lines_show_the_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def failing(_cmd: Sequence[str], folder: Path) -> int:
        (folder / "summary.json").write_text(json.dumps(_checks_summary()), encoding="utf-8")
        return 1

    _stub_execute(monkeypatch, failing)

    assert main(["--suites", "malpasset", "--output-dir", str(tmp_path)]) == 1

    out = capsys.readouterr().out
    short = "checks 5/8, failed: 1 explained, 1 moved, 1 unexplained, 1 stale explanation(s)"
    assert "[malpasset] FAIL in " in out and f"; {short}" in out
    assert f"  malpasset                FAIL  {short}" in out
    assert "checks: 5 of 8 passed; 3 failed: 1 explained and unchanged" in out
    assert "needs attention: 2 (1 moved, 1 unexplained)" in out
    assert out.rstrip().endswith("RESULT: FAIL")
    record = RunRecord.read(tmp_path / "malpasset")
    assert record is not None and record.checks is not None
    assert (record.checks["explained"], record.checks["moved"]) == (1, 1)
    assert json.loads((tmp_path / "malpasset" / "run.json").read_text())["checks"]["checks"] == 8

    levels, chosen = select(None, "malpasset")
    text = list_text(tmp_path, RunOptions(), levels, chosen)
    assert ", FAIL, standard, " in text and f"; {short}" in text
    assert "all suites with a check list: checks: 5 of 8 passed" in text
    assert "needs attention: 2 (1 moved, 1 unexplained)" in text


def test_a_run_without_the_block_records_no_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _stub_execute(monkeypatch, _passing)
    assert main(["--suites", "dambreak", "--output-dir", str(tmp_path)]) == 0
    record = RunRecord.read(tmp_path / "dambreak")
    assert record is not None and record.checks is None
    assert "needs attention" not in capsys.readouterr().out


# ── The --until time ─────────────────────────────────────────────────────────


def _clock(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, 29, hour, minute, tzinfo=UTC)


def test_until_is_the_next_time_the_clock_shows_it() -> None:
    assert parse_until("07:00", _clock(1, 50)) == _clock(7)
    assert parse_until("07:00", _clock(23, 50)) == _clock(7) + timedelta(days=1)
    for bad in ("7", "25:00", "07:61", "soon"):
        with pytest.raises(ValueError, match="HH:MM"):
            parse_until(bad, _clock(1))


def test_the_expected_time_is_the_last_complete_run_at_the_depth_else_scaled_else_default(
    tmp_path: Path,
) -> None:
    # dambreak: a run at this depth in its folder. liege: only at the other depth.
    _write_run(tmp_path, "dambreak", wall_s=30.0, depth="full")
    _write_run(tmp_path, "liege", wall_s=100.0, depth="standard")
    # malpasset: its folder holds a stalled attempt; the invocations keep the earlier time.
    _write_run(
        tmp_path,
        "malpasset",
        wall_s=5.0,
        depth="full",
        status="STALLED",
        invocation="2026-12-28T12",
    )
    write_invocation(
        tmp_path,
        Invocation("2026-12-28T09", 1, {"malpasset": 700.0, "coruna": 40.0}, 800.0, depth="full"),
    )
    write_invocation(
        tmp_path,
        Invocation(
            "2026-12-28T11",
            1,
            {"malpasset": 9.0, "merewether": 50.0},
            60.0,
            depth="full",
            statuses={"malpasset": "ERROR", "merewether": "PASS"},
        ),
    )
    write_invocation(tmp_path, Invocation("2026-12-28T12", 1, {"malpasset": 5.0}, 6.0))
    names = ["dambreak", "liege", "malpasset", "merewether", "coruna", "swashes"]

    full = expected_durations(tmp_path, names, "full")

    assert full["dambreak"] == Expected(30.0, "last full run")
    assert full["liege"] == Expected(100.0 * report.FULL_FROM_STANDARD, "last standard run x 3")
    # Neither the stalled attempt nor the run recorded as an error counts.
    assert full["malpasset"] == Expected(700.0, "last full run")
    assert full["merewether"].seconds == 50.0 and full["coruna"].seconds == 40.0
    assert full["swashes"] == Expected(report.DEFAULT_EXPECTED_S, "no recorded run, default")
    standard = expected_durations(tmp_path, names, "standard")
    assert standard["liege"] == Expected(100.0, "last standard run")
    assert standard["dambreak"] == Expected(30.0 * report.STANDARD_FROM_FULL, "last full run x 0.5")


def _noop(name: str, *, needs_gpu: bool = True) -> Task:
    return Task(name, needs_gpu, lambda: None)


def test_the_plan_leaves_out_what_would_pass_the_time_and_gives_the_estimated_end() -> None:
    expected = {
        "a": Expected(1800.0, "last full run"),
        "b": Expected(7200.0, "last full run"),
        "c": Expected(600.0, "last standard run x 3"),
        "cpu": Expected(3000.0, "last full run"),
    }
    schedule = Schedule(until=_clock(3), expected=expected, now=lambda: _clock(1))
    tasks = [_noop("a"), _noop("b"), _noop("c"), _noop("cpu", needs_gpu=False), _noop("new")]

    plan = {row.name: row for row in plan_runs(tasks, 1, schedule)}

    assert (plan["a"].start, plan["a"].end) == (_clock(1), _clock(1, 30))
    # b would end at 03:30; c still fits behind a, and the run without a record takes the
    # default.
    assert plan["b"].start is None
    assert plan["b"].not_started == "not started: would not finish before 03:00"
    assert (plan["c"].start, plan["c"].end) == (_clock(1, 30), _clock(1, 40))
    assert (plan["cpu"].start, plan["cpu"].end) == (_clock(1), _clock(1, 50))
    assert (plan["new"].start, plan["new"].end) == (_clock(1, 40), _clock(1, 55))
    text = plan_text(list(plan.values()), schedule)
    assert "plan from 01:00, nothing may run past 03:00" in text
    assert (
        "b                           7200 s (last full run): not started: would not finish" in text
    )
    assert "estimated end 01:55, 4 run(s) planned" in text and "not started (1): b" in text


def test_a_run_that_would_pass_the_time_is_not_started_and_is_named() -> None:
    trace = _Trace()
    lanes = Lanes()
    schedule = Schedule(
        until=_local_now() + timedelta(seconds=30),
        expected={"long": Expected(3600.0, "last full run"), "short": Expected(1.0, "last run")},
    )
    tasks = [
        trace.task("long", needs_gpu=True),
        trace.task("short", needs_gpu=True),
        trace.task("cpu-long", needs_gpu=False),
    ]
    schedule.expected = {**schedule.expected, "cpu-long": Expected(3600.0, "last full run")}

    assert run_lanes(tasks, 1, lanes, schedule) == []

    assert trace.started() == ["short"]
    reason = f"not started: would not finish before {schedule.until:%H:%M}"
    assert schedule.not_started == {"long": reason, "cpu-long": reason}
    assert not lanes.stop.is_set()


def test_at_the_time_the_live_runs_of_both_lanes_are_interrupted_and_the_report_is_rendered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cpu_live = threading.Event()

    def play(suite: str, folder: Path, lanes: Lanes) -> int:
        if suite == "dambreak":
            return _passing([suite], folder)
        if suite == "network_stress":
            cpu_live.set()
        else:
            assert cpu_live.wait(WAIT_S)
        # Both live children are stopped by the runner at the time and end on the signal.
        assert lanes.stop.wait(WAIT_S) and lanes.timed_out.is_set()
        return -15

    _lane_stub(monkeypatch, play)
    soon = _local_now() + timedelta(seconds=0.6)

    def until(_text: str, _now: datetime) -> datetime:
        return soon

    def quick(_root: Path, names: Sequence[str], _depth: str) -> dict[str, Expected]:
        return {name: Expected(0.01, "last run") for name in names}

    monkeypatch.setattr(report, "parse_until", until)
    monkeypatch.setattr(report, "expected_durations", quick)
    gated = {"correctness": [{"case": "a", "passed": True}]}
    _write_run(tmp_path, "malpasset", summary=gated)
    before = _tree(tmp_path)

    code = main(
        [
            *("--suites", "dambreak,liege,network_stress,malpasset", "--until", "07:00"),
            *("--output-dir", str(tmp_path)),
        ]
    )

    assert code == 1
    assert load_suite(BY_NAME["dambreak"], tmp_path).status == "PASS"
    for name in ("liege", "network_stress"):
        result = load_suite(BY_NAME[name], tmp_path)
        assert result.record is not None and result.record.status == "RUNNING"
        assert result.status == "INTERRUPTED"
    # malpasset was queued behind liege: not started, its earlier result untouched.
    after = _tree(tmp_path)
    assert all(after[name] == content for name, content in before.items())
    [invocation] = read_invocations(tmp_path)
    stopped = f"not started: the run was stopped at {soon:%H:%M}"
    assert invocation.not_started == {"malpasset": stopped}
    assert invocation.until == soon.isoformat() and invocation.elapsed_s is not None
    assert invocation.statuses == {
        "dambreak": "PASS",
        "liege": "INTERRUPTED",
        "network_stress": "INTERRUPTED",
    }
    assert (tmp_path / "report.html").is_file()
    out = capsys.readouterr().out
    assert f"  {'malpasset':24} {stopped}" in out and "RESULT: FAIL" in out
    assert f"malpasset {stopped}" in list_text(tmp_path, RunOptions(), [], [])


def test_list_with_until_prints_the_plan_and_runs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = _stub_execute(monkeypatch, _passing)
    _write_run(tmp_path, "dambreak", wall_s=30.0)
    _write_run(tmp_path, "malpasset", wall_s=90000.0)
    before = _tree(tmp_path)

    code = main(
        [
            *("--list", "--suites", "dambreak,malpasset", "--until", "07:00"),
            *("--output-dir", str(tmp_path)),
        ]
    )

    assert code == 0 and calls == [] and _tree(tmp_path) == before
    out = capsys.readouterr().out
    assert "nothing may run past 07:00" in out
    assert "dambreak                      30 s (last standard run): " in out
    assert "(last standard run): not started: would not finish before 07:00" in out
    assert "not started (1): malpasset" in out
    assert main(["--list", "--until", "late", "--output-dir", str(tmp_path)]) == 2


# ── The device stall ─────────────────────────────────────────────────────────


def _stalling(times: dict[str, int]) -> tuple[Callable[[str, Path, Lanes], int], list[str]]:
    """A harness that leaves the stall marker the first ``times[suite]`` times it runs."""
    started: list[str] = []

    def play(suite: str, folder: Path, lanes: Lanes) -> int:
        del lanes
        started.append(suite)
        if started.count(suite) <= times.get(suite, 0):
            (folder / report.STALL_JSON).write_text("{}", encoding="utf-8")
            # A harness that caught the error and still wrote a summary has no result.
            (folder / "summary.json").write_text("{}", encoding="utf-8")
            (folder / "run.log").write_text(f"stall {started.count(suite)}\n", encoding="utf-8")
            return 1
        return _passing([suite], folder)

    return play, started


def test_the_child_is_told_where_to_leave_the_stall_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from inundation.tuning import DEVICE_STALL_ENV, DeviceStalledError, note_device_stall

    # Under the report runner this test's own process is such a child and has the variable.
    monkeypatch.delenv(DEVICE_STALL_ENV, raising=False)
    assert issubclass(DeviceStalledError, RuntimeError)
    marker = tmp_path / report.STALL_JSON
    env = report.child_environment(needs_gpu=True, stall_file=marker)
    assert env[DEVICE_STALL_ENV] == str(marker.resolve())
    assert DEVICE_STALL_ENV not in report.child_environment(needs_gpu=True)
    code = (
        "from inundation.tuning import note_device_stall as n; n('the device no longer runs');"
        "raise SystemExit(1)"
    )
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], env=env, cwd=report.REPO_ROOT, check=False
    )
    assert done.returncode == 1
    assert json.loads(marker.read_text(encoding="utf-8"))["message"].startswith("the device")
    # Without the variable nothing is written and nothing fails.
    note_device_stall("unheard")


def test_a_stalled_run_is_tried_again_at_the_end_of_the_gpu_lane_and_keeps_every_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    play, started = _stalling({"dambreak": 1, "malpasset": 2})
    _lane_stub(monkeypatch, play)

    code = main(
        [
            "--suites",
            "dambreak,liege,malpasset",
            "--stall-pause",
            "0",
            "--output-dir",
            str(tmp_path),
        ]
    )

    # The retries come after the rest of the lane, in rounds, not at once.
    assert started == ["dambreak", "liege", "malpasset", "dambreak", "malpasset", "malpasset"]
    assert code == 0
    dambreak = load_suite(BY_NAME["dambreak"], tmp_path)
    assert dambreak.status == "PASS" and dambreak.record is not None
    assert [a["status"] for a in dambreak.record.attempts or []] == ["STALLED", "PASS"]
    assert [a["attempt"] for a in dambreak.record.attempts or []] == [1, 2]
    assert all(a["wall_s"] is not None and a["started_utc"] for a in dambreak.record.attempts or [])
    assert (tmp_path / "dambreak" / "run.attempt-1.log").read_text(encoding="utf-8") == "stall 1\n"
    malpasset = load_suite(BY_NAME["malpasset"], tmp_path)
    assert malpasset.record is not None
    assert [a["status"] for a in malpasset.record.attempts or []] == ["STALLED", "STALLED", "PASS"]
    assert sorted(p.name for p in (tmp_path / "malpasset").glob("run.attempt-*.log")) == [
        "run.attempt-1.log",
        "run.attempt-2.log",
    ]
    liege = load_suite(BY_NAME["liege"], tmp_path)
    assert liege.record is not None and len(liege.record.attempts or []) == 1
    out = capsys.readouterr().out
    assert "[dambreak] stalled; attempt 2 of 3 after 0 s" in out
    assert "[malpasset] stalled; attempt 3 of 3 after 0 s" in out
    assert f"  {'malpasset':24} PASS  3 attempts" in out


def test_a_run_that_still_stalls_after_the_retries_is_stalled_without_a_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    play, started = _stalling({"malpasset": 9})
    _lane_stub(monkeypatch, play)
    # An older result in the folder must not stand in for the stalled run.
    _write_run(tmp_path, "malpasset", summary={"correctness": [{"case": "a", "passed": True}]})

    code = main(
        [
            *("--suites", "malpasset,dambreak", "--stall-retries", "1", "--stall-pause", "0"),
            *("--output-dir", str(tmp_path)),
        ]
    )

    assert started == ["dambreak", "malpasset", "malpasset"] and code == 1
    result = load_suite(BY_NAME["malpasset"], tmp_path)
    assert result.status == "STALLED" and result.summary is None and result.counts is None
    assert result.record is not None and result.record.exit_code == 1
    assert [a["status"] for a in result.record.attempts or []] == ["STALLED", "STALLED"]
    assert not (tmp_path / "malpasset" / "summary.json").exists()
    [invocation] = read_invocations(tmp_path)
    assert invocation.statuses == {"malpasset": "STALLED", "dambreak": "PASS"}
    # The stalled attempt's short time is not what the benchmark takes.
    assert expected_durations(tmp_path, ["malpasset"], "standard")["malpasset"].seconds == (
        report.DEFAULT_EXPECTED_S
    )
    assert "STALLED" in render_html(tmp_path)


def test_a_marker_from_a_run_that_recovered_and_passed_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def play(suite: str, folder: Path, lanes: Lanes) -> int:
        del lanes
        (folder / report.STALL_JSON).write_text("{}", encoding="utf-8")
        return _passing([suite], folder)

    _lane_stub(monkeypatch, play)
    record = report.run_suite(BY_NAME["dambreak"], tmp_path, RunOptions())
    assert record is not None and record.status == "PASS"


def test_a_stalled_run_is_not_tried_again_when_the_retry_would_pass_the_time() -> None:
    started: list[str] = []
    schedule = Schedule(
        until=_local_now() + timedelta(seconds=30),
        expected={"a": Expected(1.0, "last run")},
        stall_retries=2,
        stall_pause_s=3600.0,
    )

    def run() -> RunRecord:
        started.append("a")
        return _record("dambreak", status="STALLED")

    assert run_lanes([Task("a", True, run)], 1, Lanes(), schedule) == []
    assert started == ["a"]
