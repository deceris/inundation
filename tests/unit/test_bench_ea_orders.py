# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportAttributeAccessIssue=false
"""The --scheme and --schemes switches of EA Tests 2, 3 and 4 (no GPU).

First order stays the default, so a run without the switch is the run it was before; MUSCL
is refused before any run on a backend that does not have it, and an unknown order is
refused too.
"""

from __future__ import annotations

import importlib
import sys
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

MODULES = (
    "inundation.bench.floodplain_depressions",
    "inundation.bench.momentum_obstruction",
    "inundation.bench.flood_propagation",
)


@pytest.mark.parametrize("name", MODULES)
def test_first_order_is_the_default(name: str) -> None:
    module = importlib.import_module(name)
    args = module._build_parser().parse_args([])
    assert args.schemes is None
    assert module._build_spec(args).scheme == "fv1_heun"


@pytest.mark.parametrize("name", MODULES)
@pytest.mark.parametrize(
    "argv",
    [
        ["--schemes", "muscl_heun", "--backends", "fixed_dt_batch_barrier"],
        [
            "--schemes",
            "fv1_heun,muscl_heun",
            "--backends",
            "gpu_resident_batch,fixed_dt_batch_barrier",
        ],
        ["--schemes", "second_order"],
    ],
)
def test_an_order_the_run_cannot_take_is_refused_before_running(
    name: str, argv: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = importlib.import_module(name)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [name, "--output-dir", str(out), *argv])
    assert module.main() == 2
    assert not out.exists()
