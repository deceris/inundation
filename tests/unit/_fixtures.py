"""Shared test constants and CPU-only solver stubs."""

from __future__ import annotations

import functools
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import NoReturn

    import numpy as np
    from numpy.typing import NDArray

    from inundation.mesh.geometry import MeshGeometry

TEST_MESH_SMALL_FOOTPRINT = 100
TEST_MESH_LARGE_FOOTPRINT = 10_000
TEST_GPU_FREE_BYTES = 1000

# The published EA benchmark inputs needed by the loader tests are tracked in
# benchmark_assets/. Tests still skip when a partial source distribution omits it.
EA_DATASET_ROOT = Path(__file__).resolve().parents[2] / "benchmark_assets"

requires_ea_dataset = pytest.mark.skipif(
    not EA_DATASET_ROOT.is_dir(),
    reason=f"EA benchmark dataset not present at {EA_DATASET_ROOT}; unpack it to run this test",
)


@functools.cache
def vulkan_available() -> bool:
    """True when kp can create a Vulkan device and glslang can compile shaders.

    Probed in a subprocess: without a portability-enabled driver
    ``kp.Manager()`` can hang or abort rather than raise.
    """
    if shutil.which("glslangValidator") is None:
        return False
    try:
        probe = subprocess.run(  # noqa: S603
            [sys.executable, "-c", "import kp; kp.Manager()"],
            capture_output=True,
            timeout=60,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False
    return probe.returncode == 0


requires_vulkan = pytest.mark.skipif(
    not vulkan_available(),
    reason="no Vulkan device (kp.Manager() failed) or no glslang compiler",
)


def mark_gpu_tests(items: Iterable[pytest.Item]) -> None:
    """Add the ``gpu`` marker to each test that carries ``requires_vulkan``.

    ``pytest -m "not gpu"`` then leaves those tests out instead of skipping them one by
    one, and ``-m gpu`` picks exactly them, whatever file they are in.
    """
    for item in items:
        if any(mark == requires_vulkan.mark for mark in item.iter_markers(name="skipif")):
            item.add_marker(pytest.mark.gpu)


# Every test of the collected files, before -m or -k drops any, and those of them that
# carry `slow`; conftest.py fills both and test_bench_report.py checks that each file
# keeps a test for the quick level.
COLLECTED_IDS: set[str] = set()
SLOW_IDS: set[str] = set()


def slow_cases(values: Iterable[object], *slow: object) -> list[object]:
    """``values`` for ``parametrize``, with the ``slow`` marker on the cases named after them.

    For a parameter list that several tests share while only some of its cases are slow
    in the test at hand; a list of one test takes ``pytest.param(..., marks=pytest.mark.slow)``
    directly. A tuple is one case of several arguments. Naming a case that is not in
    ``values`` is an error, so a renamed case cannot lose its marker unnoticed.
    """
    cases = list(values)
    unknown = [case for case in slow if case not in cases]
    if unknown:
        raise ValueError(f"slow cases that are not in the parameter list: {unknown}")

    def marked(case: object) -> object:
        if case not in slow:
            return case
        args = cast("tuple[object, ...]", case) if isinstance(case, tuple) else (case,)
        return pytest.param(*args, marks=pytest.mark.slow)

    return [marked(case) for case in cases]


_SOLVER_CLASS_BY_MODULE = {
    "inundation.vulkan.baseline": "SWESolverBaseline",
    "inundation.vulkan.fixed_dt_batch_barrier": "SWESolverFixedDtBatchBarrier",
    "inundation.vulkan.gpu_resident_batch": "SWESolverGpuResidentBatch",
}


class CapturingSolver:
    """CPU-only stand-in for every Vulkan backend, used by ``prepare()`` tests.

    Keeps the geometry and roughness array ``prepare()`` handed to the solver so
    tests can assert on them without a GPU or a Vulkan driver.
    """

    def __init__(
        self,
        geom: MeshGeometry,
        _spv: dict[str, object],
        _h0: NDArray[np.float32],
        _hu0: NDArray[np.float32],
        _hv0: NDArray[np.float32],
        n0: NDArray[np.float32],
        **kwargs: object,
    ) -> None:
        self.geom = geom
        self.n0 = n0.copy()
        # The real backends take these as explicit keywords; recording them lets
        # tests pin prepare()'s solver wiring without a GPU.
        self.kwargs = kwargs
        self.links: object | None = None
        self.infiltration: NDArray[np.float32] | None = None
        self.infiltration_final: NDArray[np.float32] | None = None
        self.infiltration_scale: NDArray[np.float32] | None = None

    def set_links(self, table: object) -> None:
        self.links = table

    def set_infiltration(
        self,
        rate: NDArray[np.float32],
        final: NDArray[np.float32] | None = None,
        scale_m: NDArray[np.float32] | None = None,
    ) -> None:
        self.infiltration = rate.copy()
        self.infiltration_final = None if final is None else final.copy()
        self.infiltration_scale = None if scale_m is None else scale_m.copy()


def _no_shaders(flux: str = "hllc", eddy_alpha: float = 0.0) -> dict[str, object]:  # noqa: ARG001
    """Stand-in for ``_compile_solver_shaders`` that skips GLSL compilation."""
    return {}


def stub_solver_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the Vulkan backends and shader compilation with CPU-only stubs.

    ``SWEWorkflow.prepare()`` then runs on any machine; the installed stub is
    ``CapturingSolver``.
    """
    from inundation import workflow as workflow_module

    for module_name, class_name in _SOLVER_CLASS_BY_MODULE.items():
        module = types.ModuleType(module_name)
        setattr(module, class_name, CapturingSolver)
        monkeypatch.setitem(sys.modules, module_name, module)
    monkeypatch.setattr(workflow_module, "_compile_solver_shaders", _no_shaders)


def forbid_mesh_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make any mesh-file load inside the workflow fail the test."""
    from inundation import workflow as workflow_module

    def _fail(_path: str) -> NoReturn:
        pytest.fail("this code path must not read a mesh file")

    monkeypatch.setattr(workflow_module, "load_mesh_file", _fail)
