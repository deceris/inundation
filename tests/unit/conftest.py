"""Shared setup for the unit tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from inundation.tuning import ALLOW_UNVERIFIED_MESH_ENV

from ._fixtures import COLLECTED_IDS, SLOW_IDS, mark_gpu_tests

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture(scope="session", autouse=True)
def allow_unverified_mesh() -> Iterator[None]:
    """Let the tests' synthetic meshes, which pavé never judged, through the verdict gate.

    Session scope, because a module's shared fixtures load meshes before any
    function-scoped fixture runs. test_mesh_verdict.py removes the variable to test the
    gate itself.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(ALLOW_UNVERIFIED_MESH_ENV, "1")
        yield


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Before ``-m`` selects: set ``gpu`` on tests that need a device; note which are ``slow``."""
    mark_gpu_tests(items)
    COLLECTED_IDS.update(item.nodeid for item in items)
    SLOW_IDS.update(item.nodeid for item in items if item.get_closest_marker("slow"))
