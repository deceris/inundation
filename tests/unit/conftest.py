"""Shared setup for the unit tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from inundation.tuning import ALLOW_UNVERIFIED_MESH_ENV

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
