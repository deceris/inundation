"""Shared setup for the unit tests."""

from __future__ import annotations

import pytest

from inundation.tuning import ALLOW_UNVERIFIED_MESH_ENV


@pytest.fixture(autouse=True)
def allow_unverified_mesh(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the tests' synthetic meshes, which pavé never judged, through the verdict gate.

    test_mesh_verdict.py removes the variable to test the gate itself.
    """
    monkeypatch.setenv(ALLOW_UNVERIFIED_MESH_ENV, "1")
