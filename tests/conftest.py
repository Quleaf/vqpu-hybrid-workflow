"""Shared fixtures.

Tests marked ``sim`` execute circuits on a real engine and are meant for a
cluster (``scripts/run_sim_tests.sh``); they take the engine and device from the
``QBB_TEST_ENGINE`` (default ``aer``) and ``QBB_TEST_DEVICE`` (default ``CPU``)
environment variables. Everything else uses the stand-in engine from
``qbitbridge.sim.testing`` and simulates nothing.
"""

import os

import pytest

from qbitbridge.sim import BackendSpec


@pytest.fixture
def sim_spec() -> BackendSpec:
    """The real back end the ``sim`` tests run on."""
    return BackendSpec(
        engine=os.environ.get("QBB_TEST_ENGINE", "aer"),
        device=os.environ.get("QBB_TEST_DEVICE", "CPU").upper(),
    )
