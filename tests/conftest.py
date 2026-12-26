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


class RecordingReporter:
    """A reporter that keeps every call, in order, as ``(method name, arguments...)`` tuples."""

    def __init__(self) -> None:
        self.events: list[tuple] = []

    def step_started(self, seq, key, title, kind, detail):
        self.events.append(("step_started", seq, key, title, kind, dict(detail)))

    def step_updated(self, seq, detail):
        self.events.append(("step_updated", seq, dict(detail)))

    def step_finished(self, seq, status, detail, seconds):
        self.events.append(("step_finished", seq, status, dict(detail), seconds))

    def output(self, key, value):
        self.events.append(("output", key, value))

    def named(self, name: str) -> list[tuple]:
        return [event for event in self.events if event[0] == name]

    @property
    def steps(self) -> list[tuple]:
        """``(seq, key, kind, final status)`` of every step, in the order they started."""
        final = {event[1]: event[2] for event in self.named("step_finished")}
        return [(event[1], event[2], event[4], final.get(event[1], "running")) for event in self.named("step_started")]

    @property
    def outputs(self) -> dict:
        """The last value reported for each output."""
        return {event[1]: event[2] for event in self.named("output")}


@pytest.fixture
def recorder() -> RecordingReporter:
    return RecordingReporter()


@pytest.fixture(scope="session")
def prefect_harness():
    """A temporary Prefect API for the whole session, so flows run without a server being set up."""
    from prefect.testing.utilities import prefect_test_harness

    with prefect_test_harness(server_startup_timeout=120):
        yield
