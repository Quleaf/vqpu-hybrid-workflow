"""A stand-in engine for tests: it answers with the counts it is told to and simulates nothing.

Everything above the engine can be tested with it: the device hook, the generic
transpile, seeds, batching, usage accounting, error mapping. Only what a real
simulator returns needs a real simulator.

    from qbitbridge.sim import BackendSpec, run_circuits
    from qbitbridge.sim.testing import fake_engine

    with fake_engine(lambda circuit, shots, seed: {"00": shots}) as engine:
        result = run_circuits(BackendSpec(), [circuit], shots=100)
    assert engine.calls[0].shots == 100

A real engine also says how it ran each circuit, which need not be what it was
asked for. ``reports`` makes the stand-in do the same:

    with fake_engine(reports={"method": "stabilizer", "device": "CPU"}):
        result = run_circuits(BackendSpec(device="GPU"), [circuit], shots=100)
    assert result.device == "CPU"

The stand-in replaces an engine for the current process only. Workers in other
processes, such as those of a Dask cluster, still build the real engine.
"""

from __future__ import annotations

import time
import threading
from types import SimpleNamespace
from typing import Any
from contextlib import contextmanager
from dataclasses import field, dataclass
from collections.abc import Mapping, Callable, Iterator, Sequence

from . import engines
from .spec import BackendSpec

__all__ = ["FakeBackend", "FakeCall", "FakeEngine", "fake_engine"]

# what the stand-in says about a circuit it ran: the same for every circuit, or worked out from the circuit
Reports = Callable[[Any], Mapping[str, Any]] | Mapping[str, Any]
CountsSource = Callable[[Any, int, "int | None"], Mapping[str, int]] | Mapping[str, int] | Sequence[Mapping[str, int]]


@dataclass
class FakeCall:
    """One ``backend.run`` call as the stand-in saw it."""

    spec: BackendSpec
    circuits: list
    shots: int
    seeds: list  # one entry per circuit; None when the call gave no seed
    options: dict = field(default_factory=dict)


class _FakeResult:
    def __init__(self, counts: list[dict[str, int]], said: list[dict]) -> None:
        self._counts = counts
        self.results = [SimpleNamespace(success=True, status="DONE", metadata=metadata) for metadata in said]
        self.success = True
        self.status = "COMPLETED"

    def get_counts(self, experiment: int | None = None) -> Any:
        if experiment is None:
            return self._counts[0] if len(self._counts) == 1 else list(self._counts)
        return self._counts[experiment]


class _FakeJob:
    def __init__(self, result: _FakeResult) -> None:
        self._result = result

    def result(self) -> _FakeResult:
        return self._result


class FakeBackend:
    """Looks like an ``AerSimulator`` to :func:`qbitbridge.sim.run_circuits`; runs nothing."""

    def __init__(self, engine: FakeEngine, spec: BackendSpec) -> None:
        self._engine = engine
        self.spec = spec
        self.backend_version = engine.version
        self.options = SimpleNamespace(precision=engine.precision or spec.precision)

    def run(self, run_input: Any, shots: int = 1024, seed_simulator: Any = None, **options: Any) -> _FakeJob:
        circuits = list(run_input) if isinstance(run_input, (list, tuple)) else [run_input]
        if isinstance(seed_simulator, (list, tuple)):
            seeds = list(seed_simulator)
        elif seed_simulator is None:
            seeds = [None] * len(circuits)
        else:
            seeds = [seed_simulator + i for i in range(len(circuits))]
        counts = self._engine._answer(self.spec, circuits, int(shots), seeds, options)
        return _FakeJob(_FakeResult(counts, [self._engine._report_on(circuit) for circuit in circuits]))


class FakeEngine:
    """The stand-in behind :func:`fake_engine`.

    Args:
        counts: what a circuit 'measures'. A callable ``(circuit, shots, seed) -> counts``, one counts
            dictionary used for every circuit, or a sequence of dictionaries handed out in call order.
            The default puts every shot on the all-zeros bitstring.
        version: reported as the engine version.
        delay: seconds each circuit takes, to make concurrency visible.
        reports: what the engine says about each circuit it ran, such as ``{"method": "stabilizer",
            "device": "CPU"}``; a dictionary for every circuit, or a callable ``circuit -> dictionary``.
            By default it says nothing.
        precision: the precision its back ends run with whatever is asked for; the one asked for when None.

    Attributes:
        calls: every ``backend.run`` call, in order.
        specs: the spec of every back end built, in order.
        max_in_flight: the largest number of ``backend.run`` calls that overlapped.
    """

    def __init__(
        self,
        counts: CountsSource | None = None,
        *,
        version: str = "0.0-fake",
        delay: float = 0.0,
        reports: Reports | None = None,
        precision: str | None = None,
    ) -> None:
        self._counts = counts
        self._reports = reports
        self.precision = precision
        self._queue = list(counts) if isinstance(counts, (list, tuple)) else None
        self.version = version
        self.delay = delay
        self.calls: list[FakeCall] = []
        self.specs: list[BackendSpec] = []
        self.max_in_flight = 0
        self._in_flight = 0
        self._lock = threading.Lock()

    @property
    def circuits(self) -> list:
        """Every circuit that reached the engine, in call order."""
        return [circuit for call in self.calls for circuit in call.circuits]

    def make_backend(self, spec: BackendSpec) -> FakeBackend:
        with self._lock:
            self.specs.append(spec)
        return FakeBackend(self, spec)

    def _report_on(self, circuit: Any) -> dict:
        return dict((self._reports(circuit) if callable(self._reports) else self._reports) or {})

    def _counts_for(self, circuit: Any, shots: int, seed: int | None) -> dict[str, int]:
        if callable(self._counts):
            counts = self._counts(circuit, shots, seed)
        elif self._queue is not None:
            with self._lock:
                if not self._queue:
                    raise AssertionError("the fake engine was asked for more counts than it was given")
                counts = self._queue.pop(0)
        elif self._counts is not None:
            counts = self._counts
        else:
            counts = {"0" * max(1, getattr(circuit, "num_clbits", 1)): shots}
        return dict(counts)

    def _answer(self, spec: BackendSpec, circuits: list, shots: int, seeds: list, options: dict) -> list[dict]:
        with self._lock:
            self.calls.append(FakeCall(spec=spec, circuits=circuits, shots=shots, seeds=seeds, options=options))
            self._in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self._in_flight)
        try:
            answers = []
            for circuit, seed in zip(circuits, seeds):
                if self.delay:
                    time.sleep(self.delay)
                answers.append(self._counts_for(circuit, shots, seed))
            return answers
        finally:
            with self._lock:
                self._in_flight -= 1

    @contextmanager
    def installed(self, engine_id: str = "aer") -> Iterator[FakeEngine]:
        """Answer for ``engine_id`` in this process until the block ends."""
        if engine_id not in engines.ENGINE_IDS:
            raise ValueError(f"unknown engine {engine_id!r}; the known engines are: {', '.join(engines.ENGINE_IDS)}")
        previous = engines._FACTORIES[engine_id]
        engines._FACTORIES[engine_id] = self.make_backend
        try:
            yield self
        finally:
            engines._FACTORIES[engine_id] = previous


@contextmanager
def fake_engine(
    counts: CountsSource | None = None,
    *,
    engine_id: str = "aer",
    version: str = "0.0-fake",
    delay: float = 0.0,
    reports: Reports | None = None,
    precision: str | None = None,
) -> Iterator[FakeEngine]:
    """Replace ``engine_id`` with a :class:`FakeEngine` for the duration of the block."""
    engine = FakeEngine(counts, version=version, delay=delay, reports=reports, precision=precision)
    with engine.installed(engine_id):
        yield engine
