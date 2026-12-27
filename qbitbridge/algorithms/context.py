"""The context a template runs in: back end, shots, progress reporting, cancellation, circuit execution.

A template's ``run`` function receives a :class:`FlowContext` and uses three
things from it:

* ``ctx.step(...)`` wraps each stage of the work, so whoever started the run
  can watch it progress;
* ``ctx.execute(circuits)`` runs circuits on the configured back end and
  returns their counts;
* ``ctx.check_cancelled()`` gives a long classical stage a place to stop.

Steps and outputs are reported from the flow body, on the driver. A worker task
never touches the reporter, so a reporter can be any ordinary object.

What ran where
--------------

A reporter that has the optional method ``batch_updated`` is also told about every
batch of circuits, so that whoever started the run can show what ran where, and
when: once when the batch is submitted and again at each change (see
:class:`Reporter`). A change is reported by the thread that learns of it, which
under Dask is mostly the event loop of the Dask client. What is guaranteed:

* The updates of a run come one at a time and in order, so those of each batch do
  too, and its status never goes back.
* :meth:`FlowContext.execute` returns, or raises, after the last update about its
  batches, so a step ends after what ran in it. Only a reporter that blocks for
  seconds breaks this.
* A batch is ``"completed"`` when its result has been collected and not when its
  worker is through with it, so the completed batches are the ones counted in
  ``usage``. In between it is ``"running"`` with ``finished_at`` set.

How this is done is described in :mod:`qbitbridge.algorithms.progress`.

How circuits are put into batches
---------------------------------

Handing a batch to a worker costs a tenth of a second or more, whatever is in it, while a small circuit
computes in a few milliseconds. A large circuit takes minutes, and then a batch should hold nothing else, so
that the work spreads evenly and a cancelled run stops soon. How long a circuit takes is not known
beforehand, so two things work together (inside a flow; outside one nothing is handed over, and a batch
is one circuit):

* The circuits of a call are shared out over ``limits.max_parallel`` batches. As soon as a batch has
  returned, and said how long a circuit takes, later ones are made to hold at least
  :attr:`FlowContext.least_seconds` and at most :attr:`FlowContext.most_seconds` of work.
* A worker starts no further circuit once it has been at a batch for :attr:`FlowContext.most_seconds`. It returns
  what it has, and the rest is submitted again. So a wrong guess costs one hand-over, and large
  circuits end up in a batch each.

The time budget
---------------

``Limits.max_run_seconds`` is wall time counted from the moment the first circuit
of the run starts to compute. The time a run waits for its first worker does not
count; whatever comes after that moment does, a later wait included. The budget
bounds the circuits: it is looked at before a batch is submitted and while one is
computing, and never once the last circuit has returned, so a result that exists
is not thrown away for being late.

How the start is learned depends on the task runner:

* Outside a flow the batch starts in this very thread.
* Prefect's own runners hold a ``concurrent.futures.Future``, which says that it
  is running. It is asked whenever the wait for a batch is interrupted, a few
  times per second.
* Under Dask a future looks the same whether its task is queued or computing, so
  the worker says it: the circuit task writes an event to Dask's event log as it
  starts, and the scheduler passes it on to this process (see
  :mod:`qbitbridge.algorithms.batches`).
* Every batch also reports with its result how long it was at work, which gives
  the start in hindsight, should a task runner offer none of the above.

All of them are put on this process's own clock, so the clocks of two hosts are
never compared.

Prefect is imported only inside :meth:`FlowContext.execute`, and only to find
out whether a flow is running.
"""

from __future__ import annotations

import time
import logging
import weakref
import threading
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, runtime_checkable
from contextlib import contextmanager
from collections import deque
from dataclasses import field, replace, dataclass
from collections.abc import Callable, Iterator, Sequence

from qbitbridge.sim import BackendSpec

from .base import (
    Limits,
    OutputSpec,
    OutputError,
    RunCancelled,
    LimitExceeded,
    validate_output,
)
from .batches import TOPIC, Batch, Leftovers, hear
from .progress import BatchReports, BatchProgress

if TYPE_CHECKING:  # pragma: no cover
    from qiskit import QuantumCircuit

    from qbitbridge.sim import RunResult

__all__ = [
    "STEP_KINDS",
    "STEP_STATUSES",
    "FlowContext",
    "LoggingReporter",
    "NullReporter",
    "Reporter",
    "StepHandle",
]

logger = logging.getLogger("qbitbridge.algorithms")

STEP_KINDS: tuple[str, ...] = ("classical", "circuits")
STEP_STATUSES: tuple[str, ...] = ("running", "completed", "failed", "cancelled")


@runtime_checkable
class Reporter(Protocol):
    """Receives a run's progress. Every ``detail`` is a small JSON-serialisable dictionary.

    A reporter may have one more method. It is optional, and therefore not declared below: an object
    without it is a ``Reporter`` as well. ::

        def batch_updated(self, batch: dict) -> None

    It is called when a batch of circuits is submitted and whenever something about it changes, each time
    with all that is known about the batch, in a dictionary the reporter may keep:

    ================== ============= ==================================================================
    key                type          meaning
    ================== ============= ==================================================================
    ``n``              int           number within the run, from 1, in order of submission
    ``step``           int or None   ``seq`` of the innermost step that was open when it was submitted
    ``first_circuit``  int           index of its first circuit within the run, from 0
    ``circuits``       int           how many circuits it holds; once it is completed, how many of them it
                                     has run (the others are in a later batch)
    ``qubits``         int           the width of the widest of them, as the template built it
    ``shots``          int           shots per circuit
    ``status``         str           ``"waiting"``, ``"running"``, then ``"completed"``, ``"failed"`` or
                                     ``"cancelled"``
    ``submitted_at``   float         when it was handed to the task runner
    ``started_at``     float or None when a worker (last) started it; None if that is not known
    ``finished_at``    float or None when its worker was through with it or, failing that, when its
                                     result was collected or the run gave up on it
    ``worker``         str or None   Dask address of the worker that (last) started it; None outside Dask
    ``starts``         int           how often it was started: more than once if a worker was lost
    ``engine_seconds`` float or None how long the engine call took; None until it is completed
    ================== ============= ==================================================================

    The times are ``time.time()`` of this process, never of a worker.

    ``"failed"`` is the batch whose error ended the run. The others that were out at that moment, and all of
    them when the run was cancelled or its time was spent, are ``"cancelled"``, although one that was
    computing runs to its end. Nothing more is said about a batch after one of the last three.

    The other methods are called by the thread the run is in. This one can be called by any thread,
    Dask's event loop included, though never by two at once. So it must not block, and it must not
    call back into the context when it is not in the run's own thread. What it raises is logged and
    does not harm the run.
    """

    def step_started(self, seq: int, key: str, title: str, kind: str, detail: dict) -> None:
        """Step ``seq`` (numbered from 1) began. ``kind`` is ``"classical"`` or ``"circuits"``."""

    def step_updated(self, seq: int, detail: dict) -> None:
        """Step ``seq`` has new detail; ``detail`` is the whole detail, not a difference."""

    def step_finished(self, seq: int, status: str, detail: dict, seconds: float) -> None:
        """Step ``seq`` ended as ``"completed"``, ``"failed"`` or ``"cancelled"`` after ``seconds``."""

    def output(self, key: str, value: Any) -> None:
        """An output value is available. May be called repeatedly for one key; the last value wins."""


class NullReporter:
    """Ignores everything."""

    def step_started(self, seq: int, key: str, title: str, kind: str, detail: dict) -> None:
        return None

    def step_updated(self, seq: int, detail: dict) -> None:
        return None

    def step_finished(self, seq: int, status: str, detail: dict, seconds: float) -> None:
        return None

    def output(self, key: str, value: Any) -> None:
        return None

    def batch_updated(self, batch: dict) -> None:
        return None


class LoggingReporter:
    """Logs each call; used by the command line. Batches, of which there can be thousands, at debug level."""

    def __init__(self, log: logging.Logger | None = None, level: int = logging.INFO) -> None:
        self._log = log or logger
        self._level = level

    def step_started(self, seq: int, key: str, title: str, kind: str, detail: dict) -> None:
        self._log.log(self._level, "step %d [%s] %s: started (%s)%s", seq, key, title, kind, _suffix(detail))

    def step_updated(self, seq: int, detail: dict) -> None:
        self._log.log(self._level, "step %d: %s", seq, _suffix(detail).lstrip() or "updated")

    def step_finished(self, seq: int, status: str, detail: dict, seconds: float) -> None:
        self._log.log(self._level, "step %d: %s in %.2f s%s", seq, status, seconds, _suffix(detail))

    def output(self, key: str, value: Any) -> None:
        self._log.log(self._level, "output %s is available", key)

    def batch_updated(self, batch: dict) -> None:
        self._log.debug("batch %s:%s", batch["n"], _suffix({key: batch[key] for key in batch if key != "n"}))


def _suffix(detail: dict) -> str:
    return " " + ", ".join(f"{name}={value}" for name, value in detail.items()) if detail else ""


class StepHandle:
    """The step a ``with ctx.step(...)`` block is in.

    Attributes:
        seq: the step's number within the run, starting at 1.
        detail: the step's current detail.
    """

    def __init__(self, context: FlowContext, seq: int, kind: str, detail: dict) -> None:
        self._context = context
        self.seq = seq
        self.kind = kind
        self.detail = detail

    def update(self, **detail: Any) -> None:
        """Merge ``detail`` into the step's detail and report it."""
        self.detail.update(detail)
        self._context._report("step_updated", self.seq, dict(self.detail))


class _Finished:
    """A batch that already ran, shaped like a future."""

    def __init__(self, result: RunResult) -> None:
        self._result = result

    def result(self) -> RunResult:
        return self._result


# What a run reports about each circuit it ran. Circuits of one run can differ in these, and all that
# occurred is reported, joined by "+".
_SAID_PER_CIRCUIT = ("device", "precision", "method", "sampling_mode")

# Metadata of a batch that is not passed on in ``engine_info``: a host name is not for a result file,
# and the times at work are only there for the time budget and the size of the batches.
_NOT_PASSED_ON = ("hostname", "task_seconds", "circuit_seconds")


def _run_inline(spec: BackendSpec, circuits: list, shots: int) -> _Finished:
    from qbitbridge import sim

    return _Finished(sim.run_circuits(spec, circuits, shots))


def _never_cancelled() -> bool:
    return False


def _new_usage() -> dict:
    return {"circuits": 0, "shots": 0, "engine_seconds": 0.0}


@dataclass
class FlowContext:
    """What a template's ``run`` function works with. Use one context per run.

    Attributes:
        backend: how circuits are simulated.
        shots: shots per circuit, unless :meth:`execute` is told otherwise.
        reporter: receives step events and outputs.
        is_cancelled: returns True once the run should stop.
        limits: the limits in effect; None means the template's own.
        usage: ``{"circuits": int, "shots": int, "engine_seconds": float}``, kept up to date by :meth:`execute`.
            ``engine_seconds`` is the time of all engine calls added up, the start-up of the engine in
            each of them included. Batches that ran side by side each count in full, so it can be more
            than the time the run took, and it is not a measure of how fast an engine simulates.
        engine_info: what the engine, and the process it ran in, said about the circuits
            :meth:`execute` has run: ``{"id", "version", "device", "precision", "method",
            "reported_by_engine", "qiskit_version", "batch_job_id", ...}``. ``device``,
            ``precision``, ``method`` and ``sampling_mode`` cover every circuit of the run so far,
            joined by ``+`` where circuits ran differently; ``reported_by_engine`` is False as soon
            as one of them is what was asked for and not what the engine said. The rest is from the
            latest batch. Empty until something has run.
        flow_run_id: the id of the Prefect flow run that executes this run, as a string. None until
            ``run_algorithm`` has started the flow; it is set before the template's first step, so
            a reporter can read it as soon as it is called.
    """

    backend: BackendSpec
    shots: int
    reporter: Reporter = field(default_factory=NullReporter)
    is_cancelled: Callable[[], bool] = _never_cancelled
    limits: Limits | None = None
    usage: dict = field(default_factory=_new_usage)

    engine_info: dict = field(default_factory=dict, init=False)
    flow_run_id: str | None = field(default=None, init=False)
    _seq: int = field(default=0, init=False, repr=False)
    _open_steps: list = field(default_factory=list, init=False, repr=False)
    _run_limits: Limits | None = field(default=None, init=False, repr=False)
    _output_specs: dict | None = field(default=None, init=False, repr=False)
    # when the first circuit began to compute, on this process's monotonic clock; None until it is known
    _began: float | None = field(default=None, init=False, repr=False)
    _began_lock: Any = field(default_factory=threading.Lock, init=False, repr=False, compare=False)
    # a weak reference to the Dask client that passes on what workers say about the batches, if there is one
    _listening: Any = field(default=None, init=False, repr=False, compare=False)
    # batches submitted by execute() and not yet collected, oldest first
    _in_flight: deque = field(default_factory=deque, init=False, repr=False, compare=False)
    # batches that were out when a call of execute() raised, until they finish
    _leftovers: Leftovers = field(default_factory=Leftovers, init=False, repr=False, compare=False)
    # what the reporter is told about the batches; its lock may be taken under _lock, never the other way round
    _batch_reports: Any = field(default=None, init=False, repr=False, compare=False)
    # how long a circuit was last seen to take on a worker; None until a batch has said it
    _circuit_seconds: float | None = field(default=None, init=False, repr=False, compare=False)
    _lock: Any = field(default_factory=threading.RLock, init=False, repr=False, compare=False)
    _stop: Any = field(default_factory=threading.Event, init=False, repr=False, compare=False)

    # seconds between looks at the cancellation flag while a batch is running
    poll_seconds: ClassVar[float] = 0.2
    # circuits per batch, that is per worker task. None: as described under "How circuits are put into
    # batches" at the top of this module. With a number every batch holds that many, however long they take.
    batch_size: ClassVar[int | None] = None
    # seconds of work a batch should hold at least, as far as there are circuits for it
    least_seconds: ClassVar[float] = 0.25
    # seconds after which a worker starts no further circuit of a batch
    most_seconds: ClassVar[float] = 1.0
    # circuits per batch at most; they travel to the worker together
    most_circuits: ClassVar[int] = 100

    def __post_init__(self) -> None:
        self._batch_reports = BatchReports(self._report_batch)

    # --- set up by the runner ----------------------------------------------------------------

    def _bind(self, limits: Limits, outputs: Sequence[OutputSpec]) -> None:
        """Tie the context to one run of one template: its effective limits, outputs and time budget."""
        self._run_limits = limits
        self._output_specs = {output.key: output for output in outputs}
        self._began = None

    def _limits_in_effect(self) -> Limits | None:
        return self._run_limits if self._run_limits is not None else self.limits

    def _computing_at(self, moment: float) -> None:
        """Note that a circuit of the run was computing at ``moment``. The earliest one starts the time budget."""
        # A lock of its own: Dask's event loop calls this, and must not wait for a submission in progress.
        with self._began_lock:
            if self._began is None or moment < self._began:
                self._began = moment

    def _check_budget(self) -> None:
        """Raise when the time budget is used up. Call this only while there are circuits left to run or wait for."""
        if self._run_limits is None or self._began is None:
            return
        budget = self._run_limits.max_run_seconds
        if time.monotonic() - self._began >= budget:
            raise LimitExceeded(
                f"the run used up its time budget of {budget} s, counted from the start of its first circuit"
            )

    def _report(self, method: str, *args: Any, optional: bool = False) -> None:
        # Progress is display data: a reporter that fails must not fail the run.
        try:
            if optional and getattr(self.reporter, method, None) is None:
                return
            getattr(self.reporter, method)(*args)
        except Exception as error:
            logger.warning("the reporter failed in %s: %s: %s", method, type(error).__name__, error)

    def _report_batch(self, batch: dict) -> None:
        self._report("batch_updated", batch, optional=True)

    # --- for templates -----------------------------------------------------------------------

    def _cancelled(self) -> bool:
        return self._stop.is_set() or bool(self.is_cancelled())

    def check_cancelled(self) -> None:
        """Raise :class:`RunCancelled` if the run has been cancelled.

        A run is cancelled once ``is_cancelled()`` returns True or :meth:`cancel_in_flight` was called.
        """
        if self._cancelled():
            raise RunCancelled("the run was cancelled")

    @contextmanager
    def step(self, key: str, title: str, kind: str = "classical", **detail: Any) -> Iterator[StepHandle]:
        """Report the enclosed block as one step of the run.

        Steps are numbered from 1 in the order they start. The step is reported as started on entry
        and as ``"completed"`` on a normal exit. If the block raises, the step is reported as
        ``"failed"`` (``"cancelled"`` for :class:`RunCancelled`) and the exception continues.

        Args:
            key: a short stable name, such as ``"build"``.
            title: what the step does, for display.
            kind: ``"classical"``, or ``"circuits"`` for a step that executes circuits.
            **detail: small JSON-serialisable facts about the step.

        Raises:
            RunCancelled: the run was already cancelled; no step is started.
        """
        if kind not in STEP_KINDS:
            raise ValueError(f"unknown step kind {kind!r}; the kinds are: {', '.join(STEP_KINDS)}")
        self.check_cancelled()
        self._seq += 1
        handle = StepHandle(self, self._seq, kind, dict(detail))
        self._report("step_started", handle.seq, key, title, kind, dict(handle.detail))
        self._open_steps.append(handle)
        started = time.monotonic()
        status = "completed"
        try:
            yield handle
        except RunCancelled:
            status = "cancelled"
            raise
        except BaseException as error:
            status = "failed"
            handle.detail["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            self._open_steps.remove(handle)
            self._report("step_finished", handle.seq, status, dict(handle.detail), time.monotonic() - started)

    def output(self, key: str, value: Any) -> None:
        """Publish an output value before the run ends, for example a curve that grows as results arrive.

        The value a template finally returns for ``key`` replaces it. Inside a run started by
        ``run_algorithm`` the value is checked against the template's declared outputs first.

        Raises:
            OutputError: ``key`` is not a declared output, or ``value`` does not have its type's shape.
        """
        if self._output_specs is not None:
            spec = self._output_specs.get(key)
            if spec is None:
                raise OutputError(f"{key!r} is an undeclared output; declared: {sorted(self._output_specs)}")
            validate_output(spec, value)
        self._report("output", key, value)

    def check_circuit(self, circuit: QuantumCircuit, shots: int | None = None) -> int:
        """Make sure, before anything is submitted, that ``circuit`` can run with ``shots`` shots.

        A template's plan knows the width of the circuits it builds. What runs can be wider: placing a
        circuit on a device moves its qubits through others. When the back end has a ``prepare`` hook,
        the hook is called here as it will be called on the worker, and whatever it raises because the
        circuit is too wide, would take too long or cannot be placed goes up unchanged. How wide a
        placed circuit may be is for the hook to say, which knows the device and the engine;
        ``limits.max_qubits`` bounds the circuit as the template built it.

        Nothing is simulated. A template calls this with its largest circuit, and with the largest
        number of shots it will ask for, before its first call of :meth:`execute`.

        Args:
            circuit: a circuit as it would be given to :meth:`execute`.
            shots: the most shots a circuit like it will run with; the context's ``shots`` when None.

        Returns:
            The number of qubits of the circuit that will run.

        Raises:
            LimitExceeded: the circuit is wider than ``limits.max_qubits``.
            Exception: whatever the hook raises, unchanged.
        """
        limits = self._limits_in_effect()
        if limits is not None and circuit.num_qubits > limits.max_qubits:
            raise LimitExceeded(f"this run needs {circuit.num_qubits} qubits; the limit is {limits.max_qubits}")
        if self.backend.prepare is None:
            return int(circuit.num_qubits)
        ready, _ = self.backend.prepare(circuit, self.shots if shots is None else int(shots))
        return int(ready.num_qubits)

    def execute(self, circuits: Sequence[QuantumCircuit], shots: int | None = None) -> list[dict[str, int]]:
        """Run ``circuits`` on the configured back end and return their counts in input order.

        The circuits are split into batches (see "How circuits are put into batches" at the top of this
        module). Inside a Prefect flow each batch is submitted to the flow's task runner, with at most
        ``limits.max_parallel`` batches in flight (one when no limits are set). Outside a flow the
        batches run one after another in the calling thread. Circuit number ``n`` of the run,
        counting from 0 across calls, runs with seed ``backend.seed + n`` when a seed is set.

        Cancellation is looked for before every batch is submitted, while a batch is awaited, and
        after every batch, the last one included. Once it is seen, no further batch is submitted and
        :class:`RunCancelled` is raised without waiting for the batches that are out. A cancelled run
        never returns counts to carry on with. ``usage`` is updated as each batch returns, so it also
        counts a batch that finished just as the run was cancelled.

        The time budget is looked at before every submission and while a batch is awaited, never when
        nothing is left to wait for (see "The time budget" at the top of this module). A run whose
        budget ends stops like a cancelled one.

        Whatever makes this method raise, batches can still be out at that moment. The ones that have
        not started are cancelled. One that is computing cannot be interrupted: it runs to its end,
        its result is dropped, and :meth:`in_flight_keys` lists it until then. How to have it stop
        earlier is described under :meth:`cancel_in_flight`.

        Args:
            circuits: the circuits, each with its measurements.
            shots: shots per circuit; the context's ``shots`` when None.

        Raises:
            RunCancelled: the run was cancelled; batches not yet submitted never run. An error from a
                batch that arrives after the run was cancelled (the task runner reporting the future
                as cancelled, or its worker as lost) is reported as this too.
            LimitExceeded: the run would execute more circuits than ``limits.max_circuits``, or its
                time budget is spent.
            EngineUnavailable, EngineRunError: from the engine.
            Exception: any other failure of the task runner or a worker, unchanged, when the run was
                not cancelled.
        """
        circuits = list(circuits)
        shots = self.shots if shots is None else int(shots)
        self.check_cancelled()
        if not circuits:
            return []
        self._check_budget()

        limits = self._limits_in_effect()
        if limits is not None and self.usage["circuits"] + len(circuits) > limits.max_circuits:
            raise LimitExceeded(
                f"the run would execute {self.usage['circuits'] + len(circuits)} circuits; "
                f"the limit is {limits.max_circuits}"
            )
        max_parallel = max(1, limits.max_parallel) if limits is not None else 1

        step = self._open_steps[-1] if self._open_steps and self._open_steps[-1].kind == "circuits" else None
        if step is not None:
            step.detail["circuits_total"] = step.detail.get("circuits_total", 0) + len(circuits)
            step.detail.setdefault("circuits_done", 0)

        first = self.usage["circuits"]  # where circuit 0 of this call sits in the run
        submit = self._submitter()
        # what is still to be submitted, as (start, stop) within this call
        waiting: deque[tuple[int, int]] = deque([(0, len(circuits))])
        counts: list[Any] = [None] * len(circuits)

        def collect() -> None:
            with self._lock:
                batch = self._in_flight[0]
            result = self._await(batch)
            error = result.metadata.pop("error", None)  # of a circuit after the ones it holds
            if error is None:
                batch.progress.completed(result)
            else:
                batch.progress.failed()
            with self._lock:
                self._in_flight.popleft()
            self._batch_reports.deliver()
            counts[batch.start : batch.start + len(result.counts)] = result.counts
            if len(result.counts) < batch.size:  # its time was up: the rest comes next
                waiting.appendleft((batch.start + len(result.counts), batch.start + batch.size))
            self._account(result, shots)
            if step is not None:
                step.update(circuits_done=step.detail["circuits_done"] + len(result.counts))
            if error is not None:
                if self._cancelled():
                    raise RunCancelled("the run was cancelled") from error
                raise error

        try:
            while waiting or self._in_flight:
                if not waiting or len(self._in_flight) >= max_parallel:
                    collect()
                    # After the last batch as well: a run cancelled while that batch was computing must
                    # stop here, not hand its counts on to the stage that follows. The time budget is not
                    # looked at here: a batch that has returned is kept, and _await looks while it waits.
                    self.check_cancelled()
                    continue
                # Before every submission, not only when the window is full: once the run is seen
                # to be cancelled, or its time is up, no further batch may be handed over.
                self.check_cancelled()
                self._check_budget()
                start, stop = waiting.popleft()
                size = (
                    1 if submit is _run_inline and self.batch_size is None else self._size(len(circuits), max_parallel)
                )
                if start + size < stop:
                    waiting.appendleft((start + size, stop))
                    stop = start + size
                spec = self.backend
                if spec.seed is not None:
                    spec = replace(spec, seed=spec.seed + first + start)
                self._submit_batch(submit, start, spec, circuits[start:stop], shots, first + start)
        except BaseException:
            # whatever went wrong, nothing this call submitted is wanted any more
            with self._lock:
                abandoned = list(self._in_flight)
                left = self._leftovers.take(abandoned)
                self._in_flight.clear()
            for batch in abandoned:
                batch.progress.cancelled()  # unless it is the one that failed
            for batch in abandoned:
                batch.give_up()
            self._leftovers.follow(left)
            self._batch_reports.finish()
            raise
        self._batch_reports.finish()
        return counts

    def in_flight_keys(self) -> list[str]:
        """The Dask keys of the circuit tasks :meth:`execute` has submitted that have not finished.

        This is how whoever owns the cluster finds the workers that are computing for this run when it
        has to stop them. A batch is listed from its submission until it has really finished, whatever
        becomes of the run: also after :meth:`execute`, and the flow, have returned or raised because
        the run was cancelled, its time was spent, another batch failed or for any other reason. While
        a listed batch computes, the scheduler knows which worker it is on, unless
        :meth:`cancel_in_flight` was called: a scheduler forgets what is cancelled, at once.

        Empty when the task runner is not Dask: only a future that wraps a ``distributed.Future`` has
        a key. Empty too once a cluster is gone that the flow had started for itself.

        Safe to call at any time and from any thread. It asks neither the scheduler nor a worker: the
        end of a batch is reported by its worker as it happens, and the loss of a worker is noticed
        within seconds.
        """
        with self._lock:
            batches = [batch for batch in self._in_flight if batch.key is not None]
            keys = [batch.key for batch in batches if not batch.finished()] + self._leftovers.keys()
        return [str(key) for key in keys]

    def cancel_in_flight(self) -> None:
        """Cancel the batches :meth:`execute` has submitted, and submit no more.

        It never raises, and it may be called from another thread. The run counts as cancelled from
        here on: an :meth:`execute` that is waiting raises :class:`RunCancelled` promptly instead of
        waiting for its batches, and later steps do not start.

        What this guarantees, and what it only attempts, once it has returned:

        * A batch that had not been submitted is never submitted. This holds by construction: the
          flag is set, and every submission is made, under one lock, so a submission that was under
          way is waited for and then cancelled with the rest, and none begins afterwards.
        * Every batch that had been submitted has been asked to cancel. Whether that stops one that
          has not started is **best effort**: a task the Dask scheduler still holds will not start,
          but one it had already dispatched to a worker, waiting there behind a running task, may
          still start if the worker reaches it before the cancellation does.
        * A batch that is already computing is not interrupted: Dask cannot interrupt a running
          task. It runs to its end.

        So after this call a queued batch may still start, and a running one keeps running; their
        results are discarded, never returned and never counted in ``usage``. Compute is stopped
        for certain only by stopping the workers, which is the business of whoever owns the cluster.
        It takes three steps, in this order:

        1. Take :meth:`in_flight_keys` and ask the scheduler which workers hold them. It knows this
           only until the next step.
        2. Call this method, also when the run has ended already. A batch whose worker is lost is
           otherwise given to another worker by Dask.
        3. Stop those of the workers that are still computing one of the keys.
        """
        try:
            with self._lock:
                self._stop.set()
                batches = list(self._in_flight)
            for batch in batches:
                batch.cancel()
            self._leftovers.cancel()
        except Exception as error:  # pragma: no cover - nothing above is expected to raise
            logger.debug("cancelling in-flight batches failed: %s", error)

    # --- internals of execute ------------------------------------------------------------------

    def _size(self, how_many: int, max_parallel: int) -> int:
        """How many circuits the next batch may hold, in a call of :meth:`execute` with ``how_many``."""
        if self.batch_size is not None:
            return max(1, int(self.batch_size))
        size = -(-how_many // max_parallel)
        if self._circuit_seconds is not None:
            each = max(self._circuit_seconds, 1e-6)
            size = min(max(size, int(self.least_seconds / each)), int(self.most_seconds / each))
        return max(1, min(size, self.most_circuits))

    def _submit_batch(
        self, submit: Callable[..., Any], start: int, spec: BackendSpec, circuits: list, shots: int, first_circuit: int
    ) -> None:
        """Hand one batch over and record it, unless :meth:`cancel_in_flight` got there first.

        The stop flag is read, the batch submitted and its future recorded under the lock in which
        :meth:`cancel_in_flight` sets the flag and takes stock. Either this batch is recorded before
        the cancellation looks, and is cancelled by it, or it is never submitted.

        The batch is noted for the reporter before it is submitted, since a worker can be heard to start it
        before the submission returns, and the reporter is told once the lock is free again.
        """

        def note() -> BatchProgress:
            return self._batch_reports.submit(
                step=self._open_steps[-1].seq if self._open_steps else None,
                first_circuit=first_circuit,
                circuits=len(circuits),
                qubits=max(int(circuit.num_qubits) for circuit in circuits),
                shots=shots,
            )

        if submit is _run_inline:
            # The batch computes here, in this thread, and may take long: only the decision to start
            # it is taken under the lock, so that other threads are not kept waiting for it.
            submitted = Batch(start, len(circuits))
            with self._lock:
                if self._stop.is_set():
                    raise RunCancelled("the run was cancelled")
                submitted.progress = note()
            with self._settled_if_it_raises(submitted.progress):
                submitted.progress.started()
                self._batch_reports.deliver()
                self._computing_at(time.monotonic())
                submitted.submitted_as(submit(spec, circuits, shots))
            submitted.progress.ended()
            self._batch_reports.deliver()
            with self._lock:
                self._in_flight.append(submitted)
            return
        reports = self._listening is not None and self._listening() is not None
        submitted = Batch(start, len(circuits), on_start=lambda: self._computing_at(time.monotonic()), reports=reports)
        options: dict[str, Any] = {"report_as": submitted.id} if reports else {}
        if self.batch_size is None:
            options["most_seconds"] = self.most_seconds
        with self._lock:
            if self._stop.is_set():
                raise RunCancelled("the run was cancelled")
            submitted.progress = note()
            with self._settled_if_it_raises(submitted.progress):
                submitted.submitted_as(submit(spec, circuits, shots, **options))
            self._in_flight.append(submitted)
            cancelled_meanwhile = self._stop.is_set()
        if cancelled_meanwhile:
            # Only this thread could have set the flag while it held the lock: something reached
            # cancel_in_flight() from inside the submission, before this batch was on record.
            submitted.cancel()
            raise RunCancelled("the run was cancelled")
        self._note_the_end(submitted)
        self._batch_reports.deliver()

    @staticmethod
    @contextmanager
    def _settled_if_it_raises(progress: BatchProgress) -> Iterator[None]:
        """For the time in which a batch is not on record yet, so that nobody else would settle it."""
        try:
            yield
        except BaseException as error:
            if isinstance(error, Exception) and not isinstance(error, RunCancelled):
                progress.failed()
            else:
                progress.cancelled()
            raise

    def _note_the_end(self, batch: Batch) -> None:
        """Have Prefect's own task runners say when ``batch`` is through; under Dask its worker does.

        Batches are collected in the order of their submission, so that one was collected can be long after.
        """
        add_done_callback = getattr(batch.wrapped, "add_done_callback", None)
        if batch.key is not None or not callable(add_done_callback):
            return

        def through(future: Any) -> None:
            if not future.cancelled():  # or it never ran
                batch.progress.ended()
                self._batch_reports.deliver()

        add_done_callback(through)

    def _submitter(self) -> Callable[..., Any]:
        """How a batch is started: through the running flow's task runner, or directly when there is none."""
        try:
            from prefect.context import FlowRunContext
        except ImportError:
            return _run_inline
        flow_run = FlowRunContext.get()
        if flow_run is None:
            return _run_inline
        from .tasks import run_circuits_task

        self._listen(flow_run.task_runner)
        return run_circuits_task.submit

    def _listen(self, task_runner: Any) -> None:
        """Under Dask, have this process told when a worker starts a batch and when it is through with it.

        Subscribing before the first submission leaves no gap: both go to the scheduler over the same
        connection, in this order.
        """
        client = getattr(task_runner, "client", None)
        if client is not None and self._listening is not None and self._listening() is client:
            return
        self._listening = None
        if not callable(getattr(client, "subscribe_topic", None)):
            return
        try:
            client.subscribe_topic(TOPIC, hear)
            self._listening = weakref.ref(client)
        except Exception as error:  # the start is then learned from the first result
            logger.debug("cannot listen for the start of the circuits: %s", error)

    def _await(self, batch: Batch) -> RunResult:
        """Wait for a batch, looking at the cancellation flag and the time budget while it runs."""
        future = batch.future
        wrapped = getattr(future, "wrapped_future", None)
        looking = False  # what is raised by a look at the run is not the fault of the batch
        try:
            if wrapped is not None and hasattr(wrapped, "done") and hasattr(future, "wait"):
                while not wrapped.done():
                    future.wait(timeout=self.poll_seconds)
                    if not wrapped.done():
                        looking = True
                        self.check_cancelled()
                        running = getattr(wrapped, "running", None)
                        if callable(running) and running():
                            self._computing_at(time.monotonic())
                        self._look_who_runs()
                        self._check_budget()
                        looking = False
            return future.result()
        except RunCancelled:
            raise
        except Exception as error:
            # Once the run is cancelled, a batch can fail in ways that only say so indirectly: the task
            # runner reports its future as cancelled, or its worker as lost because it was stopped.
            # Without a cancellation the same errors are real failures and go up unchanged.
            if self._cancelled():
                raise RunCancelled("the run was cancelled") from error
            if not looking:
                batch.progress.failed()
            raise

    def _look_who_runs(self) -> None:
        """Note which of the batches run, where the future can tell: Prefect's own task runners, not Dask."""
        for batch in list(self._in_flight):  # changed by this thread only
            running = getattr(batch.wrapped, "running", None)
            if callable(running) and running():
                batch.progress.seen_running()
        self._batch_reports.deliver()

    def _account(self, result: RunResult, shots: int) -> None:
        done = len(result.counts)
        if "circuit_seconds" in result.metadata:
            self._circuit_seconds = float(result.metadata["circuit_seconds"])
        if "task_seconds" in result.metadata:
            # the batch ended before now, so it began no later than this
            self._computing_at(time.monotonic() - float(result.metadata["task_seconds"]))
        self.usage["circuits"] += done
        self.usage["shots"] += done * shots
        self.usage["engine_seconds"] = float(self.usage["engine_seconds"]) + float(result.seconds)
        info = {
            "id": result.engine,
            "version": result.engine_version,
            "device": result.device,
            "precision": result.precision,
        }
        info.update(
            (key, value) for key, value in result.metadata.items() if key not in _NOT_PASSED_ON and key not in info
        )
        # one entry for the whole run, whose circuits come in batches and may not all have run alike
        for key in _SAID_PER_CIRCUIT:
            said = [str(value) for value in (self.engine_info.get(key), info.get(key)) if value is not None]
            if said:
                info[key] = "+".join(sorted({part for value in said for part in value.split("+")}))
        if self.engine_info.get("reported_by_engine") is False and "reported_by_engine" in info:
            info["reported_by_engine"] = False
        self.engine_info.clear()
        self.engine_info.update(info)
