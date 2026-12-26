"""The context a template runs in: back end, shots, progress reporting, cancellation, circuit execution.

A template's ``run`` function receives a :class:`FlowContext` and uses three
things from it:

* ``ctx.step(...)`` wraps each stage of the work, so whoever started the run
  can watch it progress;
* ``ctx.execute(circuits)`` runs circuits on the configured back end and
  returns their counts;
* ``ctx.check_cancelled()`` gives a long classical stage a place to stop.

Steps are reported from the flow body, on the driver. A worker task never
touches the reporter, so a reporter can be any ordinary object.

Prefect is imported only inside :meth:`FlowContext.execute`, and only to find
out whether a flow is running.
"""

from __future__ import annotations

import time
import logging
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
    """Receives a run's progress. Every ``detail`` is a small JSON-serialisable dictionary."""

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


class LoggingReporter:
    """Logs each call; used by the command line."""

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
        engine_info: what the engine, and the process it ran in, said the last time :meth:`execute`
            ran something: ``{"id", "version", "device", "precision", "qiskit_version",
            "batch_job_id", ...}``. Empty until then.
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
    _deadline: float | None = field(default=None, init=False, repr=False)
    # batches submitted by execute() and not yet collected, oldest first: (index of first circuit, future)
    _in_flight: deque = field(default_factory=deque, init=False, repr=False, compare=False)
    _lock: Any = field(default_factory=threading.RLock, init=False, repr=False, compare=False)
    _stop: Any = field(default_factory=threading.Event, init=False, repr=False, compare=False)

    # seconds between looks at the cancellation flag while a batch is running
    poll_seconds: ClassVar[float] = 0.2
    # circuits per batch, that is per worker task. One keeps cancellation and parallelism as fine as
    # they can be; a larger batch saves an engine that starts a process per call some start-up time.
    batch_size: ClassVar[int] = 1

    # --- set up by the runner ----------------------------------------------------------------

    def _bind(self, limits: Limits, outputs: Sequence[OutputSpec]) -> None:
        """Tie the context to one run of one template: its effective limits, outputs and time budget."""
        self._run_limits = limits
        self._output_specs = {output.key: output for output in outputs}
        self._deadline = time.monotonic() + limits.max_run_seconds

    def _limits_in_effect(self) -> Limits | None:
        return self._run_limits if self._run_limits is not None else self.limits

    def _check_budget(self) -> None:
        if self._deadline is not None and time.monotonic() > self._deadline:
            budget = self._run_limits.max_run_seconds if self._run_limits is not None else "its"
            raise LimitExceeded(f"the run used up its time budget of {budget} s")

    def _report(self, method: str, *args: Any) -> None:
        # Progress is display data: a reporter that fails must not fail the run.
        try:
            getattr(self.reporter, method)(*args)
        except Exception as error:
            logger.warning("the reporter failed in %s: %s: %s", method, type(error).__name__, error)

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
        self._check_budget()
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

    def execute(self, circuits: Sequence[QuantumCircuit], shots: int | None = None) -> list[dict[str, int]]:
        """Run ``circuits`` on the configured back end and return their counts in input order.

        The circuits are split into batches of ``batch_size`` (one circuit by default). Inside a
        Prefect flow each batch is submitted to the flow's task runner, with at most
        ``limits.max_parallel`` batches in flight (one when no limits are set). Outside a flow the
        batches run one after another in the calling thread. Circuit number ``n`` of the run,
        counting from 0 across calls, runs with seed ``backend.seed + n`` when a seed is set.

        Cancellation is looked for before every batch is submitted, while a batch is awaited, and
        after every batch, the last one included. Once it is seen, no further batch is submitted,
        :class:`RunCancelled` is raised without waiting for the batches that are out, and those
        batches are asked to cancel on the way. A cancelled run never returns counts to carry on
        with. ``usage`` is updated as each batch returns, so it also counts a batch that finished
        just as the run was cancelled. What can still happen to batches already submitted is
        described under :meth:`cancel_in_flight`.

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
        self._check_budget()
        if not circuits:
            return []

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
        size = max(1, int(self.batch_size))
        submit = self._submitter()
        counts: list[Any] = [None] * len(circuits)

        def collect() -> None:
            with self._lock:
                start, future = self._in_flight[0]
            result = self._await(future)
            with self._lock:
                self._in_flight.popleft()
            counts[start : start + len(result.counts)] = result.counts
            self._account(result, shots)
            if step is not None:
                step.update(circuits_done=step.detail["circuits_done"] + len(result.counts))

        try:
            for start in range(0, len(circuits), size):
                while len(self._in_flight) >= max_parallel:
                    collect()
                    self.check_cancelled()
                    self._check_budget()
                # Before every submission, not only when the window is full: once the run is seen
                # to be cancelled, no further batch may be handed over.
                self.check_cancelled()
                spec = self.backend
                if spec.seed is not None:
                    spec = replace(spec, seed=spec.seed + first + start)
                self._submit_batch(submit, start, spec, circuits[start : start + size], shots)
            while self._in_flight:
                collect()
                # After the last batch as well: a run cancelled while that batch was computing must
                # stop here, not hand its counts on to the stage that follows.
                self.check_cancelled()
                if self._in_flight:
                    self._check_budget()
        except BaseException:
            # whatever went wrong, nothing this call submitted is wanted any more
            with self._lock:
                abandoned = [future for _, future in self._in_flight]
                self._in_flight.clear()
            for future in abandoned:
                _cancel(future)
            raise
        return counts

    def in_flight_keys(self) -> list[str]:
        """The Dask keys of the circuit tasks :meth:`execute` has submitted that have not finished.

        Empty when the task runner is not Dask: only a future that wraps a ``distributed.Future``
        has a key. This is how whoever owns the cluster finds the workers that are computing for
        this run when it has to stop them. Safe to call from another thread while :meth:`execute`
        is waiting.
        """
        with self._lock:
            futures = [future for _, future in self._in_flight]
        keys: list[str] = []
        for future in futures:
            try:
                wrapped = getattr(future, "wrapped_future", None)
                key = getattr(wrapped, "key", None)
                if key is None:
                    continue
                done = getattr(wrapped, "done", None)
                if callable(done) and done():
                    continue
                keys.append(str(key))
            except Exception as error:  # a future in an odd state must not break the caller
                logger.debug("could not read the key of an in-flight batch: %s", error)
        return keys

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
        for certain only by stopping the workers, which is the business of whoever owns the cluster
        (:meth:`in_flight_keys` says which tasks are out).
        """
        try:
            with self._lock:
                self._stop.set()
                futures = [future for _, future in self._in_flight]
            for future in futures:
                _cancel(future)
        except Exception as error:  # pragma: no cover - nothing above is expected to raise
            logger.debug("cancelling in-flight batches failed: %s", error)

    # --- internals of execute ------------------------------------------------------------------

    def _submit_batch(self, submit: Callable[..., Any], start: int, spec: BackendSpec, batch: list, shots: int) -> None:
        """Hand one batch over and record it, unless :meth:`cancel_in_flight` got there first.

        The stop flag is read, the batch submitted and its future recorded under the lock in which
        :meth:`cancel_in_flight` sets the flag and takes stock. Either this batch is recorded before
        the cancellation looks, and is cancelled by it, or it is never submitted.
        """
        if submit is _run_inline:
            # The batch computes here, in this thread, and may take long: only the decision to start
            # it is taken under the lock, so that other threads are not kept waiting for it.
            with self._lock:
                if self._stop.is_set():
                    raise RunCancelled("the run was cancelled")
            future = submit(spec, batch, shots)
            with self._lock:
                self._in_flight.append((start, future))
            return
        with self._lock:
            if self._stop.is_set():
                raise RunCancelled("the run was cancelled")
            future = submit(spec, batch, shots)
            self._in_flight.append((start, future))
            cancelled_meanwhile = self._stop.is_set()
        if cancelled_meanwhile:
            # Only this thread could have set the flag while it held the lock: something reached
            # cancel_in_flight() from inside the submission, before this batch was on record.
            _cancel(future)
            raise RunCancelled("the run was cancelled")

    def _submitter(self) -> Callable[[BackendSpec, list, int], Any]:
        """How a batch is started: through the running flow's task runner, or directly when there is none."""
        try:
            from prefect.context import FlowRunContext
        except ImportError:
            return _run_inline
        if FlowRunContext.get() is None:
            return _run_inline
        from .tasks import run_circuits_task

        return run_circuits_task.submit

    def _await(self, future: Any) -> RunResult:
        """Wait for a batch, looking at the cancellation flag while it runs."""
        wrapped = getattr(future, "wrapped_future", None)
        try:
            if wrapped is not None and hasattr(wrapped, "done") and hasattr(future, "wait"):
                while not wrapped.done():
                    future.wait(timeout=self.poll_seconds)
                    if not wrapped.done():
                        self.check_cancelled()
            return future.result()
        except RunCancelled:
            raise
        except Exception as error:
            # Once the run is cancelled, a batch can fail in ways that only say so indirectly: the task
            # runner reports its future as cancelled, or its worker as lost because it was stopped.
            # Without a cancellation the same errors are real failures and go up unchanged.
            if self._cancelled():
                raise RunCancelled("the run was cancelled") from error
            raise

    def _account(self, result: RunResult, shots: int) -> None:
        done = len(result.counts)
        self.usage["circuits"] += done
        self.usage["shots"] += done * shots
        self.usage["engine_seconds"] = float(self.usage["engine_seconds"]) + float(result.seconds)
        info = {
            "id": result.engine,
            "version": result.engine_version,
            "device": result.device,
            "precision": result.precision,
        }
        # what the run said about itself, except where it ran: a host name is not for a result file
        info.update((key, value) for key, value in result.metadata.items() if key != "hostname" and key not in info)
        self.engine_info.clear()
        self.engine_info.update(info)


def _cancel(future: Any) -> None:
    """Ask the task runner to drop a batch that is no longer wanted. Best effort; never raises."""
    try:
        wrapped = getattr(future, "wrapped_future", None)
        if wrapped is not None and hasattr(wrapped, "cancel"):
            wrapped.cancel()
    except Exception as error:
        logger.debug("could not cancel a batch: %s", error)
