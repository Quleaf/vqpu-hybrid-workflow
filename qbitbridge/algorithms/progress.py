"""What a reporter is told about each batch of circuits: where it is, and when it got there.

:class:`~qbitbridge.algorithms.context.FlowContext` keeps one :class:`BatchReports` for its run, and that
one a :class:`BatchProgress` for every batch. Whoever learns something about a batch notes it there: the
thread that is in ``execute``, Dask's event loop, or a thread of Prefect's own task runner. Each change puts
the full state of the batch into one outbox, from which the reporter is told.

**No lock is held while the reporter is called.** There is one lock here, held for a moment only, and
nothing else is waited for under it, so it can be taken while the context holds its own. Of the threads that
have something to say, the first empties the outbox and the others leave theirs with it. So the
reporter hears everything in the order in which it was noted, is told one thing at a time, and is waited
for by Dask's event loop only while the event loop itself is telling it something.

**A batch is settled by the thread that is in** ``execute``, once: as ``"completed"`` when its result has been
collected, as ``"failed"`` when its error ends the run, as ``"cancelled"`` when the run gives up on it.
That a worker is through with a batch does not settle it. The worker may have failed, and a result can still
be lost with its worker, in which case Dask starts the batch again. So such a batch is still
``"running"``, with ``finished_at`` set. Whatever is heard of a batch after it was settled changes nothing.

All times are this process's own. The word of a worker counts from the moment it is heard, so the clocks
of two hosts are never compared.
"""

from __future__ import annotations

import time
import threading
from typing import TYPE_CHECKING, Any
from collections import deque
from collections.abc import Callable

if TYPE_CHECKING:  # pragma: no cover
    from qbitbridge.sim import RunResult

__all__ = ["BATCH_STATUSES", "BatchProgress", "BatchReports"]

BATCH_STATUSES: tuple[str, ...] = ("waiting", "running", "completed", "failed", "cancelled")

# How long ``execute`` waits, before it returns or raises, for another thread that is still telling the
# reporter about its batches. It only runs out on a reporter that blocks, which it must not.
LAST_WORD_SECONDS = 5.0


class BatchReports:
    """The batches of one run, and the way to its reporter.

    Args:
        report: called with the state of a batch, a dictionary of its own each time. It must not raise.
    """

    def __init__(self, report: Callable[[dict], None]) -> None:
        self._report = report
        self._submitted = 0
        self._outbox: deque[dict] = deque()
        self._teller: int | None = None  # the thread that is emptying the outbox
        self.lock = threading.Condition(threading.Lock())

    def submit(self, **facts: Any) -> BatchProgress:
        """Number a batch and note it as waiting. Call this right before it is handed over."""
        with self.lock:
            self._submitted += 1
            batch = BatchProgress(self, self._submitted, facts)
            self.put(batch.state)
        return batch

    def put(self, state: dict) -> None:
        """Leave ``state`` for the reporter. The caller holds the lock."""
        self._outbox.append(dict(state))

    def deliver(self) -> None:
        """Tell the reporter what there is to tell, unless another thread is at it, which then tells this too."""
        me = threading.get_ident()
        with self.lock:
            if self._teller is not None:
                return
            self._teller = me
        try:
            while True:
                with self.lock:
                    if not self._outbox:
                        self._teller = None
                        self.lock.notify_all()
                        return
                    state = self._outbox.popleft()
                self._report(state)
        except BaseException:  # an interrupt: what is left is told with the next change
            with self.lock:
                if self._teller == me:
                    self._teller = None
                    self.lock.notify_all()
            raise

    def finish(self) -> None:
        """Deliver, and return once the reporter has been told everything, by whichever thread."""
        self.deliver()
        with self.lock:
            if self._teller != threading.get_ident():  # or the reporter itself has led here
                self.lock.wait_for(lambda: self._teller is None and not self._outbox, timeout=LAST_WORD_SECONDS)


class BatchProgress:
    """How far one batch has got. Its methods note a change; :meth:`BatchReports.deliver` reports it.

    Attributes:
        state: what the reporter is told, see :class:`~qbitbridge.algorithms.context.Reporter`.
    """

    def __init__(self, reports: BatchReports, n: int, facts: dict) -> None:
        self._reports = reports
        self._heard: set[tuple] = set()
        self._start_seen_late = False
        self.state: dict[str, Any] = {
            "n": n,
            "step": facts["step"],
            "first_circuit": facts["first_circuit"],
            "circuits": facts["circuits"],
            "qubits": facts["qubits"],
            "shots": facts["shots"],
            "status": "waiting",
            "submitted_at": time.time(),
            "started_at": None,
            "finished_at": None,
            "worker": None,
            "starts": 0,
            "engine_seconds": None,
        }

    @property
    def _settled(self) -> bool:
        return self.state["status"] not in ("waiting", "running")

    def _change(self, **changes: Any) -> None:
        self.state.update(changes)
        self._reports.put(self.state)

    def _start(self, worker: str | None) -> None:
        starts = self.state["starts"] + 1
        self._change(status="running", started_at=time.time(), finished_at=None, worker=worker, starts=starts)

    # --- while it is out ---------------------------------------------------------------------------

    def hear(self, event: str, worker: str, stamp: float) -> None:
        """Take in, and pass on, what a Dask worker reports. Called in Dask's event loop.

        ``stamp`` is the scheduler's, and only tells one event from another: each Dask client of this
        process that listens passes on the events of every run, so one event can arrive several times.
        """
        said = (stamp, event, worker)
        with self._reports.lock:
            if self._settled or said in self._heard:
                return
            self._heard.add(said)
            if event == "started":
                self._start(worker)
            elif event == "ended" and worker == self.state["worker"]:
                self._change(finished_at=time.time())
        self._reports.deliver()

    def started(self) -> None:
        """The batch starts now, in this process."""
        with self._reports.lock:
            self._start(None)

    def seen_running(self) -> None:
        """The batch is running, and was found to be by looking: it may have started a little earlier."""
        with self._reports.lock:
            if self.state["status"] == "waiting":
                self._start_seen_late = True
                self._start(None)

    def ended(self) -> None:
        """The batch is through, in this process. Without a look at the right moment its start is not known."""
        with self._reports.lock:
            if not self._settled and self.state["finished_at"] is None:
                self._change(status="running", finished_at=time.time(), starts=max(1, self.state["starts"]))

    # --- settled, by the thread that is in execute --------------------------------------------------

    def completed(self, result: RunResult) -> None:
        """The result has been collected. It fills in what was not heard: the batch says how long it was at work."""
        at_work = result.metadata.get("task_seconds")
        with self._reports.lock:
            if self._settled:
                return
            now = time.time()
            started, finished = self.state["started_at"], self.state["finished_at"]
            start_is_known = started is not None and not self._start_seen_late
            if finished is None:
                finished = min(now, started + at_work) if start_is_known and at_work is not None else now
            if not start_is_known and at_work is not None:
                begun = max(self.state["submitted_at"], finished - at_work)
                started = begun if started is None else min(started, begun)
            self._change(
                status="completed",
                circuits=len(result.counts),
                started_at=started,
                finished_at=finished,
                starts=max(1, self.state["starts"]),
                engine_seconds=float(result.seconds),
            )

    def failed(self) -> None:
        """The error of this batch ends the run."""
        self._give_up("failed")

    def cancelled(self) -> None:
        """The run has given up on the batch."""
        self._give_up("cancelled")

    def _give_up(self, status: str) -> None:
        with self._reports.lock:
            if not self._settled:
                finished = self.state["finished_at"]  # a worker that is through with it has said when
                self._change(status=status, finished_at=time.time() if finished is None else finished)
