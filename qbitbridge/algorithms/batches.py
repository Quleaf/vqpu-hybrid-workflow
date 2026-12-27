"""The batches of circuits a run has handed to its task runner, followed until they really finish.

:class:`~qbitbridge.algorithms.context.FlowContext` submits circuits in batches and says which of them
have not finished (``in_flight_keys``). While the run waits for a batch, its future answers that. Once
the run gives up, because it was cancelled, its time is spent or another batch failed, the future is no
longer enough. Dask cannot interrupt a task that is computing, and yet

* a Dask future counts as done the moment it is cancelled, and
* every future of a flow is let go when the flow ends and its Dask client closes,

while the worker computes on. Three things make up for it.

**The workers say what they do.** The circuit task writes an event to Dask's event log when it starts a
batch and another when it ends it, with the address of the worker. The scheduler passes them on to the
driver. All runs share one topic, :data:`TOPIC`, because a scheduler keeps the log of every topic it has
ever seen; each batch has an id of its own.

**The scheduler keeps the computing batches of a run that gave up.** They are left to end by themselves,
with ``distributed.fire_and_forget``, and only the ones that have not started are cancelled. So the
scheduler can still say which worker holds a key, and it drops the result when there is one.

**A second, small connection follows what is left.** It is opened as the run gives up, while the client of
the flow still listens, and closed as soon as nothing is left. If the scheduler goes away, so has
everything that could be said about its tasks, and the batches are forgotten.

Nothing here is needed for a task runner whose futures have no key. ``distributed`` is imported only to
follow batches that Dask already has.
"""

from __future__ import annotations

import time
import uuid
import logging
import weakref
import threading
from typing import Any
from collections.abc import Callable, Iterable

__all__ = ["TOPIC", "Batch", "Leftovers", "hear"]

logger = logging.getLogger("qbitbridge.algorithms")

# The topic of Dask's event log on which workers report the start and the end of batches. A message is
# {"batch": id of the batch, "event": "started" or "ended", "worker": address}.
TOPIC = "qbitbridge-batches"

# Seconds between two looks at the batches left behind by a run. The end of a batch is reported by its
# worker and needs no look; this is for a worker, or a scheduler, that is gone and cannot report.
LOOK_SECONDS = 1.0

# A batch that was cancelled before it started can still start, when a worker had it already and takes it
# up before the cancellation arrives. For this many seconds a word from the worker is waited for.
LATE_START_SECONDS = 5.0

# How long the scheduler may take to answer, and a worker to say what it is computing.
CONNECT_SECONDS = 5.0
ANSWER_SECONDS = 10.0

# Every batch somebody still holds, by id: where the word of a worker goes.
_batches: weakref.WeakValueDictionary[str, Batch] = weakref.WeakValueDictionary()


def hear(event: tuple) -> None:
    """Take in one event of :data:`TOPIC`. Called by a Dask client, in its event loop: it must not block."""
    try:
        stamp, message = event
        batch = _batches.get(message["batch"])
        if batch is not None:
            batch.hear(message["event"], message["worker"])
            if batch.progress is not None:
                batch.progress.hear(message["event"], message["worker"], stamp)
    except Exception as error:
        logger.debug("an event about a batch could not be read: %s", error)


class Batch:
    """One batch that a run has submitted, or is about to.

    Attributes:
        start: the index of its first circuit within the call of ``execute`` it belongs to.
        size: how many circuits it holds.
        id: what its worker calls it when it reports.
        future: the future of the task runner. None once a connection of its own follows the batch.
        key: the Dask key of the batch. None when the task runner is not Dask.
        reports: True if the start and the end of the batch are heard of.
        worker: the address of the worker that has started it. None as long as none has.
        ended: True once that worker is through with it.
        left_at: when its run gave up on it, on this process's monotonic clock.
        progress: the :class:`~qbitbridge.algorithms.progress.BatchProgress` its reporter hears of. None for a batch nobody reports on.
    """

    def __init__(
        self, start: int = 0, size: int = 0, on_start: Callable[[], None] | None = None, reports: bool = False
    ) -> None:
        self.start = start
        self.size = size
        self.id = uuid.uuid4().hex
        self.future: Any = None
        self.key: Any = None
        self.reports = reports
        self.worker: str | None = None
        self.ended = False
        self.left_at = 0.0
        self.progress: Any = None
        self.on_start = on_start
        self.on_end: Callable[[], None] | None = None
        self._cancelled = False
        self._left_to_end = False
        _batches[self.id] = self

    def submitted_as(self, future: Any) -> None:
        self.future = future
        self.key = getattr(self.wrapped, "key", None)

    def hear(self, event: str, worker: str) -> None:
        """Take in what a worker reports. Dask gives the batch of a worker it lost to another one, which starts it."""
        if event == "started":
            self.worker, self.ended = worker, False
            if self.on_start is not None:
                self.on_start()
        elif event == "ended" and worker == self.worker:
            self.ended = True
            if self.on_end is not None:
                self.on_end()

    @property
    def wrapped(self) -> Any:
        """The future of the cluster inside the future of the task runner; None when there is none."""
        return getattr(self.future, "wrapped_future", None)

    def finished(self) -> bool:
        """True if the batch is not computing and is not going to be.

        The future is asked as long as there is one. That a cancelled future is done says nothing about
        a batch that had started: that one ends when its worker says so.
        """
        wrapped = self.wrapped
        if wrapped is not None:
            done = getattr(wrapped, "done", None)
            cancelled = getattr(wrapped, "cancelled", None)
            try:
                if not callable(done) or not done():
                    return False
                if not (self.reports and callable(cancelled) and cancelled()):
                    return True
            except Exception as error:  # a future in an odd state must not break the caller
                logger.debug("a future does not say whether it is done: %s", error)
                return False
        return self.worker is None or self.ended

    def may_have_started(self) -> bool:
        """True if the batch was cancelled and no worker was heard to start it, which proves little.

        A worker can be at it already, with its word still on the way, or get to it before the cancellation does.
        """
        try:
            return self.reports and self.worker is None and bool(self.wrapped.cancelled())
        except Exception:  # not a future that can tell
            return False

    def cancel(self) -> None:
        """Ask the task runner to drop the batch. Best effort; never raises."""
        self._cancelled = True
        try:
            wrapped = self.wrapped
            if wrapped is None or not hasattr(wrapped, "cancel"):
                return
            if self._left_to_end:
                wrapped.cancel(force=True)  # the scheduler wants it too, on behalf of nobody
            else:
                wrapped.cancel()
        except Exception as error:
            logger.debug("could not cancel a batch: %s", error)

    def give_up(self) -> None:
        """Cancel the batch, unless it is computing: then let it end, so that it can be found until it does."""
        if self._cancelled:
            return
        if self.worker is None or not self.reports or self.finished():
            self.cancel()
            return
        self._left_to_end = True
        try:
            from distributed import fire_and_forget

            fire_and_forget(self.wrapped)
        except Exception as error:
            logger.debug("could not leave a batch to itself: %s", error)


class Leftovers:
    """The batches that were not finished, or not for certain, when their run gave up on them."""

    def __init__(self) -> None:
        self._lock = threading.Lock()  # held for a moment only, never while the scheduler is asked something
        self._batches: list[Batch] = []
        self._client: Any = None
        self._look_now = threading.Event()

    def take(self, batches: Iterable[Batch]) -> list[Batch]:
        """Note the ones of ``batches`` that are not finished for certain, and return them. This does not block."""
        left = [
            batch for batch in batches if _tells_its_end(batch) and (not batch.finished() or batch.may_have_started())
        ]
        for batch in left:
            batch.left_at = time.monotonic()
            batch.on_end = self._look_now.set
        with self._lock:
            if self._client is None:  # nobody else clears up
                self._batches = [batch for batch in self._batches if not batch.finished()]
            self._batches = self._batches + left
        return left

    def follow(self, batches: list[Batch]) -> None:
        """See to it that what :meth:`take` has noted is known to end when it does. Call it before the flow ends.

        Connecting takes a moment, a few hundredths of a second as a rule. If it fails, the futures are
        all there is to go by, and they count as done once the client of the flow is closed.
        """
        if not any(batch.reports for batch in batches):
            return
        with self._lock:
            client = self._client
        if client is None:
            client = _connect(next(getattr(batch.wrapped, "client", None) for batch in batches if batch.reports))
            if client is None:
                for batch in batches:
                    batch.reports = False
                return
            with self._lock:
                self._client = client
            threading.Thread(target=self._watch, args=(client,), name="qbitbridge-leftovers", daemon=True).start()
        for batch in batches:
            if batch.reports:
                batch.future = None  # and with it the client of the flow, and a result nobody asks for

    def keys(self) -> list[Any]:
        """The keys of the batches that are not finished. Asks nobody."""
        with self._lock:
            batches = list(self._batches)
        return [batch.key for batch in batches if not batch.finished()]

    def cancel(self) -> None:
        """Have the scheduler forget the batches, so that it gives none of them to another worker."""
        with self._lock:
            batches = [batch for batch in self._batches if not batch.finished()]
        for batch in batches:
            batch.cancel()
        with self._lock:  # looked at after the futures were used: follow() takes them away once this is set
            client = self._client
        if client is not None and batches:
            _forget(client, batches)

    # --- the thread that follows them ----------------------------------------------------------

    def _watch(self, client: Any) -> None:
        try:
            while True:
                self._look_now.wait(LOOK_SECONDS)
                self._look_now.clear()
                over = self._look(client)
                # A batch can end just before the scheduler learns that nobody waits for it. It would
                # then keep the result for good.
                _forget(client, over)
                with self._lock:
                    if client.status != "running":
                        logger.info("the connection to the Dask scheduler is lost, and with it what was left there")
                        self._batches = []
                    self._batches = [batch for batch in self._batches if batch not in over]
                    if not self._batches:
                        self._client = None
                        return
        except Exception as error:  # pragma: no cover - whatever is expected to fail is caught where it does
            logger.warning("no longer following the circuits left behind: %s: %s", type(error).__name__, error)
            with self._lock:
                self._batches, self._client = [], None
        finally:
            _close(client)

    def _look(self, client: Any) -> set[Batch]:
        """Those of the batches that are over, as far as the scheduler and the workers can be asked."""
        with self._lock:
            batches = list(self._batches)
        late = time.monotonic() - LATE_START_SECONDS
        over = {batch for batch in batches if batch.finished() and (batch.ended or batch.left_at < late)}
        computing = [batch for batch in batches if batch not in over and batch.worker is not None]
        if not computing:
            return over
        try:
            states = client.sync(
                client.scheduler.get_task_status,
                keys=[batch.key for batch in computing],
                callback_timeout=ANSWER_SECONDS,
            )
            workers = client.nthreads()
        except Exception as error:
            logger.debug("the scheduler did not answer: %s", error)
            return over
        lost = [batch for batch in computing if batch.worker not in workers]
        if any(states.get(batch.key) is not None for batch in lost):
            _forget(client, lost)  # or Dask starts it again on another worker, for nobody
        over.update(batch for batch in lost if states.get(batch.key) is None)
        # The scheduler forgets a batch when it is cancelled. Only the worker can say whether it goes on.
        asked = [batch for batch in computing if batch.worker in workers and states.get(batch.key) is None]
        answers = _ask(client, {batch.worker for batch in asked})
        over.update(
            batch
            for batch in asked
            if isinstance(answers.get(batch.worker), list) and str(batch.key) not in answers[batch.worker]
        )
        return over


def _tells_its_end(batch: Batch) -> bool:
    return batch.key is not None and callable(getattr(batch.wrapped, "done", None))


def _connect(run_client: Any) -> Any:
    """A Dask client to the scheduler of ``run_client`` that hears of every batch from now on, or None."""
    client = None
    try:
        from distributed import Client

        client = Client(
            run_client.scheduler.address,
            security=run_client.security,
            set_as_default=False,
            timeout=CONNECT_SECONDS,
            name="qbitbridge-leftovers",
        )
        client.subscribe_topic(TOPIC, hear)
        # The subscription is on its way and nobody confirms it. It is there once an event comes back.
        confirmed = threading.Event()
        probe = Batch(on_start=confirmed.set)
        deadline = time.monotonic() + CONNECT_SECONDS
        while not confirmed.is_set():
            if time.monotonic() > deadline:
                raise TimeoutError("the scheduler passes no events on")
            client.log_event(TOPIC, {"batch": probe.id, "event": "started", "worker": ""})
            confirmed.wait(0.05)
        return client
    except Exception as error:
        logger.warning(
            "cannot follow the circuits that are still computing (%s: %s); they are not listed as in flight "
            "once the flow has ended",
            type(error).__name__,
            error,
        )
        if client is not None:
            _close(client)
        return None


def _close(client: Any) -> None:
    try:
        client.close()
    except Exception as error:
        logger.debug("could not close a Dask client: %s", error)


def _forget(client: Any, batches: Iterable[Batch]) -> None:
    """Have the scheduler drop ``batches`` and their results, whoever else wants them. Best effort; never raises."""
    if not batches:
        return
    try:
        from distributed import Future

        client.cancel([Future(batch.key, client=client) for batch in batches], force=True)
    except Exception as error:
        logger.debug("could not cancel what is left of a run: %s", error)


def _computing(dask_worker: Any) -> list[str]:
    """Runs on a worker: the keys of the tasks its threads are at."""
    return [str(key) for key in list(dask_worker.active_keys)]


def _ask(client: Any, workers: set[str]) -> dict[str, Any]:
    """What each of ``workers`` is computing. One that is too busy to answer is not in the result."""
    if not workers:
        return {}
    try:
        answers = client.run(_computing, workers=sorted(workers), on_error="return", callback_timeout=ANSWER_SECONDS)
        return dict(answers)
    except Exception as error:
        logger.debug("workers did not say what they compute: %s", error)
        return {}
