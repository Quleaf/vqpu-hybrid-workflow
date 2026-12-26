"""The Prefect task that runs circuits on a worker.

:meth:`FlowContext.execute <qbitbridge.algorithms.context.FlowContext.execute>`
submits this task to the flow's task runner. Under Prefect's default runner it
runs in a thread of the driver; under a ``DaskTaskRunner`` it runs on a Dask
worker, which receives the back-end spec and the circuits by pickle.

Only this module and ``runner`` import Prefect when they are imported.
"""

from __future__ import annotations

import sys
import time
import logging
from typing import TYPE_CHECKING

from prefect import task
from prefect.cache_policies import NO_CACHE

from qbitbridge import sim

from .batches import TOPIC

if TYPE_CHECKING:  # pragma: no cover
    from qiskit import QuantumCircuit

__all__ = ["run_circuits_task"]

logger = logging.getLogger(__name__)


def _tell(batch: str | None, event: str) -> None:
    """Have this Dask worker say that ``batch`` ``"started"`` or ``"ended"`` here. Best effort; never raises."""
    distributed = sys.modules.get("distributed")  # a process that is a Dask worker has imported it
    if batch is None or distributed is None:
        return
    try:
        worker = distributed.get_worker()
        worker.log_event(TOPIC, {"batch": batch, "event": event, "worker": worker.address})
    except Exception as error:
        # the driver then goes by the future and the result
        logger.debug("could not report that a batch %s: %s", event, error)


# No caching and no result persistence: the inputs are circuits and a noise model, which are costly
# to hash and need not be serialisable by Prefect, and the counts go straight back to the flow.
@task(name="qbitbridge-run-circuits", cache_policy=NO_CACHE, persist_result=False, retries=0)
def run_circuits_task(
    spec: sim.BackendSpec,
    circuits: list[QuantumCircuit],
    shots: int,
    transpile_to_target: bool = True,
    report_as: str | None = None,
) -> sim.RunResult:
    """Run ``circuits`` with :func:`qbitbridge.sim.run_circuits` and return its :class:`RunResult`.

    The driver needs to know when circuits start here and when they are through, which a Dask future
    does not tell: a queued task looks like a computing one, and a cancelled one like a finished one.
    So when ``report_as`` is given, both moments are reported in Dask's event log, under that name (see
    :mod:`qbitbridge.algorithms.batches`). The result's metadata has ``task_seconds``, the time from
    the start of this task to its end.
    """
    started = time.monotonic()
    _tell(report_as, "started")
    try:
        result = sim.run_circuits(spec, circuits, shots, transpile_to_target=transpile_to_target)
        result.metadata["task_seconds"] = time.monotonic() - started
        return result
    finally:
        _tell(report_as, "ended")
