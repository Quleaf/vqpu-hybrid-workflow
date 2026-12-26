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

if TYPE_CHECKING:  # pragma: no cover
    from qiskit import QuantumCircuit

__all__ = ["run_circuits_task"]

logger = logging.getLogger(__name__)


def _announce_start(topic: str) -> None:
    """Tell whoever listens to ``topic`` that this Dask worker has started. Best effort; never raises."""
    distributed = sys.modules.get("distributed")  # a process that is a Dask worker has imported it
    if distributed is None:
        return
    try:
        distributed.get_worker().log_event(topic, "started")
    except Exception as error:
        # the driver learns the start from the result instead
        logger.debug("could not announce the start of a batch: %s", error)


# No caching and no result persistence: the inputs are circuits and a noise model, which are costly
# to hash and need not be serialisable by Prefect, and the counts go straight back to the flow.
@task(name="qbitbridge-run-circuits", cache_policy=NO_CACHE, persist_result=False, retries=0)
def run_circuits_task(
    spec: sim.BackendSpec,
    circuits: list[QuantumCircuit],
    shots: int,
    transpile_to_target: bool = True,
    start_topic: str | None = None,
) -> sim.RunResult:
    """Run ``circuits`` with :func:`qbitbridge.sim.run_circuits` and return its :class:`RunResult`.

    The driver counts a run's time budget from the moment its first circuits start here, which it
    cannot see from the outside: a Dask future does not tell a queued task from a computing one. So
    the start is announced on ``start_topic``, a topic of Dask's event log, when one is given, and
    the result's metadata has ``task_seconds``, the time from the start of this task to its end.
    """
    started = time.monotonic()
    if start_topic is not None:
        _announce_start(start_topic)
    result = sim.run_circuits(spec, circuits, shots, transpile_to_target=transpile_to_target)
    result.metadata["task_seconds"] = time.monotonic() - started
    return result
