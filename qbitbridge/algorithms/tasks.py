"""The Prefect task that runs circuits on a worker.

:meth:`FlowContext.execute <qbitbridge.algorithms.context.FlowContext.execute>`
submits this task to the flow's task runner. Under Prefect's default runner it
runs in a thread of the driver; under a ``DaskTaskRunner`` it runs on a Dask
worker, which receives the back-end spec and the circuits by pickle.

Only this module and ``runner`` import Prefect when they are imported.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from prefect import task
from prefect.cache_policies import NO_CACHE

from qbitbridge import sim

if TYPE_CHECKING:  # pragma: no cover
    from qiskit import QuantumCircuit

__all__ = ["run_circuits_task"]


# No caching and no result persistence: the inputs are circuits and a noise model, which are costly
# to hash and need not be serialisable by Prefect, and the counts go straight back to the flow.
@task(name="qbitbridge-run-circuits", cache_policy=NO_CACHE, persist_result=False, retries=0)
def run_circuits_task(
    spec: sim.BackendSpec,
    circuits: list[QuantumCircuit],
    shots: int,
    transpile_to_target: bool = True,
) -> sim.RunResult:
    """Run ``circuits`` with :func:`qbitbridge.sim.run_circuits` and return its :class:`RunResult`."""
    return sim.run_circuits(spec, circuits, shots, transpile_to_target=transpile_to_target)
