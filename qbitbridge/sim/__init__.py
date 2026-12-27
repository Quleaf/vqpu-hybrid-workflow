"""Simulation engines for QBitBridge.

``qbitbridge.sim`` builds an Aer-compatible back end from a serialisable
:class:`BackendSpec` and runs circuits on it. Two engines are supported:
``aer`` (Qiskit Aer) and ``qsimadv``. The sub-package does not import Prefect,
and imports Qiskit only inside the functions that need it, so it can be used on
its own:

    from qbitbridge.sim import BackendSpec, probe_engines, run_circuits

    print([engine.to_dict() for engine in probe_engines()])
    result = run_circuits(BackendSpec(engine="aer", seed=7), [circuit], shots=1024)
    print(result.counts[0])

``qbitbridge.sim.testing`` has a stand-in engine for tests that must not simulate.
"""

from .run import RunResult, join_results, run_circuits
from .spec import PRESERVE_GATES, BackendSpec
from .engines import (
    ENGINE_IDS,
    EngineInfo,
    EngineRunError,
    EngineUnavailable,
    make_backend,
    probe_engines,
)

__all__ = [
    "ENGINE_IDS",
    "PRESERVE_GATES",
    "BackendSpec",
    "EngineInfo",
    "EngineRunError",
    "EngineUnavailable",
    "RunResult",
    "join_results",
    "make_backend",
    "probe_engines",
    "run_circuits",
]
