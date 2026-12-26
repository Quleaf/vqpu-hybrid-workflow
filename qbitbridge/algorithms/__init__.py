"""Algorithm templates for QBitBridge.

A template is a classic quantum algorithm packaged so that it can be listed,
described, parameterised and run without writing a workflow:

    python -m qbitbridge.algorithms list
    python -m qbitbridge.algorithms run grover --params '{"num_qubits": 4, "marked": ["1011"]}'

or from Python:

    from qbitbridge.sim import BackendSpec
    from qbitbridge.algorithms import FlowContext, run_algorithm

    ctx = FlowContext(backend=BackendSpec(engine="aer"), shots=1024)
    outputs = run_algorithm("bernstein-vazirani", {"secret": "1011"}, ctx)

Importing this package, reading the catalogue and using a template's pure
builder functions need neither Prefect nor a simulator. ``run_algorithm`` runs
a template as a Prefect flow and is loaded on first use.
"""

from .base import (
    CATEGORIES,
    OUTPUT_TYPES,
    Limits,
    RunPlan,
    OutputSpec,
    ParamError,
    OutputError,
    RunCancelled,
    AlgorithmSpec,
    LimitExceeded,
    check_plan,
    validate_output,
    validate_params,
)
from .context import Reporter, StepHandle, FlowContext, NullReporter, LoggingReporter
from .registry import register, catalogue, unregister, get_algorithm, list_algorithms

__all__ = [
    "CATEGORIES",
    "OUTPUT_TYPES",
    "AlgorithmSpec",
    "FlowContext",
    "LimitExceeded",
    "Limits",
    "LoggingReporter",
    "NullReporter",
    "OutputError",
    "OutputSpec",
    "ParamError",
    "Reporter",
    "RunCancelled",
    "RunPlan",
    "StepHandle",
    "catalogue",
    "check_plan",
    "get_algorithm",
    "list_algorithms",
    "register",
    "run_algorithm",
    "unregister",
    "validate_output",
    "validate_params",
]


def __getattr__(name: str):
    # run_algorithm needs Prefect; everything else in this package does not.
    if name == "run_algorithm":
        from .runner import run_algorithm

        return run_algorithm
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
