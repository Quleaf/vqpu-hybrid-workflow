"""Run a template as a Prefect flow.

:func:`run_algorithm` is the one entry point for executing a template: it
validates the parameters, checks the plan against the limits, runs the
template's ``run`` function inside a flow so that
:meth:`FlowContext.execute <qbitbridge.algorithms.context.FlowContext.execute>`
goes through the flow's task runner, and holds every output to its declared
shape before returning it.
"""

from __future__ import annotations

import uuid
import logging
from typing import Any
from dataclasses import field, dataclass

import pydantic
from prefect import flow
from prefect.states import Cancelled
from prefect.runtime import flow_run

from .base import (
    OutputError,
    RunCancelled,
    AlgorithmSpec,
    check_plan,
    validate_output,
    validate_params,
)
from .context import FlowContext
from .registry import get_algorithm

__all__ = ["run_algorithm"]

logger = logging.getLogger("qbitbridge.algorithms")


@dataclass
class _Run:
    """One run in progress: what the flow body needs, and what it leaves behind for the caller."""

    spec: AlgorithmSpec
    params: pydantic.BaseModel
    ctx: FlowContext
    outcome: dict[str, Any] = field(default_factory=dict)


# Runs in progress in this process, by token. The flow function below finds its run here instead of
# closing over it: a task runner such as Dask pickles the flow and its parameters and sends them to
# every worker, and a context (reporter, locks, cancellation check) must not and cannot travel.
_RUNS: dict[str, _Run] = {}


def _checked_outputs(spec: AlgorithmSpec, outputs: Any) -> dict[str, Any]:
    """The template's outputs, once every one of them has the shape its declared type requires."""
    if not isinstance(outputs, dict):
        raise OutputError(f"template {spec.id!r} returned {type(outputs).__name__} instead of a dictionary of outputs")
    declared = {output.key: output for output in spec.outputs}
    undeclared = sorted(str(key) for key in outputs if key not in declared)
    if undeclared:
        raise OutputError(
            f"template {spec.id!r} returned undeclared outputs {undeclared}; declared: {sorted(declared)}"
        )
    for key, value in outputs.items():
        validate_output(declared[key], value)
    # declared order, so every consumer sees the outputs the way the template lists them
    return {key: outputs[key] for key in declared if key in outputs}


def _algorithm_flow(
    token: str, algorithm: str, version: str, params: dict, engine: str, device: str, shots: int
) -> Any:
    """The body of every template's flow. All parameters but ``token`` are there for the flow-run record."""
    run = _RUNS[token]
    run.ctx.flow_run_id = str(flow_run.id) if flow_run.id else None
    try:
        outputs = _checked_outputs(run.spec, run.spec.run(run.params, run.ctx))
        for key, value in outputs.items():
            run.ctx._report("output", key, value)
        run.outcome["outputs"] = outputs
    except RunCancelled as error:
        run.outcome["error"] = error
        return Cancelled(message=str(error))
    except BaseException as error:
        run.outcome["error"] = error
        raise
    return {"outputs": sorted(outputs), "usage": dict(run.ctx.usage)}


def run_algorithm(
    algorithm_id: str,
    params: dict,
    ctx: FlowContext,
    *,
    task_runner: Any | None = None,
) -> dict[str, Any]:
    """Run the template ``algorithm_id`` with ``params`` and return its outputs.

    The steps are: validate the parameters, ask the template for its plan, check the plan against the
    limits in effect (``ctx.limits``, or the template's own when that is None), then run the template
    as a Prefect flow named ``qbitbridge-<id>``. Every output is checked against its declared type and
    sent to the reporter before it is returned. Use one :class:`FlowContext` per call; while the flow
    runs, ``ctx.flow_run_id`` holds the id of its Prefect flow run.

    The flow blocks the calling thread until the run ends; call it from a worker thread when the
    caller has an event loop to keep alive.

    A run that has come to its end is not lost with Prefect: if the API cannot be reached to record the
    last state of the flow run, a warning is logged, and the outputs are returned, or the template's error
    raised, all the same. The flow run then stays in the state Prefect last heard of. This comes after
    Prefect has given up trying, which takes some minutes unless ``PREFECT_CLIENT_MAX_RETRIES`` is lowered.

    Args:
        algorithm_id: the template's id.
        params: the template's parameters, as plain JSON data.
        ctx: back end, shots, reporter, cancellation check and limits for this run.
        task_runner: a Prefect task runner, for example a ``DaskTaskRunner``; None uses Prefect's
            default local runner.

    Returns:
        ``{output key: value}`` in the order the template declares its outputs.

    Raises:
        KeyError: no template has this id.
        ParamError: a parameter is not valid.
        LimitExceeded: the run needs more than the limits allow, or ran out of its time budget.
        RunCancelled: the run was cancelled.
        EngineUnavailable, EngineRunError: from the engine.
        OutputError: the template produced a malformed output.
    """
    spec = get_algorithm(algorithm_id)
    model = validate_params(spec, params)
    limits = ctx.limits if ctx.limits is not None else spec.limits
    check_plan(spec.plan(model), limits)
    ctx.check_cancelled()
    ctx._bind(limits, spec.outputs)

    options: dict[str, Any] = {"task_runner": task_runner} if task_runner is not None else {}
    template_flow = flow(
        _algorithm_flow,
        name=f"qbitbridge-{spec.id}",
        version=spec.version,
        description=spec.summary,
        validate_parameters=False,
        **options,
    )
    token = uuid.uuid4().hex
    run = _RUNS[token] = _Run(spec=spec, params=model, ctx=ctx)
    try:
        state = template_flow(
            token,
            spec.id,
            spec.version,
            model.model_dump(mode="json"),
            ctx.backend.engine,
            ctx.backend.device,
            ctx.shots,
            return_state=True,
        )
    except Exception as error:
        if not run.outcome:
            raise
        # The template is through, so everything has been computed. What failed is Prefect's record of it.
        logger.warning(
            "the end of the flow run %s of %r could not be recorded (%s: %s); its outcome is kept",
            ctx.flow_run_id,
            spec.id,
            type(error).__name__,
            error,
        )
    finally:
        del _RUNS[token]

    # The caller gets the template's own exception, whatever Prefect made of the flow run's state.
    if "error" in run.outcome:
        raise run.outcome["error"]
    if "outputs" not in run.outcome:
        # The body never ran to an end and raised nothing we saw: let Prefect say what it recorded.
        state.result()
        raise RuntimeError(f"the flow for {spec.id!r} ended in state {state.type} without running the template")
    return run.outcome["outputs"]
