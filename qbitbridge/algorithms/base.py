"""What an algorithm template is: its self-description, its limits and the shapes of its results.

A template is one :class:`AlgorithmSpec`. It names a pydantic model for its
parameters (the model's JSON Schema drives the form a user fills in), the
outputs it produces, the limits it runs within, a cheap ``plan`` that says what
a run will need, and the ``run`` function that does the work.

This module imports neither Prefect nor Qiskit.
"""

from __future__ import annotations

import re
import math
from typing import TYPE_CHECKING, Any
from dataclasses import asdict, dataclass
from collections.abc import Mapping, Callable

import pydantic

if TYPE_CHECKING:  # pragma: no cover
    from .context import FlowContext

__all__ = [
    "CATEGORIES",
    "OUTPUT_TYPES",
    "AlgorithmSpec",
    "LimitExceeded",
    "Limits",
    "OutputError",
    "OutputSpec",
    "ParamError",
    "RunCancelled",
    "RunPlan",
    "check_plan",
    "describe_validation_error",
    "validate_output",
    "validate_params",
]

OUTPUT_TYPES: tuple[str, ...] = ("counts", "series", "table", "scalar", "text", "circuit")

CATEGORIES: tuple[str, ...] = ("oracle", "search", "phase", "variational", "sweep")


class ParamError(ValueError):
    """A problem with the parameters. The message is shown to the user."""


class LimitExceeded(ValueError):
    """The run needs more than the limits in effect allow."""


class RunCancelled(Exception):
    """The run was cancelled."""


class OutputError(ValueError):
    """A template produced an output that does not have the shape its type requires."""


@dataclass(frozen=True)
class OutputSpec:
    """One result a template produces.

    Attributes:
        key: the name of the output in the result dictionary.
        title: a short label for display.
        type: one of :data:`OUTPUT_TYPES`; it fixes the shape of the value (see :func:`validate_output`).
        description: one sentence on what the value means.
    """

    key: str
    title: str
    type: str
    description: str = ""


@dataclass(frozen=True)
class Limits:
    """The bounds a run stays within.

    Attributes:
        max_qubits: widest circuit.
        max_circuits: total circuits one run may execute.
        max_iterations: optimiser iterations; 0 for templates that do not iterate.
        max_parallel: circuit batches in flight at once.
        max_run_seconds: wall-time budget of one run, counted from the moment its first circuit starts to
            compute. Waiting for the first worker does not use any of it.
    """

    max_qubits: int
    max_circuits: int
    max_iterations: int
    max_parallel: int
    max_run_seconds: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class RunPlan:
    """What a run will need, worked out from the parameters without building or simulating anything.

    Attributes:
        num_qubits: width of the widest circuit, exactly.
        num_circuits: circuits the run executes, as an upper bound.
        iterations: optimiser iterations, as an upper bound; 0 when the template does not iterate.
    """

    num_qubits: int
    num_circuits: int
    iterations: int


@dataclass(frozen=True)
class AlgorithmSpec:
    """A template's description of itself.

    Attributes:
        id: kebab-case and stable; it is how a template is asked for.
        version: semantic version; bump it on any change to the parameters or outputs.
        title: display name.
        summary: one paragraph on what the template does.
        category: one of :data:`CATEGORIES`.
        params_model: pydantic model of the parameters. Every field has a title and a description.
        outputs: the outputs ``run`` returns.
        limits: the template's own limits.
        run: ``(validated params, context) -> {output key: value}``.
        plan: ``(validated params) -> RunPlan``; cheap, no simulation.
    """

    id: str
    version: str
    title: str
    summary: str
    category: str
    params_model: type[pydantic.BaseModel]
    outputs: tuple[OutputSpec, ...]
    limits: Limits
    run: Callable[[pydantic.BaseModel, FlowContext], dict[str, Any]]
    plan: Callable[[pydantic.BaseModel], RunPlan]

    def describe(self) -> dict:
        """The catalogue entry: everything a front end needs to offer this template, as plain JSON."""
        return {
            "id": self.id,
            "version": self.version,
            "title": self.title,
            "summary": self.summary,
            "category": self.category,
            "params_schema": self.params_model.model_json_schema(),
            "outputs": [asdict(output) for output in self.outputs],
            "limits": self.limits.to_dict(),
        }


# --- parameters and plans ------------------------------------------------------------------------


def describe_validation_error(error: pydantic.ValidationError) -> str:
    """One readable line for a pydantic validation error: ``field: what is wrong; field: ...``."""
    problems = []
    for item in error.errors(include_url=False, include_context=False, include_input=False):
        where = ".".join(str(part) for part in item.get("loc", ()))
        message = str(item.get("msg", "is not valid"))
        for prefix in ("Value error, ", "Assertion failed, "):
            message = message.removeprefix(prefix)
        problems.append(f"{where}: {message}" if where else message)
    return "; ".join(problems) or "the parameters are not valid"


def validate_params(spec: AlgorithmSpec, params: Any) -> pydantic.BaseModel:
    """Check ``params`` against the template's model and return the validated model.

    Raises:
        ParamError: a parameter is missing, unknown, of the wrong type, out of range, or fails one of
            the template's own checks. The message names each offending parameter.
    """
    if isinstance(params, spec.params_model):
        return params
    if not isinstance(params, Mapping):
        raise ParamError(f"the parameters must be a JSON object; got {type(params).__name__}")
    try:
        return spec.params_model.model_validate(dict(params))
    except pydantic.ValidationError as error:
        raise ParamError(describe_validation_error(error)) from error


def check_plan(plan: RunPlan, limits: Limits) -> None:
    """Raise :class:`LimitExceeded` when ``plan`` needs more than ``limits`` allow."""
    if plan.num_qubits > limits.max_qubits:
        raise LimitExceeded(f"this run needs {plan.num_qubits} qubits; the limit is {limits.max_qubits}")
    if plan.num_circuits > limits.max_circuits:
        raise LimitExceeded(
            f"this run would execute up to {plan.num_circuits} circuits; the limit is {limits.max_circuits}"
        )
    if plan.iterations > limits.max_iterations:
        raise LimitExceeded(
            f"this run would take up to {plan.iterations} optimiser iterations; the limit is {limits.max_iterations}"
        )


# --- output values -------------------------------------------------------------------------------

_BITSTRING = re.compile(r"[01]+")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value)


def _keys(value: Any, expected: tuple[str, ...]) -> str | None:
    if not isinstance(value, dict):
        return f"must be an object with the keys {list(expected)}; got {type(value).__name__}"
    if set(value) != set(expected):
        return f"must have exactly the keys {list(expected)}; got {sorted(str(key) for key in value)}"
    return None


def _check_counts(value: Any) -> str | None:
    problem = _keys(value, ("counts", "shots"))
    if problem:
        return problem
    if not isinstance(value["counts"], dict):
        return "'counts' must be an object mapping bitstrings to integers"
    for key, count in value["counts"].items():
        if not isinstance(key, str) or not _BITSTRING.fullmatch(key):
            return f"counts key {key!r} is not a bitstring of 0s and 1s"
        if not _is_int(count) or count < 0:
            return f"the count for {key!r} must be a non-negative integer; got {count!r}"
    if not _is_int(value["shots"]) or value["shots"] < 0:
        return f"'shots' must be a non-negative integer; got {value['shots']!r}"
    return None


def _check_series(value: Any) -> str | None:
    problem = _keys(value, ("x_label", "y_label", "series"))
    if problem:
        return problem
    for label in ("x_label", "y_label"):
        if not isinstance(value[label], str):
            return f"{label!r} must be a string"
    if not isinstance(value["series"], list):
        return "'series' must be a list"
    for index, series in enumerate(value["series"]):
        problem = _keys(series, ("name", "x", "y"))
        if problem:
            return f"series {index} {problem}"
        if not isinstance(series["name"], str):
            return f"series {index}: 'name' must be a string"
        for axis in ("x", "y"):
            points = series[axis]
            if not isinstance(points, list) or not all(_is_number(point) for point in points):
                return f"series {index}: {axis!r} must be a list of finite numbers"
        if len(series["x"]) != len(series["y"]):
            return f"series {index}: 'x' has {len(series['x'])} points and 'y' has {len(series['y'])}"
    return None


def _check_table(value: Any) -> str | None:
    problem = _keys(value, ("columns", "rows"))
    if problem:
        return problem
    columns, rows = value["columns"], value["rows"]
    if not isinstance(columns, list) or not all(isinstance(column, str) for column in columns):
        return "'columns' must be a list of strings"
    if not isinstance(rows, list):
        return "'rows' must be a list of rows"
    for index, row in enumerate(rows):
        if not isinstance(row, list):
            return f"row {index} must be a list"
        if len(row) != len(columns):
            return f"row {index} has {len(row)} cells for {len(columns)} columns"
        for cell in row:
            if not (cell is None or isinstance(cell, (str, bool)) or _is_number(cell)):
                return f"row {index}: cell {cell!r} must be a string, a finite number, a boolean or null"
    return None


def _check_scalar(value: Any) -> str | None:
    problem = _keys(value, ("value", "unit"))
    if problem:
        return problem
    if not (isinstance(value["value"], (str, bool)) or _is_number(value["value"])):
        return f"'value' must be a finite number, a string or a boolean; got {value['value']!r}"
    if not (value["unit"] is None or isinstance(value["unit"], str)):
        return f"'unit' must be a string or null; got {value['unit']!r}"
    return None


def _check_text(value: Any) -> str | None:
    problem = _keys(value, ("text",))
    if problem:
        return problem
    if not isinstance(value["text"], str):
        return "'text' must be a string"
    return None


def _check_circuit(value: Any) -> str | None:
    problem = _keys(value, ("qasm3", "num_qubits", "depth"))
    if problem:
        return problem
    if not isinstance(value["qasm3"], str):
        return "'qasm3' must be a string of OpenQASM 3"
    for name in ("num_qubits", "depth"):
        if not _is_int(value[name]) or value[name] < 0:
            return f"{name!r} must be a non-negative integer; got {value[name]!r}"
    return None


_CHECKS: dict[str, Callable[[Any], str | None]] = {
    "counts": _check_counts,
    "series": _check_series,
    "table": _check_table,
    "scalar": _check_scalar,
    "text": _check_text,
    "circuit": _check_circuit,
}


def validate_output(spec: OutputSpec, value: Any) -> None:
    """Check that ``value`` has exactly the shape the output's type requires.

    ========  =====================================================================================
    type      value
    ========  =====================================================================================
    counts    ``{"counts": {"<bitstring>": int}, "shots": int}``
    series    ``{"x_label": str, "y_label": str, "series": [{"name": str, "x": [number], "y": [number]}]}``
    table     ``{"columns": [str], "rows": [[str | number | bool | null]]}``
    scalar    ``{"value": number | str | bool, "unit": str | null}``
    text      ``{"text": str}``
    circuit   ``{"qasm3": str, "num_qubits": int, "depth": int}``
    ========  =====================================================================================

    Numbers are Python ``int`` or finite ``float``, so every valid value is JSON-serialisable.

    Raises:
        OutputError: the value does not have that shape; the message names the output and the problem.
    """
    check = _CHECKS.get(spec.type)
    if check is None:
        raise OutputError(f"output {spec.key!r} has the unknown type {spec.type!r}; known types: {list(OUTPUT_TYPES)}")
    problem = check(value)
    if problem:
        raise OutputError(f"output {spec.key!r} (type {spec.type}): {problem}")
