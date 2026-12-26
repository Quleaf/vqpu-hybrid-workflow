"""Constructors for output values, one per output type.

A template returns ``{output key: value}``; each value must have exactly the
shape :func:`qbitbridge.algorithms.base.validate_output` checks. Building the
values with these helpers gets the shape right and converts NumPy numbers to
plain Python ones, which JSON needs.
"""

from __future__ import annotations

import numbers
from typing import TYPE_CHECKING, Any
from collections.abc import Mapping, Sequence

if TYPE_CHECKING:  # pragma: no cover
    from qiskit import QuantumCircuit

__all__ = [
    "LOGICAL_CIRCUIT",
    "circuit_value",
    "counts_value",
    "scalar_value",
    "series_value",
    "table_value",
    "text_value",
]

# The end of the description of every ``circuit`` output. What an engine runs can have more qubits, other
# gates and a different depth, and none of that is in the value.
LOGICAL_CIRCUIT = (
    "This is the logical circuit, as the template wrote it, before it is placed on the qubits of a device and "
    "translated into the device's gates."
)


def _number(value: Any) -> int | float:
    """A plain ``int`` or ``float`` for any real number, NumPy scalars included."""
    if isinstance(value, bool):
        raise TypeError("a boolean is not a number here")
    if isinstance(value, numbers.Integral):
        return int(value)
    return float(value)


def counts_value(counts: Mapping[str, int], shots: int | None = None) -> dict:
    """A ``counts`` value. ``shots`` defaults to the sum of the counts."""
    plain = {str(key).replace(" ", ""): int(value) for key, value in sorted(counts.items())}
    return {"counts": plain, "shots": int(sum(plain.values()) if shots is None else shots)}


def series_value(x_label: str, y_label: str, series: Sequence[tuple[str, Sequence[Any], Sequence[Any]]]) -> dict:
    """A ``series`` value from ``(name, x values, y values)`` triples."""
    return {
        "x_label": str(x_label),
        "y_label": str(y_label),
        "series": [
            {"name": str(name), "x": [_number(x) for x in xs], "y": [_number(y) for y in ys]} for name, xs, ys in series
        ],
    }


def table_value(columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> dict:
    """A ``table`` value. Cells may be strings, numbers, booleans or None."""

    def cell(value: Any) -> Any:
        if value is None or isinstance(value, (str, bool)):
            return value
        return _number(value)

    return {"columns": [str(column) for column in columns], "rows": [[cell(value) for value in row] for row in rows]}


def scalar_value(value: Any, unit: str | None = None) -> dict:
    """A ``scalar`` value: a number, a string or a boolean, with an optional unit."""
    if not isinstance(value, (str, bool)):
        value = _number(value)
    return {"value": value, "unit": unit}


def text_value(text: str) -> dict:
    """A ``text`` value."""
    return {"text": str(text)}


def circuit_value(circuit: QuantumCircuit) -> dict:
    """A ``circuit`` value: the circuit as OpenQASM 3, with its width and depth."""
    from qiskit import qasm3

    return {"qasm3": qasm3.dumps(circuit), "num_qubits": int(circuit.num_qubits), "depth": int(circuit.depth())}
