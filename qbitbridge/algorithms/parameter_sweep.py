"""Parameter sweep: run a parametrised circuit over a grid of values and plot one outcome's probability.

The circuit is the user's own, written in OpenQASM 3. It names its free
parameters with ``input float <name>;``. One or two of them are swept over
evenly spaced values, the others are given fixed values, and every point of the
grid is one circuit. The result is the probability of one measured bitstring at
each point: a curve against the first swept parameter, with one curve per value
of the second when there are two.

Bit order follows Qiskit throughout: the rightmost character of the observed
bitstring is classical bit 0, the first classical bit the circuit declares, and
measured bitstrings are written the same way.

The circuit runs gate for gate. It is placed on a device and translated into the
device's gates like any other, but no gate is cancelled or merged with another
(``PRESERVE_GATES`` in :mod:`qbitbridge.sim`), so repeated gates collect the noise
their author meant them to.

The circuit text comes from whoever starts the run, so it is held to a few rules
before it becomes a circuit (see :mod:`qbitbridge.algorithms.circuit_text`), and
it is read, and its parameters are set, in a process of its own that is stopped
when it takes too long (see :mod:`qbitbridge.algorithms.text_reader`). The process
that runs the template only ever holds circuits in which every angle is a number.

Everything here except ``run`` needs neither Prefect nor a simulator. Reading a
circuit needs the ``qiskit_qasm3_import`` package.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Annotated
from collections.abc import Mapping, Sequence

import pydantic

from .base import Limits, RunPlan, OutputSpec, ParamError, AlgorithmSpec
from .outputs import LOGICAL_CIRCUIT, table_value, series_value
from .registry import register
from .text_reader import read_bound, read_facts
from .circuit_text import (
    MAX_BITS,
    CircuitFacts,
    short,
    refuse_other_versions,
    refuse_foreign_includes,
)

if TYPE_CHECKING:  # pragma: no cover
    from qiskit import QuantumCircuit

    from .context import FlowContext

__all__ = [
    "LIMITS",
    "MAX_CIRCUIT_CHARS",
    "MAX_POINTS",
    "MAX_SERIES",
    "SPEC",
    "ParameterSweepParams",
    "SweepAxis",
    "axis_values",
    "check_circuit",
    "collect_counts",
    "grid_points",
    "load_circuit",
    "outcome_probability",
    "parse_circuit",
    "plan",
    "run",
]

LIMITS = Limits(max_qubits=20, max_circuits=256, max_iterations=0, max_parallel=8, max_run_seconds=1800)

# Characters of circuit text. Reading a text takes about two seconds per 10 000 characters.
# What a text may come to besides (qubits, operations, terms of an angle) is bounded in circuit_text.
MAX_CIRCUIT_CHARS = 20_000

# Values of the second swept parameter: each is one curve of the result.
MAX_SERIES = 8

# Values of one swept parameter. Far more than the circuits a run may execute, so that a grid that is
# too large is refused by the check of the plan against the limits in effect, not by this number.
MAX_POINTS = 4096

# Names of the result table's own columns.
_RESERVED_NAMES = ("probability", "shots")

_MAX_NAME_CHARS = 64


class SweepAxis(pydantic.BaseModel):
    """One swept parameter: evenly spaced values from ``start`` to ``stop``, both included."""

    model_config = pydantic.ConfigDict(extra="forbid", title="Swept parameter")

    name: str = pydantic.Field(
        min_length=1,
        max_length=_MAX_NAME_CHARS,
        title="Parameter",
        description="The name of an input parameter of the circuit, as it is declared with: input float <name>;",
        examples=["theta"],
    )
    start: float = pydantic.Field(
        allow_inf_nan=False,
        title="From",
        description="The first value of the parameter.",
        examples=[0.0],
    )
    stop: float = pydantic.Field(
        allow_inf_nan=False,
        title="To",
        description="The last value of the parameter. It is run too.",
        examples=[3.141592653589793],
    )
    points: int = pydantic.Field(
        ge=2,
        le=MAX_POINTS,
        title="Points",
        description="How many evenly spaced values to run, counting the first and the last.",
        examples=[9],
    )

    @pydantic.model_validator(mode="after")
    def _values_differ(self) -> SweepAxis:
        values = axis_values(self)
        if not all(math.isfinite(value) for value in values):
            raise ParamError(f"the values from {self.start} to {self.stop} are too large to work with")
        if len(set(values)) != len(values):
            if self.start == self.stop:
                raise ParamError(f"start and stop are both {self.start}; give two different values")
            raise ParamError(
                f"{self.points} values from {self.start} to {self.stop} are too close together to tell apart; "
                "use fewer points or a wider range"
            )
        return self


class ParameterSweepParams(pydantic.BaseModel):
    """Parameters of the parameter sweep template."""

    model_config = pydantic.ConfigDict(extra="forbid", title="Parameter sweep parameters")

    circuit: str = pydantic.Field(
        min_length=1,
        max_length=MAX_CIRCUIT_CHARS,
        title="Circuit",
        description=(
            "The circuit as OpenQASM 3 source, of at most 20 000 characters. It declares each free "
            'parameter with a line such as "input float theta;" and must measure at least one qubit '
            'into a classical bit. The only file it may include is "stdgates.inc". It runs gate for gate: '
            "gates that undo each other are not cancelled."
        ),
        examples=[
            (
                'OPENQASM 3.0;\ninclude "stdgates.inc";\ninput float theta;\nqubit[1] q;\nbit[1] c;\n'
                "ry(theta) q[0];\nc[0] = measure q[0];\n"
            )
        ],
    )
    sweep: list[SweepAxis] = pydantic.Field(
        min_length=1,
        max_length=2,
        title="Sweep",
        description=(
            "One or two parameters to sweep, each over evenly spaced values. With two, every combination "
            f"is run, and the second may take at most {MAX_SERIES} values: each is one curve of the result."
        ),
    )
    fixed: dict[
        Annotated[str, pydantic.Field(min_length=1, max_length=_MAX_NAME_CHARS)],
        Annotated[float, pydantic.Field(allow_inf_nan=False)],
    ] = pydantic.Field(
        default={},
        title="Fixed parameters",
        description="A value for every input parameter of the circuit that is not swept, by name.",
        examples=[{"phi": 0.5}],
    )
    observe: str = pydantic.Field(
        min_length=1,
        max_length=MAX_BITS,
        pattern=r"^[01]+$",
        title="Observed outcome",
        description=(
            "The measured bitstring whose probability is reported, with one character (0 or 1) per "
            "classical bit of the circuit. The rightmost character is classical bit 0, which is qubit 0 "
            "when every qubit is measured into the bit of the same number: the same order as in the "
            "measured counts."
        ),
        examples=["1"],
    )

    @pydantic.field_validator("circuit", mode="before")
    @classmethod
    def _explain_a_bad_circuit(cls, value: Any) -> Any:
        # Runs before the schema's own checks, and before anything parses the text.
        if not isinstance(value, str):
            raise ParamError("the circuit must be given as OpenQASM 3 source text")
        if not value.strip():
            raise ParamError("the circuit is empty; give its OpenQASM 3 source")
        if len(value) > MAX_CIRCUIT_CHARS:
            raise ParamError(f"the circuit has {len(value)} characters; at most {MAX_CIRCUIT_CHARS} are supported")
        refuse_foreign_includes(value)
        refuse_other_versions(value)
        return value

    @pydantic.field_validator("sweep", mode="before")
    @classmethod
    def _explain_a_bad_sweep(cls, value: Any) -> Any:
        if isinstance(value, (str, Mapping)) or not isinstance(value, (list, tuple)):
            raise ParamError(
                "give the sweep as a list of one or two parameters, for example "
                '[{"name": "theta", "start": 0, "stop": 3.14, "points": 9}]'
            )
        if not value:
            raise ParamError("give at least one parameter to sweep")
        if len(value) > 2:
            raise ParamError(f"{len(value)} parameters were given to sweep; at most 2 are supported")
        return list(value)

    @pydantic.field_validator("fixed", mode="before")
    @classmethod
    def _explain_bad_fixed_values(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            raise ParamError('give the fixed parameters as names with their values, for example {"phi": 0.5}')
        for name, number in value.items():
            not_a_number = isinstance(number, float) and math.isnan(number)
            if isinstance(number, bool) or not isinstance(number, (int, float)) or not_a_number:
                raise ParamError(f'the fixed value of "{short(str(name))}" must be a number; got {short(repr(number))}')
        return dict(value)

    @pydantic.field_validator("observe", mode="before")
    @classmethod
    def _explain_a_bad_outcome(cls, value: Any) -> Any:
        if not isinstance(value, str):
            raise ParamError('must be text made of 0s and 1s, in quotes, for example "01"')
        if not value:
            raise ParamError('is empty; give one character (0 or 1) per classical bit of the circuit, for example "01"')
        if len(value) > MAX_BITS:
            raise ParamError(f"has {len(value)} characters; at most {MAX_BITS} are supported")
        if set(value) - {"0", "1"}:
            raise ParamError(f'may only contain the characters 0 and 1; got "{short(value)}"')
        return value

    @pydantic.model_validator(mode="after")
    def _axes_fit_together(self) -> ParameterSweepParams:
        names = [axis.name for axis in self.sweep]
        if len(set(names)) != len(names):
            raise ParamError(f'the parameter "{names[0]}" is swept twice; sweep two different parameters')
        for name in names:
            if name in self.fixed:
                raise ParamError(f'the parameter "{name}" is both swept and fixed; remove it from one of the two')
            if name in _RESERVED_NAMES:
                raise ParamError(
                    f'a swept parameter cannot be called "{name}": the result table has a column of that name. '
                    "Rename the parameter in the circuit"
                )
        if len(self.sweep) == 2 and self.sweep[1].points > MAX_SERIES:
            raise ParamError(
                f'the second swept parameter, "{self.sweep[1].name}", has {self.sweep[1].points} values; '
                f"at most {MAX_SERIES} are supported, because each is one curve of the result. "
                "Give it fewer points, or sweep it first"
            )
        return self


# --- the circuit against its sweep -----------------------------------------------------------


def _quoted(names: Sequence[str]) -> str:
    return ", ".join(f'"{name}"' for name in names)


def check_circuit(circuit: CircuitFacts, params: ParameterSweepParams) -> None:
    """Hold a circuit, given by its facts, against the sweep that was asked of it.

    Raises:
        ParamError: a swept or fixed name is not an input parameter of the circuit; an input
            parameter is neither swept nor fixed; the circuit measures nothing; or ``observe`` does
            not have one character per classical bit. The message names what is wrong.
    """
    inputs = list(circuit.parameters)
    swept = [axis.name for axis in params.sweep]
    unknown = [name for name in (*swept, *sorted(params.fixed)) if name not in inputs]
    if unknown:
        declared = (
            f"its input parameters are: {_quoted(inputs)}"
            if inputs
            else "it declares none. Declare one with a line such as: input float theta;"
        )
        raise ParamError(f"the circuit has no input parameter named {_quoted(unknown)}: {declared}")
    unbound = [name for name in inputs if name not in swept and name not in params.fixed]
    if unbound:
        one = len(unbound) == 1
        raise ParamError(
            f"the circuit's input parameter{'' if one else 's'} {_quoted(unbound)} {'is' if one else 'are'} "
            f"neither swept nor fixed; sweep {'it' if one else 'them'}, or give {'it' if one else 'them'} "
            'a value in "fixed"'
        )
    if not circuit.measures:
        raise ParamError(
            "the circuit measures nothing; measure at least one qubit into a classical bit, "
            "for example: c[0] = measure q[0];"
        )
    if len(params.observe) != circuit.num_clbits:
        bits = "1 classical bit" if circuit.num_clbits == 1 else f"{circuit.num_clbits} classical bits"
        raise ParamError(
            f'observe "{short(params.observe)}" has {len(params.observe)} characters but the circuit has {bits}; '
            "give one character (0 or 1) per classical bit"
        )


def load_circuit(params: ParameterSweepParams) -> CircuitFacts:
    """Read the circuit of ``params``, hold it against its sweep and return its facts."""
    facts = read_facts(params.circuit)
    check_circuit(facts, params)
    return facts


def parse_circuit(source: str) -> QuantumCircuit:
    """The circuit of an OpenQASM 3 text with its input parameters left open.

    For looking at a circuit. A run does not use it: the reader sets the parameters too, so that the
    process of the run never holds an angle that is not a number (see
    :mod:`qbitbridge.algorithms.text_reader`).

    Raises:
        ParamError, ImportError, RuntimeError: as :func:`qbitbridge.algorithms.text_reader.read_facts`.
    """
    return read_bound(source, [{}]).circuits[0]


# --- the grid and its circuits ---------------------------------------------------------------


def axis_values(axis: SweepAxis) -> list[float]:
    """The ``points`` evenly spaced values of one swept parameter, from ``start`` to ``stop`` exactly."""
    last = axis.points - 1
    values = [axis.start + (axis.stop - axis.start) * index / last for index in range(axis.points)]
    values[-1] = float(axis.stop)
    return values


def grid_points(sweep: Sequence[SweepAxis]) -> list[tuple[float, ...]]:
    """Every point of the grid, one value per swept parameter.

    With two parameters this is every combination, with the first parameter outermost: all values of
    the second are run for the first value of the first, then for its second value, and so on.
    """
    points: list[tuple[float, ...]] = [()]
    for axis in sweep:
        points = [(*point, value) for point in points for value in axis_values(axis)]
    return points


# --- the analysis ----------------------------------------------------------------------------


def outcome_probability(counts: Mapping[str, int], observe: str) -> tuple[float, int]:
    """The fraction of the shots that measured exactly ``observe``, and the number of shots.

    Spaces in a measured bitstring, which separate classical registers, are ignored.

    Raises:
        ValueError: a measured bitstring does not have as many bits as ``observe``.
    """
    shots = hits = 0
    for bitstring, count in counts.items():
        outcome = str(bitstring).replace(" ", "")
        if len(outcome) != len(observe):
            raise ValueError(
                f'the outcome "{short(outcome)}" was measured, which has {len(outcome)} bits, '
                f'but the observed outcome "{short(observe)}" has {len(observe)}'
            )
        shots += int(count)
        if outcome == observe:
            hits += int(count)
    return (hits / shots if shots else 0.0), shots


def _labels(values: Sequence[float]) -> list[str]:
    """The values written as briefly as still tells them apart."""
    for digits in range(6, 18):
        labels = [format(value, f".{digits}g") for value in values]
        if len(set(labels)) == len(labels):
            break
    return labels


def collect_counts(sweep: Sequence[SweepAxis], observe: str, counts: Sequence[Mapping[str, int]]) -> dict[str, Any]:
    """The probability of ``observe`` at every point of the grid, as curves and as rows.

    Args:
        sweep: the swept parameters.
        observe: the bitstring whose probability is wanted.
        counts: the counts of each circuit, in the order of :func:`grid_points`.

    Returns:
        ``{"names", "points", "probabilities", "shots", "x", "series", "rows"}``. ``series`` is a list
        of ``(name, probabilities along the first parameter)``: one called ``"measured"`` for a single
        swept parameter, and one per value of the second parameter, called ``"<name>=<value>"``, for
        two. ``rows`` has one row per grid point: the parameter values, the probability, the shots.
    """
    points = grid_points(sweep)
    if len(counts) != len(points):
        raise ValueError(f"there are {len(points)} grid points but {len(counts)} counts dictionaries")
    measured = [outcome_probability(one, observe) for one in counts]
    probabilities = [probability for probability, _ in measured]
    shots = [total for _, total in measured]
    if len(sweep) == 1:
        series = [("measured", probabilities)]
    else:
        second = sweep[1]
        series = [
            (f"{second.name}={label}", probabilities[index :: second.points])
            for index, label in enumerate(_labels(axis_values(second)))
        ]
    return {
        "names": [axis.name for axis in sweep],
        "points": points,
        "probabilities": probabilities,
        "shots": shots,
        "x": axis_values(sweep[0]),
        "series": series,
        "rows": [[*point, probability, total] for point, probability, total in zip(points, probabilities, shots)],
    }


# --- the template ----------------------------------------------------------------------------


def plan(params: ParameterSweepParams) -> RunPlan:
    """The circuit's own qubits; one circuit per point of the grid.

    The number of qubits is only known once the text has been read, so this has it read. Nothing is
    run and the grid is not built.
    """
    circuit = load_circuit(params)
    return RunPlan(
        num_qubits=circuit.num_qubits,
        num_circuits=math.prod(axis.points for axis in params.sweep),
        iterations=0,
    )


def _inner_point(sweep: Sequence[SweepAxis]) -> int:
    """The place in :func:`grid_points` of a point that is not at the ends of the swept ranges, if there is one.

    Sweeps like to start and end at angles such as 0, where a gate does nothing and may be dropped
    before the circuit runs. A point in between stands for the circuit in its full size.
    """
    place = 0
    for axis in sweep:
        place = place * axis.points + max(1, axis.points // 3)
    return place


def run(params: ParameterSweepParams, ctx: FlowContext) -> dict[str, Any]:
    """Read the circuit, set its parameters at every point of the grid, run it and collect the probability."""
    sweep, observe = list(params.sweep), params.observe
    names = [axis.name for axis in sweep]

    with ctx.step("parse", "Read the circuit") as step:
        circuit = load_circuit(params)
        step.update(num_qubits=circuit.num_qubits, num_clbits=circuit.num_clbits, parameters=list(circuit.parameters))

    with ctx.step("bind", "Set the parameters at every point of the grid", swept=names) as step:
        points = [{**params.fixed, **dict(zip(names, point))} for point in grid_points(sweep)]
        # the first circuit is written out here too, so one that cannot be shown is refused before anything runs
        bound = read_bound(params.circuit, points, check=ctx.check_cancelled)
        step.update(circuits=len(bound.circuits), depth=bound.shown["depth"])
        ctx.check_circuit(bound.circuits[_inner_point(sweep)])

    with ctx.step("run", "Run the circuits", kind="circuits"):
        all_counts = ctx.execute(bound.circuits)

    with ctx.step("collect", "Work out the probability at every point") as step:
        collected = collect_counts(sweep, observe, all_counts)
        step.update(
            lowest_probability=min(collected["probabilities"]),
            highest_probability=max(collected["probabilities"]),
        )

    return {
        "curve": series_value(
            names[0],
            f'Probability of "{short(observe)}"',
            [(name, collected["x"], values) for name, values in collected["series"]],
        ),
        "table": table_value([*names, *_RESERVED_NAMES], collected["rows"]),
        "circuit": bound.shown,
    }


SPEC = register(
    AlgorithmSpec(
        id="parameter-sweep",
        version="1.0.1",
        title="Parameter sweep",
        summary=(
            "Runs your own parametrised OpenQASM 3 circuit over a grid of parameter values and reports "
            "the probability of one measured bitstring at every point. One swept parameter gives a "
            "curve; a second one gives one curve per value. The circuit names its free parameters with "
            '"input float", and every one of them is either swept or given a fixed value.'
        ),
        category="sweep",
        params_model=ParameterSweepParams,
        outputs=(
            OutputSpec(
                "curve",
                "Probability against the swept parameter",
                "series",
                "The fraction of shots that measured the observed bitstring, against the first swept "
                'parameter: one curve ("measured"), or with two swept parameters one curve per value of '
                'the second, named "<name>=<value>".',
            ),
            OutputSpec(
                "table",
                "Grid points",
                "table",
                "One row per grid point: the value of each swept parameter, the probability of the "
                "observed bitstring, and the shots it was estimated from.",
            ),
            OutputSpec(
                "circuit",
                "Circuit",
                "circuit",
                "The circuit at the first grid point, with its parameter values set, as OpenQASM 3. Its for loops "
                f"are written out when one of them uses its variable in an angle. {LOGICAL_CIRCUIT}",
            ),
        ),
        limits=LIMITS,
        run=run,
        plan=plan,
    )
)
