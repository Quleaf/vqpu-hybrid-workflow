"""Quantum phase estimation: read the phase of a gate's eigenvalue into a register of qubits.

The gate here is the phase gate ``U = P(2 * pi * phase)``. Its eigenstate ``|1>``
has the eigenvalue ``exp(2 * pi * i * phase)``, and ``phase`` is a fraction of a
full turn, from 0 up to 1. With ``t`` counting qubits the circuit measures an
integer ``m`` between 0 and ``2**t - 1``, and ``m / 2**t`` is the estimate of the
phase. A phase that is a multiple of ``1 / 2**t`` is measured exactly and with
certainty. Any other phase is most often rounded to the nearest multiple, which
is off by at most ``1 / 2**(t + 1)``: without noise every counting qubit halves
that bound. With noise the longer circuit of a larger register can cost more than
the finer grid gains, and the error can grow.

Bit order follows Qiskit throughout: the rightmost character of a measured
bitstring is classical bit 0, which holds the least significant bit of ``m``, so
``int(bitstring, 2)`` is ``m``.

The inverse Fourier transform is built without its qubit swaps. That leaves the
bits of ``m`` on the counting qubits in reverse order, and the measurement puts
them back: counting qubit ``j`` is measured into classical bit ``t - 1 - j``.

Everything here except ``run`` is pure and needs neither Prefect nor a simulator.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Annotated
from collections.abc import Mapping, Sequence

import pydantic

from .base import (
    Limits,
    RunPlan,
    OutputSpec,
    ParamError,
    AlgorithmSpec,
    describe_validation_error,
)
from .outputs import (
    LOGICAL_CIRCUIT,
    counts_value,
    scalar_value,
    series_value,
    circuit_value,
)
from .registry import register

if TYPE_CHECKING:  # pragma: no cover
    from qiskit import QuantumCircuit

    from .context import FlowContext

__all__ = [
    "LIMITS",
    "MAX_COUNTING_QUBITS",
    "SPEC",
    "CountingRange",
    "QPEParams",
    "analyse_counts",
    "build_circuit",
    "build_inverse_qft",
    "circular_distance",
    "counting_sizes",
    "kickback_angle",
    "most_frequent_outcome",
    "plan",
    "resolution",
    "run",
]

LIMITS = Limits(max_qubits=16, max_circuits=16, max_iterations=0, max_parallel=8, max_run_seconds=900)

# the circuit has the counting qubits plus one target qubit
MAX_COUNTING_QUBITS = LIMITS.max_qubits - 1


class CountingRange(pydantic.BaseModel):
    """A range of counting-register sizes; one circuit is run for each size in it."""

    model_config = pydantic.ConfigDict(extra="forbid", title="Range of counting qubits")

    min: int = pydantic.Field(
        ge=1,
        le=MAX_COUNTING_QUBITS,
        title="From",
        description="The smallest number of counting qubits to run.",
    )
    max: int = pydantic.Field(
        ge=1,
        le=MAX_COUNTING_QUBITS,
        title="To",
        description="The largest number of counting qubits to run. One circuit is run for every number in between.",
    )

    @pydantic.model_validator(mode="after")
    def _ordered(self) -> CountingRange:
        if self.max < self.min:
            raise ParamError(f"max ({self.max}) must not be smaller than min ({self.min})")
        return self


def _one_of(schema: dict) -> None:
    # The alternatives exclude each other, so say so: form generators offer a oneOf as a choice.
    if "anyOf" in schema:
        schema["oneOf"] = schema.pop("anyOf")


class QPEParams(pydantic.BaseModel):
    """Parameters of the quantum phase estimation template."""

    model_config = pydantic.ConfigDict(extra="forbid", title="Quantum phase estimation parameters")

    phase: float = pydantic.Field(
        ge=0.0,
        lt=1.0,
        allow_inf_nan=False,
        title="Phase",
        description=(
            "The phase to estimate, as a fraction of a full turn: a number from 0 up to, but not "
            "including, 1. The circuit estimates it from the phase gate P(2*pi*phase)."
        ),
        examples=[0.3125],
    )
    counting_qubits: Annotated[int, pydantic.Field(ge=1, le=MAX_COUNTING_QUBITS)] | CountingRange = pydantic.Field(
        default=4,
        title="Counting qubits",
        description=(
            "Either one number of counting qubits t, or a range of them, which runs one circuit per "
            "number and shows how the error changes as qubits are added. The estimate is a multiple of "
            "1/2^t, and the circuit uses t qubits plus one."
        ),
        json_schema_extra=_one_of,
    )

    @pydantic.field_validator("phase", mode="before")
    @classmethod
    def _explain_a_bad_phase(cls, value: Any) -> Any:
        # Runs before the schema's own checks, so the user reads a sentence and not a comparison.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ParamError("must be a number from 0 up to, but not including, 1, for example 0.3125")
        if not 0 <= value < 1:
            raise ParamError(
                f"must be from 0 up to, but not including, 1, because it is a fraction of a full turn; got {value}"
            )
        return value

    @pydantic.field_validator("counting_qubits", mode="before")
    @classmethod
    def _a_number_or_a_range(cls, value: Any) -> Any:
        if isinstance(value, CountingRange):
            return value
        if isinstance(value, int) and not isinstance(value, bool):
            if not 1 <= value <= MAX_COUNTING_QUBITS:
                raise ParamError(f"must be between 1 and {MAX_COUNTING_QUBITS}; got {value}")
            return value
        if isinstance(value, Mapping):
            try:
                return CountingRange.model_validate(dict(value))
            except pydantic.ValidationError as error:
                raise ParamError(describe_validation_error(error)) from None
        raise ParamError('must be a whole number such as 4, or a range such as {"min": 2, "max": 6}')


# --- the mathematics -------------------------------------------------------------------------


def counting_sizes(params: QPEParams) -> list[int]:
    """The counting-register sizes a run executes, smallest first, one circuit each."""
    if isinstance(params.counting_qubits, CountingRange):
        return list(range(params.counting_qubits.min, params.counting_qubits.max + 1))
    return [params.counting_qubits]


def kickback_angle(phase: float, power: int) -> float:
    """The angle of ``U ** (2 ** power)``: ``2 * pi * phase * 2 ** power``, brought into ``[0, 2 * pi)``.

    Whole turns change nothing about a phase gate and are dropped. Multiplying by a power of two and
    taking the fractional part are both exact in floating point, so no accuracy is lost.
    """
    return 2 * math.pi * ((phase * 2**power) % 1.0)


def resolution(counting_qubits: int) -> float:
    """``1 / 2 ** (t + 1)``: the largest error of rounding a phase to the nearest multiple of ``1 / 2 ** t``."""
    return 0.5**counting_qubits / 2


def circular_distance(first: float, second: float) -> float:
    """How far apart two phases are around the circle: 0.99 and 0.0 are 0.01 apart."""
    difference = abs(first - second) % 1.0
    return min(difference, 1.0 - difference)


# --- the circuits ----------------------------------------------------------------------------


def build_inverse_qft(num_qubits: int) -> QuantumCircuit:
    """The inverse quantum Fourier transform on ``num_qubits`` qubits, without the qubit swaps.

    The input is the state phase estimation prepares for a whole number ``m``: qubit ``j`` is
    ``|0> + exp(2 * pi * i * m * 2 ** j / 2 ** t) |1>``, with ``t = num_qubits``. Qubits are decoded
    from the last to the first. The last one depends on bit 0 of ``m`` alone, so a Hadamard turns it
    into that bit. Each earlier qubit first has the bits already decoded rotated out of its phase,
    by ``-pi / 2 ** (k - j)`` controlled on qubit ``k`` for every ``k > j``, and then its own
    Hadamard.

    Qubit ``j`` ends up holding bit ``t - 1 - j`` of ``m``: the bits come out in reverse order,
    which is what the swaps of the textbook circuit would undo. A caller undoes it for free by
    reading the qubits in reverse (see :func:`build_circuit`).
    """
    from qiskit import QuantumCircuit

    inverse = QuantumCircuit(num_qubits, name="inverse-qft")
    for qubit in reversed(range(num_qubits)):
        for decoded in range(qubit + 1, num_qubits):
            inverse.cp(-math.pi / 2 ** (decoded - qubit), decoded, qubit)
        inverse.h(qubit)
    return inverse


def build_circuit(phase: float, counting_qubits: int) -> QuantumCircuit:
    """The phase estimation circuit for ``P(2 * pi * phase)`` with ``counting_qubits`` counting qubits.

    Qubits ``0 .. t-1`` count, where ``t = counting_qubits``, and qubit ``t`` is the target, prepared
    in the eigenstate ``|1>``. Counting qubit ``j`` controls ``U ** (2 ** j)``, a phase gate with the
    angle :func:`kickback_angle`, which kicks that phase back onto the control. The inverse Fourier
    transform, without swaps, then leaves bit ``t - 1 - j`` of the answer on counting qubit ``j``.

    Counting qubit ``j`` is therefore measured into classical bit ``t - 1 - j``, so that classical
    bit ``i`` holds bit ``i`` of the measured integer ``m`` and ``int(bitstring, 2)`` is ``m``.
    The target is not measured.
    """
    from qiskit import QuantumCircuit

    target = counting_qubits
    circuit = QuantumCircuit(counting_qubits + 1, counting_qubits, name=f"qpe-{counting_qubits}")
    # the target in the eigenstate |1>, the counting qubits in a uniform superposition
    circuit.x(target)
    circuit.h(range(counting_qubits))
    # phase kickback: counting qubit j picks up the phase of U applied 2**j times
    for power in range(counting_qubits):
        circuit.cp(kickback_angle(phase, power), power, target)
    # the inverse Fourier transform turns those phases into the bits of m, in reverse order
    circuit.compose(build_inverse_qft(counting_qubits), qubits=range(counting_qubits), inplace=True)
    for qubit in range(counting_qubits):
        circuit.measure(qubit, counting_qubits - 1 - qubit)
    return circuit


# --- the analysis ----------------------------------------------------------------------------


def most_frequent_outcome(counts: Mapping[str, int]) -> int:
    """The most frequently measured bitstring, read as an integer; the smallest one on a tie.

    The rightmost character of a bitstring is the least significant bit.
    """
    if not counts or sum(counts.values()) <= 0:
        raise ValueError("there are no shots to estimate the phase from")
    return min((-int(count), int(str(bitstring).replace(" ", ""), 2)) for bitstring, count in counts.items())[1]


def analyse_counts(phase: float, counting_qubits: Sequence[int], counts: Sequence[Mapping[str, int]]) -> dict[str, Any]:
    """Estimate the phase from each circuit's counts and compare it with the phase that was set.

    Args:
        phase: the phase the circuits were built for.
        counting_qubits: the number of counting qubits ``t`` of each circuit that was run.
        counts: the counts of each circuit, in the same order.

    Returns:
        ``{"counting_qubits", "outcomes", "estimates", "errors", "resolution", "largest_index",
        "estimated_phase", "error", "winning_share"}``. For each circuit the outcome is the most frequent integer
        ``m`` (the smallest on a tie), the estimate is ``m / 2 ** t``, the error is the distance
        between the estimate and ``phase`` around the circle, and the resolution is
        ``1 / 2 ** (t + 1)``. ``estimated_phase`` and ``error`` are those of the circuit with the
        most counting qubits, which is at ``largest_index``, and ``winning_share`` is the fraction of
        its shots that measured its outcome.
    """
    if len(counting_qubits) != len(counts) or not counting_qubits:
        raise ValueError("there must be one counts dictionary per number of counting qubits, and at least one")
    outcomes = [most_frequent_outcome(one) for one in counts]
    estimates = [outcome / 2**size for outcome, size in zip(outcomes, counting_qubits)]
    errors = [circular_distance(estimate, phase) for estimate in estimates]
    largest = max(range(len(counting_qubits)), key=lambda index: counting_qubits[index])
    winning_shots = max(int(count) for count in counts[largest].values())
    return {
        "counting_qubits": [int(size) for size in counting_qubits],
        "outcomes": outcomes,
        "estimates": estimates,
        "errors": errors,
        "resolution": [resolution(size) for size in counting_qubits],
        "largest_index": largest,
        "estimated_phase": estimates[largest],
        "error": errors[largest],
        "winning_share": winning_shots / sum(int(count) for count in counts[largest].values()),
    }


# --- the template ----------------------------------------------------------------------------


def plan(params: QPEParams) -> RunPlan:
    """The largest counting register plus the target qubit; one circuit per number of counting qubits."""
    if isinstance(params.counting_qubits, CountingRange):
        largest = params.counting_qubits.max
        num_circuits = params.counting_qubits.max - params.counting_qubits.min + 1
    else:
        largest = params.counting_qubits
        num_circuits = 1
    return RunPlan(num_qubits=largest + 1, num_circuits=num_circuits, iterations=0)


def run(params: QPEParams, ctx: FlowContext) -> dict[str, Any]:
    """Build one circuit per number of counting qubits, run them in parallel, and estimate the phase."""
    phase = params.phase
    sizes = counting_sizes(params)

    with ctx.step(
        "build",
        "Build the phase estimation circuits",
        num_qubits=max(sizes) + 1,
        circuits=len(sizes),
    ) as step:
        circuits = []
        for counting_qubits in sizes:
            ctx.check_cancelled()
            circuits.append(build_circuit(phase, counting_qubits))
        ctx.check_circuit(circuits[-1])  # the largest
        step.update(max_depth=max(int(circuit.depth()) for circuit in circuits))

    with ctx.step("run", "Run the circuits", kind="circuits"):
        all_counts = ctx.execute(circuits)

    with ctx.step("analyse", "Estimate the phase from the counts") as step:
        analysis = analyse_counts(phase, sizes, all_counts)
        largest = analysis["largest_index"]
        step.update(
            estimated_phase=analysis["estimated_phase"],
            error=analysis["error"],
            winning_share=analysis["winning_share"],
        )

    return {
        "counts": counts_value(all_counts[largest]),
        "estimated_phase": scalar_value(analysis["estimated_phase"]),
        "error": scalar_value(analysis["error"]),
        "winning_share": scalar_value(analysis["winning_share"]),
        "precision_curve": series_value(
            "Counting qubits",
            "Phase error",
            [
                ("measured", analysis["counting_qubits"], analysis["errors"]),
                ("resolution", analysis["counting_qubits"], analysis["resolution"]),
            ],
        ),
        "circuit": circuit_value(circuits[largest]),
    }


SPEC = register(
    AlgorithmSpec(
        id="qpe",
        version="1.1.0",
        title="Quantum phase estimation",
        summary=(
            "Estimates the phase of the phase gate P(2*pi*phase) on its eigenstate |1>. Counting qubits "
            "pick up the phase of the gate applied 1, 2, 4, ... times, and an inverse quantum Fourier "
            "transform turns those phases into the binary digits of the phase. Every counting qubit added "
            "halves the bound on the error of a device without noise. On a noisy one the longer circuit can "
            "make the error grow instead; running a range of counting-register sizes shows which of the two wins."
        ),
        category="phase",
        params_model=QPEParams,
        outputs=(
            OutputSpec(
                "counts",
                "Measured bitstrings",
                "counts",
                "How often each bitstring was measured with the most counting qubits. Read as a binary "
                "number m, a bitstring stands for the phase m / 2^t.",
            ),
            OutputSpec(
                "estimated_phase",
                "Estimated phase",
                "scalar",
                "The most frequently measured bitstring as a phase, m / 2^t, with the most counting qubits.",
            ),
            OutputSpec(
                "error",
                "Error",
                "scalar",
                "The distance between the estimated phase and the phase that was set, measured around "
                "the circle, so that 0.99 and 0 are 0.01 apart.",
            ),
            OutputSpec(
                "winning_share",
                "Share of the winning outcome",
                "scalar",
                "The fraction of shots that measured the bitstring the estimate is read from, with the most "
                "counting qubits. Without noise it is about 0.41 or more, and 1 when the phase is a multiple of "
                "1 / 2^t. A share that is hardly above that of the other bitstrings means that the estimate is "
                "noise, however small its error happens to be.",
            ),
            OutputSpec(
                "precision_curve",
                "Error against counting qubits",
                "series",
                'The error of the estimate ("measured"), and the largest error that rounding to a multiple of '
                '1 / 2^t leaves on a device without noise, 1 / 2^(t + 1) ("resolution"), for each number of '
                "counting qubits t that was run. The bound halves with every qubit; the measured error need not.",
            ),
            OutputSpec(
                "circuit",
                "Circuit",
                "circuit",
                f"The circuit with the most counting qubits, as OpenQASM 3. {LOGICAL_CIRCUIT}",
            ),
        ),
        limits=LIMITS,
        run=run,
        plan=plan,
    )
)
