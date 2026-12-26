"""Grover search: find marked bitstrings among all ``2**n`` with about ``sqrt(2**n)`` oracle queries.

Each Grover iteration is a phase oracle, which flips the sign of every marked
state, followed by the diffuser, which reflects about the uniform
superposition. With ``M`` marked states among ``N = 2**n`` and
``theta = asin(sqrt(M / N))``, measuring after ``k`` iterations finds a marked
state with probability ``sin((2k + 1) * theta) ** 2``.

Bit order follows Qiskit throughout: the rightmost character of a marked
bitstring is qubit 0, and measured bitstrings are written the same way.

The oracle uses no ancilla qubits: the circuit is exactly ``n`` qubits wide.
Everything here except ``run`` is pure and needs neither Prefect nor a simulator.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Literal, Annotated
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
    "MAX_ITERATIONS",
    "MAX_MARKED",
    "SPEC",
    "GroverParams",
    "IterationRange",
    "analyse_counts",
    "build_circuit",
    "build_diffuser",
    "build_oracle",
    "ideal_success_probability",
    "iteration_counts",
    "optimal_iterations",
    "plan",
    "rotation_angle",
    "run",
    "success_fraction",
]

LIMITS = Limits(max_qubits=14, max_circuits=32, max_iterations=0, max_parallel=8, max_run_seconds=900)

# Largest iteration count a range may ask for. The optimal count at the widest search this template
# allows (14 qubits, one marked state) is 100, so this leaves room to watch the probability come back down.
MAX_ITERATIONS = 256

MAX_MARKED = 8


class IterationRange(pydantic.BaseModel):
    """A range of Grover iteration counts; one circuit is run for each count in it."""

    model_config = pydantic.ConfigDict(extra="forbid", title="Range of iteration counts")

    min: int = pydantic.Field(
        ge=1,
        le=MAX_ITERATIONS,
        title="From",
        description="The smallest number of Grover iterations to run.",
    )
    max: int = pydantic.Field(
        ge=1,
        le=MAX_ITERATIONS,
        title="To",
        description="The largest number of Grover iterations to run. One circuit is run for every count in between.",
    )

    @pydantic.model_validator(mode="after")
    def _ordered(self) -> IterationRange:
        if self.max < self.min:
            raise ParamError(f"max ({self.max}) must not be smaller than min ({self.min})")
        return self


def _one_of(schema: dict) -> None:
    # The alternatives exclude each other, so say so: form generators offer a oneOf as a choice.
    if "anyOf" in schema:
        schema["oneOf"] = schema.pop("anyOf")


class GroverParams(pydantic.BaseModel):
    """Parameters of the Grover search template."""

    model_config = pydantic.ConfigDict(extra="forbid", title="Grover search parameters")

    num_qubits: int = pydantic.Field(
        ge=2,
        le=LIMITS.max_qubits,
        title="Qubits",
        description="The number of qubits n. The search runs over all 2^n bitstrings of that length.",
        examples=[4],
    )
    marked: list[Annotated[str, pydantic.Field(pattern=r"^[01]+$")]] = pydantic.Field(
        min_length=1,
        max_length=MAX_MARKED,
        title="Marked states",
        description=(
            "The bitstrings the search should find, each with one character (0 or 1) per qubit. "
            "The rightmost character is qubit 0. All must differ, and fewer than half of all "
            "bitstrings may be marked."
        ),
        examples=[["1011"]],
        json_schema_extra={"uniqueItems": True},
    )
    iterations: Literal["optimal"] | IterationRange = pydantic.Field(
        default="optimal",
        title="Grover iterations",
        description=(
            'Either "optimal", which runs the single iteration count that makes success most likely, '
            "or a range of counts, which runs one circuit per count and shows how the success "
            "probability rises and falls with the number of iterations."
        ),
        json_schema_extra=_one_of,
    )

    @pydantic.field_validator("marked", mode="before")
    @classmethod
    def _explain_bad_marked_states(cls, value: Any) -> Any:
        if isinstance(value, str) or not isinstance(value, (list, tuple)):
            raise ParamError('give the marked states as a list of bitstrings, for example ["1011"]')
        if not value:
            raise ParamError("give at least one marked state")
        if len(value) > MAX_MARKED:
            raise ParamError(f"{len(value)} marked states were given; at most {MAX_MARKED} are supported")
        for state in value:
            if not isinstance(state, str) or not state or set(state) - {"0", "1"}:
                raise ParamError(f"a marked state may only contain the characters 0 and 1; got {state!r}")
        return list(value)

    @pydantic.field_validator("iterations", mode="before")
    @classmethod
    def _optimal_or_a_range(cls, value: Any) -> Any:
        if value == "optimal" or isinstance(value, IterationRange):
            return value
        if isinstance(value, Mapping):
            try:
                return IterationRange.model_validate(dict(value))
            except pydantic.ValidationError as error:
                raise ParamError(describe_validation_error(error)) from None
        raise ParamError('must be "optimal" or a range such as {"min": 1, "max": 6}')

    @pydantic.model_validator(mode="after")
    def _marked_states_fit_the_search(self) -> GroverParams:
        size = 2**self.num_qubits
        for state in self.marked:
            if len(state) != self.num_qubits:
                raise ParamError(
                    f'marked state "{state}" has {len(state)} characters but num_qubits is {self.num_qubits}; '
                    "give one character (0 or 1) per qubit"
                )
        repeated = sorted({state for state in self.marked if self.marked.count(state) > 1})
        if repeated:
            raise ParamError(f'marked state "{repeated[0]}" is listed more than once')
        if 2 * len(self.marked) >= size:
            raise ParamError(
                f"{len(self.marked)} marked states is too many for {self.num_qubits} qubits: fewer than half "
                f"of the {size} bitstrings may be marked (at most {size // 2 - 1})"
            )
        return self


# --- the mathematics -------------------------------------------------------------------------


def rotation_angle(num_qubits: int, num_marked: int) -> float:
    """``theta = asin(sqrt(M / N))``: one Grover iteration rotates the state by ``2 * theta``."""
    return math.asin(math.sqrt(num_marked / 2**num_qubits))


def ideal_success_probability(num_qubits: int, num_marked: int, iterations: int) -> float:
    """The probability of measuring a marked state after ``iterations`` iterations, in theory and without noise."""
    return math.sin((2 * iterations + 1) * rotation_angle(num_qubits, num_marked)) ** 2


def optimal_iterations(num_qubits: int, num_marked: int) -> int:
    """The iteration count that brings the state closest to the marked ones; at least 1."""
    return max(1, round(math.pi / (4 * rotation_angle(num_qubits, num_marked)) - 0.5))


def iteration_counts(params: GroverParams) -> list[int]:
    """The iteration counts a run executes, one circuit each."""
    if isinstance(params.iterations, IterationRange):
        return list(range(params.iterations.min, params.iterations.max + 1))
    return [optimal_iterations(params.num_qubits, len(params.marked))]


# --- the circuits ----------------------------------------------------------------------------


def _flip_all_ones(circuit: QuantumCircuit) -> None:
    """Flip the sign of the all-ones state: a Z on the last qubit controlled by all the others."""
    last = circuit.num_qubits - 1
    if circuit.num_qubits == 2:
        circuit.cz(0, 1)
        return
    circuit.h(last)
    circuit.mcx(list(range(last)), last)
    circuit.h(last)


def build_oracle(num_qubits: int, marked: Sequence[str]) -> QuantumCircuit:
    """The phase oracle: flips the sign of every marked state and leaves the others alone.

    For each marked bitstring, X gates on the qubits where it has a 0 turn that state into all ones,
    a multi-controlled Z flips the sign of all ones, and the same X gates turn it back. Character
    ``i`` of a bitstring counted from the right belongs to qubit ``i``. No ancilla is used.
    """
    from qiskit import QuantumCircuit

    oracle = QuantumCircuit(num_qubits, name="oracle")
    for state in marked:
        zeros = [qubit for qubit, bit in enumerate(reversed(state)) if bit == "0"]
        if zeros:
            oracle.x(zeros)
        _flip_all_ones(oracle)
        if zeros:
            oracle.x(zeros)
    return oracle


def build_diffuser(num_qubits: int) -> QuantumCircuit:
    """The diffuser: a reflection about the uniform superposition (up to a global phase)."""
    from qiskit import QuantumCircuit

    diffuser = QuantumCircuit(num_qubits, name="diffuser")
    qubits = list(range(num_qubits))
    diffuser.h(qubits)
    diffuser.x(qubits)
    _flip_all_ones(diffuser)
    diffuser.x(qubits)
    diffuser.h(qubits)
    return diffuser


def build_circuit(num_qubits: int, marked: Sequence[str], iterations: int) -> QuantumCircuit:
    """The Grover circuit: a uniform superposition, ``iterations`` times (oracle, diffuser), then measure.

    Qubit ``i`` is measured into classical bit ``i``, so the measured bitstrings read like the marked ones.
    """
    from qiskit import QuantumCircuit

    oracle = build_oracle(num_qubits, marked)
    diffuser = build_diffuser(num_qubits)
    circuit = QuantumCircuit(num_qubits, num_qubits, name=f"grover-{iterations}")
    circuit.h(range(num_qubits))
    for _ in range(iterations):
        circuit.compose(oracle, inplace=True)
        circuit.compose(diffuser, inplace=True)
    circuit.measure(range(num_qubits), range(num_qubits))
    return circuit


# --- the analysis ----------------------------------------------------------------------------


def success_fraction(counts: Mapping[str, int], marked: Sequence[str]) -> float:
    """The fraction of shots that measured a marked state."""
    shots = sum(counts.values())
    if shots == 0:
        return 0.0
    return sum(int(counts.get(state, 0)) for state in set(marked)) / shots


def analyse_counts(
    num_qubits: int, marked: Sequence[str], iterations: Sequence[int], counts: Sequence[Mapping[str, int]]
) -> dict[str, Any]:
    """Compare the measured success probabilities with noiseless theory and pick the best iteration count.

    Args:
        num_qubits: the width of the search.
        marked: the marked bitstrings.
        iterations: the iteration count of each circuit that was run.
        counts: the counts of each circuit, in the same order.

    Returns:
        ``{"iterations", "measured", "ideal", "best_index", "best_iterations", "success_probability"}``.
        ``ideal`` is noiseless theory, not a measurement. The best count is the one with the highest
        measured success probability; the smallest on a tie.
    """
    if len(iterations) != len(counts) or not iterations:
        raise ValueError("there must be one counts dictionary per iteration count, and at least one")
    measured = [success_fraction(one, marked) for one in counts]
    ideal = [ideal_success_probability(num_qubits, len(marked), k) for k in iterations]
    best_index = max(range(len(iterations)), key=lambda index: (measured[index], -iterations[index]))
    return {
        "iterations": [int(k) for k in iterations],
        "measured": measured,
        "ideal": ideal,
        "best_index": best_index,
        "best_iterations": int(iterations[best_index]),
        "success_probability": measured[best_index],
    }


# --- the template ----------------------------------------------------------------------------


def plan(params: GroverParams) -> RunPlan:
    """``num_qubits`` qubits; one circuit for "optimal", one per iteration count for a range."""
    if isinstance(params.iterations, IterationRange):
        num_circuits = params.iterations.max - params.iterations.min + 1
    else:
        num_circuits = 1
    return RunPlan(num_qubits=params.num_qubits, num_circuits=num_circuits, iterations=0)


def run(params: GroverParams, ctx: FlowContext) -> dict[str, Any]:
    """Build one circuit per iteration count, run them in parallel, and compare with noiseless theory."""
    num_qubits, marked = params.num_qubits, list(params.marked)
    counts_per_circuit = iteration_counts(params)

    with ctx.step(
        "build",
        "Build the search circuits",
        num_qubits=num_qubits,
        circuits=len(counts_per_circuit),
    ) as step:
        circuits = []
        for iterations in counts_per_circuit:
            ctx.check_cancelled()
            circuits.append(build_circuit(num_qubits, marked, iterations))
        ctx.check_circuit(circuits[-1])  # the one with the most iterations, so the longest
        step.update(max_depth=max(int(circuit.depth()) for circuit in circuits))

    with ctx.step("run", "Run the circuits", kind="circuits"):
        all_counts = ctx.execute(circuits)

    with ctx.step("analyse", "Compare with noiseless theory") as step:
        analysis = analyse_counts(num_qubits, marked, counts_per_circuit, all_counts)
        best = analysis["best_index"]
        step.update(
            best_iterations=analysis["best_iterations"],
            success_probability=analysis["success_probability"],
        )

    return {
        "success_curve": series_value(
            "Grover iterations",
            "Success probability",
            [
                ("measured", analysis["iterations"], analysis["measured"]),
                ("noiseless theory", analysis["iterations"], analysis["ideal"]),
            ],
        ),
        "counts": counts_value(all_counts[best]),
        "best_iterations": scalar_value(analysis["best_iterations"], "iterations"),
        "success_probability": scalar_value(analysis["success_probability"]),
        "circuit": circuit_value(circuits[best]),
    }


SPEC = register(
    AlgorithmSpec(
        id="grover",
        version="1.1.0",
        title="Grover search",
        summary=(
            "Searches all bitstrings of a given length for the marked ones. Each Grover iteration applies a "
            "phase oracle and a diffuser, and raises the chance of measuring a marked state until it peaks "
            "after about the square root of the search-space size; running a range of iteration counts "
            "shows that rise and fall against the curve theory gives for a device without noise."
        ),
        category="search",
        params_model=GroverParams,
        outputs=(
            OutputSpec(
                "success_curve",
                "Success probability against iterations",
                "series",
                'The fraction of shots that measured a marked state ("measured"), and the probability theory '
                'gives for a device without noise ("noiseless theory"), for each iteration count that was run.',
            ),
            OutputSpec(
                "counts",
                "Measured bitstrings",
                "counts",
                "How often each bitstring was measured at the best iteration count.",
            ),
            OutputSpec(
                "best_iterations",
                "Best iteration count",
                "scalar",
                "The iteration count with the highest measured success probability among those that were run. "
                "Counts whose probabilities are closer than the shot noise can trade places from run to run.",
            ),
            OutputSpec(
                "success_probability",
                "Success probability",
                "scalar",
                "The fraction of shots that measured a marked state at the best iteration count. For a range of "
                "iteration counts this is the highest of the measured values, picked after the fact, and so "
                "slightly higher on average than another run at the same count would give.",
            ),
            OutputSpec(
                "circuit",
                "Circuit",
                "circuit",
                f"The circuit at the best iteration count, as OpenQASM 3. {LOGICAL_CIRCUIT}",
            ),
        ),
        limits=LIMITS,
        run=run,
        plan=plan,
    )
)
