"""Bernstein-Vazirani: recover a hidden bitstring with one query to its oracle.

The oracle computes ``f(x) = s.x mod 2`` for a secret ``s``. Classically ``s``
takes one query per bit; the quantum circuit reads all of it in a single query.

Bit order follows Qiskit throughout: the rightmost character of the secret is
qubit 0, and the measured bitstring is written the same way, so an ideal run
measures the secret exactly as it was typed.

The functions ``build_circuit`` and ``analyse_counts`` are pure: they need
neither Prefect nor a simulator.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from collections.abc import Mapping

import pydantic

from .base import Limits, RunPlan, OutputSpec, ParamError, AlgorithmSpec
from .outputs import LOGICAL_CIRCUIT, counts_value, scalar_value, circuit_value
from .registry import register

if TYPE_CHECKING:  # pragma: no cover
    from qiskit import QuantumCircuit

    from .context import FlowContext

__all__ = ["LIMITS", "SPEC", "BernsteinVaziraniParams", "analyse_counts", "build_circuit", "plan", "run"]

LIMITS = Limits(max_qubits=20, max_circuits=1, max_iterations=0, max_parallel=1, max_run_seconds=600)

# the circuit has one qubit per secret bit plus one ancilla
MAX_SECRET_BITS = LIMITS.max_qubits - 1


class BernsteinVaziraniParams(pydantic.BaseModel):
    """Parameters of the Bernstein-Vazirani template."""

    model_config = pydantic.ConfigDict(extra="forbid", title="Bernstein-Vazirani parameters")

    secret: str = pydantic.Field(
        title="Secret bitstring",
        description=(
            "The hidden bitstring the algorithm recovers, written with the characters 0 and 1. "
            "The rightmost character is qubit 0. The circuit uses one qubit per character plus one ancilla."
        ),
        min_length=1,
        max_length=MAX_SECRET_BITS,
        pattern=r"^[01]+$",
        examples=["1011"],
    )

    @pydantic.field_validator("secret", mode="before")
    @classmethod
    def _explain_a_bad_secret(cls, value: Any) -> Any:
        # Runs before the schema's own checks, so the user reads a sentence and not a regular expression.
        if not isinstance(value, str):
            raise ParamError('the secret must be text made of 0s and 1s, in quotes, for example "1011"')
        if not value:
            raise ParamError('the secret is empty; give at least one bit, for example "1011"')
        if set(value) - {"0", "1"}:
            raise ParamError(f'the secret may only contain the characters 0 and 1; got "{value}"')
        if len(value) > MAX_SECRET_BITS:
            raise ParamError(f"the secret has {len(value)} bits; at most {MAX_SECRET_BITS} are supported")
        return value


def build_circuit(secret: str) -> QuantumCircuit:
    """The Bernstein-Vazirani circuit for ``secret``.

    Qubits ``0 .. n-1`` are the inputs, where ``n = len(secret)``, and qubit ``n`` is the ancilla.
    Input qubit ``i`` stands for the secret's character ``i`` counted from the right, and is measured
    into classical bit ``i``. The ancilla is not measured.
    """
    from qiskit import QuantumCircuit

    num_bits = len(secret)
    ancilla = num_bits
    circuit = QuantumCircuit(num_bits + 1, num_bits, name="bernstein-vazirani")
    # ancilla in |->, inputs in a uniform superposition
    circuit.x(ancilla)
    circuit.h(range(num_bits + 1))
    # the oracle: the ancilla picks up the parity of the inputs selected by the secret
    for qubit, bit in enumerate(reversed(secret)):
        if bit == "1":
            circuit.cx(qubit, ancilla)
    # interference turns the phases the oracle kicked back into the secret itself
    circuit.h(range(num_bits))
    circuit.measure(range(num_bits), range(num_bits))
    return circuit


def analyse_counts(secret: str, counts: Mapping[str, int]) -> dict[str, Any]:
    """What the measured counts say about the secret.

    Returns ``{"recovered": str, "success_probability": float, "shots": int}``: the most frequent
    bitstring (the smallest one on a tie), the fraction of shots equal to the secret, and the total.
    """
    shots = int(sum(counts.values()))
    if shots == 0:
        return {"recovered": "", "success_probability": 0.0, "shots": 0}
    recovered = min(counts, key=lambda bitstring: (-counts[bitstring], bitstring))
    return {
        "recovered": str(recovered),
        "success_probability": int(counts.get(secret, 0)) / shots,
        "shots": shots,
    }


def plan(params: BernsteinVaziraniParams) -> RunPlan:
    """One circuit on ``len(secret) + 1`` qubits."""
    return RunPlan(num_qubits=len(params.secret) + 1, num_circuits=1, iterations=0)


def run(params: BernsteinVaziraniParams, ctx: FlowContext) -> dict[str, Any]:
    """Build the circuit, run it, and compare what was measured with the secret."""
    secret = params.secret

    with ctx.step("build", "Build the oracle circuit", num_qubits=len(secret) + 1) as step:
        circuit = build_circuit(secret)
        ctx.check_circuit(circuit)
        step.update(depth=int(circuit.depth()))

    with ctx.step("run", "Run the circuit", kind="circuits"):
        (counts,) = ctx.execute([circuit])

    with ctx.step("analyse", "Read the secret from the counts") as step:
        analysis = analyse_counts(secret, counts)
        step.update(recovered=analysis["recovered"], success_probability=analysis["success_probability"])

    return {
        "counts": counts_value(counts, analysis["shots"]),
        "recovered": scalar_value(analysis["recovered"]),
        "success_probability": scalar_value(analysis["success_probability"]),
        "circuit": circuit_value(circuit),
    }


SPEC = register(
    AlgorithmSpec(
        id="bernstein-vazirani",
        version="1.0.1",
        title="Bernstein-Vazirani",
        summary=(
            "Recovers a hidden bitstring with a single query to an oracle that computes its dot product "
            "with the input. A classical algorithm needs one query per bit; the quantum circuit reads the "
            "whole string at once, so a run without noise measures the secret with certainty."
        ),
        category="oracle",
        params_model=BernsteinVaziraniParams,
        outputs=(
            OutputSpec("counts", "Measured bitstrings", "counts", "How often each bitstring was measured."),
            OutputSpec("recovered", "Recovered secret", "scalar", "The most frequently measured bitstring."),
            OutputSpec(
                "success_probability",
                "Success probability",
                "scalar",
                "The fraction of shots that measured exactly the secret.",
            ),
            OutputSpec("circuit", "Circuit", "circuit", f"The circuit as OpenQASM 3. {LOGICAL_CIRCUIT}"),
        ),
        limits=LIMITS,
        run=run,
        plan=plan,
    )
)
