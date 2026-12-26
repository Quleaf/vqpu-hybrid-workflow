"""VQE for the hydrogen molecule: the ground-state energy of H2 in the STO-3G basis on two qubits.

The variational quantum eigensolver prepares a trial state with a parameterised circuit, estimates
its energy from measurements, and lets a classical optimiser change the parameters until the energy
stops falling. The energy of any state is at or above the ground-state energy, so the lowest energy
found approaches it from above.

The Hamiltonian comes from :mod:`qbitbridge.algorithms.chemistry.h2_sto3g`, which derives it from
the bond length: a sum of Pauli strings on two qubits whose expectation value is the total energy in
hartree. In that encoding the Hartree-Fock state is ``01`` and the only configuration it mixes with
in the ground state is ``10``.

Two trial circuits are offered:

* ``"ucc"`` has one parameter and is exact for this problem. It prepares the Hartree-Fock state and
  rotates it towards the doubly excited configuration: ``cos(theta / 2) |01> + sin(theta / 2) |10>``.
* ``"hardware-efficient"`` alternates layers of RY rotations on both qubits with one CX gate, as a
  circuit written for a device rather than for the molecule would. It has ``2 (depth + 1)`` parameters.

Both start from the Hartree-Fock state. The Pauli strings are measured in as few circuits as their
measurement bases allow: one circuit for the strings made of ``Z``, one for ``XX``.

Bit order follows Qiskit throughout: in a Pauli string, a basis state and a counts key the
rightmost character belongs to qubit 0.

Everything here except ``optimise`` and ``run`` is pure and needs neither Prefect nor a simulator.
"""

from __future__ import annotations

import math
import functools
from typing import TYPE_CHECKING, Any, Literal, Annotated
from dataclasses import dataclass
from collections.abc import Mapping, Callable, Sequence

import numpy as np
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
    table_value,
    scalar_value,
    series_value,
    circuit_value,
)
from .registry import register
from .optimizers import (
    EVALUATIONS_PER_ITERATION,
    OptimizeResult,
    minimize,
    final_shots,
)
from .chemistry.h2_sto3g import NUM_QUBITS, H2Hamiltonian, h2_hamiltonian

if TYPE_CHECKING:  # pragma: no cover
    from qiskit import QuantumCircuit

    from .context import FlowContext

__all__ = [
    "DEFAULT_BOND_LENGTH",
    "GROUPS_PER_EVALUATION",
    "LIMITS",
    "MAX_BOND_LENGTH",
    "MAX_DEPTH",
    "MAX_SCAN_POINTS",
    "MIN_BOND_LENGTH",
    "SPEC",
    "SPSA_LEARNING_RATE",
    "BondLengthScan",
    "MeasurementGroup",
    "VqeH2Params",
    "bond_lengths",
    "build_ansatz",
    "build_measurement_circuit",
    "energy_from_counts",
    "expectation",
    "initial_parameters",
    "measurement_groups",
    "num_parameters",
    "optimise",
    "parameter_names",
    "plan",
    "run",
]

LIMITS = Limits(max_qubits=2, max_circuits=6000, max_iterations=100, max_parallel=4, max_run_seconds=3600)

# Bond lengths in angstrom. Below the lower end the nuclei repel so strongly that nothing of interest
# is left; at the upper end the molecule has come apart into two atoms.
MIN_BOND_LENGTH = 0.3
MAX_BOND_LENGTH = 3.0
# Close to where the energy curve has its minimum in this basis; the usual choice for this example.
DEFAULT_BOND_LENGTH = 0.735

MAX_SCAN_POINTS = 16
MAX_DEPTH = 3

# Circuits one energy evaluation takes: the Hamiltonian's strings fall into a Z basis and an X basis
# at every bond length (measurement_groups works it out; the tests hold this number to it).
GROUPS_PER_EVALUATION = 2

# SPSA's step size for an energy in hartree as a function of angles in radians, to be divided by the
# number of parameters (see optimizers). At its minimum the energy of the "ucc" circuit bends by
# 1.6 hartree per radian squared at the shortest bond length allowed and by 0.3 at the longer ones;
# 1.5 keeps the first steps stable at the stiff end and still arrives within the default 40
# iterations at the soft end.
SPSA_LEARNING_RATE = 1.5

# What the curves and the table call the lowest eigenvalue of the Hamiltonian. It is exact for this basis,
# which is a small one: the real molecule lies lower.
EXACT = "exact in STO-3G"

# Every angle of the circuits that are checked before a run. A gate at a special angle such as 0, where the
# optimiser starts, can be dropped before the circuit runs, and the check is about the circuit in full.
_CHECK_ANGLE = 0.5


class BondLengthScan(pydantic.BaseModel):
    """A range of bond lengths; the energy is minimised at each of them in turn."""

    model_config = pydantic.ConfigDict(extra="forbid", title="Scan of bond lengths")

    start: float = pydantic.Field(
        ge=MIN_BOND_LENGTH,
        le=MAX_BOND_LENGTH,
        title="From",
        description="The first bond length, in angstrom.",
    )
    stop: float = pydantic.Field(
        ge=MIN_BOND_LENGTH,
        le=MAX_BOND_LENGTH,
        title="To",
        description="The last bond length, in angstrom. It must be larger than the first.",
    )
    points: int = pydantic.Field(
        ge=2,
        le=MAX_SCAN_POINTS,
        title="Points",
        description=(
            "How many bond lengths to run, evenly spaced and including both ends. Each one is a whole "
            "optimisation that starts from the parameters the previous one ended at."
        ),
    )

    @pydantic.model_validator(mode="after")
    def _ordered(self) -> BondLengthScan:
        if not self.stop > self.start:
            raise ParamError(f"stop ({self.stop:g}) must be larger than start ({self.start:g})")
        return self


def _one_of(schema: dict) -> None:
    # The alternatives exclude each other, so say so: form generators offer a oneOf as a choice.
    if "anyOf" in schema:
        schema["oneOf"] = schema.pop("anyOf")


class VqeH2Params(pydantic.BaseModel):
    """Parameters of the VQE template for the hydrogen molecule."""

    model_config = pydantic.ConfigDict(extra="forbid", title="VQE for H2 parameters")

    bond_length: Annotated[float, pydantic.Field(ge=MIN_BOND_LENGTH, le=MAX_BOND_LENGTH)] | BondLengthScan = (
        pydantic.Field(
            default=DEFAULT_BOND_LENGTH,
            title="Bond length",
            description=(
                "The distance between the two hydrogen nuclei in angstrom, from 0.3 to 3.0, or a scan such "
                'as {"start": 0.5, "stop": 2.0, "points": 4}, which finds the energy at each of several '
                "distances and draws the curve along which the molecule comes apart."
            ),
            json_schema_extra=_one_of,
        )
    )
    ansatz: Literal["ucc", "hardware-efficient"] = pydantic.Field(
        default="ucc",
        title="Trial circuit",
        description=(
            'The circuit whose parameters are optimised. "ucc" has one parameter and can reach the exact '
            'ground state of this molecule. "hardware-efficient" is a generic circuit of RY rotations and '
            "CX gates with 2 x (depth + 1) parameters."
        ),
    )
    depth: int = pydantic.Field(
        default=1,
        ge=1,
        le=MAX_DEPTH,
        title="Depth",
        description=(
            'How many times the "hardware-efficient" circuit repeats its CX gate and layer of rotations. '
            'Not used by "ucc".'
        ),
    )
    optimizer: Literal["cobyla", "spsa"] = pydantic.Field(
        default="cobyla",
        title="Optimiser",
        description=(
            'How the parameters are adjusted. "cobyla" measures the energy once per iteration and may stop '
            'before the last iteration once its steps have become small. "spsa" measures it twice per '
            "iteration, always uses every iteration, and copes better with noisy results."
        ),
    )
    max_iterations: int = pydantic.Field(
        default=40,
        ge=1,
        le=LIMITS.max_iterations,
        title="Iterations",
        description="The most optimiser iterations to run. In a scan this is the most for each bond length.",
    )
    seed: int | None = pydantic.Field(
        default=None,
        ge=0,
        title="Optimiser seed",
        description=(
            'Seeds the random directions "spsa" tries, so that a run can be repeated; leave it out for '
            'different ones each run. "cobyla" makes no random choices. The starting parameters never '
            "depend on it, and the simulator has its own seed."
        ),
    )

    @pydantic.field_validator("bond_length", mode="before")
    @classmethod
    def _a_length_or_a_scan(cls, value: Any) -> Any:
        if isinstance(value, BondLengthScan):
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if not MIN_BOND_LENGTH <= value <= MAX_BOND_LENGTH:
                raise ParamError(
                    f"a bond length of {value:g} angstrom is outside the range this template covers, "
                    f"{MIN_BOND_LENGTH:g} to {MAX_BOND_LENGTH:g} angstrom"
                )
            return float(value)
        if isinstance(value, Mapping):
            try:
                return BondLengthScan.model_validate(dict(value))
            except pydantic.ValidationError as error:
                raise ParamError(describe_validation_error(error)) from None
        raise ParamError(
            "must be a bond length in angstrom such as 0.735, or a scan such as "
            '{"start": 0.5, "stop": 2.0, "points": 4}'
        )


def bond_lengths(params: VqeH2Params) -> list[float]:
    """The bond lengths a run goes through, in order: one, or the evenly spaced points of a scan."""
    scan = params.bond_length
    if isinstance(scan, BondLengthScan):
        return [round(float(length), 9) for length in np.linspace(scan.start, scan.stop, scan.points)]
    return [float(scan)]


# --- the trial circuits ------------------------------------------------------------------------


def num_parameters(ansatz: str, depth: int = 1) -> int:
    """How many parameters the trial circuit has: 1 for ``"ucc"``, ``2 (depth + 1)`` for ``"hardware-efficient"``."""
    return 1 if ansatz == "ucc" else 2 * (depth + 1)


def parameter_names(ansatz: str, depth: int = 1) -> list[str]:
    """A name for each parameter, in the order the optimiser holds them.

    ``"ucc"`` has ``theta``. ``"hardware-efficient"`` has ``ry[layer][qubit]``, layer by layer with
    qubit 0 first; layer 0 comes before the first CX gate.
    """
    if ansatz == "ucc":
        return ["theta"]
    return [f"ry[{layer}][{qubit}]" for layer in range(depth + 1) for qubit in range(NUM_QUBITS)]


def initial_parameters(ansatz: str, depth: int = 1) -> list[float]:
    """The parameters the optimiser starts from; with them either circuit prepares the Hartree-Fock state.

    ``"ucc"``: ``theta = 0``. ``"hardware-efficient"``: every angle 0 except the last rotation of
    qubit 0, which is pi and turns ``00`` into ``01``. The CX gates before it do nothing to ``00``.
    """
    if ansatz == "ucc":
        return [0.0]
    parameters = [0.0] * num_parameters(ansatz, depth)
    parameters[2 * depth] = math.pi
    return parameters


def build_ansatz(ansatz: str, parameters: Sequence[float], depth: int = 1) -> QuantumCircuit:
    """The trial circuit on two qubits, without measurements.

    ``"ucc"``: ``X`` on qubit 0 prepares the Hartree-Fock state ``01``. The rotation between ``01``
    and ``10`` is ``CX(1, 0) RY(theta) on qubit 1 CX(1, 0)``; on ``01`` its first CX does nothing,
    because its control, qubit 1, is 0, so the circuit is ``X`` on qubit 0, ``RY(theta)`` on qubit 1
    and ``CX`` from qubit 1 to qubit 0. The state is ``cos(theta / 2) |01> + sin(theta / 2) |10>``.

    ``"hardware-efficient"``: ``RY`` on both qubits, then ``depth`` times a ``CX`` from qubit 0 to
    qubit 1 followed by ``RY`` on both qubits. The parameters are ordered as
    :func:`parameter_names` lists them.

    Raises:
        ValueError: the number of parameters does not fit the circuit.
    """
    from qiskit import QuantumCircuit

    expected = num_parameters(ansatz, depth)
    if len(parameters) != expected:
        raise ValueError(f'the "{ansatz}" circuit takes {expected} parameters; got {len(parameters)}')
    values = [float(value) for value in parameters]
    circuit = QuantumCircuit(NUM_QUBITS, name=f"vqe-h2-{ansatz}")
    if ansatz == "ucc":
        circuit.x(0)
        circuit.ry(values[0], 1)
        circuit.cx(1, 0)
        return circuit
    circuit.ry(values[0], 0)
    circuit.ry(values[1], 1)
    for layer in range(1, depth + 1):
        circuit.cx(0, 1)
        circuit.ry(values[2 * layer], 0)
        circuit.ry(values[2 * layer + 1], 1)
    return circuit


# --- measuring the energy ----------------------------------------------------------------------


@dataclass(frozen=True)
class MeasurementGroup:
    """Pauli strings that one circuit measures together.

    Attributes:
        basis: the basis each qubit is measured in, one of ``X``, ``Y``, ``Z`` per qubit, rightmost
            character on qubit 0.
        terms: the Pauli strings of the group. Each has, on every qubit, either the identity or the
            character of ``basis``.
    """

    basis: str
    terms: tuple[str, ...]


def measurement_groups(paulis: Mapping[str, float]) -> list[MeasurementGroup]:
    """Sort the Pauli strings of a Hamiltonian into groups that one circuit each can measure.

    Two strings can share a circuit when on every qubit they ask for the same basis, or at least one
    of them has the identity there (they commute qubit by qubit). The strings are taken in sorted
    order and each joins the first group it fits, so the result does not depend on how the
    Hamiltonian happens to be ordered. The identity string needs no measurement and is left out. A
    qubit no string of a group acts on is measured in the Z basis.
    """
    bases: list[list[str]] = []
    members: list[list[str]] = []
    for label in sorted(paulis):
        if set(label) <= {"I"}:
            continue
        for basis, terms in zip(bases, members):
            if all(want == "I" or have in ("I", want) for want, have in zip(label, basis)):
                for position, want in enumerate(label):
                    if want != "I":
                        basis[position] = want
                terms.append(label)
                break
        else:
            bases.append(list(label))
            members.append([label])
    return [
        MeasurementGroup(basis="".join(basis).replace("I", "Z"), terms=tuple(terms))
        for basis, terms in zip(bases, members)
    ]


def build_measurement_circuit(ansatz: QuantumCircuit, basis: str) -> QuantumCircuit:
    """``ansatz`` followed by a measurement of every qubit in the basis ``basis`` names for it.

    A qubit measured in X gets an ``H`` first, one measured in Y an ``Sdg`` and then an ``H``; either
    turns the eigenstates of that Pauli operator into 0 (eigenvalue +1) and 1 (eigenvalue -1). The
    rightmost character of ``basis`` is qubit 0, and qubit ``i`` is measured into classical bit ``i``.
    """
    from qiskit import QuantumCircuit

    num_qubits = ansatz.num_qubits
    if len(basis) != num_qubits or set(basis) - set("XYZ"):
        raise ValueError(f"the basis must have one of X, Y, Z for each of the {num_qubits} qubits; got {basis!r}")
    circuit = QuantumCircuit(num_qubits, num_qubits, name=f"{ansatz.name}-{basis}")
    circuit.compose(ansatz, inplace=True)
    for qubit, character in enumerate(reversed(basis)):
        if character == "Y":
            circuit.sdg(qubit)
        if character in "XY":
            circuit.h(qubit)
    circuit.measure(range(num_qubits), range(num_qubits))
    return circuit


def expectation(counts: Mapping[str, int], pauli: str) -> float:
    """The expectation value of a Pauli string from counts measured in a basis that fits it.

    A shot contributes +1 when it has an even number of 1s on the qubits where ``pauli`` is not the
    identity, and -1 when that number is odd. ``pauli`` and the counts keys are read the same way:
    the rightmost character is qubit 0. So ``"IZ"`` is Z on qubit 0 and looks at the rightmost bit.

    Raises:
        ValueError: there are no shots, or a counts key is not as long as ``pauli``.
    """
    total = 0
    shots = 0
    for key, count in counts.items():
        bits = str(key).replace(" ", "")
        if len(bits) != len(pauli):
            raise ValueError(f"the counts key {key!r} does not have one bit for each character of {pauli!r}")
        ones = sum(1 for character, bit in zip(pauli, bits) if character != "I" and bit == "1")
        total += -int(count) if ones % 2 else int(count)
        shots += int(count)
    if shots == 0:
        raise ValueError("an expectation value needs at least one shot")
    return total / shots


def energy_from_counts(
    paulis: Mapping[str, float], groups: Sequence[MeasurementGroup], counts: Sequence[Mapping[str, int]]
) -> float:
    """The energy: every string's expectation value times its coefficient, plus the identity's coefficient.

    Args:
        paulis: the Hamiltonian, ``{Pauli string: coefficient}``.
        groups: its measurement groups, from :func:`measurement_groups`.
        counts: the counts of each group's circuit, in the same order.
    """
    if len(counts) != len(groups):
        raise ValueError(f"there must be one counts dictionary per measurement group; got {len(counts)}")
    energy = sum(coefficient for label, coefficient in paulis.items() if set(label) <= {"I"})
    for group, group_counts in zip(groups, counts):
        for label in group.terms:
            energy += paulis[label] * expectation(group_counts, label)
    return float(energy)


def _measure_energies(
    ctx: FlowContext,
    problem: H2Hamiltonian,
    groups: Sequence[MeasurementGroup],
    ansatz: str,
    depth: int,
    points: Sequence[Sequence[float]],
    shots: int | None = None,
) -> list[float]:
    """The energy at each of ``points``: every basis of every point goes into one ``ctx.execute`` call."""
    circuits = [
        build_measurement_circuit(build_ansatz(ansatz, point, depth), group.basis)
        for point in points
        for group in groups
    ]
    counts = ctx.execute(circuits, shots)
    return [
        energy_from_counts(problem.paulis, groups, counts[start : start + len(groups)])
        for start in range(0, len(counts), len(groups))
    ]


def _energy_curve(curve: Sequence[float], problem: H2Hamiltonian) -> dict:
    iterations = list(range(1, len(curve) + 1))
    return series_value(
        "Iteration",
        "Energy (hartree)",
        [
            ("VQE", iterations, list(curve)),
            (EXACT, iterations, [problem.exact_energy] * len(curve)),
            ("Hartree-Fock", iterations, [problem.hartree_fock_energy] * len(curve)),
        ],
    )


def _dissociation_curve(rows: Sequence[Mapping[str, Any]]) -> dict:
    lengths = [row["bond_length"] for row in rows]
    return series_value(
        "Bond length (angstrom)",
        "Energy (hartree)",
        [
            ("VQE", lengths, [row["energy"] for row in rows]),
            (EXACT, lengths, [row["exact"] for row in rows]),
            ("Hartree-Fock", lengths, [row["hartree_fock"] for row in rows]),
        ],
    )


def _energies_table(rows: Sequence[Mapping[str, Any]]) -> dict:
    return table_value(
        ["bond length (angstrom)", "VQE (hartree)", f"{EXACT} (hartree)", "error (hartree)", "iterations"],
        [
            [row["bond_length"], row["energy"], row["exact"], row["energy"] - row["exact"], row["iterations"]]
            for row in rows
        ],
    )


# --- the template ----------------------------------------------------------------------------


def plan(params: VqeH2Params) -> RunPlan:
    """Two qubits; per bond length, the circuits of every iteration plus those of the final measurement.

    ``iterations`` is the most one optimisation takes. A scan runs one optimisation per bond length,
    so it may take that many for each of them; ``num_circuits`` counts them all.
    """
    evaluations = params.max_iterations * EVALUATIONS_PER_ITERATION[params.optimizer] + 1
    return RunPlan(
        num_qubits=NUM_QUBITS,
        num_circuits=len(bond_lengths(params)) * evaluations * GROUPS_PER_EVALUATION,
        iterations=params.max_iterations,
    )


def optimise(
    params: VqeH2Params,
    ctx: FlowContext,
    evaluate: Callable[[list[list[float]]], Sequence[float]],
    initial: Sequence[float],
    problem: H2Hamiltonian,
    *,
    publish: bool = True,
) -> tuple[OptimizeResult, list[float]]:
    """Minimise the energy at one bond length, one step of the run per optimiser iteration.

    Each iteration opens a step, hands the points the optimiser asks for to ``evaluate`` together,
    and reports the iteration's energy in the step's detail (``iteration``, ``objective``,
    ``bond_length``). A cancelled run stops at the next iteration, or at once when the cancellation
    arrives while an iteration's circuits are running.

    Args:
        params: the template's parameters.
        ctx: the run's context.
        evaluate: ``evaluate(points) -> energies``, one per point, where a point is the list of the
            trial circuit's parameters. ``run`` passes a function that executes the circuits; a test
            may pass any function of the parameters.
        initial: the parameters to start from.
        problem: the molecule at this bond length, for the reference energies.
        publish: publish the ``energy_curve`` output after every iteration.

    Returns:
        The optimiser's result and the energy of every iteration.
    """
    curve: list[float] = []

    def energies(points: list[np.ndarray]) -> list[float]:
        iteration = len(curve) + 1
        with ctx.step(
            "iteration",
            f"Optimiser iteration {iteration}",
            kind="circuits",
            iteration=iteration,
            bond_length=problem.bond_length,
        ) as step:
            values = [float(value) for value in evaluate([[float(angle) for angle in point] for point in points])]
            # a cancellation that arrived while the circuits ran ends the loop here, not an iteration later
            ctx.check_cancelled()
            # the value of an iteration is the mean over the points it asked for (see optimizers)
            value = sum(values) / len(values)
            step.update(objective=value)
        curve.append(value)
        if publish:
            ctx.output("energy_curve", _energy_curve(curve, problem))
        return values

    result = minimize(
        energies,
        initial,
        method=params.optimizer,
        max_iterations=params.max_iterations,
        seed=params.seed,
        options={"a": SPSA_LEARNING_RATE / len(initial)} if params.optimizer == "spsa" else None,
    )
    return result, curve


def run(params: VqeH2Params, ctx: FlowContext) -> dict[str, Any]:
    """Minimise the energy at each bond length in turn, then compare with the exact energies."""
    scan = isinstance(params.bond_length, BondLengthScan)
    ansatz, depth = params.ansatz, params.depth
    shots = final_shots(ctx.shots)
    parameters = initial_parameters(ansatz, depth)
    rows: list[dict[str, Any]] = []
    energy_curve: dict = {}

    for length in bond_lengths(params):
        with ctx.step("hamiltonian", f"Build the Hamiltonian at {length:g} angstrom", bond_length=length) as step:
            problem = h2_hamiltonian(length)
            groups = measurement_groups(problem.paulis)
            step.update(
                terms=len(problem.paulis),
                measurement_bases=", ".join(group.basis for group in groups),
                exact_energy=problem.exact_energy,
                hartree_fock_energy=problem.hartree_fock_energy,
            )

        if not rows:
            with ctx.step("check", "Check that the circuits fit the back end", shots=shots) as step:
                # The circuits of the whole run differ in their angles only, and the last ones have the most shots.
                trial = build_ansatz(ansatz, [_CHECK_ANGLE] * num_parameters(ansatz, depth), depth)
                widths = [ctx.check_circuit(build_measurement_circuit(trial, group.basis), shots) for group in groups]
                step.update(num_qubits=max(widths))

        evaluate = functools.partial(_measure_energies, ctx, problem, groups, ansatz, depth)

        # in a scan each bond length starts from the parameters the previous one ended at
        result, curve = optimise(params, ctx, evaluate, parameters, problem, publish=not scan)
        parameters = list(result.x)
        energy_curve = _energy_curve(curve, problem)

        with ctx.step(
            "measure",
            "Measure the energy at the final parameters",
            kind="circuits",
            bond_length=length,
            shots=shots,
        ) as step:
            (energy,) = evaluate([parameters], shots=shots)
            step.update(energy=energy)

        rows.append(
            {
                "bond_length": length,
                "energy": energy,
                "exact": problem.exact_energy,
                "hartree_fock": problem.hartree_fock_energy,
                "iterations": result.iterations,
            }
        )
        if scan:
            ctx.output("dissociation_curve", _dissociation_curve(rows))
            ctx.output("energies", _energies_table(rows))

    with ctx.step("analyse", "Compare with the exact energy in this basis") as step:
        last = rows[-1]
        circuit = build_measurement_circuit(build_ansatz(ansatz, parameters, depth), "Z" * NUM_QUBITS)
        worst = max(rows, key=lambda row: abs(row["energy"] - row["exact"]))
        step.update(
            energy=last["energy"],
            error=last["energy"] - last["exact"],
            largest_error=worst["energy"] - worst["exact"],
        )

    if scan:
        return {
            "dissociation_curve": _dissociation_curve(rows),
            "energies": _energies_table(rows),
            "circuit": circuit_value(circuit),
        }
    return {
        "energy_curve": energy_curve,
        "final_energy": scalar_value(last["energy"], "hartree"),
        "exact_energy": scalar_value(last["exact"], "hartree"),
        "error": scalar_value(last["energy"] - last["exact"], "hartree"),
        "parameters": table_value(
            ["parameter", "value (radians)"],
            [[name, value] for name, value in zip(parameter_names(ansatz, depth), parameters)],
        ),
        "circuit": circuit_value(circuit),
    }


SPEC = register(
    AlgorithmSpec(
        id="vqe-h2",
        version="1.1.0",
        title="VQE for the hydrogen molecule",
        summary=(
            "Finds the ground-state energy of the hydrogen molecule on two qubits. The molecule's "
            "Hamiltonian is worked out from the distance between the nuclei, a parameterised circuit "
            "prepares a trial state, and a classical optimiser lowers the measured energy one iteration at "
            "a time; the result is compared with the exact energy in the same small basis (STO-3G) and with the "
            "Hartree-Fock energy the search starts from. A scan repeats this over a range of distances and draws the curve along "
            "which the molecule comes apart."
        ),
        category="variational",
        params_model=VqeH2Params,
        outputs=(
            OutputSpec(
                "energy_curve",
                "Energy against iterations",
                "series",
                'The measured energy at each optimiser iteration ("VQE"), with the exact ground-state energy in '
                'this basis ("exact in STO-3G") and the Hartree-Fock energy ("Hartree-Fock") as constants, both '
                'worked out without shots or device noise. With the "spsa" optimiser a measured value is the mean '
                "of the two points it measured to either side of its current parameters, not a measurement at those "
                "parameters. Only for a single bond length.",
            ),
            OutputSpec(
                "final_energy",
                "Final energy",
                "scalar",
                "The energy measured at the final parameters, with four times the shots of one iteration. "
                "Only for a single bond length.",
            ),
            OutputSpec(
                "exact_energy",
                "Exact energy in this basis",
                "scalar",
                "The ground-state energy in the STO-3G basis, found by diagonalising the Hamiltonian, without shots "
                "or device noise. It is not the energy of the real molecule, which a larger basis comes closer to, "
                "and not what a noisy device can be expected to reach. Only for a single bond length.",
            ),
            OutputSpec(
                "error",
                "Error",
                "scalar",
                "The final energy minus the exact energy in this basis: what the optimiser, the number of shots and "
                "the noise of the device leave together. It can be negative by chance. Only for a single bond length.",
            ),
            OutputSpec(
                "parameters",
                "Final parameters",
                "table",
                'The trial circuit\'s parameters at which the final energy was measured. With the "cobyla" optimiser '
                "these are the ones with the lowest measured energy of all iterations, not those of the last; with "
                '"spsa" they are the ones it reached after its last step. Only for a single bond length.',
            ),
            OutputSpec(
                "dissociation_curve",
                "Energy against bond length",
                "series",
                'The final energy at each bond length ("VQE"), with the exact energy in this basis ("exact in '
                'STO-3G") and the Hartree-Fock energy ("Hartree-Fock"), both without shots or device noise. Only '
                "for a scan.",
            ),
            OutputSpec(
                "energies",
                "Energies of the scan",
                "table",
                "For each bond length: the final energy, the exact energy in this basis, their difference, and "
                "the optimiser iterations it took. Only for a scan.",
            ),
            OutputSpec(
                "circuit",
                "Circuit",
                "circuit",
                "The trial circuit at the final parameters (of the last bond length in a scan), measured in "
                f"the computational basis, as OpenQASM 3. {LOGICAL_CIRCUIT}",
            ),
        ),
        limits=LIMITS,
        run=run,
        plan=plan,
    )
)
