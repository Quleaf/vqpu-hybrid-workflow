"""The VQE template for the hydrogen molecule.

The trial circuits' structure, the measurement grouping, the arithmetic from counts to an energy and
the flow of a run are tested here with the stand-in engine or with a classical function in place of
the circuits. The chemistry has its own tests in ``test_h2_sto3g.py``. The tests marked ``sim`` run
the circuits on a real engine and belong on a cluster.
"""

import json
import math
import dataclasses

import numpy as np
import pytest

from qbitbridge.sim import BackendSpec
from qbitbridge.algorithms import vqe_h2 as vqe
from qbitbridge.sim.testing import fake_engine
from qbitbridge.algorithms.base import (
    Limits,
    RunPlan,
    ParamError,
    RunCancelled,
    LimitExceeded,
    check_plan,
    validate_output,
    validate_params,
)
from qbitbridge.algorithms.context import FlowContext
from qbitbridge.algorithms.registry import get_algorithm
from qbitbridge.algorithms.chemistry import h2_sto3g as chem

pytest.importorskip("qiskit")

SPEC = vqe.SPEC
EQUILIBRIUM = 0.735
SCAN = {"start": 0.5, "stop": 2.0, "points": 4}
SINGLE_OUTPUTS = ("energy_curve", "final_energy", "exact_energy", "error", "parameters", "circuit")
SCAN_OUTPUTS = ("dissociation_curve", "energies", "circuit")


def params_of(**values):
    return validate_params(SPEC, values)


def qubit_indices(circuit, instruction) -> list[int]:
    return [circuit.find_bit(qubit).index for qubit in instruction.qubits]


def gate_trace(circuit) -> list[tuple[str, tuple[int, ...]]]:
    return [(instruction.operation.name, tuple(qubit_indices(circuit, instruction))) for instruction in circuit.data]


def rotation_angles(circuit) -> list[float]:
    return [float(i.operation.params[0]) for i in circuit.data if i.operation.name == "ry"]


def assert_outputs_have_their_declared_shapes(spec, outputs, expected) -> None:
    declared = {output.key: output for output in spec.outputs}
    assert list(outputs) == [key for key in declared if key in expected]
    for key, value in outputs.items():
        validate_output(declared[key], value)
    json.dumps(outputs, allow_nan=False)


class TwoStateModel:
    """What the ``"ucc"`` circuit is designed to do, in closed form.

    The circuit is meant to prepare ``cos(theta / 2) |01> + sin(theta / 2) |10>``. In that state a
    Z-basis measurement gives ``10`` with probability ``sin(theta / 2)^2`` and ``01`` otherwise, the
    expectation value of ``XX`` is ``sin(theta)``, and the energy follows from the Hamiltonian's
    matrix on those two states. Whether the circuit really prepares that state is for the ``sim``
    tests; this model stands in for it everywhere else.
    """

    def __init__(self, bond_length: float) -> None:
        self.problem = chem.h2_hamiltonian(bond_length)
        matrix = chem.pauli_matrix(self.problem.paulis).real
        hartree_fock, excited = int(chem.HARTREE_FOCK_STATE, 2), int(chem.DOUBLY_EXCITED_STATE, 2)
        self.diagonal = (matrix[hartree_fock, hartree_fock], matrix[excited, excited])
        self.coupling = matrix[hartree_fock, excited]

    def energy(self, theta: float) -> float:
        low, high = self.diagonal
        return math.cos(theta / 2) ** 2 * low + math.sin(theta / 2) ** 2 * high + math.sin(theta) * self.coupling

    @property
    def best_theta(self) -> float:
        low, high = self.diagonal
        return math.atan2(-self.coupling, (high - low) / 2)

    def counts(self, theta: float, basis: str, shots: int) -> dict[str, int]:
        if basis == "ZZ":
            answer = {"10": round(shots * math.sin(theta / 2) ** 2)}
            answer["01"] = shots - answer["10"]
        elif basis == "XX":
            # an even number of ones means XX = +1; the split within each parity does not matter here
            answer = {"00": round(shots * (1 + math.sin(theta)) / 2)}
            answer["01"] = shots - answer["00"]
        else:
            raise AssertionError(f"this Hamiltonian is not measured in the basis {basis}")
        return {bitstring: count for bitstring, count in answer.items() if count}


# --- the description -------------------------------------------------------------------------------


def test_spec():
    assert get_algorithm("vqe-h2") is SPEC
    assert (SPEC.id, SPEC.version, SPEC.category) == ("vqe-h2", "1.1.0", "variational")
    assert SPEC.limits == Limits(
        max_qubits=2, max_circuits=6000, max_iterations=100, max_parallel=4, max_run_seconds=3600
    )
    assert [(output.key, output.type) for output in SPEC.outputs] == [
        ("energy_curve", "series"),
        ("final_energy", "scalar"),
        ("exact_energy", "scalar"),
        ("error", "scalar"),
        ("parameters", "table"),
        ("dissociation_curve", "series"),
        ("energies", "table"),
        ("circuit", "circuit"),
    ]
    assert set(SINGLE_OUTPUTS) | set(SCAN_OUTPUTS) == {output.key for output in SPEC.outputs}
    assert SPEC.title and SPEC.summary
    assert all(output.title and output.description for output in SPEC.outputs)


def test_descriptions_say_what_the_exact_energy_is_exact_for():
    described = {output.key: output.description for output in SPEC.outputs}
    for key in ("energy_curve", "dissociation_curve"):
        assert '"exact in STO-3G"' in described[key] and "without shots or device noise" in described[key]
    assert "not the energy of the real molecule" in described["exact_energy"]
    assert "mean of the two points" in described["energy_curve"]
    assert "lowest measured energy of all iterations, not those of the last" in described["parameters"]
    assert "logical circuit" in described["circuit"]


def test_parameter_schema_drives_a_form():
    schema = SPEC.describe()["params_schema"]
    assert "required" not in schema and schema["additionalProperties"] is False  # everything has a default
    properties = schema["properties"]
    assert list(properties) == ["bond_length", "ansatz", "depth", "optimizer", "max_iterations", "seed"]
    for prop in properties.values():
        assert prop["title"] and prop["description"]

    bond_length = properties["bond_length"]
    assert bond_length["default"] == 0.735 and "anyOf" not in bond_length
    assert bond_length["oneOf"] == [
        {"type": "number", "minimum": 0.3, "maximum": 3.0},
        {"$ref": "#/$defs/BondLengthScan"},
    ]
    scan = schema["$defs"]["BondLengthScan"]
    assert scan["required"] == ["start", "stop", "points"] and scan["additionalProperties"] is False
    for name in ("start", "stop"):
        assert (scan["properties"][name]["minimum"], scan["properties"][name]["maximum"]) == (0.3, 3.0)
    assert (scan["properties"]["points"]["minimum"], scan["properties"]["points"]["maximum"]) == (2, 16)
    for prop in scan["properties"].values():
        assert prop["title"] and prop["description"]

    assert properties["ansatz"]["enum"] == ["ucc", "hardware-efficient"] and properties["ansatz"]["default"] == "ucc"
    assert (properties["depth"]["default"], properties["depth"]["minimum"], properties["depth"]["maximum"]) == (1, 1, 3)
    assert properties["optimizer"]["enum"] == ["cobyla", "spsa"] and properties["optimizer"]["default"] == "cobyla"
    iterations = properties["max_iterations"]
    assert (iterations["default"], iterations["minimum"], iterations["maximum"]) == (40, 1, 100)
    assert properties["seed"]["default"] is None


# --- parameters --------------------------------------------------------------------------------------


def test_defaults_and_valid_forms():
    params = params_of()
    assert (params.bond_length, params.ansatz, params.depth) == (0.735, "ucc", 1)
    assert (params.optimizer, params.max_iterations, params.seed) == ("cobyla", 40, None)
    assert vqe.bond_lengths(params) == [0.735]

    assert params_of(bond_length=0.3).bond_length == 0.3
    assert params_of(bond_length=3).bond_length == 3.0
    scan = params_of(bond_length=SCAN, ansatz="hardware-efficient", depth=3, optimizer="spsa", seed=0)
    assert isinstance(scan.bond_length, vqe.BondLengthScan)
    assert vqe.bond_lengths(scan) == [0.5, 1.0, 1.5, 2.0]
    assert scan.model_dump(mode="json")["bond_length"] == {"start": 0.5, "stop": 2.0, "points": 4}
    assert vqe.bond_lengths(params_of(bond_length={"start": 0.3, "stop": 3.0, "points": 2})) == [0.3, 3.0]
    sixteen = vqe.bond_lengths(params_of(bond_length={"start": 0.4, "stop": 1.9, "points": 16}))
    assert sixteen == pytest.approx([0.4 + 0.1 * step for step in range(16)])
    assert validate_params(SPEC, scan) is scan
    assert params_of(bond_length=scan.bond_length).bond_length is scan.bond_length


@pytest.mark.parametrize(
    "values, words",
    [
        ({"bond_length": 0.29}, "0.29 angstrom is outside the range this template covers, 0.3 to 3 angstrom"),
        ({"bond_length": 3.5}, "3.5 angstrom is outside the range"),
        ({"bond_length": -0.7}, "outside the range"),
        ({"bond_length": "0.735"}, "must be a bond length in angstrom such as 0.735, or a scan"),
        ({"bond_length": [0.5, 1.0]}, "must be a bond length in angstrom"),
        ({"bond_length": True}, "must be a bond length in angstrom"),
        ({"bond_length": None}, "must be a bond length in angstrom"),
        ({"bond_length": {"start": 2.0, "stop": 0.5, "points": 4}}, "stop .0.5. must be larger than start .2."),
        ({"bond_length": {"start": 1.0, "stop": 1.0, "points": 4}}, "must be larger than start"),
        ({"bond_length": {"start": 0.1, "stop": 1.0, "points": 4}}, "start"),
        ({"bond_length": {"start": 0.5, "stop": 3.1, "points": 4}}, "stop"),
        ({"bond_length": {"start": 0.5, "stop": 2.0, "points": 1}}, "points"),
        ({"bond_length": {"start": 0.5, "stop": 2.0, "points": 17}}, "points"),
        ({"bond_length": {"start": 0.5, "stop": 2.0}}, "points"),
        ({"bond_length": {"start": 0.5, "stop": 2.0, "points": 4, "step": 0.1}}, "step"),
        ({"ansatz": "uccsd"}, "ansatz"),
        ({"depth": 0}, "depth"),
        ({"depth": 4}, "depth"),
        ({"optimizer": "adam"}, "optimizer"),
        ({"max_iterations": 0}, "max_iterations"),
        ({"max_iterations": 101}, "max_iterations"),
        ({"seed": -1}, "seed"),
        ({"shots": 100}, "shots"),
        ({"molecule": "LiH"}, "molecule"),
    ],
)
def test_invalid_parameters_say_what_to_fix(values, words):
    with pytest.raises(ParamError, match=words):
        validate_params(SPEC, values)


# --- the trial circuits ------------------------------------------------------------------------------


def test_ucc_circuit():
    circuit = vqe.build_ansatz("ucc", [0.4])
    assert circuit.num_qubits == 2 and circuit.num_clbits == 0
    # X on qubit 0 is the Hartree-Fock state "01"; the rotation is on qubit 1, which then controls the CX
    assert gate_trace(circuit) == [("x", (0,)), ("ry", (1,)), ("cx", (1, 0))]
    assert rotation_angles(circuit) == [0.4]
    assert vqe.num_parameters("ucc") == 1 == vqe.num_parameters("ucc", 3)
    assert vqe.parameter_names("ucc") == ["theta"]
    assert vqe.initial_parameters("ucc") == [0.0]
    assert chem.HARTREE_FOCK_STATE == "01"


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_hardware_efficient_circuit(depth):
    count = vqe.num_parameters("hardware-efficient", depth)
    assert count == 2 * (depth + 1)
    parameters = [0.1 * (index + 1) for index in range(count)]
    circuit = vqe.build_ansatz("hardware-efficient", parameters, depth)

    assert circuit.num_qubits == 2 and circuit.num_clbits == 0
    assert dict(circuit.count_ops()) == {"ry": count, "cx": depth}
    layer = [("ry", (0,)), ("ry", (1,))]
    assert gate_trace(circuit) == layer + ([("cx", (0, 1))] + layer) * depth
    # the parameters fill the rotations in order: layer by layer, qubit 0 first
    assert rotation_angles(circuit) == pytest.approx(parameters)
    names = vqe.parameter_names("hardware-efficient", depth)
    assert len(names) == count == len(set(names))
    assert names[:2] == ["ry[0][0]", "ry[0][1]"] and names[-1] == f"ry[{depth}][1]"


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_hardware_efficient_circuit_starts_in_the_hartree_fock_state(depth):
    initial = vqe.initial_parameters("hardware-efficient", depth)
    assert len(initial) == 2 * (depth + 1)
    # everything zero, so the CX gates see "00" and do nothing, until the last rotation flips qubit 0
    assert [index for index, value in enumerate(initial) if value != 0.0] == [2 * depth]
    assert initial[2 * depth] == math.pi
    assert vqe.parameter_names("hardware-efficient", depth)[2 * depth] == f"ry[{depth}][0]"
    circuit = vqe.build_ansatz("hardware-efficient", initial, depth)
    turned = [
        (qubit_indices(circuit, i)[0], float(i.operation.params[0])) for i in circuit.data if i.operation.name == "ry"
    ]
    assert [entry for entry in turned if entry[1] != 0.0] == [(0, math.pi)]
    assert turned[-2] == (0, math.pi)


def test_ansatz_needs_the_right_number_of_parameters():
    with pytest.raises(ValueError, match='"ucc" circuit takes 1 parameters; got 2'):
        vqe.build_ansatz("ucc", [0.1, 0.2])
    with pytest.raises(ValueError, match='"hardware-efficient" circuit takes 6 parameters; got 4'):
        vqe.build_ansatz("hardware-efficient", [0.0] * 4, depth=2)


# --- measuring -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("bond_length", [0.3, 0.735, 1.5, 3.0])
def test_the_hamiltonian_needs_a_z_circuit_and_an_x_circuit(bond_length):
    groups = vqe.measurement_groups(chem.h2_hamiltonian(bond_length).paulis)
    assert groups == [
        vqe.MeasurementGroup(basis="ZZ", terms=("IZ", "ZI", "ZZ")),
        vqe.MeasurementGroup(basis="XX", terms=("XX",)),
    ]
    assert len(groups) == vqe.GROUPS_PER_EVALUATION


def test_measurement_groups_in_general():
    # strings share a circuit when on every qubit they want the same basis or one of them wants none
    paulis = {"II": 1.0, "XX": 0.5, "YY": 0.5, "ZI": 0.2, "IZ": 0.3, "XI": 0.1, "IY": 0.4}
    assert vqe.measurement_groups(paulis) == [
        vqe.MeasurementGroup(basis="XY", terms=("IY", "XI")),
        vqe.MeasurementGroup(basis="ZZ", terms=("IZ", "ZI")),
        vqe.MeasurementGroup(basis="XX", terms=("XX",)),
        vqe.MeasurementGroup(basis="YY", terms=("YY",)),
    ]
    # the order of the dictionary does not matter, and every string but the identity is in exactly one group
    assert vqe.measurement_groups(dict(reversed(list(paulis.items())))) == vqe.measurement_groups(paulis)
    grouped = [label for group in vqe.measurement_groups(paulis) for label in group.terms]
    assert sorted(grouped) == sorted(label for label in paulis if label != "II")
    # a qubit that no string of a group touches is measured in Z
    assert vqe.measurement_groups({"XI": 1.0}) == [vqe.MeasurementGroup(basis="XZ", terms=("XI",))]
    assert vqe.measurement_groups({"IY": 1.0, "II": 2.0}) == [vqe.MeasurementGroup(basis="ZY", terms=("IY",))]
    assert vqe.measurement_groups({"II": 2.0}) == []
    assert vqe.measurement_groups({}) == []


@pytest.mark.parametrize(
    "basis, rotations",
    [
        ("ZZ", []),
        ("XX", [("h", (0,)), ("h", (1,))]),
        ("YY", [("sdg", (0,)), ("h", (0,)), ("sdg", (1,)), ("h", (1,))]),
        ("XZ", [("h", (1,))]),  # the rightmost character is qubit 0: X is on qubit 1
        ("ZX", [("h", (0,))]),
        ("ZY", [("sdg", (0,)), ("h", (0,))]),
        ("YX", [("h", (0,)), ("sdg", (1,)), ("h", (1,))]),
    ],
)
def test_measurement_circuit_rotates_each_qubit_into_its_basis(basis, rotations):
    ansatz = vqe.build_ansatz("ucc", [0.3])
    circuit = vqe.build_measurement_circuit(ansatz, basis)
    assert circuit.num_qubits == 2 and circuit.num_clbits == 2
    assert circuit.name == f"vqe-h2-ucc-{basis}"
    assert gate_trace(circuit) == gate_trace(ansatz) + rotations + [("measure", (0,)), ("measure", (1,))]
    measured = {
        qubit_indices(circuit, instruction)[0]: circuit.find_bit(instruction.clbits[0]).index
        for instruction in circuit.data
        if instruction.operation.name == "measure"
    }
    assert measured == {0: 0, 1: 1}
    assert gate_trace(ansatz) == [("x", (0,)), ("ry", (1,)), ("cx", (1, 0))]  # the ansatz itself is not changed


def test_measurement_circuit_refuses_a_basis_that_does_not_fit():
    ansatz = vqe.build_ansatz("ucc", [0.3])
    for basis in ("Z", "ZZZ", "IZ", "zz", ""):
        with pytest.raises(ValueError, match="one of X, Y, Z for each of the 2 qubits"):
            vqe.build_measurement_circuit(ansatz, basis)


def test_expectation_from_hand_written_counts():
    counts = {"01": 75, "00": 25}  # qubit 0 is 1 in three shots out of four; qubit 1 is always 0
    assert vqe.expectation(counts, "IZ") == pytest.approx(-0.5)  # Z on qubit 0, the rightmost bit
    assert vqe.expectation(counts, "ZI") == pytest.approx(1.0)  # Z on qubit 1, the leftmost bit
    assert vqe.expectation(counts, "ZZ") == pytest.approx(-0.5)
    assert vqe.expectation(counts, "II") == pytest.approx(1.0)

    mirrored = {"10": 75, "00": 25}
    assert vqe.expectation(mirrored, "IZ") == pytest.approx(1.0)
    assert vqe.expectation(mirrored, "ZI") == pytest.approx(-0.5)

    spread = {"00": 40, "01": 30, "10": 20, "11": 10}
    assert vqe.expectation(spread, "IZ") == pytest.approx((40 - 30 + 20 - 10) / 100)
    assert vqe.expectation(spread, "ZI") == pytest.approx((40 + 30 - 20 - 10) / 100)
    assert vqe.expectation(spread, "ZZ") == pytest.approx((40 - 30 - 20 + 10) / 100)
    # counts from a rotated basis are read the same way, whatever the letters
    assert vqe.expectation(spread, "XX") == vqe.expectation(spread, "YY") == vqe.expectation(spread, "ZZ")
    assert vqe.expectation(spread, "IX") == vqe.expectation(spread, "IZ")
    assert vqe.expectation({"1 0": 5}, "ZI") == -1.0  # spaces between registers are ignored


def test_expectation_refuses_counts_that_do_not_fit():
    with pytest.raises(ValueError, match="at least one shot"):
        vqe.expectation({}, "ZZ")
    with pytest.raises(ValueError, match="at least one shot"):
        vqe.expectation({"00": 0}, "ZZ")
    with pytest.raises(ValueError, match="does not have one bit for each character"):
        vqe.expectation({"001": 5}, "ZZ")


def test_energy_from_hand_written_counts():
    paulis = {"II": 0.5, "IZ": 0.25, "ZI": -0.125, "ZZ": 2.0, "XX": -1.0}
    groups = vqe.measurement_groups(paulis)
    z_counts = {"01": 75, "00": 25}  # <Z0> = -0.5, <Z1> = 1, <Z1 Z0> = -0.5
    x_counts = {"00": 10, "11": 20, "01": 70}  # <XX> = (30 - 70) / 100
    energy = vqe.energy_from_counts(paulis, groups, [z_counts, x_counts])
    assert energy == pytest.approx(0.5 + 0.25 * -0.5 - 0.125 * 1.0 + 2.0 * -0.5 - 1.0 * -0.4)
    assert isinstance(energy, float)
    with pytest.raises(ValueError, match="one counts dictionary per measurement group"):
        vqe.energy_from_counts(paulis, groups, [z_counts])
    assert vqe.energy_from_counts({"II": 0.7}, [], []) == pytest.approx(0.7)


@pytest.mark.parametrize("bond_length", [0.5, 0.735, 2.0])
def test_energy_of_the_basis_states_from_counts(bond_length):
    problem = chem.h2_hamiltonian(bond_length)
    groups = vqe.measurement_groups(problem.paulis)
    no_correlation = {"00": 50, "01": 50}  # <XX> = 0, as in any basis state
    hartree_fock = vqe.energy_from_counts(problem.paulis, groups, [{"01": 100}, no_correlation])
    assert hartree_fock == pytest.approx(problem.hartree_fock_energy, abs=1e-12)
    # read the other way round, "10", the energy is that of the doubly excited configuration
    mirrored = vqe.energy_from_counts(problem.paulis, groups, [{"10": 100}, no_correlation])
    assert mirrored > hartree_fock + 0.04


@pytest.mark.parametrize("bond_length", [0.3, 0.735, 1.5, 3.0])
def test_the_two_state_model_reaches_the_exact_energy(bond_length):
    # the one-parameter family contains the ground state, and the model's counts give the model's energy
    model = TwoStateModel(bond_length)
    problem = model.problem
    assert model.energy(0.0) == pytest.approx(problem.hartree_fock_energy, abs=1e-12)
    assert model.energy(model.best_theta) == pytest.approx(problem.exact_energy, abs=1e-12)
    assert -math.pi / 2 < model.best_theta < 0
    groups = vqe.measurement_groups(problem.paulis)
    for theta in (-1.2, -0.3, 0.0, 0.4):
        counts = [model.counts(theta, group.basis, 10**7) for group in groups]
        assert vqe.energy_from_counts(problem.paulis, groups, counts) == pytest.approx(model.energy(theta), abs=1e-6)


# --- the plan --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "values, expected",
    [
        ({}, RunPlan(2, (40 + 1) * 2, 40)),
        ({"optimizer": "spsa"}, RunPlan(2, (40 * 2 + 1) * 2, 40)),
        ({"max_iterations": 1}, RunPlan(2, 4, 1)),
        ({"ansatz": "hardware-efficient", "depth": 3, "max_iterations": 100}, RunPlan(2, 202, 100)),
        ({"bond_length": SCAN}, RunPlan(2, 4 * 82, 40)),
        ({"bond_length": {"start": 0.3, "stop": 3.0, "points": 16}, "max_iterations": 100}, RunPlan(2, 3232, 100)),
        ({"bond_length": SCAN, "optimizer": "spsa", "max_iterations": 7}, RunPlan(2, 4 * 15 * 2, 7)),
    ],
)
def test_plan_is_exact_about_qubits_and_bounds_the_rest_without_building_anything(monkeypatch, values, expected):
    def forbidden(*args, **kwargs):
        raise AssertionError("plan() must not build a circuit or a Hamiltonian")

    params = params_of(**values)
    for name in ("build_ansatz", "build_measurement_circuit", "h2_hamiltonian", "measurement_groups"):
        monkeypatch.setattr(vqe, name, forbidden)
    assert SPEC.plan(params) == expected
    check_plan(SPEC.plan(params), SPEC.limits)


def test_a_scan_that_needs_too_many_circuits_is_refused_by_the_plan_check():
    # sixteen bond lengths of a hundred SPSA iterations: 16 x (100 x 2 + 1) x 2 circuits
    largest = params_of(bond_length={"start": 0.3, "stop": 3.0, "points": 16}, optimizer="spsa", max_iterations=100)
    with pytest.raises(LimitExceeded, match="up to 6432 circuits; the limit is 6000"):
        check_plan(SPEC.plan(largest), SPEC.limits)
    check_plan(SPEC.plan(largest.model_copy(update={"max_iterations": 90})), SPEC.limits)
    check_plan(SPEC.plan(largest.model_copy(update={"optimizer": "cobyla"})), SPEC.limits)


# --- the optimisation loop, with a classical function in place of the circuits -------------------------


@pytest.mark.parametrize("optimizer", ["cobyla", "spsa"])
def test_loop_runs_one_step_per_iteration_and_finds_the_ground_state(recorder, optimizer):
    model = TwoStateModel(EQUILIBRIUM)
    params = params_of(optimizer=optimizer, seed=3)
    ctx = FlowContext(backend=BackendSpec(), shots=100, reporter=recorder)
    asked: list[int] = []

    def evaluate(points):
        asked.append(len(points))
        return [model.energy(point[0]) for point in points]

    result, curve = vqe.optimise(params, ctx, evaluate, [0.0], model.problem)

    assert 1 <= result.iterations <= 40 and len(curve) == result.iterations == len(asked)
    assert set(asked) == {1 if optimizer == "cobyla" else 2}
    assert recorder.steps == [(seq, "iteration", "circuits", "completed") for seq in range(1, result.iterations + 1)]
    for started, finished in zip(recorder.named("step_started"), recorder.named("step_finished")):
        iteration = started[1]
        assert started[3] == f"Optimiser iteration {iteration}"
        assert started[5] == {"iteration": iteration, "bond_length": EQUILIBRIUM}
        assert finished[3] == {"iteration": iteration, "bond_length": EQUILIBRIUM, "objective": curve[iteration - 1]}
    (theta,) = result.x
    assert theta == pytest.approx(model.best_theta, abs=0.03)
    assert model.energy(theta) == pytest.approx(model.problem.exact_energy, abs=5e-4)
    assert model.energy(theta) < model.problem.hartree_fock_energy - 0.015


def test_cobyla_loop_starts_at_the_parameters_it_is_given(recorder):
    model = TwoStateModel(EQUILIBRIUM)
    seen = []

    def evaluate(points):
        seen.extend(points)
        return [model.energy(point[0]) for point in points]

    ctx = FlowContext(backend=BackendSpec(), shots=100, reporter=recorder)
    _, curve = vqe.optimise(params_of(max_iterations=3), ctx, evaluate, [-0.4], model.problem)
    assert seen[0] == [-0.4] and curve[0] == model.energy(-0.4)
    assert all(isinstance(point, list) and isinstance(point[0], float) for point in seen)


@pytest.mark.parametrize("optimizer", ["cobyla", "spsa"])
@pytest.mark.parametrize("cap", [1, 2, 5])
def test_loop_stops_at_the_iteration_cap(recorder, optimizer, cap):
    rng = np.random.default_rng(cap)

    def noisy(points):  # too noisy to converge on, so only the cap ends the loop
        return [-1.0 + rng.normal() for _ in points]

    params = params_of(ansatz="hardware-efficient", depth=2, optimizer=optimizer, max_iterations=cap, seed=1)
    ctx = FlowContext(backend=BackendSpec(), shots=100, reporter=recorder)
    start = vqe.initial_parameters("hardware-efficient", 2)
    result, curve = vqe.optimise(params, ctx, noisy, start, chem.h2_hamiltonian(EQUILIBRIUM))
    assert result.iterations == cap == len(curve)
    assert len(result.x) == 6
    assert [step[1] for step in recorder.steps] == ["iteration"] * cap


def test_loop_publishes_the_energy_curve_as_it_grows(recorder):
    model = TwoStateModel(EQUILIBRIUM)
    problem = model.problem
    ctx = FlowContext(backend=BackendSpec(), shots=100, reporter=recorder)
    _, curve = vqe.optimise(
        params_of(max_iterations=6), ctx, lambda points: [model.energy(p[0]) for p in points], [0.0], problem
    )

    published = recorder.named("output")
    assert [event[1] for event in published] == ["energy_curve"] * 6
    for length, (_, _, value) in enumerate(published, start=1):
        validate_output(SPEC.outputs[0], value)
        assert (value["x_label"], value["y_label"]) == ("Iteration", "Energy (hartree)")
        measured, exact, hartree_fock = value["series"]
        iterations = list(range(1, length + 1))
        assert measured == {"name": "VQE", "x": iterations, "y": curve[:length]}
        assert exact == {"name": "exact in STO-3G", "x": iterations, "y": [problem.exact_energy] * length}
        assert hartree_fock == {"name": "Hartree-Fock", "x": iterations, "y": [problem.hartree_fock_energy] * length}
    assert curve[0] == pytest.approx(problem.hartree_fock_energy)  # theta = 0 is the Hartree-Fock state
    kinds = [event[0] for event in recorder.events if event[0] in ("step_started", "step_finished", "output")]
    assert kinds == ["step_started", "step_finished", "output"] * 6


def test_loop_can_keep_the_curve_to_itself(recorder):
    model = TwoStateModel(EQUILIBRIUM)
    ctx = FlowContext(backend=BackendSpec(), shots=100, reporter=recorder)

    def evaluate(points):
        return [model.energy(point[0]) for point in points]

    vqe.optimise(params_of(max_iterations=3), ctx, evaluate, [0.0], model.problem, publish=False)
    assert recorder.named("output") == [] and len(recorder.steps) == 3


@pytest.mark.parametrize("optimizer", ["cobyla", "spsa"])
def test_cancelling_while_an_iteration_runs_stops_the_loop_in_that_iteration(recorder, optimizer):
    model = TwoStateModel(EQUILIBRIUM)
    cancelled = []
    calls = []

    def evaluate(points):
        calls.append(len(points))
        if len(calls) == 3:
            cancelled.append(True)  # the cancellation arrives while the third iteration is being evaluated
        return [model.energy(point[0]) for point in points]

    ctx = FlowContext(backend=BackendSpec(), shots=100, reporter=recorder, is_cancelled=lambda: bool(cancelled))
    with pytest.raises(RunCancelled):
        vqe.optimise(params_of(optimizer=optimizer, seed=1), ctx, evaluate, [0.0], model.problem)

    assert len(calls) == 3
    assert recorder.steps == [
        (1, "iteration", "circuits", "completed"),
        (2, "iteration", "circuits", "completed"),
        (3, "iteration", "circuits", "cancelled"),
    ]
    assert len(recorder.outputs["energy_curve"]["series"][0]["y"]) == 2


def test_cancelling_between_iterations_starts_no_further_step(recorder):
    model = TwoStateModel(EQUILIBRIUM)
    calls = []

    def evaluate(points):
        calls.append(len(points))
        return [model.energy(point[0]) for point in points]

    ctx = FlowContext(
        backend=BackendSpec(),
        shots=100,
        reporter=recorder,
        is_cancelled=lambda: len(recorder.named("step_finished")) >= 2,
    )
    with pytest.raises(RunCancelled):
        vqe.optimise(params_of(), ctx, evaluate, [0.0], model.problem)
    assert len(calls) == 2
    assert recorder.steps == [(1, "iteration", "circuits", "completed"), (2, "iteration", "circuits", "completed")]


# --- a whole run, with the stand-in engine -----------------------------------------------------------


def engine_for(models: list[TwoStateModel]):
    """Counts for the stand-in engine from the two-state model of the bond length the run has reached.

    Nothing in a circuit names its bond length, so the engine starts with the first model and is
    moved on with ``advance()``; :class:`AdvancingReporter` does that when a run builds its next
    Hamiltonian.
    """
    reached = [0]

    def counts(circuit, shots, seed):
        (theta,) = rotation_angles(circuit)
        return models[reached[0]].counts(theta, circuit.name.rsplit("-", 1)[1], shots)

    def advance() -> None:
        reached[0] += 1

    counts.advance = advance
    return counts


class AdvancingReporter:
    """Passes everything to the recorder, and moves the stand-in engine on when a later Hamiltonian is built."""

    def __init__(self, recorder, engine_counts) -> None:
        self._recorder = recorder
        self._counts = engine_counts
        self._hamiltonians = 0

    def step_started(self, seq, key, title, kind, detail):
        if key == "hamiltonian":
            self._hamiltonians += 1
            if self._hamiltonians > 1:
                self._counts.advance()
        self._recorder.step_started(seq, key, title, kind, detail)

    def step_updated(self, seq, detail):
        self._recorder.step_updated(seq, detail)

    def step_finished(self, seq, status, detail, seconds):
        self._recorder.step_finished(seq, status, detail, seconds)

    def output(self, key, value):
        self._recorder.output(key, value)


def test_run_at_one_bond_length_produces_the_single_outputs(recorder):
    model = TwoStateModel(EQUILIBRIUM)
    problem = model.problem
    shots = 100_000
    ctx = FlowContext(backend=BackendSpec(), shots=shots, reporter=recorder)
    with fake_engine(engine_for([model])) as engine:
        outputs = SPEC.run(params_of(), ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs, SINGLE_OUTPUTS)
    measured, exact, hartree_fock = outputs["energy_curve"]["series"]
    iterations = len(measured["y"])
    assert 3 <= iterations <= 40
    assert measured["x"] == exact["x"] == hartree_fock["x"] == list(range(1, iterations + 1))
    assert measured["y"][0] == pytest.approx(problem.hartree_fock_energy, abs=1e-5)  # the run starts at Hartree-Fock
    assert set(exact["y"]) == {problem.exact_energy} and set(hartree_fock["y"]) == {problem.hartree_fock_energy}

    # the steps: the Hamiltonian, the check of the circuits, one per iteration, the final measurement, the analysis
    assert recorder.steps == (
        [(1, "hamiltonian", "classical", "completed"), (2, "check", "classical", "completed")]
        + [(seq, "iteration", "circuits", "completed") for seq in range(3, iterations + 3)]
        + [(iterations + 3, "measure", "circuits", "completed"), (iterations + 4, "analyse", "classical", "completed")]
    )
    hamiltonian_finished = recorder.named("step_finished")[0][3]
    assert hamiltonian_finished == {
        "bond_length": EQUILIBRIUM,
        "terms": 5,
        "measurement_bases": "ZZ, XX",
        "exact_energy": problem.exact_energy,
        "hartree_fock_energy": problem.hartree_fock_energy,
    }

    # two circuits per iteration, a Z-basis and an X-basis one, in one execute call; then two more with 4x the shots
    assert [circuit.name for circuit in engine.circuits] == ["vqe-h2-ucc-ZZ", "vqe-h2-ucc-XX"] * (iterations + 1)
    assert [call.shots for call in engine.calls] == [shots] * (2 * iterations) + [4 * shots] * 2
    assert ctx.usage["circuits"] == 2 * (iterations + 1)
    finished = {event[1]: event[3] for event in recorder.named("step_finished")}
    for seq in range(3, iterations + 3):
        assert (finished[seq]["circuits_total"], finished[seq]["circuits_done"]) == (2, 2)
        assert finished[seq]["objective"] == measured["y"][seq - 3]
    assert finished[iterations + 3]["shots"] == 4 * shots

    (row,) = outputs["parameters"]["rows"]
    assert outputs["parameters"]["columns"] == ["parameter", "value (radians)"]
    assert row[0] == "theta" and row[1] == pytest.approx(model.best_theta, abs=0.05)
    assert rotation_angles(engine.circuits[-1]) == [row[1]]  # the final measurement is at the final parameters
    final = outputs["final_energy"]
    assert final["unit"] == "hartree" and final["value"] == pytest.approx(model.energy(row[1]), abs=1e-5)
    assert final["value"] == pytest.approx(problem.exact_energy, abs=1e-3)
    assert final["value"] < problem.hartree_fock_energy - 0.015
    assert outputs["exact_energy"] == {"value": problem.exact_energy, "unit": "hartree"}
    assert outputs["error"] == {"value": pytest.approx(final["value"] - problem.exact_energy), "unit": "hartree"}
    assert outputs["circuit"]["num_qubits"] == 2 and outputs["circuit"]["depth"] == 3
    assert "ry(" in outputs["circuit"]["qasm3"] and "cx q[1], q[0];" in outputs["circuit"]["qasm3"]


def test_run_of_a_scan_goes_through_the_bond_lengths_in_order(recorder):
    lengths = [0.5, 1.0, 1.5, 2.0]
    models = [TwoStateModel(length) for length in lengths]
    counts = engine_for(models)
    shots = 100_000
    ctx = FlowContext(backend=BackendSpec(), shots=shots, reporter=AdvancingReporter(recorder, counts))
    with fake_engine(counts) as engine:
        outputs = SPEC.run(params_of(bond_length=SCAN), ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs, SCAN_OUTPUTS)
    measured, exact, hartree_fock = outputs["dissociation_curve"]["series"]
    assert outputs["dissociation_curve"]["x_label"] == "Bond length (angstrom)"
    assert [series["name"] for series in outputs["dissociation_curve"]["series"]] == [
        "VQE",
        "exact in STO-3G",
        "Hartree-Fock",
    ]
    assert measured["x"] == exact["x"] == hartree_fock["x"] == lengths
    assert exact["y"] == [model.problem.exact_energy for model in models]
    assert hartree_fock["y"] == [model.problem.hartree_fock_energy for model in models]
    assert measured["y"] == pytest.approx(exact["y"], abs=2e-3)
    assert all(energy < reference - 0.01 for energy, reference in zip(measured["y"], hartree_fock["y"]))

    table = outputs["energies"]
    assert table["columns"] == [
        "bond length (angstrom)",
        "VQE (hartree)",
        "exact in STO-3G (hartree)",
        "error (hartree)",
        "iterations",
    ]
    assert [row[0] for row in table["rows"]] == lengths
    assert [row[1] for row in table["rows"]] == measured["y"]
    assert [row[2] for row in table["rows"]] == exact["y"]
    assert [row[3] for row in table["rows"]] == pytest.approx([m - e for m, e in zip(measured["y"], exact["y"])])
    iterations = [row[4] for row in table["rows"]]
    assert all(isinstance(count, int) and 1 <= count <= 40 for count in iterations)

    # per bond length: the Hamiltonian, the iterations, the final measurement; the circuits are checked once,
    # before the first iteration, and there is one analysis at the very end
    keys = [step[1] for step in recorder.steps]
    expected_keys = []
    for count in iterations:
        expected_keys += ["hamiltonian"] + ["iteration"] * count + ["measure"]
    expected_keys.insert(1, "check")
    assert keys == expected_keys + ["analyse"]
    assert all(step[3] == "completed" for step in recorder.steps)
    started = recorder.named("step_started")
    assert [event[5]["bond_length"] for event in started if event[2] == "hamiltonian"] == lengths
    assert [event[5]["iteration"] for event in started if event[2] == "iteration"] == [
        number for count in iterations for number in range(1, count + 1)
    ]
    assert ctx.usage["circuits"] == 2 * (sum(iterations) + 4)

    # each bond length starts from the parameters the previous one ended at
    position = 0
    previous_final = 0.0
    for count in iterations:
        first_circuit = engine.circuits[2 * position]
        assert rotation_angles(first_circuit) == [pytest.approx(previous_final)]
        final_circuit = engine.circuits[2 * (position + count)]
        (previous_final,) = rotation_angles(final_circuit)
        position += count + 1
    assert previous_final == pytest.approx(models[-1].best_theta, abs=0.05)

    # the curve and the table were published as each bond length finished
    curves = [event[2] for event in recorder.named("output") if event[1] == "dissociation_curve"]
    assert [curve["series"][0]["x"] for curve in curves] == [lengths[: n + 1] for n in range(4)]
    tables = [event[2] for event in recorder.named("output") if event[1] == "energies"]
    assert [len(value["rows"]) for value in tables] == [1, 2, 3, 4]
    assert "energy_curve" not in recorder.outputs


def test_run_with_spsa_sends_all_four_circuits_of_an_iteration_in_one_call(recorder):
    model = TwoStateModel(EQUILIBRIUM)
    ctx = FlowContext(backend=BackendSpec(), shots=50_000, reporter=recorder)
    with fake_engine(engine_for([model])) as engine:
        outputs = SPEC.run(params_of(optimizer="spsa", max_iterations=30, seed=4), ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs, SINGLE_OUTPUTS)
    assert [step[1] for step in recorder.steps] == ["hamiltonian", "check"] + ["iteration"] * 30 + [
        "measure",
        "analyse",
    ]
    assert len(engine.circuits) == 30 * 4 + 2 and ctx.usage["circuits"] == 122
    finished = {event[1]: event[3] for event in recorder.named("step_finished")}
    for seq in range(3, 33):
        assert (finished[seq]["circuits_total"], finished[seq]["circuits_done"]) == (4, 4)
    # the first iteration looks to either side of the Hartree-Fock state by SPSA's first perturbation
    first = [rotation_angles(circuit)[0] for circuit in engine.circuits[:4]]
    assert first[0] == first[1] == -first[2] == -first[3] and abs(first[0]) == pytest.approx(0.15)
    assert outputs["final_energy"]["value"] == pytest.approx(model.problem.exact_energy, abs=2e-3)
    assert len(outputs["energy_curve"]["series"][0]["y"]) == 30


def test_run_with_the_hardware_efficient_circuit(recorder):
    ctx = FlowContext(backend=BackendSpec(), shots=200, reporter=recorder)
    with fake_engine({"01": 150, "10": 50}) as engine:
        outputs = SPEC.run(params_of(ansatz="hardware-efficient", depth=2, max_iterations=5), ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs, SINGLE_OUTPUTS)
    assert [row[0] for row in outputs["parameters"]["rows"]] == vqe.parameter_names("hardware-efficient", 2)
    assert len(outputs["parameters"]["rows"]) == 6
    assert [circuit.name for circuit in engine.circuits[:2]] == [
        "vqe-h2-hardware-efficient-ZZ",
        "vqe-h2-hardware-efficient-XX",
    ]
    assert rotation_angles(engine.circuits[0]) == pytest.approx(vqe.initial_parameters("hardware-efficient", 2))
    assert all(dict(circuit.count_ops())["cx"] == 2 for circuit in engine.circuits)
    # the same counts whatever the parameters: every iteration measures the same energy
    problem = chem.h2_hamiltonian(EQUILIBRIUM)
    groups = vqe.measurement_groups(problem.paulis)
    energy = vqe.energy_from_counts(problem.paulis, groups, [{"01": 150, "10": 50}] * 2)
    assert outputs["energy_curve"]["series"][0]["y"] == pytest.approx([energy] * 5)
    assert outputs["final_energy"]["value"] == pytest.approx(energy)
    assert outputs["circuit"]["num_qubits"] == 2


def test_run_algorithm_with_the_stand_in_engine(prefect_harness, recorder):
    from qbitbridge.algorithms.runner import run_algorithm

    model = TwoStateModel(EQUILIBRIUM)
    ctx = FlowContext(backend=BackendSpec(seed=70), shots=20_000, reporter=recorder)
    with fake_engine(engine_for([model])) as engine:
        outputs = run_algorithm("vqe-h2", {"max_iterations": 12}, ctx)

    # the outputs that belong to a scan are declared and simply absent
    assert_outputs_have_their_declared_shapes(SPEC, outputs, SINGLE_OUTPUTS)
    assert recorder.outputs == outputs
    iterations = len(outputs["energy_curve"]["series"][0]["y"])
    assert [step[1] for step in recorder.steps] == ["hamiltonian", "check"] + ["iteration"] * iterations + [
        "measure",
        "analyse",
    ]
    assert sorted(seed for call in engine.calls for seed in call.seeds) == list(range(70, 70 + 2 * iterations + 2))
    assert len([event for event in recorder.named("output") if event[1] == "energy_curve"]) == iterations + 1


def test_run_algorithm_runs_a_scan(prefect_harness, recorder):
    from qbitbridge.algorithms.runner import run_algorithm

    models = [TwoStateModel(length) for length in (0.6, 0.9, 1.2)]
    counts = engine_for(models)
    ctx = FlowContext(backend=BackendSpec(), shots=50_000, reporter=AdvancingReporter(recorder, counts))
    with fake_engine(counts):
        outputs = run_algorithm(
            "vqe-h2", {"bond_length": {"start": 0.6, "stop": 1.2, "points": 3}, "max_iterations": 15}, ctx
        )

    assert_outputs_have_their_declared_shapes(SPEC, outputs, SCAN_OUTPUTS)
    assert recorder.outputs == outputs
    assert outputs["dissociation_curve"]["series"][0]["x"] == [0.6, 0.9, 1.2]
    assert [row[1] for row in outputs["energies"]["rows"]] == pytest.approx(
        [model.problem.exact_energy for model in models], abs=5e-3
    )


def test_run_algorithm_reports_a_run_cancelled_mid_loop_as_cancelled(prefect_harness, recorder):
    from qbitbridge.algorithms.runner import run_algorithm

    answers = engine_for([TwoStateModel(EQUILIBRIUM)])
    cancelled = []
    served = []

    def counts(circuit, shots, seed):
        served.append(circuit.name)
        if len(served) == 5:
            cancelled.append(True)  # arrives while the third iteration's first circuit is running
        return answers(circuit, shots, seed)

    ctx = FlowContext(backend=BackendSpec(), shots=1000, reporter=recorder, is_cancelled=lambda: bool(cancelled))
    with fake_engine(counts):
        with pytest.raises(RunCancelled):
            run_algorithm("vqe-h2", {}, ctx)

    assert recorder.steps == [
        (1, "hamiltonian", "classical", "completed"),
        (2, "check", "classical", "completed"),
        (3, "iteration", "circuits", "completed"),
        (4, "iteration", "circuits", "completed"),
        (5, "iteration", "circuits", "cancelled"),
    ]
    assert set(recorder.outputs) == {"energy_curve"}
    assert len(recorder.outputs["energy_curve"]["series"][0]["y"]) == 2


def test_command_line_runs_the_template_and_leaves_out_what_does_not_apply(prefect_harness, capsys):
    from qbitbridge.algorithms import __main__ as cli

    with fake_engine(engine_for([TwoStateModel(EQUILIBRIUM)])):
        status = cli.main(["run", "vqe-h2", "--params", '{"max_iterations": 6}', "--shots", "20000"])
    captured = capsys.readouterr()
    assert status == 0, captured.err

    result = json.loads(captured.out)
    assert set(result) == {"outputs", "usage", "engine"}
    assert_outputs_have_their_declared_shapes(SPEC, result["outputs"], SINGLE_OUTPUTS)
    iterations = len(result["outputs"]["energy_curve"]["series"][0]["y"])
    assert result["usage"]["circuits"] == 2 * (iterations + 1)
    assert "step 1 [hamiltonian] Build the Hamiltonian at 0.735 angstrom" in captured.err
    assert f"step {iterations + 3} [measure]" in captured.err and f"step {iterations + 4} [analyse]" in captured.err
    assert "step 3 [iteration] Optimiser iteration 1: started (circuits)" in captured.err

    assert cli.main(["run", "vqe-h2", "--params", '{"bond_length": 5}']) == 2
    assert "outside the range this template covers" in capsys.readouterr().err


def test_effective_limits_are_checked_before_anything_is_built(recorder):
    from qbitbridge.algorithms.runner import run_algorithm

    with fake_engine() as engine:
        few_iterations = dataclasses.replace(SPEC.limits, max_iterations=10)
        ctx = FlowContext(backend=BackendSpec(), shots=10, reporter=recorder, limits=few_iterations)
        with pytest.raises(LimitExceeded, match="up to 40 optimiser iterations; the limit is 10"):
            run_algorithm("vqe-h2", {}, ctx)
        few_circuits = dataclasses.replace(SPEC.limits, max_circuits=300)
        ctx = FlowContext(backend=BackendSpec(), shots=10, reporter=recorder, limits=few_circuits)
        with pytest.raises(LimitExceeded, match="up to 328 circuits; the limit is 300"):
            run_algorithm("vqe-h2", {"bond_length": SCAN}, ctx)
        ctx = FlowContext(backend=BackendSpec(), shots=10, reporter=recorder)
        with pytest.raises(LimitExceeded, match="up to 6432 circuits; the limit is 6000"):
            run_algorithm(
                "vqe-h2",
                {
                    "bond_length": {"start": 0.3, "stop": 3.0, "points": 16},
                    "optimizer": "spsa",
                    "max_iterations": 100,
                },
                ctx,
            )
    assert engine.calls == [] and recorder.events == []


# --- on a real engine (cluster only) ---------------------------------------------------------------

SIM_SHOTS = 8192


@pytest.mark.sim
@pytest.mark.parametrize(
    "ansatz, depth",
    [("ucc", 1), ("hardware-efficient", 1), ("hardware-efficient", 2), ("hardware-efficient", 3)],
)
def test_both_circuits_start_in_the_hartree_fock_state_on_a_real_engine(sim_spec, ansatz, depth):
    from qbitbridge.sim import run_circuits

    shots = 2000
    prepared = vqe.build_ansatz(ansatz, vqe.initial_parameters(ansatz, depth), depth)
    circuit = vqe.build_measurement_circuit(prepared, "ZZ")
    (counts,) = run_circuits(dataclasses.replace(sim_spec, seed=41), [circuit], shots).counts
    # qubit 0 is 1 and qubit 1 is 0, with certainty; "10" would be the bit order reversed
    assert counts == {"01": shots}
    assert vqe.expectation(counts, "IZ") == -1.0 and vqe.expectation(counts, "ZI") == 1.0


@pytest.mark.sim
@pytest.mark.parametrize("bond_length", [0.735, 1.5])
@pytest.mark.parametrize("theta", [-1.1, -0.6, 0.0, 0.5])
def test_the_ucc_circuit_prepares_the_two_state_family_on_a_real_engine(sim_spec, bond_length, theta):
    from qbitbridge.sim import run_circuits

    model = TwoStateModel(bond_length)
    problem = model.problem
    groups = vqe.measurement_groups(problem.paulis)
    shots = 40000
    prepared = vqe.build_ansatz("ucc", [theta])
    circuits = [vqe.build_measurement_circuit(prepared, group.basis) for group in groups]
    z_counts, x_counts = run_circuits(dataclasses.replace(sim_spec, seed=43), circuits, shots).counts

    sigma = 1.0 / math.sqrt(shots)
    # only "01" and "10" appear, "10" with probability sin(theta / 2)^2
    assert set(z_counts) <= {"01", "10"}
    assert z_counts.get("10", 0) / shots == pytest.approx(math.sin(theta / 2) ** 2, abs=5 * sigma)
    # <XX> = sin(theta): its sign is the relative sign of the two configurations
    assert vqe.expectation(x_counts, "XX") == pytest.approx(math.sin(theta), abs=5 * sigma)
    energy = vqe.energy_from_counts(problem.paulis, groups, [z_counts, x_counts])
    assert energy == pytest.approx(model.energy(theta), abs=5 * sigma)
    assert energy >= problem.exact_energy - 5 * sigma


@pytest.mark.sim
def test_the_best_ucc_angle_gives_the_exact_energy_on_a_real_engine(sim_spec):
    from qbitbridge.sim import run_circuits

    model = TwoStateModel(EQUILIBRIUM)
    problem = model.problem
    groups = vqe.measurement_groups(problem.paulis)
    shots = 100000
    prepared = vqe.build_ansatz("ucc", [model.best_theta])
    circuits = [vqe.build_measurement_circuit(prepared, group.basis) for group in groups]
    counts = run_circuits(dataclasses.replace(sim_spec, seed=47), circuits, shots).counts
    energy = vqe.energy_from_counts(problem.paulis, groups, counts)
    assert energy == pytest.approx(problem.exact_energy, abs=0.004)
    assert energy < problem.hartree_fock_energy - 0.012


@pytest.mark.sim
def test_ucc_reaches_the_exact_energy_at_the_equilibrium_bond_length(prefect_harness, sim_spec, recorder):
    from qbitbridge.algorithms.runner import run_algorithm

    problem = chem.h2_hamiltonian(EQUILIBRIUM)
    ctx = FlowContext(backend=dataclasses.replace(sim_spec, seed=53), shots=SIM_SHOTS, reporter=recorder)
    outputs = run_algorithm("vqe-h2", {"bond_length": EQUILIBRIUM, "ansatz": "ucc"}, ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs, SINGLE_OUTPUTS)
    final = outputs["final_energy"]["value"]
    assert outputs["exact_energy"]["value"] == problem.exact_energy
    assert abs(final - problem.exact_energy) < 0.01
    assert final < problem.hartree_fock_energy
    assert outputs["error"]["value"] == pytest.approx(final - problem.exact_energy)
    ((name, theta),) = outputs["parameters"]["rows"]
    assert name == "theta" and theta == pytest.approx(TwoStateModel(EQUILIBRIUM).best_theta, abs=0.2)
    measured = outputs["energy_curve"]["series"][0]["y"]
    iterations = len(measured)
    assert 1 <= iterations <= 40
    assert measured[0] == pytest.approx(problem.hartree_fock_energy, abs=0.02)  # the search starts at Hartree-Fock
    assert [step[1] for step in recorder.steps] == ["hamiltonian", "check"] + ["iteration"] * iterations + [
        "measure",
        "analyse",
    ]
    assert all(step[3] == "completed" for step in recorder.steps)
    assert ctx.usage["circuits"] == 2 * (iterations + 1)
    assert ctx.usage["shots"] == 2 * iterations * SIM_SHOTS + 2 * 4 * SIM_SHOTS


@pytest.mark.sim
def test_a_scan_follows_the_exact_dissociation_curve(prefect_harness, sim_spec):
    from qbitbridge.algorithms.runner import run_algorithm

    ctx = FlowContext(backend=dataclasses.replace(sim_spec, seed=59), shots=SIM_SHOTS)
    outputs = run_algorithm("vqe-h2", {"bond_length": SCAN}, ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs, SCAN_OUTPUTS)
    measured, exact, hartree_fock = outputs["dissociation_curve"]["series"]
    assert measured["x"] == [0.5, 1.0, 1.5, 2.0]
    assert exact["y"] == [chem.h2_hamiltonian(length).exact_energy for length in measured["x"]]
    for length, energy, reference in zip(measured["x"], measured["y"], exact["y"]):
        assert abs(energy - reference) < 0.02, f"at {length} angstrom: VQE {energy:.4f}, exact {reference:.4f}"
    # the further the atoms are apart, the more the exact curve, and VQE with it, gains on Hartree-Fock
    assert measured["y"][-1] < hartree_fock["y"][-1] - 0.1
    assert [row[0] for row in outputs["energies"]["rows"]] == measured["x"]
    assert all(abs(row[3]) < 0.02 and 1 <= row[4] <= 40 for row in outputs["energies"]["rows"])


@pytest.mark.sim
def test_hardware_efficient_circuit_gets_below_hartree_fock(prefect_harness, sim_spec):
    from qbitbridge.algorithms.runner import run_algorithm

    problem = chem.h2_hamiltonian(EQUILIBRIUM)
    ctx = FlowContext(backend=dataclasses.replace(sim_spec, seed=61), shots=SIM_SHOTS)
    outputs = run_algorithm(
        "vqe-h2",
        {"bond_length": EQUILIBRIUM, "ansatz": "hardware-efficient", "depth": 2, "max_iterations": 100},
        ctx,
    )

    assert_outputs_have_their_declared_shapes(SPEC, outputs, SINGLE_OUTPUTS)
    final = outputs["final_energy"]["value"]
    # The search starts at the Hartree-Fock energy, and the final energy is measured afresh, so staying
    # level would leave it on either side by chance; a margin of a quarter of the gap to the exact
    # energy says it really went down.
    assert final < problem.hartree_fock_energy - 0.005
    assert final > problem.exact_energy - 0.01
    assert len(outputs["parameters"]["rows"]) == 6


@pytest.mark.sim
def test_spsa_finds_the_stretched_molecule(prefect_harness, sim_spec):
    from qbitbridge.algorithms.runner import run_algorithm

    problem = chem.h2_hamiltonian(1.5)
    ctx = FlowContext(backend=dataclasses.replace(sim_spec, seed=67), shots=SIM_SHOTS)
    outputs = run_algorithm("vqe-h2", {"bond_length": 1.5, "optimizer": "spsa", "seed": 13}, ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs, SINGLE_OUTPUTS)
    assert abs(outputs["final_energy"]["value"] - problem.exact_energy) < 0.02
    assert outputs["final_energy"]["value"] < problem.hartree_fock_energy - 0.05
    assert len(outputs["energy_curve"]["series"][0]["y"]) == 40
    assert ctx.usage["circuits"] == 40 * 4 + 2


@pytest.mark.sim
def test_spsa_with_the_hardware_efficient_circuit_does_not_end_above_where_it_started(prefect_harness, sim_spec):
    from qbitbridge.algorithms.runner import run_algorithm

    problem = chem.h2_hamiltonian(EQUILIBRIUM)
    ctx = FlowContext(backend=dataclasses.replace(sim_spec, seed=79), shots=SIM_SHOTS)
    outputs = run_algorithm(
        "vqe-h2", {"ansatz": "hardware-efficient", "depth": 2, "optimizer": "spsa", "seed": 17}, ctx
    )

    assert_outputs_have_their_declared_shapes(SPEC, outputs, SINGLE_OUTPUTS)
    # The search starts in the Hartree-Fock state. SPSA moves all six parameters at once; steps that
    # did not shrink with their number would carry the energy uphill from there.
    final = outputs["final_energy"]["value"]
    assert final < problem.hartree_fock_energy + 0.005
    assert final > problem.exact_energy - 0.01
    assert len(outputs["energy_curve"]["series"][0]["y"]) == 40
    assert ctx.usage["circuits"] == 40 * 4 + 2
