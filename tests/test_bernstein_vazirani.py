"""The Bernstein-Vazirani template.

Circuit construction, analysis and the flow of a run are tested here with the stand-in engine.
The tests marked ``sim`` run the circuit on a real engine and belong on a cluster.
"""

import json
import dataclasses

import pytest

from qbitbridge.sim import BackendSpec
from qbitbridge.algorithms import bernstein_vazirani as bv
from qbitbridge.sim.testing import fake_engine
from qbitbridge.algorithms.base import (
    Limits,
    RunPlan,
    ParamError,
    LimitExceeded,
    check_plan,
    validate_output,
    validate_params,
)
from qbitbridge.algorithms.context import FlowContext
from qbitbridge.algorithms.registry import get_algorithm

pytest.importorskip("qiskit")

SPEC = bv.SPEC
ASYMMETRIC = "1011000"  # reads differently backwards, so a bit-order mistake cannot hide


def qubit_indices(circuit, instruction) -> list[int]:
    return [circuit.find_bit(qubit).index for qubit in instruction.qubits]


def assert_outputs_have_their_declared_shapes(spec, outputs) -> None:
    declared = {output.key: output for output in spec.outputs}
    assert set(outputs) == set(declared)
    for key, value in outputs.items():
        validate_output(declared[key], value)
    json.dumps(outputs, allow_nan=False)


# --- the description -------------------------------------------------------------------------------


def test_spec():
    assert get_algorithm("bernstein-vazirani") is SPEC
    assert (SPEC.id, SPEC.version, SPEC.category) == ("bernstein-vazirani", "1.0.0", "oracle")
    assert SPEC.limits == Limits(max_qubits=20, max_circuits=1, max_iterations=0, max_parallel=1, max_run_seconds=600)
    assert [(output.key, output.type) for output in SPEC.outputs] == [
        ("counts", "counts"),
        ("recovered", "scalar"),
        ("success_probability", "scalar"),
        ("circuit", "circuit"),
    ]
    assert SPEC.title and SPEC.summary


def test_parameter_schema_drives_a_form():
    schema = SPEC.describe()["params_schema"]
    assert schema["required"] == ["secret"] and schema["additionalProperties"] is False
    secret = schema["properties"]["secret"]
    assert secret["type"] == "string"
    assert secret["pattern"] == "^[01]+$"
    assert (secret["minLength"], secret["maxLength"]) == (1, 19)
    assert secret["title"]
    assert "rightmost character is qubit 0" in secret["description"]


# --- parameters --------------------------------------------------------------------------------------


@pytest.mark.parametrize("secret", ["0", "1", "1011", "0" * 19, "1" * 19])
def test_valid_secrets(secret):
    assert validate_params(SPEC, {"secret": secret}).secret == secret


@pytest.mark.parametrize(
    "params, words",
    [
        ({"secret": "10a1"}, "only contain the characters 0 and 1"),
        ({"secret": "1 0"}, "only contain the characters 0 and 1"),
        ({"secret": ""}, "empty"),
        ({"secret": "1" * 20}, "20 bits; at most 19"),
        ({"secret": 1011}, "in quotes"),
        ({"secret": None}, "in quotes"),
        ({}, "secret"),
        ({"secret": "1", "shots": 5}, "shots"),
    ],
)
def test_invalid_parameters_say_what_to_fix(params, words):
    with pytest.raises(ParamError, match=words):
        validate_params(SPEC, params)


# --- the plan --------------------------------------------------------------------------------------


@pytest.mark.parametrize("secret", ["1", "1011", ASYMMETRIC, "0" * 19])
def test_plan_is_exact_and_builds_nothing(monkeypatch, secret):
    def forbidden(*args, **kwargs):
        raise AssertionError("plan() must not build a circuit")

    monkeypatch.setattr(bv, "build_circuit", forbidden)
    planned = SPEC.plan(validate_params(SPEC, {"secret": secret}))
    assert planned == RunPlan(num_qubits=len(secret) + 1, num_circuits=1, iterations=0)
    monkeypatch.undo()
    assert bv.build_circuit(secret).num_qubits == planned.num_qubits


def test_the_longest_secret_fits_the_template_limits_and_no_longer_one_validates():
    check_plan(SPEC.plan(validate_params(SPEC, {"secret": "1" * 19})), SPEC.limits)
    with pytest.raises(ParamError):
        validate_params(SPEC, {"secret": "1" * 20})


# --- the circuit ---------------------------------------------------------------------------------


def test_circuit_shape():
    circuit = bv.build_circuit(ASYMMETRIC)
    assert circuit.num_qubits == 8 and circuit.num_clbits == 7
    assert dict(circuit.count_ops()) == {"h": 15, "x": 1, "cx": 3, "measure": 7}


def test_oracle_couples_exactly_the_qubits_where_the_secret_has_a_one():
    # "1011000" read from the right: qubits 0, 1, 2 are 0; qubit 3 is 1; 4 is 1; 5 is 0; 6 is 1
    circuit = bv.build_circuit(ASYMMETRIC)
    ancilla = 7
    controlled = [
        qubit_indices(circuit, instruction) for instruction in circuit.data if instruction.operation.name == "cx"
    ]
    assert sorted(control for control, _ in controlled) == [3, 4, 6]
    assert {target for _, target in controlled} == {ancilla}


@pytest.mark.parametrize("secret", ["1", "0", "10", "01", "0110", "1000", "0001", ASYMMETRIC])
def test_oracle_follows_the_secret_from_the_right(secret):
    circuit = bv.build_circuit(secret)
    ancilla = len(secret)
    controls = sorted(
        qubit_indices(circuit, instruction)[0] for instruction in circuit.data if instruction.operation.name == "cx"
    )
    assert controls == [index for index, bit in enumerate(reversed(secret)) if bit == "1"]
    assert circuit.num_qubits == ancilla + 1


def test_ancilla_is_prepared_before_the_oracle_and_never_measured():
    circuit = bv.build_circuit(ASYMMETRIC)
    ancilla = 7
    on_ancilla = [
        instruction.operation.name for instruction in circuit.data if ancilla in qubit_indices(circuit, instruction)
    ]
    assert on_ancilla == ["x", "h", "cx", "cx", "cx"]


def test_every_input_qubit_gets_h_oracle_h_measure_into_its_own_bit():
    circuit = bv.build_circuit(ASYMMETRIC)
    ones = {3, 4, 6}
    for qubit in range(7):
        names = [
            instruction.operation.name for instruction in circuit.data if qubit in qubit_indices(circuit, instruction)
        ]
        assert names == (["h", "cx", "h", "measure"] if qubit in ones else ["h", "h", "measure"])
    measured = {
        qubit_indices(circuit, instruction)[0]: circuit.find_bit(instruction.clbits[0]).index
        for instruction in circuit.data
        if instruction.operation.name == "measure"
    }
    assert measured == {qubit: qubit for qubit in range(7)}


def test_an_all_zero_secret_has_an_empty_oracle():
    assert "cx" not in bv.build_circuit("0000").count_ops()


# --- the analysis ----------------------------------------------------------------------------------


def test_analysis_of_hand_written_counts():
    analysis = bv.analyse_counts("1011", {"1011": 90, "0000": 6, "1111": 4})
    assert analysis == {"recovered": "1011", "success_probability": 0.9, "shots": 100}


def test_analysis_when_the_secret_is_not_the_most_frequent():
    analysis = bv.analyse_counts("1011", {"1011": 30, "1101": 70})
    assert analysis["recovered"] == "1101"
    assert analysis["success_probability"] == pytest.approx(0.3)


def test_analysis_when_the_secret_was_never_measured():
    assert bv.analyse_counts("1011", {"0000": 10})["success_probability"] == 0.0


def test_analysis_breaks_ties_towards_the_smallest_bitstring():
    assert bv.analyse_counts("11", {"10": 5, "01": 5})["recovered"] == "01"


def test_analysis_of_no_shots():
    assert bv.analyse_counts("11", {}) == {"recovered": "", "success_probability": 0.0, "shots": 0}


# --- a whole run, with the stand-in engine -----------------------------------------------------------


def test_run_without_prefect_produces_every_output_in_its_shape(recorder):
    params = validate_params(SPEC, {"secret": ASYMMETRIC})
    ctx = FlowContext(backend=BackendSpec(), shots=200, reporter=recorder)
    with fake_engine({ASYMMETRIC: 200}) as engine:
        outputs = SPEC.run(params, ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    assert outputs["counts"] == {"counts": {ASYMMETRIC: 200}, "shots": 200}
    assert outputs["recovered"] == {"value": ASYMMETRIC, "unit": None}
    assert outputs["success_probability"] == {"value": 1.0, "unit": None}
    assert outputs["circuit"]["num_qubits"] == 8
    assert outputs["circuit"]["depth"] == bv.build_circuit(ASYMMETRIC).depth()
    assert outputs["circuit"]["qasm3"].startswith("OPENQASM 3")
    assert "cx q[3], q[7];" in outputs["circuit"]["qasm3"]

    assert recorder.steps == [
        (1, "build", "classical", "completed"),
        (2, "run", "circuits", "completed"),
        (3, "analyse", "classical", "completed"),
    ]
    (call,) = engine.calls
    assert call.shots == 200 and len(call.circuits) == 1
    assert call.circuits[0].num_qubits == 8 and call.circuits[0].num_clbits == 7
    assert ctx.usage["circuits"] == 1 and ctx.usage["shots"] == 200


def test_run_reports_a_noisy_result_honestly(recorder):
    params = validate_params(SPEC, {"secret": "101"})
    ctx = FlowContext(backend=BackendSpec(), shots=100, reporter=recorder)
    with fake_engine({"101": 60, "001": 25, "111": 15}):
        outputs = SPEC.run(params, ctx)
    assert outputs["recovered"]["value"] == "101"
    assert outputs["success_probability"]["value"] == pytest.approx(0.6)
    assert outputs["counts"]["shots"] == 100
    assert_outputs_have_their_declared_shapes(SPEC, outputs)


def test_run_algorithm_with_the_stand_in_engine(prefect_harness, recorder):
    from qbitbridge.algorithms.runner import run_algorithm

    ctx = FlowContext(backend=BackendSpec(seed=7), shots=64, reporter=recorder)
    with fake_engine({"1011": 64}) as engine:
        outputs = run_algorithm("bernstein-vazirani", {"secret": "1011"}, ctx)
    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    assert list(outputs) == ["counts", "recovered", "success_probability", "circuit"]
    assert recorder.outputs == outputs
    assert [step[1] for step in recorder.steps] == ["build", "run", "analyse"]
    assert engine.calls[0].seeds == [7]


def test_effective_limits_narrower_than_the_secret_are_refused(recorder):
    from qbitbridge.algorithms.runner import run_algorithm

    narrow = dataclasses.replace(SPEC.limits, max_qubits=5)
    ctx = FlowContext(backend=BackendSpec(), shots=10, reporter=recorder, limits=narrow)
    with fake_engine() as engine:
        with pytest.raises(LimitExceeded, match="needs 6 qubits; the limit is 5"):
            run_algorithm("bernstein-vazirani", {"secret": "10110"}, ctx)
    assert engine.calls == [] and recorder.events == []


# --- on a real engine (cluster only) ---------------------------------------------------------------


@pytest.mark.sim
@pytest.mark.parametrize("secret", ["1", "0000", "10", ASYMMETRIC])
def test_ideal_simulation_recovers_the_secret_with_certainty(sim_spec, secret):
    from qbitbridge.sim import run_circuits

    shots = 500
    result = run_circuits(dataclasses.replace(sim_spec, seed=3), [bv.build_circuit(secret)], shots)
    assert result.counts == [{secret: shots}]
    analysis = bv.analyse_counts(secret, result.counts[0])
    assert analysis["recovered"] == secret and analysis["success_probability"] == 1.0


@pytest.mark.sim
def test_run_algorithm_on_a_real_engine(prefect_harness, sim_spec, recorder):
    from qbitbridge.algorithms.runner import run_algorithm

    ctx = FlowContext(backend=dataclasses.replace(sim_spec, seed=11), shots=400, reporter=recorder)
    outputs = run_algorithm("bernstein-vazirani", {"secret": ASYMMETRIC}, ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    assert outputs["counts"] == {"counts": {ASYMMETRIC: 400}, "shots": 400}
    assert outputs["recovered"]["value"] == ASYMMETRIC
    assert outputs["success_probability"]["value"] == 1.0
    assert [step[3] for step in recorder.steps] == ["completed"] * 3
    assert ctx.usage["circuits"] == 1 and ctx.usage["shots"] == 400 and ctx.usage["engine_seconds"] > 0
    assert ctx.engine_info["id"] == sim_spec.engine
    # the circuit is Clifford, which an engine may run on the CPU whatever was asked for, and then says so
    assert ctx.engine_info["device"] in ("CPU", sim_spec.device)
