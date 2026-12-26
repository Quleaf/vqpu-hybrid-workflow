"""Every template makes sure that its largest circuit can run before it submits any.

A back end can have a device hook that places a circuit and refuses one that is too wide or would run too
long. The templates call it on the driver, for the largest circuit and the most shots of the run, before the
first circuit goes to a worker. Nothing here is simulated.
"""

import importlib.util

import pytest

from qbitbridge.sim import BackendSpec
from qbitbridge.sim.testing import fake_engine
from qbitbridge.algorithms.base import validate_params
from qbitbridge.algorithms.context import FlowContext
from qbitbridge.algorithms.registry import get_algorithm, list_algorithms

pytest.importorskip("qiskit")

SHOTS = 100

SWEEP = {
    "circuit": (
        'OPENQASM 3.0;\ninclude "stdgates.inc";\ninput float a;\ninput float b;\nqubit[2] q;\nbit[2] c;\n'
        "rx(a) q[0];\nrx(b) q[1];\nc = measure q;\n"
    ),
    "sweep": [{"name": "a", "start": 0, "stop": 3, "points": 4}, {"name": "b", "start": 0, "stop": 3, "points": 3}],
    "observe": "00",
}

# template -> (parameters, names of the circuits that are checked, the shots they are checked at)
RUNS = {
    "bernstein-vazirani": ({"secret": "101"}, ["bernstein-vazirani"], SHOTS),
    "grover": ({"num_qubits": 3, "marked": ["101"], "iterations": {"min": 2, "max": 5}}, ["grover-5"], SHOTS),
    "qpe": ({"phase": 0.3, "counting_qubits": {"min": 2, "max": 4}}, ["qpe-4"], SHOTS),
    "parameter-sweep": (SWEEP, ["sweep-4"], SHOTS),  # a = 1 and b = 1.5, away from the ends
    "qaoa-maxcut": ({"graph": {"kind": "ring", "nodes": 4}, "max_iterations": 3}, ["qaoa-maxcut"], 4 * SHOTS),
    "vqe-h2": ({"max_iterations": 3}, ["vqe-h2-ucc-ZZ", "vqe-h2-ucc-XX"], 4 * SHOTS),
}


def needs_importer(template: str) -> None:
    if template == "parameter-sweep" and importlib.util.find_spec("qiskit_qasm3_import") is None:
        pytest.skip("reading OpenQASM 3 needs the qiskit_qasm3_import package")


class DoesNotFit(Exception):
    """What a device hook raises for a circuit it cannot place."""


def test_every_template_is_covered():
    assert {spec.id for spec in list_algorithms()} == set(RUNS)


@pytest.mark.parametrize("template", RUNS)
def test_a_circuit_that_does_not_fit_is_refused_before_anything_runs(template, recorder):
    needs_importer(template)
    values, names, shots = RUNS[template]
    asked = []
    refusal = DoesNotFit("the placed circuit needs 28 qubits")

    def hook(circuit, shots):
        asked.append((circuit.name, shots))
        raise refusal

    spec = get_algorithm(template)
    ctx = FlowContext(BackendSpec(prepare=hook), shots=SHOTS, reporter=recorder)
    with fake_engine() as engine, pytest.raises(DoesNotFit) as caught:
        spec.run(validate_params(spec, values), ctx)
    assert caught.value is refusal  # unchanged, so whoever owns the hook recognises it
    assert asked == [(names[0], shots)]
    assert engine.calls == [] and ctx.usage["circuits"] == 0
    # the step the user sees failing comes before any step that runs circuits
    assert recorder.steps[-1][2:] == ("classical", "failed")
    assert all(kind == "classical" for _, _, kind, _ in recorder.steps)


@pytest.mark.parametrize("template", RUNS)
def test_the_largest_circuit_is_checked_at_the_most_shots_of_the_run(template, recorder):
    needs_importer(template)
    values, names, shots = RUNS[template]
    asked = []
    ran_when_asked = []
    marked = set()

    def hook(circuit, shots):
        asked.append((circuit.name, circuit.size(), shots))
        marked.add((circuit.metadata or {}).get("preserve_gates", False))
        ran_when_asked.append(ctx.usage["circuits"])
        return circuit, None

    spec = get_algorithm(template)
    ctx = FlowContext(BackendSpec(prepare=hook), shots=SHOTS, reporter=recorder)
    with fake_engine() as engine:
        spec.run(validate_params(spec, values), ctx)
    checked, ran = asked[: len(names)], asked[len(names) :]
    assert [name for name, _, _ in checked] == names
    assert ran_when_asked[: len(names)] == [0] * len(names)
    # the hook was then called again for every circuit that ran, and none of those was larger or had more shots
    assert len(ran) == len(engine.circuits) == ctx.usage["circuits"]
    assert {at for _, _, at in checked} == {shots} == {max(at for _, _, at in ran)}
    assert max(size for _, size, _ in checked) == max(size for _, size, _ in ran)
    # Only a circuit that the user wrote runs gate for gate. The others are for a transpiler to improve.
    assert marked == {template == "parameter-sweep"}


@pytest.mark.parametrize("ansatz, depth", [("ucc", 1), ("hardware-efficient", 3)])
def test_the_checked_vqe_circuit_has_no_gate_that_does_nothing(ansatz, depth):
    """The optimiser starts at angles of 0, where a gate can be dropped; the check is about the full circuit."""
    seen = []

    def hook(circuit, shots):
        seen.append(circuit)
        raise DoesNotFit

    spec = get_algorithm("vqe-h2")
    ctx = FlowContext(BackendSpec(prepare=hook), shots=SHOTS)
    with pytest.raises(DoesNotFit):
        spec.run(validate_params(spec, {"ansatz": ansatz, "depth": depth}), ctx)
    angles = [float(one.operation.params[0]) for one in seen[0].data if one.operation.name == "ry"]
    assert len(angles) == (1 if ansatz == "ucc" else 2 * (depth + 1))
    assert all(0.1 < angle < 1.4 for angle in angles)


def test_the_iterative_templates_show_how_wide_the_placed_circuit_is(recorder):
    from qiskit import QuantumCircuit

    def hook(circuit, shots):
        placed = QuantumCircuit(circuit.num_qubits + 10, circuit.num_clbits, name=circuit.name)
        return placed.compose(circuit, range(circuit.num_qubits), range(circuit.num_clbits)), None

    for template, width in (("qaoa-maxcut", 14), ("vqe-h2", 12)):
        spec = get_algorithm(template)
        ctx = FlowContext(BackendSpec(prepare=hook), shots=SHOTS, reporter=recorder)
        with fake_engine():
            spec.run(validate_params(spec, RUNS[template][0]), ctx)
        (check,) = [event for event in recorder.named("step_started") if event[2] == "check"]
        details = [event[3] for event in recorder.named("step_finished") if event[1] == check[1]]
        assert details == [{"shots": 4 * SHOTS, "num_qubits": width}]
        recorder.events.clear()
