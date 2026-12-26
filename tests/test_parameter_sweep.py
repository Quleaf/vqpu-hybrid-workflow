"""The parameter sweep template.

The parameters, the circuit against its sweep, the grid, the analysis and the flow of a run are tested
here with the stand-in engine. What is allowed in a circuit text is tested in ``test_circuit_text.py``
and the process that reads it in ``test_text_reader.py``. The tests marked ``sim`` run the circuits on a
real engine and belong on a cluster.

Reading OpenQASM 3 needs the ``qiskit_qasm3_import`` package. The tests that read a text are skipped
without it; the others get their circuits built by hand, so the rest of the template is tested either
way. The ``sim`` tests are not skipped: where they run, the package has to be there.
"""

import sys
import json
import math
import pathlib
import textwrap
import subprocess
import dataclasses
import importlib.util

import pytest

from qbitbridge.sim import BackendSpec
from qbitbridge.algorithms import parameter_sweep as sweep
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
from qbitbridge.algorithms.outputs import circuit_value
from qbitbridge.algorithms.registry import get_algorithm
from qbitbridge.algorithms.text_reader import BoundCircuits
from qbitbridge.algorithms.circuit_text import facts_of, bind_circuit

pytest.importorskip("qiskit")

SPEC = sweep.SPEC

needs_importer = pytest.mark.skipif(
    importlib.util.find_spec("qiskit_qasm3_import") is None,
    reason="reading OpenQASM 3 needs the qiskit_qasm3_import package",
)

HEADER = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'

# one qubit, one parameter: P("1") = sin(theta / 2) ** 2
RY = HEADER + "input float theta;\nqubit[1] q;\nbit[1] c;\nry(theta) q[0];\nc[0] = measure q[0];\n"

# two qubits, one parameter each, qubit i measured into bit i:
# P("01") = sin(alpha / 2) ** 2 * cos(beta / 2) ** 2 and P("10") = cos(alpha / 2) ** 2 * sin(beta / 2) ** 2
TWO = (
    HEADER
    + "input float alpha;\ninput float beta;\nqubit[2] q;\nbit[2] c;\n"
    + "ry(alpha) q[0];\nry(beta) q[1];\nc[0] = measure q[0];\nc[1] = measure q[1];\n"
)

THETA = {"name": "theta", "start": 0.0, "stop": math.pi, "points": 9}
ALPHA = {"name": "alpha", "start": 0.0, "stop": math.pi, "points": 3}
BETA = {"name": "beta", "start": 0.0, "stop": math.pi / 2, "points": 2}


def one_axis(**changes) -> dict:
    return {"circuit": RY, "sweep": [THETA], "observe": "1", **changes}


def two_axes(**changes) -> dict:
    return {"circuit": TWO, "sweep": [ALPHA, BETA], "observe": "01", **changes}


def params_of(values: dict):
    return validate_params(SPEC, values)


def handmade_ry():
    """The circuit of ``RY``, built without reading any text."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter

    circuit = QuantumCircuit(1, 1)
    circuit.ry(Parameter("theta"), 0)
    circuit.measure(0, 0)
    return circuit


def handmade_two():
    """The circuit of ``TWO``, built without reading any text."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter

    circuit = QuantumCircuit(2, 2)
    circuit.ry(Parameter("alpha"), 0)
    circuit.ry(Parameter("beta"), 1)
    circuit.measure([0, 1], [0, 1])
    return circuit


def read_by_hand(monkeypatch, build) -> None:
    """Make the template 'read' the circuit ``build(source)``, here instead of in a process of its own."""

    def bound(source, points, *, check=None):
        circuits = [bind_circuit(build(source), point, name=f"sweep-{index}") for index, point in enumerate(points)]
        return BoundCircuits(circuits, circuit_value(circuits[0]))

    monkeypatch.setattr(sweep, "read_facts", lambda source: facts_of(build(source)))
    monkeypatch.setattr(sweep, "read_bound", bound)


@pytest.fixture
def handmade(monkeypatch):
    """Make the template 'read' hand-built circuits, so that a test needs no OpenQASM 3 importer."""
    built = {RY: handmade_ry, TWO: handmade_two}
    read_by_hand(monkeypatch, lambda source: built[source]())


def run_python(code: str) -> subprocess.CompletedProcess:
    """Run ``code`` in a fresh interpreter, so nothing imported by this test session leaks in."""
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=300, check=False
    )


def assert_outputs_have_their_declared_shapes(spec, outputs) -> None:
    declared = {output.key: output for output in spec.outputs}
    assert set(outputs) == set(declared)
    for key, value in outputs.items():
        validate_output(declared[key], value)
    json.dumps(outputs, allow_nan=False)


def flat(rows) -> list:
    """The items of every row, one after the other: ``pytest.approx`` compares flat lists."""
    return [item for row in rows for item in row]


def angles_of(circuit) -> list[float]:
    """The angle of every ``ry`` gate of a bound circuit, in circuit order."""
    return [
        float(instruction.operation.params[0]) for instruction in circuit.data if instruction.operation.name == "ry"
    ]


def ideal_two(alpha: float, beta: float) -> dict[str, float]:
    """The ideal distribution of ``TWO``: the two qubits are independent, and qubit 0 is the rightmost character."""
    one = (math.cos(alpha / 2) ** 2, math.sin(alpha / 2) ** 2)  # qubit 0
    other = (math.cos(beta / 2) ** 2, math.sin(beta / 2) ** 2)  # qubit 1
    return {f"{high}{low}": other[high] * one[low] for high in (0, 1) for low in (0, 1)}


def ideal_counts(circuit, shots, seed):
    """Counts for the stand-in engine that follow the ideal distribution of ``RY`` or ``TWO``, to the nearest shot."""
    angles = angles_of(circuit)
    if len(angles) == 1:
        ones = round(shots * math.sin(angles[0] / 2) ** 2)
        answer = {"1": ones, "0": shots - ones}
    else:
        distribution = ideal_two(*angles)
        answer = {outcome: round(shots * probability) for outcome, probability in distribution.items()}
        likeliest = max(answer, key=answer.get)
        answer[likeliest] += shots - sum(answer.values())
    return {outcome: count for outcome, count in answer.items() if count}


# --- the description -------------------------------------------------------------------------------


def test_spec():
    assert get_algorithm("parameter-sweep") is SPEC
    assert (SPEC.id, SPEC.version, SPEC.category) == ("parameter-sweep", "1.0.1", "sweep")
    assert SPEC.limits == Limits(
        max_qubits=20, max_circuits=256, max_iterations=0, max_parallel=8, max_run_seconds=1800
    )
    assert [(output.key, output.type) for output in SPEC.outputs] == [
        ("curve", "series"),
        ("table", "table"),
        ("circuit", "circuit"),
    ]
    assert SPEC.title and SPEC.summary
    assert all(output.title and output.description for output in SPEC.outputs)


def test_parameter_schema_drives_a_form():
    schema = SPEC.describe()["params_schema"]
    assert schema["required"] == ["circuit", "sweep", "observe"] and schema["additionalProperties"] is False
    properties = schema["properties"]

    assert properties["circuit"]["type"] == "string"
    assert (properties["circuit"]["minLength"], properties["circuit"]["maxLength"]) == (1, 20_000)
    assert "at most 20 000 characters" in properties["circuit"]["description"]
    assert (
        "input float" in properties["circuit"]["description"] and "stdgates.inc" in properties["circuit"]["description"]
    )

    assert properties["sweep"]["type"] == "array"
    assert properties["sweep"]["items"] == {"$ref": "#/$defs/SweepAxis"}
    assert (properties["sweep"]["minItems"], properties["sweep"]["maxItems"]) == (1, 2)
    axis = schema["$defs"]["SweepAxis"]
    assert axis["required"] == ["name", "start", "stop", "points"] and axis["additionalProperties"] is False
    assert axis["properties"]["name"]["type"] == "string"
    assert axis["properties"]["start"]["type"] == axis["properties"]["stop"]["type"] == "number"
    assert axis["properties"]["points"]["type"] == "integer" and axis["properties"]["points"]["minimum"] == 2
    for prop in axis["properties"].values():
        assert prop["title"] and prop["description"]

    assert properties["fixed"]["type"] == "object" and properties["fixed"]["default"] == {}
    assert properties["fixed"]["additionalProperties"] == {"type": "number"}

    assert properties["observe"]["type"] == "string" and properties["observe"]["pattern"] == "^[01]+$"
    assert "rightmost character is classical bit 0" in properties["observe"]["description"]
    for prop in properties.values():
        assert prop["title"] and prop["description"]


# --- parameters --------------------------------------------------------------------------------------


def test_valid_forms():
    single = params_of(one_axis())
    assert single.fixed == {} and len(single.sweep) == 1
    assert (single.sweep[0].name, single.sweep[0].points) == ("theta", 9)
    double = params_of(two_axes(fixed={"gamma": 0.5}))
    assert [axis.name for axis in double.sweep] == ["alpha", "beta"] and double.fixed == {"gamma": 0.5}
    # downwards, through zero, and with as many values of the second parameter as there may be
    params_of(one_axis(sweep=[{"name": "theta", "start": 1.0, "stop": -1.0, "points": 2}]))
    params_of(two_axes(sweep=[ALPHA, {**BETA, "points": 8}]))
    # whole numbers are numbers
    assert params_of(one_axis(sweep=[{"name": "theta", "start": 0, "stop": 3, "points": 4}])).sweep[0].stop == 3.0
    # each set of parameters has its own fixed values
    first, second = params_of(one_axis()), params_of(one_axis())
    first.fixed["gamma"] = 1.0
    assert second.fixed == {}


@pytest.mark.parametrize(
    "changes, words",
    [
        ({"circuit": 7}, "circuit: the circuit must be given as OpenQASM 3 source text"),
        ({"circuit": ""}, "circuit: the circuit is empty"),
        ({"circuit": " \n\t"}, "circuit: the circuit is empty"),
        ({"circuit": RY + "// " + "x" * 20_000}, "has 20119 characters; at most 20000 are supported"),
        ({"circuit": RY.replace("OPENQASM 3.0;", "OPENQASM 2.0;")}, "circuit: the circuit says it is OpenQASM 2.0"),
        ({"sweep": THETA}, "sweep: give the sweep as a list of one or two parameters"),
        ({"sweep": "theta"}, "sweep: give the sweep as a list of one or two parameters"),
        ({"sweep": []}, "sweep: give at least one parameter to sweep"),
        ({"sweep": [THETA, THETA, THETA]}, "3 parameters were given to sweep; at most 2 are supported"),
        ({"sweep": [{**THETA, "points": 1}]}, r"sweep\.0\.points"),
        ({"sweep": [{**THETA, "points": 4097}]}, r"sweep\.0\.points"),
        ({"sweep": [{**THETA, "points": 2.5}]}, r"sweep\.0\.points"),
        ({"sweep": [{**THETA, "name": ""}]}, r"sweep\.0\.name"),
        ({"sweep": [{**THETA, "stop": float("inf")}]}, r"sweep\.0\.stop"),
        ({"sweep": [{**THETA, "start": float("nan")}]}, r"sweep\.0\.start"),
        ({"sweep": [{"name": "theta", "start": 0, "points": 3}]}, r"sweep\.0\.stop"),
        ({"sweep": [{**THETA, "step": 0.1}]}, r"sweep\.0\.step"),
        ({"sweep": [{**THETA, "stop": 0.0}]}, r"sweep\.0: start and stop are both 0.0; give two different values"),
        (
            {"sweep": [{"name": "theta", "start": 1.0, "stop": 1.0000000000000002, "points": 5}]},
            "too close together to tell apart",
        ),
        ({"sweep": [{"name": "theta", "start": -1e308, "stop": 1e308, "points": 5}]}, "too large to work with"),
        ({"sweep": [THETA, THETA]}, 'the parameter "theta" is swept twice'),
        ({"fixed": {"theta": 1.0}}, 'the parameter "theta" is both swept and fixed'),
        ({"sweep": [{**THETA, "name": "shots"}]}, 'a swept parameter cannot be called "shots"'),
        ({"sweep": [{**THETA, "name": "probability"}]}, 'a swept parameter cannot be called "probability"'),
        ({"fixed": [0.5]}, "fixed: give the fixed parameters as names with their values"),
        ({"fixed": {"gamma": "0.5"}}, 'fixed: the fixed value of "gamma" must be a number'),
        ({"fixed": {"gamma": True}}, 'fixed: the fixed value of "gamma" must be a number'),
        ({"fixed": {"gamma": float("nan")}}, 'fixed: the fixed value of "gamma" must be a number'),
        ({"fixed": {"gamma": float("inf")}}, r"fixed\.gamma"),
        ({"fixed": {"gamma": 10**400}}, r"fixed\.gamma"),
        ({"fixed": {"g" * 65: 0.5}}, "fixed"),
        ({"sweep": [{**THETA, "stop": 10**400}]}, r"sweep\.0\.stop"),
        ({"sweep": [{**THETA, "name": "n" * 65}]}, r"sweep\.0\.name"),
        ({"observe": "1" * 10_001}, "observe: has 10001 characters; at most 10000 are supported"),
        ({"observe": 1}, "observe: must be text made of 0s and 1s, in quotes"),
        ({"observe": ""}, "observe: is empty"),
        ({"observe": "1x"}, 'observe: may only contain the characters 0 and 1; got "1x"'),
        ({"observe": "0 1"}, "observe: may only contain the characters 0 and 1"),
        ({"shots": 10}, "shots"),
    ],
)
def test_invalid_parameters_say_what_to_fix(changes, words):
    with pytest.raises(ParamError, match=words):
        validate_params(SPEC, one_axis(**changes))


@pytest.mark.parametrize("missing", ["circuit", "sweep", "observe"])
def test_required_parameters(missing):
    values = one_axis()
    del values[missing]
    with pytest.raises(ParamError, match=missing):
        validate_params(SPEC, values)


def test_the_second_swept_parameter_may_have_at_most_eight_values():
    with pytest.raises(ParamError, match='the second swept parameter, "beta", has 9 values; at most 8 are supported'):
        validate_params(SPEC, two_axes(sweep=[ALPHA, {**BETA, "points": 9}]))
    # the first may have many more: it is the horizontal axis
    params_of(two_axes(sweep=[{**ALPHA, "points": 30}, {**BETA, "points": 8}]))


def test_describing_and_validating_need_no_qiskit():
    proc = run_python("""
        import sys
        for blocked in ("prefect", "qiskit", "qiskit_aer", "qiskit_qasm3_import", "openqasm3"):
            sys.modules[blocked] = None      # makes "import <blocked>" raise ImportError
        from qbitbridge.algorithms import ParamError, get_algorithm, validate_params

        spec = get_algorithm("parameter-sweep")
        assert spec.describe()["params_schema"]["properties"]["circuit"]["maxLength"] == 20000
        text = 'OPENQASM 3.0; include "stdgates.inc"; input float theta; qubit q; bit c; ry(theta) q; c = measure q;'
        values = {"circuit": text, "sweep": [{"name": "theta", "start": 0, "stop": 1, "points": 3}], "observe": "1"}
        params = validate_params(spec, values)

        # a foreign include is refused on the text alone: nothing that could parse it can be imported here
        try:
            validate_params(spec, {**values, "circuit": text + ' include "/etc/hostname";'})
        except ParamError as error:
            assert "stdgates.inc" in str(error) and "hostname" not in str(error), error
        else:
            raise AssertionError("a foreign include was accepted")

        # and so is a text that says it is not OpenQASM 3
        try:
            validate_params(spec, {**values, "circuit": text.replace("OPENQASM 3.0;", "OPENQASM 2.0;")})
        except ParamError as error:
            assert "the circuit says it is OpenQASM 2.0" in str(error), error
        else:
            raise AssertionError("an OpenQASM 2 text was accepted")

        # the plan has to read the circuit. Another process does that, so not even now is Qiskit needed here
        try:
            plan = spec.plan(params)
        except ImportError as error:  # the importer is not installed for that other process either
            assert "qiskit-qasm3-import" in str(error), error
        else:
            assert (plan.num_qubits, plan.num_circuits) == (1, 3), plan
        print("ok")
        """)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().endswith("ok")


# --- a circuit against the sweep asked of it ---------------------------------------------------------


def test_a_circuit_that_fits_its_sweep_passes(handmade):
    sweep.check_circuit(facts_of(handmade_ry()), params_of(one_axis()))
    sweep.check_circuit(facts_of(handmade_two()), params_of(two_axes()))
    sweep.check_circuit(facts_of(handmade_two()), params_of(two_axes(sweep=[ALPHA], fixed={"beta": 0.25})))
    assert sweep.load_circuit(params_of(two_axes())).num_qubits == 2


@pytest.mark.parametrize(
    "values, words",
    [
        (
            one_axis(sweep=[{**THETA, "name": "phi"}]),
            'the circuit has no input parameter named "phi": its input parameters are: "theta"',
        ),
        (
            one_axis(fixed={"zeta": 1.0, "eta": 2.0}),
            'the circuit has no input parameter named "eta", "zeta": its input parameters are: "theta"',
        ),
        (
            two_axes(sweep=[{**ALPHA, "name": "gamma"}, BETA], fixed={"delta": 0.0}),
            'no input parameter named "gamma", "delta": its input parameters are: "alpha", "beta"',
        ),
        (
            two_axes(sweep=[ALPHA]),
            'the circuit\'s input parameter "beta" is neither swept nor fixed; sweep it, or give it a value in "fixed"',
        ),
        (
            two_axes(sweep=[{**THETA, "name": "gamma"}], fixed={}),
            'no input parameter named "gamma"',
        ),
        (
            one_axis(observe="01"),
            'observe "01" has 2 characters but the circuit has 1 classical bit; give one character',
        ),
        (two_axes(observe="1"), 'observe "1" has 1 characters but the circuit has 2 classical bits'),
        (two_axes(observe="0101"), 'observe "0101" has 4 characters but the circuit has 2 classical bits'),
    ],
)
def test_a_circuit_that_does_not_fit_its_sweep_is_refused_by_name(handmade, values, words):
    params = params_of(values)
    with pytest.raises(ParamError, match=words):
        sweep.load_circuit(params)
    with pytest.raises(ParamError, match=words):
        SPEC.plan(params)


def test_every_input_parameter_left_unset_is_named():
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter

    circuit = QuantumCircuit(1, 1)
    for name in ("theta", "lam", "beta"):
        circuit.rx(Parameter(name), 0)
    circuit.measure(0, 0)
    with pytest.raises(ParamError, match='input parameters "beta", "lam" are neither swept nor fixed; sweep them'):
        sweep.check_circuit(facts_of(circuit), params_of(one_axis()))


def test_a_circuit_without_input_parameters_or_without_a_measurement_is_refused():
    from qiskit import QuantumCircuit

    plain = QuantumCircuit(1, 1)
    plain.h(0)
    plain.measure(0, 0)
    with pytest.raises(ParamError, match='no input parameter named "theta": it declares none. Declare one with'):
        sweep.check_circuit(facts_of(plain), params_of(one_axis()))

    unmeasured = handmade_ry()
    del unmeasured.data[-1]
    with pytest.raises(ParamError, match="the circuit measures nothing; measure at least one qubit"):
        sweep.check_circuit(facts_of(unmeasured), params_of(one_axis()))


def test_a_measurement_inside_a_branch_counts_as_a_measurement():
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter

    circuit = QuantumCircuit(1, 2)
    circuit.ry(Parameter("theta"), 0)
    with circuit.if_test((circuit.clbits[0], 1)):
        circuit.measure(0, 1)
    sweep.check_circuit(facts_of(circuit), params_of(one_axis(observe="00")))


@needs_importer
@pytest.mark.parametrize(
    "changes, words",
    [
        ({"sweep": [{**THETA, "name": "phi"}]}, 'no input parameter named "phi": its input parameters are: "theta"'),
        ({"fixed": {"phi": 0.5}}, 'no input parameter named "phi"'),
        (
            {"circuit": RY.replace("input float theta;", "input float theta;\ninput float phi;")},
            'input parameter "phi" is neither swept nor fixed',
        ),
        ({"circuit": RY.replace("c[0] = measure q[0];\n", "")}, "the circuit measures nothing"),
        ({"circuit": HEADER + "qubit[1] q;\nbit[1] c;\nh q[0];\nc[0] = measure q[0];\n"}, "it declares none"),
        ({"observe": "11"}, 'observe "11" has 2 characters but the circuit has 1 classical bit'),
    ],
)
def test_a_text_that_does_not_fit_its_sweep_is_refused_by_the_plan(changes, words):
    with pytest.raises(ParamError, match=words):
        SPEC.plan(params_of(one_axis(**changes)))


# --- the plan --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "values, expected",
    [
        (one_axis(), RunPlan(1, 9, 0)),
        (one_axis(sweep=[{**THETA, "points": 256}]), RunPlan(1, 256, 0)),
        (two_axes(), RunPlan(2, 6, 0)),
        (two_axes(sweep=[{**ALPHA, "points": 32}, {**BETA, "points": 8}]), RunPlan(2, 256, 0)),
        (two_axes(sweep=[BETA], fixed={"alpha": 1.0}), RunPlan(2, 2, 0)),
    ],
)
def test_plan_reads_the_width_and_multiplies_the_points_without_binding_anything(
    monkeypatch, handmade, values, expected
):
    def forbidden(*args, **kwargs):
        raise AssertionError("plan() must not build the grid or bind a circuit")

    params = params_of(values)
    for name in ("grid_points", "read_bound", "axis_values"):
        monkeypatch.setattr(sweep, name, forbidden)
    planned = SPEC.plan(params)
    assert planned == expected
    check_plan(planned, SPEC.limits)
    monkeypatch.undo()
    assert planned.num_circuits == len(sweep.grid_points(params.sweep))


@needs_importer
def test_plan_of_a_text():
    assert SPEC.plan(params_of(one_axis())) == RunPlan(num_qubits=1, num_circuits=9, iterations=0)
    assert SPEC.plan(params_of(two_axes())) == RunPlan(num_qubits=2, num_circuits=6, iterations=0)
    wide = HEADER + "input float theta;\nqubit[7] q;\nqubit spare;\nbit[1] c;\nry(theta) q[3];\nc[0] = measure q[3];\n"
    assert SPEC.plan(params_of(one_axis(circuit=wide))).num_qubits == 8


def test_a_grid_over_the_circuit_limit_is_refused_by_the_plan_check(handmade):
    long = params_of(one_axis(sweep=[{**THETA, "points": 257}]))
    with pytest.raises(LimitExceeded, match="257 circuits; the limit is 256"):
        check_plan(SPEC.plan(long), SPEC.limits)
    square = params_of(two_axes(sweep=[{**ALPHA, "points": 33}, {**BETA, "points": 8}]))
    with pytest.raises(LimitExceeded, match="264 circuits; the limit is 256"):
        check_plan(SPEC.plan(square), SPEC.limits)
    check_plan(SPEC.plan(params_of(two_axes(sweep=[{**ALPHA, "points": 32}, {**BETA, "points": 8}]))), SPEC.limits)


def test_a_circuit_wider_than_the_limit_is_refused_by_the_plan_check(monkeypatch):
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter

    def wide(source):
        circuit = QuantumCircuit(21, 1)
        circuit.ry(Parameter("theta"), 20)
        circuit.measure(20, 0)
        return circuit

    read_by_hand(monkeypatch, wide)
    with pytest.raises(LimitExceeded, match="needs 21 qubits; the limit is 20"):
        check_plan(SPEC.plan(params_of(one_axis())), SPEC.limits)


# --- the grid --------------------------------------------------------------------------------------


def test_axis_values_are_evenly_spaced_and_end_exactly_on_stop():
    axis = params_of(one_axis()).sweep[0]
    values = sweep.axis_values(axis)
    assert values == pytest.approx([index * math.pi / 8 for index in range(9)])
    assert values[0] == 0.0 and values[-1] == math.pi

    def axis_of(start, stop, points):
        return sweep.SweepAxis(name="theta", start=start, stop=stop, points=points)

    assert sweep.axis_values(axis_of(0.1, 0.7, 2)) == [0.1, 0.7]
    assert sweep.axis_values(axis_of(1.0, -1.0, 5)) == [1.0, 0.5, 0.0, -0.5, -1.0]
    assert sweep.axis_values(axis_of(0.0, 0.3, 4))[-1] == 0.3
    assert all(isinstance(value, float) for value in sweep.axis_values(axis_of(0, 3, 4)))


def test_grid_of_one_parameter():
    assert sweep.grid_points(params_of(one_axis(sweep=[{**THETA, "stop": 1.0, "points": 3}])).sweep) == [
        (0.0,),
        (0.5,),
        (1.0,),
    ]


def test_the_inner_point_is_away_from_the_ends_of_every_range():
    def inner(*points):
        axes = [sweep.SweepAxis(name=f"p{n}", start=0, stop=1, points=count) for n, count in enumerate(points)]
        return sweep.grid_points(axes)[sweep._inner_point(axes)]

    for points in range(3, 40):
        assert 0 < inner(points)[0] < 1
        assert all(0 < value < 1 for value in inner(points, 3)) and all(0 < value < 1 for value in inner(3, points))
    assert inner(2) == (1.0,) and inner(2, 3) == (1.0, 0.5)  # two values are both ends


def test_grid_of_two_parameters_has_the_first_outermost():
    first = {"name": "alpha", "start": 0.0, "stop": 2.0, "points": 3}
    second = {"name": "beta", "start": 10.0, "stop": 11.0, "points": 2}
    points = sweep.grid_points(params_of(two_axes(sweep=[first, second])).sweep)
    assert points == [(0.0, 10.0), (0.0, 11.0), (1.0, 10.0), (1.0, 11.0), (2.0, 10.0), (2.0, 11.0)]
    # swapping the parameters swaps the roles: now beta is outermost
    swapped = sweep.grid_points(params_of(two_axes(sweep=[second, first])).sweep)
    assert swapped == [(10.0, 0.0), (10.0, 1.0), (10.0, 2.0), (11.0, 0.0), (11.0, 1.0), (11.0, 2.0)]


# --- the analysis ----------------------------------------------------------------------------------


def test_outcome_probability():
    counts = {"01": 60, "10": 25, "00": 15}
    assert sweep.outcome_probability(counts, "01") == (0.6, 100)
    assert sweep.outcome_probability(counts, "10") == (0.25, 100)
    assert sweep.outcome_probability(counts, "11") == (0.0, 100)
    assert sweep.outcome_probability({}, "11") == (0.0, 0)


def test_outcome_probability_ignores_the_spaces_between_registers():
    assert sweep.outcome_probability({"1 01": 30, "0 01": 70}, "101") == (0.3, 100)
    assert sweep.outcome_probability({"1 0 1": 30, "001": 70}, "001") == (0.7, 100)


def test_outcome_probability_refuses_outcomes_of_another_length():
    with pytest.raises(ValueError, match='the outcome "10" was measured, which has 2 bits'):
        sweep.outcome_probability({"10": 5}, "101")


def test_collect_for_one_parameter():
    axis = params_of(one_axis(sweep=[{**THETA, "stop": 1.0, "points": 3}])).sweep
    collected = sweep.collect_counts(axis, "1", [{"0": 100}, {"0": 75, "1": 25}, {"1": 50}])
    assert collected["names"] == ["theta"]
    assert collected["points"] == [(0.0,), (0.5,), (1.0,)]
    assert collected["probabilities"] == [0.0, 0.25, 1.0]
    assert collected["shots"] == [100, 100, 50]
    assert collected["x"] == [0.0, 0.5, 1.0]
    assert collected["series"] == [("measured", [0.0, 0.25, 1.0])]
    assert collected["rows"] == [[0.0, 0.0, 100], [0.5, 0.25, 100], [1.0, 1.0, 50]]


def test_collect_for_two_parameters_gives_one_series_per_value_of_the_second():
    first = {"name": "alpha", "start": 0.0, "stop": 2.0, "points": 3}
    second = {"name": "beta", "start": 0.0, "stop": 1.5, "points": 2}
    axes = params_of(two_axes(sweep=[first, second])).sweep
    # the grid point (i, j) is given the probability (10 * i + j) / 100, so no two are alike
    counts = [{"01": 10 * i + j, "10": 100 - 10 * i - j} for i in range(3) for j in range(2)]
    collected = sweep.collect_counts(axes, "01", counts)
    assert collected["names"] == ["alpha", "beta"]
    assert collected["x"] == [0.0, 1.0, 2.0]
    assert collected["series"] == [("beta=0", [0.0, 0.1, 0.2]), ("beta=1.5", [0.01, 0.11, 0.21])]
    assert collected["rows"] == [
        [0.0, 0.0, 0.0, 100],
        [0.0, 1.5, 0.01, 100],
        [1.0, 0.0, 0.1, 100],
        [1.0, 1.5, 0.11, 100],
        [2.0, 0.0, 0.2, 100],
        [2.0, 1.5, 0.21, 100],
    ]
    # the other outcome is the rest of every point
    assert sweep.collect_counts(axes, "10", counts)["probabilities"] == pytest.approx(
        [1 - (10 * i + j) / 100 for i in range(3) for j in range(2)]
    )


def test_collect_names_the_series_so_that_close_values_can_be_told_apart():
    second = {"name": "beta", "start": 1.0, "stop": 1.0000002, "points": 3}
    axes = params_of(two_axes(sweep=[ALPHA, second])).sweep
    collected = sweep.collect_counts(axes, "01", [{"01": 1}] * 9)
    assert [name for name, _ in collected["series"]] == ["beta=1", "beta=1.0000001", "beta=1.0000002"]
    third = {"name": "beta", "start": 0.0, "stop": math.pi, "points": 3}
    names = [
        name
        for name, _ in sweep.collect_counts(params_of(two_axes(sweep=[ALPHA, third])).sweep, "01", [{}] * 9)["series"]
    ]
    assert names == ["beta=0", "beta=1.5708", "beta=3.14159"]


def test_collect_needs_one_counts_per_grid_point():
    axes = params_of(two_axes()).sweep
    with pytest.raises(ValueError, match="6 grid points but 5 counts"):
        sweep.collect_counts(axes, "01", [{"01": 1}] * 5)


# --- a whole run, with the stand-in engine -----------------------------------------------------------


def test_run_binds_every_point_runs_them_and_collects_the_curve(handmade, recorder):
    ctx = FlowContext(backend=BackendSpec(), shots=1000, reporter=recorder)
    with fake_engine(ideal_counts) as engine:
        outputs = SPEC.run(params_of(one_axis()), ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    thetas = [index * math.pi / 8 for index in range(9)]
    assert [circuit.name for circuit in engine.circuits] == [f"sweep-{index}" for index in range(9)]
    assert all(len(circuit.parameters) == 0 for circuit in engine.circuits)
    assert [angles_of(circuit)[0] for circuit in engine.circuits] == pytest.approx(thetas)

    curve = outputs["curve"]
    assert (curve["x_label"], curve["y_label"]) == ("theta", 'Probability of "1"')
    (series,) = curve["series"]
    assert series["name"] == "measured" and series["x"] == pytest.approx(thetas)
    assert series["y"] == pytest.approx([math.sin(theta / 2) ** 2 for theta in thetas], abs=1 / 1000)
    assert series["y"][0] == 0.0 and series["y"][-1] == 1.0

    table = outputs["table"]
    assert table["columns"] == ["theta", "probability", "shots"]
    assert len(table["rows"]) == 9
    assert [row[0] for row in table["rows"]] == series["x"]
    assert [row[1] for row in table["rows"]] == series["y"]
    assert [row[2] for row in table["rows"]] == [1000] * 9

    # the circuit of the result is the first grid point as it was run, with its value in place
    assert outputs["circuit"]["num_qubits"] == 1 and outputs["circuit"]["depth"] == 2
    assert outputs["circuit"] == circuit_value(engine.circuits[0])
    assert angles_of(engine.circuits[0]) == [0.0]

    assert recorder.steps == [
        (1, "parse", "classical", "completed"),
        (2, "bind", "classical", "completed"),
        (3, "run", "circuits", "completed"),
        (4, "collect", "classical", "completed"),
    ]
    finished = {event[1]: event[3] for event in recorder.named("step_finished")}
    assert finished[1] == {"num_qubits": 1, "num_clbits": 1, "parameters": ["theta"]}
    assert finished[2] == {"swept": ["theta"], "circuits": 9, "depth": 2}
    assert finished[3] == {"circuits_total": 9, "circuits_done": 9}
    assert finished[4] == {"lowest_probability": 0.0, "highest_probability": 1.0}
    assert ctx.usage["circuits"] == 9 and ctx.usage["shots"] == 9000


@pytest.mark.parametrize("observe", ["01", "10", "11"])
def test_run_with_two_parameters_gives_a_series_per_value_of_the_second(handmade, recorder, observe):
    ctx = FlowContext(backend=BackendSpec(), shots=1000, reporter=recorder)
    with fake_engine(ideal_counts) as engine:
        outputs = SPEC.run(params_of(two_axes(observe=observe)), ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    alphas, betas = [0.0, math.pi / 2, math.pi], [0.0, math.pi / 2]
    # the first parameter is outermost, and each goes to its own qubit
    assert flat(angles_of(circuit) for circuit in engine.circuits) == pytest.approx(
        flat([alpha, beta] for alpha in alphas for beta in betas)
    )

    curve = outputs["curve"]
    assert (curve["x_label"], curve["y_label"]) == ("alpha", f'Probability of "{observe}"')
    assert [series["name"] for series in curve["series"]] == ["beta=0", "beta=1.5708"]
    for series, beta in zip(curve["series"], betas):
        assert series["x"] == pytest.approx(alphas)
        assert series["y"] == pytest.approx([ideal_two(alpha, beta)[observe] for alpha in alphas], abs=1 / 1000)

    table = outputs["table"]
    assert table["columns"] == ["alpha", "beta", "probability", "shots"]
    assert flat(row[:2] for row in table["rows"]) == pytest.approx(
        flat([alpha, beta] for alpha in alphas for beta in betas)
    )
    for alpha, beta, probability, shots in table["rows"]:
        assert probability == pytest.approx(ideal_two(alpha, beta)[observe], abs=1 / 1000) and shots == 1000
    # alpha = pi and beta = 0 flips qubit 0 alone: the outcome is "01", with qubit 0 on the right
    at_corner = table["rows"][4]
    assert at_corner[:2] == pytest.approx([math.pi, 0.0])
    assert at_corner[2] == {"01": 1.0, "10": 0.0, "11": 0.0}[observe]
    assert ctx.usage["circuits"] == 6 and [step[1] for step in recorder.steps] == ["parse", "bind", "run", "collect"]


def test_run_gives_the_parameters_that_are_not_swept_their_fixed_values(handmade):
    ctx = FlowContext(backend=BackendSpec(), shots=100)
    with fake_engine(ideal_counts) as engine:
        outputs = SPEC.run(params_of(two_axes(sweep=[BETA], fixed={"alpha": math.pi}, observe="01")), ctx)
    assert flat(angles_of(circuit) for circuit in engine.circuits) == pytest.approx(
        [math.pi, 0.0, math.pi, math.pi / 2]
    )
    assert outputs["curve"]["x_label"] == "beta"
    assert outputs["curve"]["series"][0]["y"] == pytest.approx([1.0, 0.5])
    assert outputs["table"]["columns"] == ["beta", "probability", "shots"]


@needs_importer
def test_run_of_a_text(recorder):
    ctx = FlowContext(backend=BackendSpec(), shots=500, reporter=recorder)
    with fake_engine(ideal_counts) as engine:
        outputs = SPEC.run(params_of(two_axes(observe="10")), ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    assert [circuit.name for circuit in engine.circuits] == [f"sweep-{index}" for index in range(6)]
    assert all(len(circuit.parameters) == 0 for circuit in engine.circuits)
    assert all((circuit.num_qubits, circuit.num_clbits) == (2, 2) for circuit in engine.circuits)
    assert [series["name"] for series in outputs["curve"]["series"]] == ["beta=0", "beta=1.5708"]
    assert outputs["curve"]["series"][0]["y"] == [0.0, 0.0, 0.0]
    assert outputs["curve"]["series"][1]["y"] == pytest.approx([0.5, 0.25, 0.0], abs=1 / 500)
    assert len(outputs["table"]["rows"]) == 6
    assert outputs["circuit"] == circuit_value(engine.circuits[0]) and angles_of(engine.circuits[0]) == [0.0, 0.0]
    assert [step[3] for step in recorder.steps] == ["completed"] * 4
    finished = {event[1]: event[3] for event in recorder.named("step_finished")}
    assert finished[1] == {"num_qubits": 2, "num_clbits": 2, "parameters": ["alpha", "beta"]}


def test_a_point_that_cannot_be_worked_out_fails_the_run_before_any_circuit_runs(monkeypatch, recorder):
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter

    def reciprocal(source):
        circuit = QuantumCircuit(1, 1)
        circuit.rx(1 / Parameter("theta"), 0)
        circuit.measure(0, 0)
        return circuit

    read_by_hand(monkeypatch, reciprocal)
    ctx = FlowContext(backend=BackendSpec(), shots=10, reporter=recorder)
    with fake_engine() as engine:
        with pytest.raises(ParamError, match="the circuit cannot be worked out at theta=0"):
            SPEC.run(params_of(one_axis()), ctx)
    assert engine.calls == []
    assert recorder.steps == [(1, "parse", "classical", "completed"), (2, "bind", "classical", "failed")]


def test_outcomes_of_the_wrong_length_fail_the_run_and_are_not_counted_as_zero(handmade, recorder):
    ctx = FlowContext(backend=BackendSpec(), shots=10, reporter=recorder)
    with fake_engine({"01": 10}):
        with pytest.raises(ValueError, match='the outcome "01" was measured, which has 2 bits'):
            SPEC.run(params_of(one_axis()), ctx)
    assert recorder.steps[-1] == (4, "collect", "classical", "failed")


def test_run_algorithm_runs_the_grid_in_parallel(prefect_harness, handmade, recorder):
    import time
    import threading

    from qbitbridge.algorithms.runner import run_algorithm

    together = threading.Barrier(3, timeout=5)

    def counts(circuit, shots, seed):
        together.wait()  # passes only while three circuits are being run at the same time
        time.sleep(0.02)
        return ideal_counts(circuit, shots, seed)

    ctx = FlowContext(backend=BackendSpec(seed=60), shots=400, reporter=recorder)
    with fake_engine(counts) as engine:
        outputs = run_algorithm("parameter-sweep", two_axes(), ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    assert list(outputs) == ["curve", "table", "circuit"]
    assert sorted(circuit.name for circuit in engine.circuits) == [f"sweep-{index}" for index in range(6)]
    assert 3 <= engine.max_in_flight <= SPEC.limits.max_parallel
    # each circuit got its own seed, whatever order the batches ran in
    assert sorted(seed for call in engine.calls for seed in call.seeds) == [60, 61, 62, 63, 64, 65]
    # the counts come back in the order of the grid, whatever order they were run in
    for alpha, beta, probability, shots in outputs["table"]["rows"]:
        assert probability == pytest.approx(ideal_two(alpha, beta)["01"], abs=1 / 400) and shots == 400
    assert recorder.outputs == outputs
    assert [step[1] for step in recorder.steps] == ["parse", "bind", "run", "collect"]


FOLDED = (
    'OPENQASM 3.0;\ninclude "stdgates.inc";\ninput float theta;\nqubit[3] q;\nbit[1] c;\nry(theta) q[0];\n'
    + "cx q[0], q[2];\n" * 6
    + "h q[1];\nh q[1];\nx q[1];\nx q[1];\n"
    + "sx q[1];\n" * 30
    + "c[0] = measure q[0];\n"
)


@needs_importer
def test_the_circuit_of_the_user_runs_gate_for_gate(prefect_harness):
    """Pairs that undo each other and long repetitions are what someone writes to see the noise of a device."""
    import cloudpickle

    from qbitbridge.algorithms.runner import run_algorithm

    line = ((0, 1), (1, 0), (1, 2), (2, 1))
    target = {"basis_gates": ("rz", "ry", "sx", "x", "cx"), "coupling_map": line}
    for spec, extra_cx in [(BackendSpec(seed=1), 0), (BackendSpec(seed=1, **target), None)]:
        ctx = FlowContext(backend=spec, shots=100)
        with fake_engine({"0": 100}) as engine:
            run_algorithm("parameter-sweep", one_axis(circuit=FOLDED, sweep=[{**THETA, "points": 3}]), ctx)
        assert len(engine.circuits) == 3
        for circuit in engine.circuits:
            counted = circuit.count_ops()
            assert counted["x"] == 2 and counted["ry"] == 1
            assert counted["sx"] + counted.get("h", 0) == 32
            swapped = counted["cx"] - 6
            assert swapped == extra_cx if extra_cx is not None else swapped >= 0 and swapped % 3 == 0
            # the mark is on what the engine gets, so it came through the reader and the binding
            assert circuit.metadata["preserve_gates"] is True
            # and it goes to a worker with the circuit
            assert cloudpickle.loads(cloudpickle.dumps(circuit)).metadata["preserve_gates"] is True


@needs_importer
def test_a_prepare_hook_is_given_circuits_marked_to_keep_their_gates():
    seen = []

    def hook(circuit, shots):
        seen.append((circuit.name, circuit.metadata.get("preserve_gates")))
        return circuit, None

    ctx = FlowContext(backend=BackendSpec(prepare=hook), shots=100)
    with fake_engine({"0": 100}):
        SPEC.run(params_of(one_axis(circuit=FOLDED, sweep=[{**THETA, "points": 3}])), ctx)
    # the check before the first circuit runs, then the circuits themselves
    assert len(seen) == 4 and all(mark is True for _, mark in seen)


@needs_importer
def test_run_algorithm_of_a_text(prefect_harness, recorder):
    from qbitbridge.algorithms.runner import run_algorithm

    ctx = FlowContext(backend=BackendSpec(seed=7), shots=200, reporter=recorder)
    with fake_engine(ideal_counts) as engine:
        outputs = run_algorithm("parameter-sweep", one_axis(sweep=[{**THETA, "points": 5}]), ctx)
    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    assert outputs["curve"]["series"][0]["y"] == pytest.approx([0.0, 0.145, 0.5, 0.855, 1.0], abs=1 / 200)
    assert len(engine.circuits) == 5 and recorder.outputs == outputs

    with fake_engine() as engine:
        for changes, words in [
            ({"circuit": RY + 'include "/etc/hostname";\n'}, 'the only file a circuit may include is "stdgates.inc"'),
            ({"circuit": RY + "foo q[0];\n"}, "the circuit is not valid OpenQASM 3: "),
            ({"circuit": RY.replace("OPENQASM 3.0;", "OPENQASM 2.0;")}, "the circuit says it is OpenQASM 2.0"),
            ({"sweep": [{**THETA, "name": "phi"}]}, 'no input parameter named "phi"'),
            ({"observe": "10"}, "has 2 characters but the circuit has 1 classical bit"),
        ]:
            with pytest.raises(ParamError, match=words):
                run_algorithm("parameter-sweep", one_axis(**changes), FlowContext(backend=BackendSpec(), shots=10))
    assert engine.calls == []


def test_effective_limits_are_checked_before_anything_is_bound_or_run(handmade, recorder):
    from qbitbridge.algorithms.runner import run_algorithm

    small = dataclasses.replace(SPEC.limits, max_qubits=1, max_circuits=8)
    ctx = FlowContext(backend=BackendSpec(), shots=10, reporter=recorder, limits=small)
    with fake_engine() as engine:
        with pytest.raises(LimitExceeded, match="9 circuits; the limit is 8"):
            run_algorithm("parameter-sweep", one_axis(), ctx)
        with pytest.raises(LimitExceeded, match="needs 2 qubits; the limit is 1"):
            run_algorithm("parameter-sweep", two_axes(), ctx)
    assert engine.calls == [] and recorder.events == []


@needs_importer
def test_the_command_line_runs_a_sweep_from_a_parameter_file(prefect_harness, tmp_path, capsys):
    from qbitbridge.algorithms import __main__ as cli

    params = tmp_path / "sweep.json"
    params.write_text(json.dumps(one_axis(sweep=[{**THETA, "points": 3}])))
    with fake_engine(ideal_counts):
        status = cli.main(["run", "parameter-sweep", "--params", f"@{params}", "--shots", "100"])
    captured = capsys.readouterr()
    assert status == 0, captured.err
    result = json.loads(captured.out)
    assert_outputs_have_their_declared_shapes(SPEC, result["outputs"])
    assert result["outputs"]["curve"]["series"][0]["y"] == [0.0, 0.5, 1.0]
    assert result["usage"]["circuits"] == 3 and result["usage"]["shots"] == 300
    for words in ("step 1 [parse]", "step 2 [bind]", "step 3 [run]", "step 4 [collect]"):
        assert words in captured.err

    # a circuit the template refuses is a mistake in the parameters: status 2, a message, nothing run
    params.write_text(json.dumps(one_axis(circuit=RY + 'include "/etc/hostname";\n')))
    with fake_engine() as engine:
        assert cli.main(["run", "parameter-sweep", "--params", f"@{params}"]) == 2
    captured = capsys.readouterr()
    assert 'the only file a circuit may include is "stdgates.inc"' in captured.err and captured.out == ""
    assert engine.calls == []


def test_the_example_in_the_documentation_is_one_the_template_accepts():
    page = (pathlib.Path(__file__).parent.parent / "docs" / "algorithms.rst").read_text()
    example = page[page.index(".. code-block:: json") :]
    values = json.loads(example[example.index("{") : example.index(".. code-block:: bash")])
    params = params_of(values)
    assert [axis.name for axis in params.sweep] == ["theta"] and params.fixed == {"phi": 0.5}
    if importlib.util.find_spec("qiskit_qasm3_import") is not None:
        planned = SPEC.plan(params)
        assert planned == RunPlan(num_qubits=2, num_circuits=9, iterations=0)
        check_plan(planned, SPEC.limits)


# --- on a real engine (cluster only) ---------------------------------------------------------------

SIM_SHOTS = 4000


def sampling_tolerance(expected: float, shots: int) -> float:
    """How far a measured fraction may be from the ideal probability ``expected`` after ``shots`` shots.

    Five standard errors of a binomial fraction, ``sqrt(p * (1 - p) / shots)``, which for 4000 shots is
    at most 0.040 (at ``p`` = 1/2). The two shots added on top matter where the outcome is certain and
    the standard error is zero: rounding in a simulation's arithmetic may still put a shot elsewhere.
    """
    return 5 * math.sqrt(expected * (1 - expected) / shots) + 2 / shots


# a gate of the user with two angles, which are not declared in alphabetical order; only the first one shows
OWN_GATE = (
    HEADER
    + "input float theta;\ngate my(z, a) t { ry(z) t; rz(a) t; }\nqubit[1] q;\nbit[1] c;\n"
    + "my(theta, 0) q[0];\nc[0] = measure q[0];\n"
)
HALF_TURNS = {"name": "theta", "start": 0.0, "stop": math.pi, "points": 3}


@needs_importer
@pytest.mark.parametrize("target", [{}, {"basis_gates": ("rz", "ry", "sx", "cx")}])
def test_a_gate_of_the_user_gets_its_angles_in_the_order_they_are_declared(prefect_harness, target):
    """What the engine is given, after the text has been read and bound in the process that reads texts."""
    from qbitbridge.algorithms.runner import run_algorithm

    ctx = FlowContext(backend=BackendSpec(seed=1, **target), shots=100)
    with fake_engine({"0": 100}) as engine:
        run_algorithm("parameter-sweep", {"circuit": OWN_GATE, "sweep": [HALF_TURNS], "observe": "1"}, ctx)
    ran = {circuit.name: circuit for circuit in engine.circuits}  # they may run in any order
    assert sorted(ran) == ["sweep-0", "sweep-1", "sweep-2"]
    for index, theta in enumerate((0.0, math.pi / 2, math.pi)):
        circuit = ran[f"sweep-{index}"]
        gates = circuit if target else circuit.data[0].operation.definition
        rotations = [(one.operation.name, float(one.operation.params[0])) for one in gates.data if one.operation.params]
        assert rotations == [("ry", pytest.approx(theta)), ("rz", 0.0)]


@pytest.mark.sim
def test_ideal_simulation_of_a_rotation_follows_sine_squared_at_every_point(prefect_harness, sim_spec, recorder):
    from qbitbridge.algorithms.runner import run_algorithm

    ctx = FlowContext(backend=dataclasses.replace(sim_spec, seed=29), shots=SIM_SHOTS, reporter=recorder)
    outputs = run_algorithm("parameter-sweep", one_axis(), ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    (series,) = outputs["curve"]["series"]
    assert series["name"] == "measured"
    assert series["x"] == pytest.approx([index * math.pi / 8 for index in range(9)])
    for theta, got in zip(series["x"], series["y"]):
        expected = math.sin(theta / 2) ** 2
        tolerance = sampling_tolerance(expected, SIM_SHOTS)
        assert (
            abs(got - expected) <= tolerance
        ), f"theta={theta:.4f}: {got:.4f}, ideal {expected:.4f} +- {tolerance:.4f}"
    table = outputs["table"]
    assert table["columns"] == ["theta", "probability", "shots"]
    assert [row[1] for row in table["rows"]] == series["y"]
    assert [row[2] for row in table["rows"]] == [SIM_SHOTS] * 9
    assert [step[3] for step in recorder.steps] == ["completed"] * 4
    assert ctx.usage["circuits"] == 9 and ctx.usage["shots"] == 9 * SIM_SHOTS and ctx.usage["engine_seconds"] > 0
    assert ctx.engine_info["id"] == sim_spec.engine and ctx.engine_info["device"] == sim_spec.device


@pytest.mark.sim
@pytest.mark.parametrize("observe", ["01", "10"])
def test_two_parameters_on_a_real_engine_tell_the_two_qubits_apart(prefect_harness, sim_spec, observe):
    from qbitbridge.algorithms.runner import run_algorithm

    ctx = FlowContext(backend=dataclasses.replace(sim_spec, seed=31), shots=SIM_SHOTS)
    outputs = run_algorithm("parameter-sweep", two_axes(observe=observe), ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    alphas, betas = [0.0, math.pi / 2, math.pi], [0.0, math.pi / 2]
    curve = outputs["curve"]
    # one series per value of the second parameter, one row per grid point
    assert [series["name"] for series in curve["series"]] == ["beta=0", "beta=1.5708"]
    assert all(series["x"] == pytest.approx(alphas) for series in curve["series"])
    table = outputs["table"]
    assert table["columns"] == ["alpha", "beta", "probability", "shots"]
    assert flat(row[:2] for row in table["rows"]) == pytest.approx(
        flat([alpha, beta] for alpha in alphas for beta in betas)
    )

    # "01" is qubit 0 flipped and qubit 1 not: sin(alpha/2)**2 * cos(beta/2)**2. "10" is the other way round.
    for alpha, beta, probability, shots in table["rows"]:
        expected = ideal_two(alpha, beta)[observe]
        tolerance = sampling_tolerance(expected, SIM_SHOTS)
        assert abs(probability - expected) <= tolerance, f"alpha={alpha:.4f}, beta={beta:.4f}: {probability:.4f}"
        assert shots == SIM_SHOTS
    for index, series in enumerate(curve["series"]):
        assert series["y"] == [row[2] for row in table["rows"][index::2]]
    # the point that a swapped bit order gets wrong with certainty: alpha = pi, beta = 0 gives "01" every time
    corner = table["rows"][4][2]
    assert corner == pytest.approx(1.0 if observe == "01" else 0.0, abs=2 / SIM_SHOTS)
    assert ctx.usage["circuits"] == 6


@pytest.mark.sim
def test_a_gate_of_the_user_with_two_angles_on_a_real_engine(prefect_harness, sim_spec):
    from qbitbridge.algorithms.runner import run_algorithm

    ctx = FlowContext(backend=dataclasses.replace(sim_spec, seed=43), shots=400)
    outputs = run_algorithm("parameter-sweep", {"circuit": OWN_GATE, "sweep": [HALF_TURNS], "observe": "1"}, ctx)
    (series,) = outputs["curve"]["series"]
    # with the two angles swapped all three are 0
    assert series["y"][0] == 0.0 and series["y"][2] == 1.0
    assert abs(series["y"][1] - 0.5) <= sampling_tolerance(0.5, 400)


@pytest.mark.sim
def test_a_gate_of_the_user_with_the_name_of_another_on_a_real_engine(prefect_harness, sim_spec):
    from qbitbridge.algorithms.runner import run_algorithm

    # this rzz turns its second qubit over at theta = pi; the one the engines know leaves "00" as it is
    text = (
        HEADER
        + "input float theta;\ngate rzz(t) a, b { rx(t) b; }\nqubit[2] q;\nbit[2] c;\n"
        + "rzz(theta) q[0], q[1];\nc = measure q;\n"
    )
    ctx = FlowContext(backend=dataclasses.replace(sim_spec, seed=47), shots=400)
    outputs = run_algorithm("parameter-sweep", {"circuit": text, "sweep": [HALF_TURNS], "observe": "10"}, ctx)
    (series,) = outputs["curve"]["series"]
    assert series["y"][0] == 0.0 and series["y"][2] == 1.0


@pytest.mark.sim
def test_a_fixed_parameter_and_an_expression_on_a_real_engine(prefect_harness, sim_spec):
    from qbitbridge.algorithms.runner import run_algorithm

    text = (
        HEADER
        + "input float theta;\ninput float phi;\nqubit[1] q;\nbit[1] c;\n"
        + "rx(2 * theta + phi) q[0];\nc[0] = measure q[0];\n"
    )
    axis = {"name": "theta", "start": 0.0, "stop": math.pi / 2, "points": 5}
    ctx = FlowContext(backend=dataclasses.replace(sim_spec, seed=37), shots=SIM_SHOTS)
    outputs = run_algorithm(
        "parameter-sweep", {"circuit": text, "sweep": [axis], "fixed": {"phi": math.pi / 4}, "observe": "1"}, ctx
    )
    (series,) = outputs["curve"]["series"]
    for theta, got in zip(series["x"], series["y"]):
        expected = math.sin((2 * theta + math.pi / 4) / 2) ** 2
        assert abs(got - expected) <= sampling_tolerance(expected, SIM_SHOTS), f"theta={theta:.4f}: {got:.4f}"


@pytest.mark.sim
def test_single_bits_next_to_a_register_are_read_in_the_order_they_are_declared(prefect_harness, sim_spec):
    from qbitbridge.algorithms.runner import run_algorithm

    # bits a[0], a[1] and b are classical bits 0, 1 and 2. Qubit 2 is always flipped into b, qubit 1 is
    # never flipped, and qubit 0 is flipped into a[0] when theta is pi: "100" at theta = 0, "101" at pi.
    text = (
        HEADER
        + "input float theta;\nqubit[3] q;\nbit[2] a;\nbit b;\nry(theta) q[0];\nx q[2];\n"
        + "a[0] = measure q[0];\na[1] = measure q[1];\nb = measure q[2];\n"
    )
    axis = {"name": "theta", "start": 0.0, "stop": math.pi, "points": 2}
    for observe, expected in [("100", [1.0, 0.0]), ("101", [0.0, 1.0]), ("001", [0.0, 0.0])]:
        ctx = FlowContext(backend=dataclasses.replace(sim_spec, seed=41), shots=400)
        outputs = run_algorithm("parameter-sweep", {"circuit": text, "sweep": [axis], "observe": observe}, ctx)
        assert outputs["curve"]["series"][0]["y"] == pytest.approx(expected, abs=2 / 400), observe
        assert [row[2] for row in outputs["table"]["rows"]] == [400, 400]
