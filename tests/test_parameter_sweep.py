"""The parameter sweep template.

The checks on the circuit text, the grid, the binding, the analysis and the flow of a run are tested
here with the stand-in engine. The tests marked ``sim`` run the circuits on a real engine and belong
on a cluster.

Reading OpenQASM 3 needs the ``qiskit_qasm3_import`` package. The tests that read a text are skipped
without it; the others get their circuits built by hand, so the rest of the template is tested either
way. The ``sim`` tests are not skipped: where they run, the package has to be there.

Where a message is looked at, it is the part the template writes. What the parser, the importer or
Qiskit say in their own words is theirs to change, and no test here depends on it.
"""

import re
import sys
import json
import math
import pickle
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


@pytest.fixture
def handmade(monkeypatch):
    """Make the template 'read' hand-built circuits, so that a test needs no OpenQASM 3 importer."""
    built = {RY: handmade_ry, TWO: handmade_two}
    monkeypatch.setattr(sweep, "parse_circuit", lambda source: built[source]())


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
    assert (SPEC.id, SPEC.version, SPEC.category) == ("parameter-sweep", "1.0.0", "sweep")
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


# --- the includes of a circuit text ------------------------------------------------------------------


@pytest.mark.parametrize(
    "statement",
    [
        'include "qelib1.inc";',  # a foreign file
        'include "/etc/hostname";',  # an absolute path
        "include '/etc/hostname';",
        'include "../../secrets/key.inc";',
        'include "C:\\\\Users\\\\someone\\\\gates.inc";',
        'include "stdgates.inc.bak";',
        'include "STDGATES.INC";',
        'include\n"/etc/hostname";',  # the path on the next line
        'include /* stdgates.inc */ "/etc/hostname";',  # a comment in between
        'include /* why */ "stdgates.inc";',  # refused too: nothing but white space may come in between
        'include"/etc/hostname";',
        "include stdgates.inc;",
        "// this circuit does not include anything else",  # the word in a comment
        "gate include_me a { x a; }",  # the word in a name
        'defcalgrammar "openpulse"; include "/etc/hostname";',
    ],
)
def test_any_include_but_stdgates_is_refused_on_the_text(statement):
    text = RY + statement + "\n"
    with pytest.raises(ParamError) as caught:
        sweep.refuse_foreign_includes(text)
    message = str(caught.value)
    assert 'the only file a circuit may include is "stdgates.inc"' in message
    assert "line 8 of the circuit" in message
    # the message quotes nothing of the text, so no path can travel in it
    for fragment in ("hostname", "etc", "secrets", "Users", "qelib1", "openpulse"):
        assert fragment not in message
    with pytest.raises(ParamError, match="circuit: line 8 of the circuit"):
        validate_params(SPEC, one_axis(circuit=text))


@pytest.mark.parametrize(
    "text",
    [
        RY,
        RY.replace('include "stdgates.inc";', "include 'stdgates.inc';"),
        RY.replace('include "stdgates.inc";', 'include   "stdgates.inc" ;'),
        RY.replace('include "stdgates.inc";', 'include\n\t"stdgates.inc";'),
        RY.replace('include "stdgates.inc";', 'include"stdgates.inc";'),
        RY.replace('include "stdgates.inc";\n', ""),
        RY + 'include "stdgates.inc";\n',  # twice is a matter for the parser, not for this check
    ],
)
def test_the_stdgates_include_is_let_through(text):
    sweep.refuse_foreign_includes(text)


def test_the_line_of_a_foreign_include_is_counted_in_the_text_as_it_was_given():
    text = '// a\n\ninclude\n   "stdgates.inc";\n\ninclude "other.inc";\n'
    with pytest.raises(ParamError, match="line 6 of the circuit"):
        sweep.refuse_foreign_includes(text)
    # an allowed include does not hide another one on the same line
    with pytest.raises(ParamError, match="line 1 of the circuit"):
        sweep.refuse_foreign_includes('include "stdgates.inc"; include "/etc/hostname";')
    # and taking it out leaves a gap: what stood on either side of it is not read as one word
    sweep.refuse_foreign_includes('inclu include "stdgates.inc" de q;')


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

        # the plan has to read the circuit, and that is the part that needs Qiskit
        try:
            spec.plan(params)
        except ImportError:
            print("ok")
        """)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().endswith("ok")


@pytest.mark.parametrize("missing", ["qiskit_qasm3_import", "openqasm3", "antlr4"])
def test_reading_a_circuit_without_the_importer_says_what_to_install(missing):
    proc = run_python(f"""
        import sys
        sys.modules[{missing!r}] = None      # makes "import {missing}" raise ImportError
        from qbitbridge.algorithms import ParamError, get_algorithm, validate_params

        spec = get_algorithm("parameter-sweep")
        text = 'OPENQASM 3.0; include "stdgates.inc"; input float theta; qubit q; bit c; ry(theta) q; c = measure q;'
        values = {{"circuit": text, "sweep": [{{"name": "theta", "start": 0, "stop": 1, "points": 3}}], "observe": "1"}}
        try:
            spec.plan(validate_params(spec, values))
        except ParamError as error:
            raise AssertionError(f"a missing package was blamed on the parameters: {{error}}")
        except ImportError as error:
            assert 'needs the "qiskit-qasm3-import" package' in str(error), error
            assert 'the "sim" extra of QBitBridge installs both' in str(error), error
            print("ok")
        """)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().endswith("ok")


# --- the version header of a circuit text --------------------------------------------------------------

BODY = RY.replace("OPENQASM 3.0;\n", "")


@pytest.mark.parametrize(
    "header",
    [
        "OPENQASM 3.0;",
        "OPENQASM 3;",
        "OPENQASM 3.1;",
        "OPENQASM\n\t3.0;",
        "OPENQASM 03.00;",
        "// a comment first\n/* and\n   another */\tOPENQASM 3.0;",
        "// OPENQASM 2.0 was the header of the circuit this one was written from\nOPENQASM 3.0;",
    ],
)
def test_the_openqasm_3_headers_are_let_through(header):
    sweep.refuse_other_versions(header + "\n" + BODY)
    params_of(one_axis(circuit=header + "\n" + BODY))


@pytest.mark.parametrize(
    "header, version",
    [
        ("OPENQASM 2.0;", "2.0"),
        ("OPENQASM 2;", "2"),
        ("OPENQASM 1.0;", "1.0"),
        ("OPENQASM 4.0;", "4.0"),
        ("OPENQASM 30;", "30"),
        ("OPENQASM 3.2;", "3.2"),  # there is no such version, and not every parser says so
        ("OPENQASM 3.0.1;", "3.0.1"),
        ("OPENQASM\n\t2.0;", "2.0"),
        ("OPENQASM2.0;", "2.0"),
        ("// OPENQASM 3.0;\nOPENQASM 2.0;", "2.0"),  # the header is the one that is not a comment
        ("/* OPENQASM 3.0; */ OPENQASM 2.0;", "2.0"),
        ("\r\n \t// one\r// two\n/**/OPENQASM 2.0;", "2.0"),
    ],
)
def test_any_other_version_is_refused_on_the_text(header, version):
    text = header + "\n" + BODY
    words = re.escape(f"the circuit says it is OpenQASM {version}; only OpenQASM 3.0 and 3.1 can be read")
    with pytest.raises(ParamError, match=words):
        sweep.refuse_other_versions(text)
    with pytest.raises(ParamError, match="circuit: " + words):
        validate_params(SPEC, one_axis(circuit=text))


def test_a_long_version_is_not_quoted_in_full():
    with pytest.raises(ParamError) as caught:
        sweep.refuse_other_versions("OPENQASM " + "3" * 5000 + ";\n" + BODY)
    assert "the circuit says it is OpenQASM 33333333333333333333...;" in str(caught.value)
    assert len(str(caught.value)) < 200


@pytest.mark.parametrize(
    "text",
    [
        BODY,  # no header at all
        "// OPENQASM 2.0 was the header of the circuit this one was written from\n" + BODY,
        "/* OPENQASM 2.0; */\n" + BODY,
        # not headers, and so not this check's to refuse: each is a syntax error for the parser to report
        "qubit[1] r;\nOPENQASM 2.0;\n" + BODY,
        "OPENQASM;\n" + BODY,
        "OPENQASMX 2.0;\n" + BODY,
        "/* never closed OPENQASM 2.0;\n" + BODY,
    ],
)
def test_a_text_without_a_version_header_is_let_through_by_the_version_check(text):
    sweep.refuse_other_versions(text)


@needs_importer
@pytest.mark.parametrize("header", ["", "OPENQASM 3;\n", "OPENQASM 3.0;\n", "OPENQASM 3.1;\n"])
def test_a_text_is_read_as_openqasm_3_with_or_without_its_header(header):
    # with no header the text is read as OpenQASM 3: that is the choice made here, and the parser's too
    circuit = sweep.parse_circuit(header + BODY + f"// header {header!r}\n")
    assert (circuit.num_qubits, circuit.num_clbits) == (1, 1)
    assert [parameter.name for parameter in circuit.parameters] == ["theta"]
    assert SPEC.plan(params_of(one_axis(circuit=header + BODY))) == RunPlan(num_qubits=1, num_circuits=9, iterations=0)


@needs_importer
def test_a_text_that_says_it_is_not_openqasm_3_never_reaches_the_parser(monkeypatch):
    from openqasm3 import parser

    def forbidden(*args, **kwargs):
        raise AssertionError("the version must be refused before the text is parsed")

    monkeypatch.setattr(parser, "parse", forbidden)
    with pytest.raises(ParamError, match="the circuit says it is OpenQASM 2.0"):
        sweep.parse_circuit(RY.replace("OPENQASM 3.0;", "OPENQASM 2.0;"))
    with pytest.raises(ParamError, match="the only file a circuit may include"):
        sweep.parse_circuit(RY + 'include "other.inc";\n')


# --- reading a circuit text --------------------------------------------------------------------------


@needs_importer
def test_parse_reads_qubits_bits_and_input_parameters():
    circuit = sweep.parse_circuit(RY)
    assert (circuit.num_qubits, circuit.num_clbits) == (1, 1)
    assert [parameter.name for parameter in circuit.parameters] == ["theta"]
    assert dict(circuit.count_ops()) == {"ry": 1, "measure": 1}

    two = sweep.parse_circuit(TWO)
    assert (two.num_qubits, two.num_clbits) == (2, 2)
    assert sorted(parameter.name for parameter in two.parameters) == ["alpha", "beta"]
    measured = {
        two.find_bit(instruction.qubits[0]).index: two.find_bit(instruction.clbits[0]).index
        for instruction in two.data
        if instruction.operation.name == "measure"
    }
    assert measured == {0: 0, 1: 1}


@needs_importer
def test_an_input_parameter_that_no_gate_uses_is_still_a_parameter_of_the_circuit():
    text = RY.replace("input float theta;", "input float theta;\ninput float spare;")
    assert sorted(parameter.name for parameter in sweep.parse_circuit(text).parameters) == ["spare", "theta"]


# What the template writes around a parser's message. Which of the two it is, and what follows it, is
# for the parser and the importer to decide.
REFUSED = r"the circuit (is not valid OpenQASM 3: |could not be read as OpenQASM 3 \()"
SYNTAX_ERROR = r"the circuit is not valid OpenQASM 3: line \d+, column \d+: syntax error at "


@needs_importer
@pytest.mark.parametrize(
    "text, words",
    [
        (RY.replace("ry(theta) q[0];", "ry(theta) q[0]"), SYNTAX_ERROR),  # a semicolon is missing
        (RY + "}\n", SYNTAX_ERROR),  # a brace too many
        (RY.rstrip().rstrip(";"), SYNTAX_ERROR + "the end of the text"),  # the last semicolon is missing
        (RY + 'x q[0] " ;\n', REFUSED),  # a character that starts nothing
        (RY + "foo q[0];\n", REFUSED),  # a gate that is not defined
        (RY + "rx(theta) q[4];\n", REFUSED),  # a qubit that is not there
        (RY.replace("input float theta;", "input int theta;"), REFUSED),  # an input that is not a number
        (RY.replace("c[0] = measure q[0];", "measure q[0];"), REFUSED),  # a measurement into nothing
        (RY + "input float theta;\n", REFUSED),  # a name declared twice
    ],
)
def test_a_text_the_parser_refuses_is_refused_as_a_mistake_in_the_parameters(text, words):
    with pytest.raises(ParamError, match=words) as caught:
        sweep.parse_circuit(text)
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
    with pytest.raises(ParamError, match=words):
        SPEC.plan(params_of(one_axis(circuit=text)))


@needs_importer
def test_a_text_with_nothing_in_it_but_a_comment_is_refused_by_the_plan():
    with pytest.raises(ParamError):
        SPEC.plan(params_of(one_axis(circuit="// nothing but a comment\n")))


@needs_importer
def test_brackets_nested_very_deeply_are_a_mistake_in_the_parameters_and_not_a_crash():
    text = RY.replace("ry(theta)", "ry(" + "(" * 3000 + "theta" + ")" * 3000 + ")")
    try:
        sweep.parse_circuit(text)  # a parser that copes with it is welcome to
    except ParamError:
        pass


@needs_importer
def test_what_the_parser_and_the_importer_say_is_passed_on(monkeypatch):
    import qiskit_qasm3_import
    from openqasm3 import parser

    def convert(program, **kwargs):
        raise qiskit_qasm3_import.ConversionError("4,2: the importer's own words")

    monkeypatch.setattr(qiskit_qasm3_import, "convert", convert)
    with pytest.raises(ParamError) as caught:
        sweep.parse_circuit(RY + "// for the importer\n")
    assert str(caught.value) == "the circuit is not valid OpenQASM 3: line 4, column 3: the importer's own words"

    def parse(source, **kwargs):
        raise parser.QASM3ParsingError("L2:C5: the parser's own words")

    monkeypatch.setattr(parser, "parse", parse)
    with pytest.raises(ParamError) as caught:
        sweep.parse_circuit(RY + "// for the parser\n")
    assert str(caught.value) == "the circuit is not valid OpenQASM 3: line 2, column 6: the parser's own words"

    def too_deep(source, **kwargs):
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(parser, "parse", too_deep)
    with pytest.raises(ParamError) as caught:
        sweep.parse_circuit(RY + "// too deep\n")
    assert str(caught.value) == "the circuit could not be read: its brackets are nested too deeply"

    def unexpected(source, **kwargs):
        raise KeyError("something the parser did not expect")

    monkeypatch.setattr(parser, "parse", unexpected)
    with pytest.raises(ParamError, match=r"the circuit could not be read as OpenQASM 3 \(KeyError: "):
        sweep.parse_circuit(RY + "// unexpected\n")


def test_the_position_of_a_syntax_error_is_spelled_out():
    # a parser that stops at a token says so underneath its error, in the cause, and not in its message
    class Token:
        line, column, text = 5, 0, "cx"

    class Stopped(Exception):
        offendingToken = Token()

    def failure(token_text: str) -> Exception:
        Token.text = token_text
        error = Exception("")
        error.__cause__ = Exception(Stopped())
        return error

    assert sweep._plain_message(failure("cx")) == "line 5, column 1: syntax error at 'cx'"
    assert sweep._plain_message(failure("<EOF>")) == "line 5, column 1: syntax error at the end of the text"


def test_a_message_is_passed_on_without_anything_that_reads_like_a_path():
    error = RuntimeError(
        "cannot open '/srv/data/secret/key.inc' (tried C:\\Users\\someone\\gates.inc, ../lib/gates.inc and ~/x/y)\n"
        "  near an unsupported binary operation '/' in a / b"
    )
    message = sweep._plain_message(error)
    for fragment in ("srv", "secret", "key.inc", "Users", "someone", "lib", "gates", "~"):
        assert fragment not in message
    assert message.count("<path>") == 4
    # one line, and what is not a path is kept: here a division sign on its own
    assert "\n" not in message and "unsupported binary operation '/' in a / b" in message
    assert len(sweep._plain_message(RuntimeError("x" * 5000))) < 320
    assert sweep._plain_message(RuntimeError("")) == "RuntimeError"
    # a position at the start of a message, with columns counted from 0, is spelled out
    assert sweep._plain_message(RuntimeError("3,9: some words")) == "line 3, column 10: some words"
    assert sweep._plain_message(RuntimeError("L3:C9: some words")) == "line 3, column 10: some words"
    assert sweep._plain_message(RuntimeError("some words, 3,9: in the middle")) == "some words, 3,9: in the middle"


@needs_importer
@pytest.mark.parametrize("unexpected", [False, True])
def test_a_parse_error_never_carries_a_filesystem_path(monkeypatch, unexpected):
    import qiskit_qasm3_import

    def convert(program, **kwargs):
        text = "3,0: could not read /srv/data/secret/key.inc nor C:\\Users\\someone\\gates.inc"
        raise OSError(text) if unexpected else qiskit_qasm3_import.ConversionError(text)

    monkeypatch.setattr(qiskit_qasm3_import, "convert", convert)
    with pytest.raises(ParamError) as caught:
        sweep.parse_circuit(RY + "// not read before\n")
    message = str(caught.value)
    assert "line 3, column 1: could not read <path> nor <path>" in message
    assert ("OSError" in message) is unexpected
    for fragment in ("srv", "secret", "key.inc", "Users", "someone", "/", "\\"):
        assert fragment not in message
    # nothing of the original error travels with the one that is raised
    assert caught.value.__cause__ is None and caught.value.__suppress_context__


def nested_gates(depth: int) -> str:
    """A text whose last gate definition expands to ``2 ** depth`` rotations: each level calls the one below twice."""
    levels = "".join(f"gate g{d}(a) q {{ g{d - 1}(a) q; g{d - 1}(a) q; }}\n" for d in range(1, depth + 1))
    return (
        HEADER
        + "input float theta;\ngate g0(a) q { rx(a) q; }\n"
        + levels
        + f"qubit[1] q;\nbit[1] c;\ng{depth}(theta) q[0];\nc[0] = measure q[0];\n"
    )


TEN_QUBITS = ", ".join(f"q[{index}]" for index in range(10))


@needs_importer
@pytest.mark.parametrize(
    "text, words",
    [
        (RY + "qubit[1000000000] big;\n", "declares more than 10000 qubits and classical bits"),
        (RY + "bit[1000000000] big;\n", "declares more than 10000 qubits and classical bits"),
        (RY + "qubit[6000] a;\nbit[6000] b;\n", "declares more than 10000 qubits and classical bits"),
        (
            HEADER + "input float theta;\nbit c;\nrx(theta) $3000000;\nc = measure $3000000;\n",
            "declares more than 10000",
        ),
        (HEADER + "input float theta;\nbit c;\nrx(theta) $" + "9" * 40 + ";\n", "declares more than 10000"),
        (RY + "qubit[2 * 3] wide;\n", 'write the size of "wide" in the circuit as a plain whole number'),
        (RY + "bit[1 + 1] wide;\n", 'write the size of "wide" in the circuit as a plain whole number'),
        (nested_gates(30), "comes to more than 20000 operations"),
        (RY + "for uint i in [0:1000000000] { ry(theta) q[0]; }\n", "comes to more than 20000 operations"),
        (RY + "for uint i in [0:200] { for uint j in [0:200] { x q[0]; } }\n", "comes to more than 20000 operations"),
        (RY + "qubit[5000] wide;\n" + "h wide;\n" * 5, "comes to more than 20000 operations"),
        (RY + "qubit[5000] wide;\n" + "reset wide;\n" * 5, "comes to more than 20000 operations"),
        (
            RY + "for uint i in [0:3 * 3] { x q[0]; }\n",
            "write the values of a for loop in the circuit as a set or a range",
        ),
        (RY + "while (c[0]) { x q[0]; c[0] = measure q[0]; }\n", "a while loop, which a sweep does not support"),
        (RY + "ctrl(1000000000) @ rx(0.5) q[0];\n", "puts 1000000000 controls on a gate that is given 1 qubits"),
        (RY + "qubit[3] w;\nctrl(2) @ negctrl(2) @ x w[0], w[1], w[2];\n", "puts 4 controls on a gate that is given 3"),
        (RY + "qubit[5] w;\nctrl(2 * 2) @ x w[0], w[1], w[2], w[3], w[4];\n", "write the number of controls"),
        (
            HEADER + f"input float theta;\nqubit[10] q;\nbit[1] c;\npow(2) @ ctrl(9) @ x {TEN_QUBITS};\n",
            "raises a gate on 10 qubits to a power; pow is supported on at most 8 qubits",
        ),
    ],
)
def test_a_text_that_would_become_too_large_a_circuit_is_refused_before_anything_is_built(monkeypatch, text, words):
    import qiskit_qasm3_import

    def forbidden(*args, **kwargs):
        raise AssertionError("the size must be checked before the circuit is built")

    monkeypatch.setattr(qiskit_qasm3_import, "convert", forbidden)
    with pytest.raises(ParamError, match=words):
        sweep.parse_circuit(text)
    with pytest.raises(ParamError, match=words):
        SPEC.plan(params_of(one_axis(circuit=text)))


@needs_importer
@pytest.mark.parametrize(
    "text",
    [
        nested_gates(6),
        RY + "for uint i in [0:9] { ry(theta) q[0]; }\n",
        RY + "for int i in [9:-1:0] { ry(theta) q[0]; }\n",
        RY + "for uint i in {1, 5, 7} { ry(theta) q[0]; }\n",
        RY + "if (c[0]) { x q[0]; } else { h q[0]; }\n",
        RY + "qubit[20] wide;\nh wide;\nbarrier wide;\nreset wide;\n",
        HEADER + "input float theta;\nbit c;\nrx(theta) $3;\nc = measure $3;\n",
        RY + "qubit[3] w;\nctrl(2) @ x w[0], w[1], w[2];\nnegctrl @ x w[0], w[1];\ninv @ s w[0];\n",
        RY + "ctrl @ gphase(0.5) q[0];\n",  # as many controls as qubits: the phase itself needs none
    ],
)
def test_ordinary_circuits_pass_the_size_check(text):
    import openqasm3

    sweep._check_size(openqasm3.parse(text))


@needs_importer
def test_the_size_check_lets_a_power_of_a_narrow_gate_through():
    import openqasm3

    # only the check is run here: converting this text would work out the gate's matrix
    sweep._check_size(openqasm3.parse(HEADER + "qubit[9] q;\npow(2) @ ctrl(7) @ x " + TEN_QUBITS[:46] + ";\n"))
    with pytest.raises(ParamError, match="on 9 qubits to a power"):
        sweep._check_size(openqasm3.parse(HEADER + "qubit[9] q;\npow(2) @ ctrl(8) @ x " + TEN_QUBITS[:52] + ";\n"))


@needs_importer
def test_gate_definitions_are_counted_where_they_stand_and_where_they_are_called():
    # twelve levels: 2 ** 13 - 1 rotations in the definitions and 2 ** 12 more in the call, under the bound
    circuit = sweep.parse_circuit(nested_gates(12))
    assert circuit.num_qubits == 1 and [parameter.name for parameter in circuit.parameters] == ["theta"]
    # one level more doubles both, and that is over it
    with pytest.raises(ParamError, match="comes to more than 20000 operations"):
        sweep.parse_circuit(nested_gates(13))


def test_bits_that_are_in_no_register_get_one_of_their_own_next_to_other_registers():
    from qiskit import QuantumCircuit
    from qiskit.circuit import Clbit, Qubit, ClassicalRegister

    def registers(circuit):
        return [(register.name, register.size) for register in circuit.cregs]

    mixed = QuantumCircuit([Qubit(), Clbit()], ClassicalRegister(2, "a"), [Clbit()])
    bits = list(mixed.clbits)
    sweep._register_loose_bits(mixed)
    # a result is cut to the registers' total size, so that has to be the number of classical bits
    assert registers(mixed) == [("a", 2), ("loose", 2)]
    assert list(mixed.clbits) == bits  # every bit keeps its place
    assert list(mixed.cregs[1]) == [bits[0], bits[3]]

    # the new register takes a name that is free
    taken = QuantumCircuit([Clbit()], ClassicalRegister(1, "loose"), ClassicalRegister(1, "loose0"))
    sweep._register_loose_bits(taken)
    assert registers(taken) == [("loose", 1), ("loose0", 1), ("loose1", 1)]

    # nothing is added when every bit is in a register, or when none is
    for untouched in (QuantumCircuit(1, 2), QuantumCircuit([Qubit(), Clbit(), Clbit()])):
        before = registers(untouched)
        sweep._register_loose_bits(untouched)
        assert registers(untouched) == before


@needs_importer
def test_a_text_that_declares_bits_one_at_a_time_and_in_registers_gets_one_character_per_bit():
    text = (
        HEADER
        + "input float theta;\nqubit[3] q;\nbit[2] a;\nbit b;\nry(theta) q[0];\n"
        + "a[0] = measure q[0];\na[1] = measure q[1];\nb = measure q[2];\n"
    )
    circuit = sweep.parse_circuit(text)
    assert circuit.num_clbits == 3
    assert all(circuit.find_bit(bit).registers for bit in circuit.clbits)
    assert sum(register.size for register in circuit.cregs) == circuit.num_clbits
    # the bits themselves stay where they were declared: a[0], a[1], then b
    measured = {
        circuit.find_bit(instruction.qubits[0]).index: circuit.find_bit(instruction.clbits[0]).index
        for instruction in circuit.data
        if instruction.operation.name == "measure"
    }
    assert measured == {0: 0, 1: 1, 2: 2}
    # all in registers or none in a register: either way the registers add up to every bit, or to nothing
    for other in (RY, HEADER + "input float theta;\nqubit q;\nbit c;\nbit d;\nry(theta) q;\nc = measure q;\n"):
        read = sweep.parse_circuit(other)
        assert sum(register.size for register in read.cregs) in (0, read.num_clbits)


@needs_importer
def test_a_text_is_parsed_once_and_every_caller_gets_its_own_circuit(monkeypatch):
    from openqasm3 import parser

    calls = []
    parse = parser.parse

    def counting(source, *args, **kwargs):
        calls.append(source)
        return parse(source, *args, **kwargs)

    monkeypatch.setattr(parser, "parse", counting)
    text = RY + "// parsed once\n"
    first = sweep.parse_circuit(text)
    first.x(0)  # whatever a caller does to its copy
    second = sweep.parse_circuit(text)
    assert len(calls) == 1
    assert dict(second.count_ops()) == {"ry": 1, "measure": 1}
    # the plan and the run of the same parameters therefore parse once between them
    params = params_of(one_axis(circuit=text))
    SPEC.plan(params)
    sweep.load_circuit(params)
    assert len(calls) == 1


# --- a circuit against the sweep asked of it ---------------------------------------------------------


def test_a_circuit_that_fits_its_sweep_passes(handmade):
    sweep.check_circuit(handmade_ry(), params_of(one_axis()))
    sweep.check_circuit(handmade_two(), params_of(two_axes()))
    sweep.check_circuit(handmade_two(), params_of(two_axes(sweep=[ALPHA], fixed={"beta": 0.25})))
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
        sweep.check_circuit(circuit, params_of(one_axis()))


def test_a_circuit_without_input_parameters_or_without_a_measurement_is_refused():
    from qiskit import QuantumCircuit

    plain = QuantumCircuit(1, 1)
    plain.h(0)
    plain.measure(0, 0)
    with pytest.raises(ParamError, match='no input parameter named "theta": it declares none. Declare one with'):
        sweep.check_circuit(plain, params_of(one_axis()))

    unmeasured = handmade_ry()
    del unmeasured.data[-1]
    with pytest.raises(ParamError, match="the circuit measures nothing; measure at least one qubit"):
        sweep.check_circuit(unmeasured, params_of(one_axis()))


def test_a_measurement_inside_a_branch_counts_as_a_measurement():
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter

    circuit = QuantumCircuit(1, 2)
    circuit.ry(Parameter("theta"), 0)
    with circuit.if_test((circuit.clbits[0], 1)):
        circuit.measure(0, 1)
    sweep.check_circuit(circuit, params_of(one_axis(observe="00")))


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
    for name in ("grid_points", "bind_circuit", "axis_values"):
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

    monkeypatch.setattr(sweep, "parse_circuit", wide)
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


def test_grid_of_two_parameters_has_the_first_outermost():
    first = {"name": "alpha", "start": 0.0, "stop": 2.0, "points": 3}
    second = {"name": "beta", "start": 10.0, "stop": 11.0, "points": 2}
    points = sweep.grid_points(params_of(two_axes(sweep=[first, second])).sweep)
    assert points == [(0.0, 10.0), (0.0, 11.0), (1.0, 10.0), (1.0, 11.0), (2.0, 10.0), (2.0, 11.0)]
    # swapping the parameters swaps the roles: now beta is outermost
    swapped = sweep.grid_points(params_of(two_axes(sweep=[second, first])).sweep)
    assert swapped == [(10.0, 0.0), (10.0, 1.0), (10.0, 2.0), (11.0, 0.0), (11.0, 1.0), (11.0, 2.0)]


# --- binding ---------------------------------------------------------------------------------------


def test_binding_leaves_no_free_parameter_and_does_not_touch_the_original():
    circuit = handmade_two()
    bound = sweep.bind_circuit(circuit, {"alpha": 0.25, "beta": 1.5}, name="sweep-3")
    assert len(bound.parameters) == 0
    assert angles_of(bound) == [0.25, 1.5]  # alpha is on qubit 0, beta on qubit 1
    assert bound.name == "sweep-3"
    assert (bound.num_qubits, bound.num_clbits) == (2, 2)
    assert sorted(parameter.name for parameter in circuit.parameters) == ["alpha", "beta"]


def test_binding_works_out_an_expression_of_several_parameters():
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter

    circuit = QuantumCircuit(1, 1)
    circuit.ry(2 * Parameter("theta") + Parameter("phi"), 0)
    circuit.measure(0, 0)
    bound = sweep.bind_circuit(circuit, {"theta": 0.5, "phi": 0.25})
    assert len(bound.parameters) == 0 and angles_of(bound) == pytest.approx([1.25])


def test_bound_circuits_can_travel_to_a_worker():
    bound = sweep.bind_circuit(handmade_two(), {"alpha": 0.25, "beta": 1.5}, name="sweep-0")
    copy = pickle.loads(pickle.dumps(bound))
    assert copy.name == "sweep-0" and angles_of(copy) == [0.25, 1.5] and len(copy.parameters) == 0


def test_a_point_where_the_circuit_cannot_be_worked_out_is_named():
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter

    circuit = QuantumCircuit(1, 1)
    circuit.rx(1 / Parameter("theta"), 0)
    circuit.measure(0, 0)
    assert len(sweep.bind_circuit(circuit, {"theta": 0.5}).parameters) == 0
    with pytest.raises(ParamError, match="the circuit cannot be worked out at theta=0: "):
        sweep.bind_circuit(circuit, {"theta": 0.0})


@needs_importer
def test_binding_a_text_at_every_grid_point():
    params = params_of(two_axes(circuit=TWO.replace("input float beta;", "input float beta;\ninput float spare;")))
    with pytest.raises(ParamError, match='"spare" is neither swept nor fixed'):
        sweep.load_circuit(params)
    params = params_of(two_axes(circuit=params.circuit, fixed={"spare": 7.0}))
    circuit = sweep.load_circuit(params)
    for point in sweep.grid_points(params.sweep):
        bound = sweep.bind_circuit(circuit, {**params.fixed, "alpha": point[0], "beta": point[1]})
        assert len(bound.parameters) == 0
        assert angles_of(bound) == pytest.approx(list(point))
        assert pickle.loads(pickle.dumps(bound)).num_qubits == 2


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

    monkeypatch.setattr(sweep, "parse_circuit", reciprocal)
    ctx = FlowContext(backend=BackendSpec(), shots=10, reporter=recorder)
    with fake_engine() as engine:
        with pytest.raises(ParamError, match="the circuit cannot be worked out at theta=0"):
            SPEC.run(params_of(one_axis()), ctx)
    assert engine.calls == []
    assert recorder.steps == [(1, "parse", "classical", "completed"), (2, "bind", "classical", "failed")]


def test_a_circuit_that_cannot_be_written_back_fails_the_run_before_any_circuit_runs(monkeypatch, handmade, recorder):
    from qiskit.qasm3 import QASM3ExporterError

    def unwritable(circuit):
        raise QASM3ExporterError("cannot write this to /srv/data/out.qasm")

    monkeypatch.setattr(sweep, "circuit_value", unwritable)
    ctx = FlowContext(backend=BackendSpec(), shots=10, reporter=recorder)
    with fake_engine() as engine:
        with pytest.raises(ParamError, match="cannot be written back as OpenQASM 3 for the result") as caught:
            SPEC.run(params_of(one_axis()), ctx)
    assert "srv" not in str(caught.value)
    assert engine.calls == [] and recorder.steps[-1] == (2, "bind", "classical", "failed")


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
