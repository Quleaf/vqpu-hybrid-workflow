"""The rules a circuit text is held to, and how it becomes a circuit.

Everything here runs in the test's own process, where the parser and the importer can be replaced; the
process that reads texts for a run is tested in ``test_text_reader.py``. Circuits are built, never run.

Reading OpenQASM 3 needs the ``qiskit_qasm3_import`` package. The tests that read a text are skipped
without it.

Where a message is looked at, it is the part this package writes. What the parser, the importer or
Qiskit say in their own words is theirs to change, and no test here depends on it.
"""

import re
import math
import pickle
import importlib.util

import pytest

from qbitbridge.algorithms import circuit_text, parameter_sweep as sweep
from qbitbridge.algorithms.base import ParamError, validate_params
from qbitbridge.algorithms.outputs import circuit_value
from qbitbridge.algorithms.registry import get_algorithm

pytest.importorskip("qiskit")

needs_importer = pytest.mark.skipif(
    importlib.util.find_spec("qiskit_qasm3_import") is None,
    reason="reading OpenQASM 3 needs the qiskit_qasm3_import package",
)

HEADER = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
RY = HEADER + "input float theta;\nqubit[1] q;\nbit[1] c;\nry(theta) q[0];\nc[0] = measure q[0];\n"
TWO = (
    HEADER
    + "input float alpha;\ninput float beta;\nqubit[2] q;\nbit[2] c;\n"
    + "ry(alpha) q[0];\nry(beta) q[1];\nc[0] = measure q[0];\nc[1] = measure q[1];\n"
)


SPEC = get_algorithm("parameter-sweep")


def one_axis(circuit: str) -> dict:
    """Parameters of a sweep over ``circuit``, for the checks that are made when parameters are validated."""
    return {"circuit": circuit, "sweep": [{"name": "theta", "start": 0, "stop": 3, "points": 9}], "observe": "1"}


def circuit_of_two():
    """The circuit of ``TWO``, built without reading any text."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter

    circuit = QuantumCircuit(2, 2)
    circuit.ry(Parameter("alpha"), 0)
    circuit.ry(Parameter("beta"), 1)
    circuit.measure([0, 1], [0, 1])
    return circuit


def names_of(circuit) -> list[str]:
    return sorted(parameter.name for parameter in circuit.parameters)


def angles_of(circuit, gate: str = "ry") -> list[float]:
    """The angles of the rotations of a circuit, in the order they stand in."""
    return [float(one.operation.params[0]) for one in circuit.data if one.operation.name == gate]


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
        circuit_text.refuse_foreign_includes(text)
    message = str(caught.value)
    assert 'the only file a circuit may include is "stdgates.inc"' in message
    assert "line 8 of the circuit" in message
    # the message quotes nothing of the text, so no path can travel in it
    for fragment in ("hostname", "etc", "secrets", "Users", "qelib1", "openpulse"):
        assert fragment not in message
    with pytest.raises(ParamError, match="circuit: line 8 of the circuit"):
        validate_params(SPEC, one_axis(text))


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
    circuit_text.refuse_foreign_includes(text)


def test_the_line_of_a_foreign_include_is_counted_in_the_text_as_it_was_given():
    text = '// a\n\ninclude\n   "stdgates.inc";\n\ninclude "other.inc";\n'
    with pytest.raises(ParamError, match="line 6 of the circuit"):
        circuit_text.refuse_foreign_includes(text)
    # an allowed include does not hide another one on the same line
    with pytest.raises(ParamError, match="line 1 of the circuit"):
        circuit_text.refuse_foreign_includes('include "stdgates.inc"; include "/etc/hostname";')
    # and taking it out leaves a gap: what stood on either side of it is not read as one word
    circuit_text.refuse_foreign_includes('inclu include "stdgates.inc" de q;')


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
    circuit_text.refuse_other_versions(header + "\n" + BODY)
    validate_params(SPEC, one_axis(header + "\n" + BODY))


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
        circuit_text.refuse_other_versions(text)
    with pytest.raises(ParamError, match="circuit: " + words):
        validate_params(SPEC, one_axis(text))


def test_a_long_version_is_not_quoted_in_full():
    with pytest.raises(ParamError) as caught:
        circuit_text.refuse_other_versions("OPENQASM " + "3" * 5000 + ";\n" + BODY)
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
    circuit_text.refuse_other_versions(text)


@needs_importer
@pytest.mark.parametrize("header", ["", "OPENQASM 3;\n", "OPENQASM 3.0;\n", "OPENQASM 3.1;\n"])
def test_a_text_is_read_as_openqasm_3_with_or_without_its_header(header):
    # with no header the text is read as OpenQASM 3: that is the choice made here, and the parser's too
    circuit = circuit_text.convert_text(header + BODY + f"// header {header!r}\n")
    assert (circuit.num_qubits, circuit.num_clbits) == (1, 1)
    assert [parameter.name for parameter in circuit.parameters] == ["theta"]


@needs_importer
def test_a_text_that_says_it_is_not_openqasm_3_never_reaches_the_parser(monkeypatch):
    from openqasm3 import parser

    def forbidden(*args, **kwargs):
        raise AssertionError("the version must be refused before the text is parsed")

    monkeypatch.setattr(parser, "parse", forbidden)
    with pytest.raises(ParamError, match="the circuit says it is OpenQASM 2.0"):
        circuit_text.convert_text(RY.replace("OPENQASM 3.0;", "OPENQASM 2.0;"))
    with pytest.raises(ParamError, match="the only file a circuit may include"):
        circuit_text.convert_text(RY + 'include "other.inc";\n')


# --- reading a circuit text --------------------------------------------------------------------------


@needs_importer
def test_parse_reads_qubits_bits_and_input_parameters():
    circuit = circuit_text.convert_text(RY)
    assert (circuit.num_qubits, circuit.num_clbits) == (1, 1)
    assert [parameter.name for parameter in circuit.parameters] == ["theta"]
    assert dict(circuit.count_ops()) == {"ry": 1, "measure": 1}

    two = circuit_text.convert_text(TWO)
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
    assert sorted(parameter.name for parameter in circuit_text.convert_text(text).parameters) == ["spare", "theta"]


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
        circuit_text.convert_text(text)
    assert caught.value.__cause__ is None and caught.value.__suppress_context__


@needs_importer
def test_a_text_with_nothing_in_it_but_a_comment_is_refused():
    with pytest.raises(ParamError):
        facts = circuit_text.facts_of(circuit_text.convert_text("// nothing but a comment\n"))
        sweep.check_circuit(facts, validate_params(SPEC, one_axis("// nothing but a comment\n")))


@needs_importer
def test_brackets_nested_very_deeply_are_a_mistake_in_the_parameters_and_not_a_crash():
    text = RY.replace("ry(theta)", "ry(" + "(" * 3000 + "theta" + ")" * 3000 + ")")
    try:
        circuit_text.convert_text(text)  # a parser that copes with it is welcome to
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
        circuit_text.convert_text(RY + "// for the importer\n")
    assert str(caught.value) == "the circuit is not valid OpenQASM 3: line 4, column 3: the importer's own words"

    def parse(source, **kwargs):
        raise parser.QASM3ParsingError("L2:C5: the parser's own words")

    monkeypatch.setattr(parser, "parse", parse)
    with pytest.raises(ParamError) as caught:
        circuit_text.convert_text(RY + "// for the parser\n")
    assert str(caught.value) == "the circuit is not valid OpenQASM 3: line 2, column 6: the parser's own words"

    def too_deep(source, **kwargs):
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(parser, "parse", too_deep)
    with pytest.raises(ParamError) as caught:
        circuit_text.convert_text(RY + "// too deep\n")
    assert str(caught.value) == "the circuit could not be read: its brackets or gate definitions are nested too deeply"

    def unexpected(source, **kwargs):
        raise KeyError("something the parser did not expect")

    monkeypatch.setattr(parser, "parse", unexpected)
    with pytest.raises(ParamError, match=r"the circuit could not be read as OpenQASM 3 \(KeyError: "):
        circuit_text.convert_text(RY + "// unexpected\n")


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

    assert circuit_text.plain_message(failure("cx")) == "line 5, column 1: syntax error at 'cx'"
    assert circuit_text.plain_message(failure("<EOF>")) == "line 5, column 1: syntax error at the end of the text"


def test_a_message_is_passed_on_without_anything_that_reads_like_a_path():
    error = RuntimeError(
        "cannot open '/srv/data/secret/key.inc' (tried C:\\Users\\someone\\gates.inc, ../lib/gates.inc and ~/x/y)\n"
        "  near an unsupported binary operation '/' in a / b"
    )
    message = circuit_text.plain_message(error)
    for fragment in ("srv", "secret", "key.inc", "Users", "someone", "lib", "gates", "~"):
        assert fragment not in message
    assert message.count("<path>") == 4
    # one line, and what is not a path is kept: here a division sign on its own
    assert "\n" not in message and "unsupported binary operation '/' in a / b" in message
    assert len(circuit_text.plain_message(RuntimeError("x" * 5000))) < 320
    assert circuit_text.plain_message(RuntimeError("")) == "RuntimeError"
    # a position at the start of a message, with columns counted from 0, is spelled out
    assert circuit_text.plain_message(RuntimeError("3,9: some words")) == "line 3, column 10: some words"
    assert circuit_text.plain_message(RuntimeError("L3:C9: some words")) == "line 3, column 10: some words"
    assert (
        circuit_text.plain_message(RuntimeError("some words, 3,9: in the middle")) == "some words, 3,9: in the middle"
    )


@needs_importer
@pytest.mark.parametrize("unexpected", [False, True])
def test_a_parse_error_never_carries_a_filesystem_path(monkeypatch, unexpected):
    import qiskit_qasm3_import

    def convert(program, **kwargs):
        text = "3,0: could not read /srv/data/secret/key.inc nor C:\\Users\\someone\\gates.inc"
        raise OSError(text) if unexpected else qiskit_qasm3_import.ConversionError(text)

    monkeypatch.setattr(qiskit_qasm3_import, "convert", convert)
    with pytest.raises(ParamError) as caught:
        circuit_text.convert_text(RY + "// not read before\n")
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
            "raises a gate on 10 qubits to a power; pow is supported on at most 7 qubits",
        ),
    ],
)
def test_a_text_that_would_become_too_large_a_circuit_is_refused_before_anything_is_built(monkeypatch, text, words):
    import qiskit_qasm3_import

    def forbidden(*args, **kwargs):
        raise AssertionError("the size must be checked before the circuit is built")

    monkeypatch.setattr(qiskit_qasm3_import, "convert", forbidden)
    with pytest.raises(ParamError, match=words):
        circuit_text.convert_text(text)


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

    circuit_text.check_size(openqasm3.parse(text))


def names(how_many: int) -> str:
    return ", ".join(f"a{index}" for index in range(how_many))


def gate(name: str, qubits: int, *body: str) -> str:
    """The definition of a gate on ``qubits`` qubits, which are called a0, a1 and so on."""
    return f"gate {name} {names(qubits)} {{ {' '.join(body)} }}\n"


def checked(*parts: str) -> None:
    """Run the size check, and nothing else, on a circuit with 14 qubits."""
    import openqasm3

    circuit_text.check_size(openqasm3.parse(HEADER + "".join(parts[:-1]) + "qubit[14] q;\n" + parts[-1] + "\n"))


def on(how_many: int) -> str:
    return ", ".join(f"q[{index}]" for index in range(how_many))


WIDE = gate("wide", 14, *(f"h a{index};" for index in range(14)))
H_100 = gate("many", 1, *["h a0; t a0;"] * 50)
RX_100 = gate("many", 1, *["rx(0.1) a0;"] * 100)


@needs_importer
@pytest.mark.parametrize(
    "text",
    [
        (WIDE, "pow(2) @ wide q[0];"),  # one operand; the matrix is built before anyone notices
        (WIDE, "pow(2) @ inv @ wide q[0];"),
        (WIDE, gate("deeper", 14, f"pow(2) @ wide {names(14)};"), "x q[0];"),
        (gate("four", 4, "h a0;"), f"pow(2) @ ctrl(10) @ four {on(14)};"),
        (gate("four", 4, "h a0;"), f"pow(2) @ ctrl(5) @ negctrl(5) @ four {on(14)};"),
        ("pow(2) @ ctrl(11) @ cswap " + on(14) + ";",),
        ("if (true) { pow(2) @ ctrl(13) @ x " + on(14) + "; }",),
    ],
)
def test_a_power_is_measured_by_the_gate_it_is_of_and_not_by_its_operands(text):
    with pytest.raises(ParamError, match="raises a gate on 14 qubits to a power; pow is supported on at most 7"):
        checked(*text)


@needs_importer
def test_a_power_counts_as_the_matrix_it_is():
    seven = gate("seven", 7, "h a0;")
    checked(seven, f"pow(2) @ seven {on(7)};")
    checked("pow(2) @ ctrl(6) @ x " + on(7) + ";")
    checked("for uint i in [0:4999] { pow(2) @ x q[0]; }")
    for too_much in (
        (seven, f"pow(2) @ seven {on(7)};\n" * 2),
        (seven, gate("again", 7, f"pow(2) @ seven {names(7)};"), f"again {on(7)};"),
        ("for uint i in [0:4999] { pow(2) @ cx q[0], q[1]; }",),
    ):
        with pytest.raises(ParamError, match="comes to more than 20000 operations"):
            checked(*too_much)
    # a power of a rotation is a rotation
    checked("for uint i in [0:9999] { pow(2) @ rx(0.1) q[0]; pow(0.5) @ t q[0]; }")


@needs_importer
def test_controls_count_what_they_make_of_a_defined_gate():
    checked(H_100, f"ctrl @ many {on(2)};\n" * 10)
    checked(H_100, f"ctrl(13) @ many {on(14)};\n" * 10)
    checked(H_100, f"ctrl @ ctrl @ many {on(3)};")
    checked(RX_100, f"ctrl(13) @ many {on(14)};")
    for too_much in (
        (H_100, f"ctrl @ ctrl @ ctrl @ many {on(4)};"),  # every control is put on what the one before has built
        (H_100, gate("one", 2, "ctrl @ many a0, a1;"), gate("two", 3, "ctrl @ one a0, a1, a2;") * 3, ""),
        (RX_100, f"ctrl(13) @ many {on(14)};\n" * 2),  # a controlled rotation takes gates for every control
        (RX_100, gate("more", 1, "many a0;"), f"ctrl(13) @ more {on(14)};\n" * 2),
        (f"ctrl(13) @ rx(0.1) {on(14)};\n" * 200,),
        (gate("full", 14, f"ctrl(13) @ rx(0.1) {names(14)};"), f"full {on(14)};\n" * 200),
    ):
        with pytest.raises(ParamError, match="comes to more than 20000 operations"):
            checked(*too_much)


@needs_importer
def test_controls_on_a_gate_of_the_library_are_one_gate():
    for one in ("ctrl @ x q[0], q[1];", "ctrl(4) @ z " + on(5) + ";", "ctrl @ ry(0.1) q[0], q[1];", "inv @ t q[0];"):
        checked(f"for uint i in [0:9999] {{ {one} }}")
    # a gate that Qiskit has with any number of controls is one operation however they are put on
    checked(f"for uint i in [0:9999] {{ ctrl(2) @ ctrl @ negctrl(3) @ x {on(7)}; }}")


@needs_importer
def test_controls_put_on_one_after_the_other_are_counted_as_what_they_build():
    checked(f"ctrl(7) @ cswap {on(10)};\n" * 30)
    with pytest.raises(ParamError, match="comes to more than 20000 operations"):
        checked(f"ctrl(1) @ ctrl(3) @ ctrl(2) @ ctrl(1) @ cswap {on(10)};")


@needs_importer
def test_an_inverse_is_as_large_as_its_gate_and_every_further_one_builds_it_again():
    checked(H_100, "inv @ many q[0];\n" * 190)
    checked(H_100, "inv @ inv @ many q[0];\n" * 90)
    with pytest.raises(ParamError, match="comes to more than 20000 operations"):
        checked(H_100, "inv @ " * 250 + "many q[0];")


@needs_importer
def test_controls_on_a_power_are_refused_with_the_order_that_works():
    four = gate("four", 4, "h a0;")
    for text in (
        (four, f"ctrl @ pow(2) @ four {on(5)};"),
        (four, f"ctrl @ inv @ pow(2) @ four {on(5)};"),
        ("negctrl(2) @ pow(2) @ x " + on(3) + ";",),
    ):
        with pytest.raises(ParamError, match=r"write pow first, which means the same: pow\(2\) @ ctrl @ x"):
            checked(*text)
    checked(four, f"pow(2) @ ctrl @ four {on(5)};")


@needs_importer
def test_a_power_of_a_global_phase_is_refused():
    with pytest.raises(ParamError, match="multiply its angle instead"):
        checked("pow(2) @ gphase(0.3);")
    checked("pow(2) @ ctrl @ gphase(0.3) q[0];")


LIBRARY = {
    **dict.fromkeys(["x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "id"], (0, 1)),
    **dict.fromkeys(["p", "phase", "rx", "ry", "rz", "u1"], (1, 1)),
    **{"u2": (2, 1), "u3": (3, 1), "U": (3, 1)},
    **dict.fromkeys(["cx", "CX", "cy", "cz", "ch", "swap"], (0, 2)),
    **dict.fromkeys(["cp", "cphase", "crx", "cry", "crz"], (1, 2)),
    **{"cu": (4, 2), "ccx": (0, 3), "cswap": (0, 3)},
}


@needs_importer
@pytest.mark.parametrize("name", LIBRARY)
def test_the_size_check_knows_the_gates_of_the_library(name):
    """What it lets through can be read and shown, and it takes a gate to have the qubits it has."""
    angles, qubits = LIBRARY[name]
    call = name + (f"({', '.join(['0.3'] * angles)})" if angles else "")
    let_through = 0
    for modifiers, controls in [("", 0), ("ctrl @ ", 1), ("pow(2) @ ", 0), ("ctrl @ pow(2) @ ", 1), ("ctrl(2) @ ", 2)]:
        text = f"{HEADER}qubit[{qubits + controls}] q;\n{modifiers}{call} {on(qubits + controls)};\n"
        try:
            circuit = circuit_text.convert_text(text)
        except ParamError as error:
            assert modifiers == "ctrl @ pow(2) @ " and "write pow first" in str(error)
        else:
            assert circuit_value(circuit)["num_qubits"] == qubits + controls
            let_through += 1
    assert let_through >= 4
    most = 7 - qubits
    checked(f"pow(2) @ ctrl({most}) @ {call} {on(7)};")
    with pytest.raises(ParamError, match="on 8 qubits to a power"):
        checked(f"pow(2) @ ctrl({most + 1}) @ {call} {on(8)};")


@needs_importer
def test_gate_definitions_are_counted_where_they_stand_and_where_they_are_called():
    # twelve levels: 2 ** 13 - 1 rotations in the definitions and 2 ** 12 more in the call, under the bound
    circuit = circuit_text.convert_text(nested_gates(12))
    assert circuit.num_qubits == 1 and [parameter.name for parameter in circuit.parameters] == ["theta"]
    # one level more doubles both, and that is over it
    with pytest.raises(ParamError, match="comes to more than 20000 operations"):
        circuit_text.convert_text(nested_gates(13))


@needs_importer
def test_a_gate_definition_may_call_its_qubit_like_a_wide_register():
    """Inside a definition the name is the gate's own qubit, so nothing is applied once per register qubit."""
    levels = "".join(f"gate g{d} q {{ g{d - 1} q; }}\n" for d in range(1, 8))
    circuit = circuit_text.convert_text(
        HEADER + "qubit[8] q;\nbit[1] c;\ngate g0 q { x q; }\n" + levels + "g7 q[0];\nc[0] = measure q[0];\n"
    )
    assert dict(circuit.count_ops()) == {"g7_": 1, "measure": 1}


# --- the size of an angle ------------------------------------------------------------------------------


def chain(levels: int, passed_on: str, parameters: str = "a", first: str = "rx(a) x;") -> str:
    """Definitions that each call the one before with ``passed_on`` as its angles."""
    text = HEADER + "input float theta;\nqubit[1] q;\nbit[1] c;\n" + f"gate g0({parameters}) x {{ {first} }}\n"
    for level in range(1, levels):
        text += f"gate g{level}({parameters}) x {{ g{level - 1}({passed_on}) x; }}\n"
    arguments = ", ".join(["theta"] * len(parameters.split(",")))
    return text + f"g{levels - 1}({arguments}) q[0];\nc[0] = measure q[0];\n"


TOO_LARGE = "an angle of the circuit comes to more than 100 terms once its gate definitions are expanded"
TREE = "theta"
for _ in range(7):
    TREE = f"({TREE} + {TREE})"  # 128 times theta, with brackets only seven deep


@needs_importer
@pytest.mark.parametrize(
    "text",
    [
        chain(10, "a + a / 3"),  # ten levels: 1023 terms, and minutes of work for whoever expands them
        chain(200, "a + a"),  # numbers of terms that would have sixty digits
        chain(8, "a / 7 - a"),
        chain(8, "a + b, a - b", parameters="a, b", first="rx(a) x; rz(b / 3) x; rx(b / (a + 1)) x;"),
        chain(12, "a + b + 1, a", parameters="a, b", first="gphase(a + b); rx(a * 0.5) x; gphase(a + 2);"),
        RY + f"rx({TREE}) q[0];\n",  # no definition at all: written out like that
        RY + "".join(f"gphase(theta / {k}.5);\n" for k in range(1, 120)),  # phases that add up to one angle
        RY + f"gate never_called(a) x {{ rx({TREE.replace('theta', 'a')}) x; }}\n",  # worked out where it stands
    ],
)
def test_an_angle_that_grows_too_large_is_refused_before_anything_is_expanded(monkeypatch, text):
    import qiskit_qasm3_import

    def forbidden(*args, **kwargs):
        raise AssertionError("the size of the angles must be worked out before the circuit is built")

    monkeypatch.setattr(qiskit_qasm3_import, "convert", forbidden)
    with pytest.raises(ParamError, match=TOO_LARGE):
        circuit_text.convert_text(text)


@needs_importer
@pytest.mark.parametrize(
    "text",
    [
        chain(5, "a + a / 3"),
        chain(40, "a"),  # deep, and every angle is one term
        chain(40, "2 * pi / 3 * 0.5"),  # numbers are worked out as they are read
        # three parameters in a circle: nothing grows but the terms each of them really collects
        chain(20, "a + b, b, c", parameters="a, b, c", first="U(a, b, c) x;"),
        chain(60, "b, c, a", parameters="a, b, c", first="U(a, b, c) x;"),
        RY + "rx(" + " + ".join(["1.5"] * 150) + ") q[0];\n",  # a long sum of numbers is one number
        RY + "gphase(theta / 2);\nrx(-(theta - pi / 2) * 3) q[0];\n",
        RY + "gphase(theta);\n" + "gphase(0.25);\n" * 150,  # one name and one number, whatever is added to it
    ],
)
def test_ordinary_angles_are_let_through(text):
    import openqasm3

    circuit_text.check_size(openqasm3.parse(text))


@needs_importer
def test_the_size_of_an_angle_is_what_expanding_it_gives():
    """The count is exact for the angles of a chain: compared with the expression Qiskit ends up with."""
    import openqasm3

    # a + a / 3: the angle at the bottom of n levels has 2 ** (n - 1) times theta and one less 3
    for levels in (2, 3, 4):
        size = circuit_text._Size(2 ** (levels - 1) - 1, (("a", 2 ** (levels - 1)),))
        assert size.terms == 2**levels - 1
        angle = circuit_text._Size(1, (("a", 2),))
        for _ in range(levels - 2):
            angle = angle.given({"a": circuit_text._Size(1, (("a", 2),))})
        assert angle == size
    # one level under the bound passes and the next does not
    circuit_text.check_size(openqasm3.parse(chain(6, "a + a / 3")))  # 63 terms
    with pytest.raises(ParamError, match=TOO_LARGE):
        circuit_text.check_size(openqasm3.parse(chain(7, "a + a / 3")))  # 127


# --- loops -----------------------------------------------------------------------------------------------


@needs_importer
def test_a_loop_whose_variable_is_part_of_an_angle_is_written_out():
    """Otherwise the angle would not be a number, even with every input parameter set."""
    text = RY + "for uint i in [0:2] { for uint j in {1, 5} { rx(i * theta + j) q[0]; } }\n"
    circuit = circuit_text.convert_text(text)
    assert "for_loop" not in circuit.count_ops() and circuit.count_ops()["rx"] == 6
    assert names_of(circuit) == ["theta"]
    bound = circuit_text.bind_circuit(circuit, {"theta": 0.5})
    assert angles_of(bound, "rx") == pytest.approx([1.0, 5.0, 1.5, 5.5, 2.0, 6.0])

    inside = RY + "if (c[0]) { for uint i in [1:2] { rx(i) q[0]; } }\n"
    branch = circuit_text.convert_text(inside).data[-1].operation
    assert branch.name == "if_else" and angles_of(branch.blocks[0], "rx") == [1.0, 2.0]


@needs_importer
def test_a_loop_that_only_repeats_stays_a_loop():
    circuit = circuit_text.convert_text(RY + "for uint i in [0:9] { rx(theta) q[0]; }\n")
    assert circuit.count_ops()["for_loop"] == 1
    bound = circuit_text.bind_circuit(circuit, {"theta": 0.5})
    (loop,) = [one.operation for one in bound.data if one.operation.name == "for_loop"]
    assert angles_of(loop.blocks[0], "rx") == [0.5]
    # and nothing in it is left open: the importer leaves a trace of the variable in every loop
    assert loop.params[1] is None and len(loop.blocks[0].parameters) == 0


@needs_importer
def test_a_phase_that_depends_on_a_loop_variable_is_an_angle_too():
    circuit = circuit_text.convert_text(RY + "for uint i in [1:3] { gphase(i / 4); }\n")
    assert "for_loop" not in circuit.count_ops()
    assert float(circuit_text.bind_circuit(circuit, {"theta": 0.5}).global_phase) == pytest.approx(1.5)


@needs_importer
def test_a_loop_that_cannot_be_written_out_is_refused():
    text = RY + "for uint i in [0:3] { rx(i) q[0]; if (c[0]) { break; } }\n"
    with pytest.raises(ParamError, match="uses its variable in an angle and contains break or continue"):
        circuit_text.convert_text(text)


# --- facts and bits ----------------------------------------------------------------------------------------


def test_facts_are_plain_values():
    facts = circuit_text.facts_of(circuit_of_two())
    assert facts == circuit_text.CircuitFacts(num_qubits=2, num_clbits=2, parameters=("alpha", "beta"), measures=True)


def test_bits_that_are_in_no_register_get_one_of_their_own_next_to_other_registers():
    from qiskit import QuantumCircuit
    from qiskit.circuit import Clbit, Qubit, ClassicalRegister

    def registers(circuit):
        return [(register.name, register.size) for register in circuit.cregs]

    mixed = QuantumCircuit([Qubit(), Clbit()], ClassicalRegister(2, "a"), [Clbit()])
    bits = list(mixed.clbits)
    circuit_text._register_loose_bits(mixed)
    # a result is cut to the registers' total size, so that has to be the number of classical bits
    assert registers(mixed) == [("a", 2), ("loose", 2)]
    assert list(mixed.clbits) == bits  # every bit keeps its place
    assert list(mixed.cregs[1]) == [bits[0], bits[3]]

    # the new register takes a name that is free
    taken = QuantumCircuit([Clbit()], ClassicalRegister(1, "loose"), ClassicalRegister(1, "loose0"))
    circuit_text._register_loose_bits(taken)
    assert registers(taken) == [("loose", 1), ("loose0", 1), ("loose1", 1)]

    # nothing is added when every bit is in a register, or when none is
    for untouched in (QuantumCircuit(1, 2), QuantumCircuit([Qubit(), Clbit(), Clbit()])):
        before = registers(untouched)
        circuit_text._register_loose_bits(untouched)
        assert registers(untouched) == before


@needs_importer
def test_a_text_that_declares_bits_one_at_a_time_and_in_registers_gets_one_character_per_bit():
    text = (
        HEADER
        + "input float theta;\nqubit[3] q;\nbit[2] a;\nbit b;\nry(theta) q[0];\n"
        + "a[0] = measure q[0];\na[1] = measure q[1];\nb = measure q[2];\n"
    )
    circuit = circuit_text.convert_text(text)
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
        read = circuit_text.convert_text(other)
        assert sum(register.size for register in read.cregs) in (0, read.num_clbits)


# --- binding ---------------------------------------------------------------------------------------


def test_binding_leaves_no_free_parameter_and_does_not_touch_the_original():
    circuit = circuit_of_two()
    bound = circuit_text.bind_circuit(circuit, {"alpha": 0.25, "beta": 1.5}, name="sweep-3")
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
    bound = circuit_text.bind_circuit(circuit, {"theta": 0.5, "phi": 0.25})
    assert len(bound.parameters) == 0 and angles_of(bound) == pytest.approx([1.25])


def test_bound_circuits_can_travel_to_a_worker():
    bound = circuit_text.bind_circuit(circuit_of_two(), {"alpha": 0.25, "beta": 1.5}, name="sweep-0")
    copy = pickle.loads(pickle.dumps(bound))
    assert copy.name == "sweep-0" and angles_of(copy) == [0.25, 1.5] and len(copy.parameters) == 0


def test_a_point_where_the_circuit_cannot_be_worked_out_is_named():
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter

    circuit = QuantumCircuit(1, 1)
    circuit.rx(1 / Parameter("theta"), 0)
    circuit.measure(0, 0)
    assert len(circuit_text.bind_circuit(circuit, {"theta": 0.5}).parameters) == 0
    with pytest.raises(ParamError, match="the circuit cannot be worked out at theta=0: "):
        circuit_text.bind_circuit(circuit, {"theta": 0.0})


# --- the gates a text defines ------------------------------------------------------------------------


def played(circuit) -> list[tuple]:
    """The library gates a circuit comes to, in order: name, angles, qubits. Gates of the text are opened up."""
    from qiskit.circuit import Gate, ControlledGate

    gates = []
    for one in circuit.data:
        operation, on = one.operation, [circuit.find_bit(qubit).index for qubit in one.qubits]
        if type(operation) in (Gate, ControlledGate):
            gates += [
                (name, angles, tuple(on[i] for i in inner)) for name, angles, inner in played(operation.definition)
            ]
        elif operation.name not in ("measure", "barrier"):
            gates.append((operation.name, tuple(round(float(angle), 9) for angle in operation.params), tuple(on)))
    return gates


def defining(gates: str, calls: str, qubits: int = 1, header: str = HEADER) -> str:
    """A text that defines ``gates``, sweeps theta, and makes ``calls``."""
    return f"{header}{gates}\ninput float theta;\nqubit[{qubits}] q;\nbit[{qubits}] c;\n{calls}\nc = measure q;\n"


def bound_at(text: str, theta: float = 0.7):
    return circuit_text.bind_circuit(circuit_text.convert_text(text), {"theta": theta})


TWO_ANGLES = "gate my(z, a) t { ry(z) t; rz(a) t; }"


@needs_importer
@pytest.mark.parametrize(
    "gates, calls, expected",
    [
        (TWO_ANGLES, "my(theta, 0) q[0];", [("ry", 0.7), ("rz", 0.0)]),
        (TWO_ANGLES, "my(0.3, theta) q[0];", [("ry", 0.3), ("rz", 0.7)]),
        (TWO_ANGLES, "my(0.3, 1.1) q[0]; rx(theta) q[0];", [("ry", 0.3), ("rz", 1.1), ("rx", 0.7)]),
        ("gate my(a, z) t { ry(z) t; rz(a) t; }", "my(0.3, theta) q[0];", [("ry", 0.7), ("rz", 0.3)]),
        (
            "gate my(m, z, a) t { rx(m) t; ry(z) t; rz(a) t; }",
            "my(0.3, theta, 1.9) q[0];",
            [("rx", 0.3), ("ry", 0.7), ("rz", 1.9)],
        ),
        # capitals sort before small letters, and "a10" before "a9"
        (
            "gate my(a9, a10, B) t { rx(a9) t; ry(a10) t; rz(B) t; }",
            "my(0.1, 0.2, theta) q[0];",
            [("rx", 0.1), ("ry", 0.2), ("rz", 0.7)],
        ),
        # one gate in another, which passes its angles on in another order
        (
            "gate in_(z, y, x1) t { rx(z) t; rz(y) t; ry(x1) t; }\ngate out(b, a) t { in_(a, b, a / 2) t; rz(b) t; }",
            "out(theta, 0.4) q[0];",
            [("rx", 0.4), ("rz", 0.7), ("ry", 0.2), ("rz", 0.7)],
        ),
        # two gates name their angles alike, and one hands them on to the other the other way round
        (
            "gate in_(z, a) t { rx(z - a) t; }\ngate out(z, a) t { in_(a, z) t; in_(z - a, a) t; }",
            "out(theta, 0.1) q[0];",
            [("rx", -0.6), ("rx", 0.5)],
        ),
        # an angle of the gate has the name of the swept parameter
        (
            "gate my(theta, a) t { rx(theta) t; rz(a + theta) t; }",
            "my(0.3, theta) q[0];",
            [("rx", 0.3), ("rz", 1.0)],
        ),
        # an angle nothing uses
        ("gate my(z, k, a) t { ry(z) t; rz(a) t; }", "my(theta, 5, 0.3) q[0];", [("ry", 0.7), ("rz", 0.3)]),
        ("gate my(z) t { h t; }", "my(theta) q[0];", [("h",)]),
        ("gate my(z, a) t { ry(z) t; rz(a - a) t; }", "my(theta, 0.3) q[0];", [("ry", 0.7), ("rz", 0.0)]),
        # called more than once, also in a loop with the loop variable
        (
            TWO_ANGLES,
            "for uint i in [1:2] { my(theta, i) q[0]; }",
            [("ry", 0.7), ("rz", 1.0), ("ry", 0.7), ("rz", 2.0)],
        ),
    ],
)
def test_a_gate_gets_its_angles_in_the_order_they_are_declared(gates, calls, expected):
    assert played(bound_at(defining(gates, calls))) == [(name, tuple(angles), (0,)) for name, *angles in expected]


@needs_importer
def test_the_order_holds_for_any_number_of_angles():
    names = [f"{letter}{index}" for index in range(5) for letter in "zAmb"][:17]
    body = " ".join(f"rx({name}) t;" for name in names)
    angles = [0.01 * index for index in range(1, 17)]
    text = defining(f"gate my({', '.join(names)}) t {{ {body} }}", f"my(theta, {', '.join(map(str, angles))}) q[0];")
    assert [gate[1][0] for gate in played(bound_at(text))] == pytest.approx([0.7, *angles])


@needs_importer
@pytest.mark.parametrize("modifier", ["ctrl @", "negctrl @", "inv @", "pow(2) @"])
def test_a_modified_gate_gets_its_angles_in_the_order_they_are_declared(modifier):
    """The matrices of circuits on one and two qubits are compared: that takes no simulation."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    qubits = 2 if "ctrl" in modifier else 1
    text = defining(TWO_ANGLES, f"{modifier} my(0.3, 1.1) {on(qubits)};\nrx(theta) q[0];", qubits)
    expected = QuantumCircuit(qubits)
    if modifier == "inv @":
        expected.rz(-1.1, 0)
        expected.ry(-0.3, 0)
    elif modifier == "pow(2) @":
        for _ in range(2):
            expected.ry(0.3, 0)
            expected.rz(1.1, 0)
    else:
        state = 0 if modifier == "negctrl @" else 1
        for gate in (expected.cry, expected.crz):
            gate({expected.cry: 0.3, expected.crz: 1.1}[gate], 0, 1, ctrl_state=state)
    expected.rx(0.7, 0)
    circuit = bound_at(text)
    circuit.remove_final_measurements()
    assert Operator(circuit).equiv(Operator(expected))


@needs_importer
def test_a_call_with_the_wrong_number_of_angles_is_refused():
    for call in ("my(theta)", "my(theta, 1, 2)", "my", "id(theta)"):
        with pytest.raises(ParamError, match="the circuit is not valid OpenQASM 3"):
            circuit_text.convert_text(defining(TWO_ANGLES, f"{call} q[0];"))
    with pytest.raises(ParamError, match="the circuit is not valid OpenQASM 3"):
        circuit_text.convert_text(defining("gate my(a, a) t { ry(a) t; }", "my(theta, 1) q[0];"))


NOT_IN_THE_INCLUDE = [
    "rzz",
    "rxx",
    "ryy",
    "rzx",
    "iswap",
    "ecr",
    "dcx",
    "csx",
    "cs",
    "u",
    "r",
    "sxdg",
    "unitary",
    "ccz",
]


@needs_importer
@pytest.mark.parametrize("name", [*NOT_IN_THE_INCLUDE, "my", "save_state", "mcx", "XGate", "pauli"])
def test_the_body_a_user_writes_is_what_runs_whatever_the_gate_is_called(name):
    """Qiskit and the engines go by the name of a gate: they know an rzz, and it is not this one."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator
    from qiskit.circuit.library import get_standard_gate_name_mapping

    from qbitbridge.sim import BackendSpec
    from qbitbridge.sim.run import _to_target

    expected = QuantumCircuit(2)
    expected.h(0)
    expected.cx(0, 1)
    expected.rx(0.7, 1)
    expected.h(0)
    text = defining(f"gate {name}(t) a, b {{ cx a, b; rx(t) b; h a; }}", f"h q[0];\n{name}(theta) q[0], q[1];", 2)
    circuit = bound_at(text)
    assert name not in circuit.count_ops()
    circuit.remove_final_measurements()
    shown = circuit_text.bind_circuit(circuit_text.convert_text(circuit_value(circuit)["qasm3"]), {})
    plain = ("cx", "rz", "sx", "x")
    for basis in (plain, (*plain, name)) if name in get_standard_gate_name_mapping() else (plain,):
        for ran in (_to_target(BackendSpec(basis_gates=basis), one) for one in (circuit, shown)):
            assert set(ran.count_ops()) <= set(basis)
            assert Operator(ran).equiv(Operator(expected))


@needs_importer
def test_a_gate_of_the_library_can_be_defined_where_the_library_is_not_included():
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    own_x = "gate x a { U(0.5, 0, 0) a; }\ngate s a { x a; }"
    text = defining(own_x, "x q[0]; ctrl @ x q[0], q[1]; inv @ s q[1]; U(theta, 0, 0) q[0];", 2, "OPENQASM 3.0;\n")
    expected = QuantumCircuit(2)
    expected.u(0.5, 0, 0, 0)
    expected.cu(0.5, 0, 0, 0, 0, 1)  # Qiskit puts a control on a gate called x by making it a cx, whatever its body
    expected.u(-0.5, 0, 0, 1)
    expected.u(0.7, 0, 0, 0)
    circuit = bound_at(text)
    circuit.remove_final_measurements()
    assert Operator(circuit).equiv(Operator(expected))


@needs_importer
@pytest.mark.parametrize("name", ["x", "id", "U"])
def test_a_gate_that_exists_already_cannot_be_defined_again(name):
    with pytest.raises(ParamError, match=f"'{name}'|{name}"):
        circuit_text.convert_text(defining(f"gate {name} a {{ h a; }}", "rx(theta) q[0];"))
    with pytest.raises(ParamError):
        circuit_text.convert_text(
            f'OPENQASM 3.0;\ngate {name} a {{ U(1, 0, 0) a; }}\ninclude "stdgates.inc";\nqubit q;\nh q;\n'
        )


@needs_importer
def test_names_that_end_in_underscores_stay_apart():
    gates = "gate g a { x a; }\ngate g_ a { h a; }\ngate g__ a { g a; g_ a; }"
    text = defining(gates, "g q[0]; g_ q[0]; g__ q[0]; rx(theta) q[0]; bit g___; g___ = measure q[0];")
    assert [gate[0] for gate in played(bound_at(text))] == ["x", "h", "x", "h", "rx"]


@needs_importer
def test_a_message_names_a_gate_as_the_text_does():
    with pytest.raises(ParamError) as caught:
        circuit_text.convert_text(defining("gate my a { x a; }\ngate my a { h a; }", "my q[0];"))
    assert "'my'" in str(caught.value) and "my_" not in str(caught.value)
    with pytest.raises(ParamError) as caught:
        circuit_text.convert_text(defining("gate my(b, a) t { rx(b) t; a t; }", "my(1, 2) q[0];"))
    assert "'a'" in str(caught.value) and "_a" not in str(caught.value) and "a_" not in str(caught.value)


@needs_importer
@pytest.mark.parametrize(
    "gates, calls, expected",
    [
        ("", "id q[0]; rx(theta) q[0];", ["id", "rx"]),
        ("", "id q; id q[0]; rx(theta) q[0];", ["id", "id", "rx"]),
        ("", "inv @ id q[0]; pow(3) @ id q[0]; rx(theta) q[0];", ["id", "id", "rx"]),
        ("", "for uint i in [1:3] { id q[0]; rx(i * theta) q[0]; }", ["id", "rx"] * 3),
        ("gate g a { id a; h a; }\ngate f a { g a; id a; }", "f q[0]; rx(theta) q[0];", ["id", "h", "id", "rx"]),
        ("gate g a { id a; h a; }", "inv @ g q[0]; rx(theta) q[0];", ["h", "id", "rx"]),
        # what is written as a rotation stays one
        ("", "U(0, 0, 0) q[0]; id q[0]; rx(theta) q[0];", ["u", "id", "rx"]),
        ("gate id_ a { x a; }", "id_ q[0]; id q[0]; rx(theta) q[0];", ["x", "id", "rx"]),
    ],
)
def test_an_identity_stays_an_identity(gates, calls, expected):
    """As a rotation by nothing it would be a gate with noise on it, and one that some devices do not have."""
    circuit = bound_at(defining(gates, calls))
    assert [gate[0] for gate in played(circuit)] == expected
    assert pickle.loads(pickle.dumps(circuit)) == circuit


@needs_importer
def test_an_identity_in_a_block_and_under_a_control():
    text = defining("gate g a { id a; h a; }", "if (c[0]) { id q[0]; } ctrl @ g q[0], q[1]; rx(theta) q[0];", 2)
    circuit = bound_at(text)
    block = next(one.operation for one in circuit.data if one.operation.name == "if_else").blocks[0]
    assert [one.operation.name for one in block.data] == ["id"]
    assert "id" in circuit_value(circuit)["qasm3"]


@needs_importer
def test_an_identity_reaches_a_device_that_has_one():
    from qbitbridge.sim import BackendSpec
    from qbitbridge.sim.run import _to_target

    circuit = bound_at(defining("gate g a { id a; id a; }", "id q[0]; g q[0]; rx(theta) q[0];"))
    assert _to_target(BackendSpec(basis_gates=("id", "rz", "sx", "cx")), circuit).count_ops()["id"] == 3
