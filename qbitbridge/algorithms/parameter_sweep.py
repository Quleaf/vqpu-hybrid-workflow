"""Parameter sweep: run a parametrised circuit over a grid of values and plot one outcome's probability.

The circuit is the user's own, written in OpenQASM 3. It names its free
parameters with ``input float <name>;``. One or two of them are swept over
evenly spaced values, the others are given fixed values, and every point of the
grid is one circuit. The result is the probability of one measured bitstring at
each point: a curve against the first swept parameter, with one curve per value
of the second when there are two.

Bit order follows Qiskit throughout: the rightmost character of the observed
bitstring is classical bit 0, the first classical bit the circuit declares, and
measured bitstrings are written the same way.

The circuit text comes from whoever starts the run, so it is held to a few rules
before it becomes a circuit (see :func:`parse_circuit`): it is OpenQASM 3.0 or
3.1, the only file it may include is ``stdgates.inc``, and its length, its
registers and the number of operations it comes to are bounded. These rules are
the template's own: they do not depend on what the parser at hand would accept.

Everything here except ``run`` is pure and needs neither Prefect nor a
simulator. Reading a circuit needs the ``qiskit_qasm3_import`` package.
"""

from __future__ import annotations

import re
import math
import functools
from typing import TYPE_CHECKING, Any, Annotated
from collections.abc import Mapping, Iterator, Sequence

import pydantic

from .base import Limits, RunPlan, OutputSpec, ParamError, AlgorithmSpec
from .outputs import table_value, series_value, circuit_value
from .registry import register

if TYPE_CHECKING:  # pragma: no cover
    from qiskit import QuantumCircuit

    from .context import FlowContext

__all__ = [
    "LIMITS",
    "MAX_BITS",
    "MAX_CIRCUIT_CHARS",
    "MAX_OPERATIONS",
    "MAX_POINTS",
    "MAX_POW_QUBITS",
    "MAX_SERIES",
    "SPEC",
    "ParameterSweepParams",
    "SweepAxis",
    "axis_values",
    "bind_circuit",
    "check_circuit",
    "collect_counts",
    "grid_points",
    "load_circuit",
    "outcome_probability",
    "parse_circuit",
    "plan",
    "refuse_foreign_includes",
    "refuse_other_versions",
    "run",
]

LIMITS = Limits(max_qubits=20, max_circuits=256, max_iterations=0, max_parallel=8, max_run_seconds=1800)

# Characters of circuit text. Reading a text takes about a second and a half per 10 000 characters,
# and the plan reads it on the driver, before anything is submitted to a worker.
MAX_CIRCUIT_CHARS = 20_000

# Values of the second swept parameter: each is one curve of the result.
MAX_SERIES = 8

# Values of one swept parameter. Far more than the circuits a run may execute, so that a grid that is
# too large is refused by the check of the plan against the limits in effect, not by this number.
MAX_POINTS = 4096

# What a circuit text may come to, checked on its syntax tree before a circuit is built from it:
# qubits and classical bits declared; operations once gate definitions are expanded and loops are
# unrolled; and the qubits of a gate raised to a power, whose matrix is worked out when it is read.
# A text of MAX_CIRCUIT_CHARS characters that writes every gate out stays well below MAX_OPERATIONS:
# that bound is there for definitions and loops, which multiply.
MAX_BITS = 10_000
MAX_OPERATIONS = 20_000
MAX_POW_QUBITS = 8

# Names of the result table's own columns.
_RESERVED_NAMES = ("probability", "shots")

_MAX_NAME_CHARS = 64


def _short(text: str, limit: int = 40) -> str:
    """``text``, cut where it is too long to quote in a message."""
    return text if len(text) <= limit else text[:limit] + "..."


class SweepAxis(pydantic.BaseModel):
    """One swept parameter: evenly spaced values from ``start`` to ``stop``, both included."""

    model_config = pydantic.ConfigDict(extra="forbid", title="Swept parameter")

    name: str = pydantic.Field(
        min_length=1,
        max_length=_MAX_NAME_CHARS,
        title="Parameter",
        description="The name of an input parameter of the circuit, as it is declared with: input float <name>;",
        examples=["theta"],
    )
    start: float = pydantic.Field(
        allow_inf_nan=False,
        title="From",
        description="The first value of the parameter.",
        examples=[0.0],
    )
    stop: float = pydantic.Field(
        allow_inf_nan=False,
        title="To",
        description="The last value of the parameter. It is run too.",
        examples=[3.141592653589793],
    )
    points: int = pydantic.Field(
        ge=2,
        le=MAX_POINTS,
        title="Points",
        description="How many evenly spaced values to run, counting the first and the last.",
        examples=[9],
    )

    @pydantic.model_validator(mode="after")
    def _values_differ(self) -> SweepAxis:
        values = axis_values(self)
        if not all(math.isfinite(value) for value in values):
            raise ParamError(f"the values from {self.start} to {self.stop} are too large to work with")
        if len(set(values)) != len(values):
            if self.start == self.stop:
                raise ParamError(f"start and stop are both {self.start}; give two different values")
            raise ParamError(
                f"{self.points} values from {self.start} to {self.stop} are too close together to tell apart; "
                "use fewer points or a wider range"
            )
        return self


class ParameterSweepParams(pydantic.BaseModel):
    """Parameters of the parameter sweep template."""

    model_config = pydantic.ConfigDict(extra="forbid", title="Parameter sweep parameters")

    circuit: str = pydantic.Field(
        min_length=1,
        max_length=MAX_CIRCUIT_CHARS,
        title="Circuit",
        description=(
            "The circuit as OpenQASM 3 source, of at most 20 000 characters. It declares each free "
            'parameter with a line such as "input float theta;" and must measure at least one qubit '
            'into a classical bit. The only file it may include is "stdgates.inc".'
        ),
        examples=[
            (
                'OPENQASM 3.0;\ninclude "stdgates.inc";\ninput float theta;\nqubit[1] q;\nbit[1] c;\n'
                "ry(theta) q[0];\nc[0] = measure q[0];\n"
            )
        ],
    )
    sweep: list[SweepAxis] = pydantic.Field(
        min_length=1,
        max_length=2,
        title="Sweep",
        description=(
            "One or two parameters to sweep, each over evenly spaced values. With two, every combination "
            f"is run, and the second may take at most {MAX_SERIES} values: each is one curve of the result."
        ),
    )
    fixed: dict[
        Annotated[str, pydantic.Field(min_length=1, max_length=_MAX_NAME_CHARS)],
        Annotated[float, pydantic.Field(allow_inf_nan=False)],
    ] = pydantic.Field(
        default={},
        title="Fixed parameters",
        description="A value for every input parameter of the circuit that is not swept, by name.",
        examples=[{"phi": 0.5}],
    )
    observe: str = pydantic.Field(
        min_length=1,
        max_length=MAX_BITS,
        pattern=r"^[01]+$",
        title="Observed outcome",
        description=(
            "The measured bitstring whose probability is reported, with one character (0 or 1) per "
            "classical bit of the circuit. The rightmost character is classical bit 0, which is qubit 0 "
            "when every qubit is measured into the bit of the same number: the same order as in the "
            "measured counts."
        ),
        examples=["1"],
    )

    @pydantic.field_validator("circuit", mode="before")
    @classmethod
    def _explain_a_bad_circuit(cls, value: Any) -> Any:
        # Runs before the schema's own checks, and before anything parses the text.
        if not isinstance(value, str):
            raise ParamError("the circuit must be given as OpenQASM 3 source text")
        if not value.strip():
            raise ParamError("the circuit is empty; give its OpenQASM 3 source")
        if len(value) > MAX_CIRCUIT_CHARS:
            raise ParamError(f"the circuit has {len(value)} characters; at most {MAX_CIRCUIT_CHARS} are supported")
        refuse_foreign_includes(value)
        refuse_other_versions(value)
        return value

    @pydantic.field_validator("sweep", mode="before")
    @classmethod
    def _explain_a_bad_sweep(cls, value: Any) -> Any:
        if isinstance(value, (str, Mapping)) or not isinstance(value, (list, tuple)):
            raise ParamError(
                "give the sweep as a list of one or two parameters, for example "
                '[{"name": "theta", "start": 0, "stop": 3.14, "points": 9}]'
            )
        if not value:
            raise ParamError("give at least one parameter to sweep")
        if len(value) > 2:
            raise ParamError(f"{len(value)} parameters were given to sweep; at most 2 are supported")
        return list(value)

    @pydantic.field_validator("fixed", mode="before")
    @classmethod
    def _explain_bad_fixed_values(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            raise ParamError('give the fixed parameters as names with their values, for example {"phi": 0.5}')
        for name, number in value.items():
            not_a_number = isinstance(number, float) and math.isnan(number)
            if isinstance(number, bool) or not isinstance(number, (int, float)) or not_a_number:
                raise ParamError(
                    f'the fixed value of "{_short(str(name))}" must be a number; got {_short(repr(number))}'
                )
        return dict(value)

    @pydantic.field_validator("observe", mode="before")
    @classmethod
    def _explain_a_bad_outcome(cls, value: Any) -> Any:
        if not isinstance(value, str):
            raise ParamError('must be text made of 0s and 1s, in quotes, for example "01"')
        if not value:
            raise ParamError('is empty; give one character (0 or 1) per classical bit of the circuit, for example "01"')
        if len(value) > MAX_BITS:
            raise ParamError(f"has {len(value)} characters; at most {MAX_BITS} are supported")
        if set(value) - {"0", "1"}:
            raise ParamError(f'may only contain the characters 0 and 1; got "{_short(value)}"')
        return value

    @pydantic.model_validator(mode="after")
    def _axes_fit_together(self) -> ParameterSweepParams:
        names = [axis.name for axis in self.sweep]
        if len(set(names)) != len(names):
            raise ParamError(f'the parameter "{names[0]}" is swept twice; sweep two different parameters')
        for name in names:
            if name in self.fixed:
                raise ParamError(f'the parameter "{name}" is both swept and fixed; remove it from one of the two')
            if name in _RESERVED_NAMES:
                raise ParamError(
                    f'a swept parameter cannot be called "{name}": the result table has a column of that name. '
                    "Rename the parameter in the circuit"
                )
        if len(self.sweep) == 2 and self.sweep[1].points > MAX_SERIES:
            raise ParamError(
                f'the second swept parameter, "{self.sweep[1].name}", has {self.sweep[1].points} values; '
                f"at most {MAX_SERIES} are supported, because each is one curve of the result. "
                "Give it fewer points, or sweep it first"
            )
        return self


# --- the circuit text ------------------------------------------------------------------------

# include "stdgates.inc" in either kind of quotes, with nothing but white space between the two
_STDGATES_INCLUDE = re.compile(r"""include[ \t\r\n]*(?:"stdgates\.inc"|'stdgates\.inc')""")

# a run of characters that are neither white space nor a quote: one word of a message
_WORD = re.compile(r"""[^\s'"]+""")

# how the parser and the importer start a message: "L3:C13: ..." and "3,13: ..." (columns from 0)
_POSITIONS = (re.compile(r"^L(\d+):C(\d+): "), re.compile(r"^(\d+),(\d+): "))

_MAX_MESSAGE_CHARS = 300


def refuse_foreign_includes(source: str) -> None:
    """Refuse a circuit text that includes any file other than ``stdgates.inc``.

    An include names a path. A parser that follows it reads a file of the machine the text is parsed
    on, and may quote that file in an error message. This check therefore runs on the text, before
    any parser sees it, and it does not try to read the text the way a parser would: comments,
    strings and names are not told apart, because a second reading of the syntax could differ from
    the parser's own. The rule is that the word ``include`` appears nowhere but in
    ``include "stdgates.inc";`` - not in another statement, a comment or a name.

    Raises:
        ParamError: the word appears anywhere else. The message gives the line and quotes nothing.
    """
    # blank out the allowed statements, keeping every character's position and line
    remaining = _STDGATES_INCLUDE.sub(lambda match: re.sub(r"[^\n]", " ", match.group()), source)
    position = remaining.find("include")
    if position >= 0:
        line = source.count("\n", 0, position) + 1
        raise ParamError(
            f'line {line} of the circuit: the only file a circuit may include is "stdgates.inc". '
            'Write that as: include "stdgates.inc"; and remove every other use of the word "include", '
            "also from comments and names"
        )


# the version header, once the white space and comments before it are passed
_VERSION_HEADER = re.compile(r"OPENQASM[ \t\r\n]*(\d+(?:\.\d+)*)")

# what the template reads, with the leading zeros of each part dropped
_VERSIONS = (("3",), ("3", "0"), ("3", "1"))


def _declared_version(source: str) -> str | None:
    """The version a text declares in its ``OPENQASM <version>;`` header, as it is written there.

    The header is the first thing in a text, after nothing but white space, ``//`` comments and
    ``/* */`` comments, which are skipped here exactly as the language's lexer skips them. None is
    returned for a text that does not start with one; an ``OPENQASM`` anywhere else is a syntax
    error, which is the parser's to report.
    """
    position, end = 0, len(source)
    while position < end:
        if source[position] in " \t\r\n":
            position += 1
        elif source.startswith("//", position):
            ends = [index for index in (source.find("\n", position), source.find("\r", position)) if index >= 0]
            position = min(ends, default=end)
        elif source.startswith("/*", position):
            closed = source.find("*/", position + 2)
            if closed < 0:
                return None
            position = closed + 2
        else:
            break
    header = _VERSION_HEADER.match(source, position)
    return None if header is None else header.group(1)


def refuse_other_versions(source: str) -> None:
    """Refuse a circuit text whose header says it is anything but OpenQASM 3.0 or 3.1.

    ``OPENQASM 3;``, ``OPENQASM 3.0;`` and ``OPENQASM 3.1;`` are let through. A text without a header
    is let through too, and read as OpenQASM 3. The decision is made here, on the text, so that it is
    the same whichever version of the parser is installed: one of them reads a text headed
    ``OPENQASM 2.0;`` as if the header were not there.

    Raises:
        ParamError: the header gives another version; the message says which.
    """
    declared = _declared_version(source)
    if declared is None:
        return
    if tuple(part.lstrip("0") or "0" for part in declared.split(".")) not in _VERSIONS:
        raise ParamError(
            f"the circuit says it is OpenQASM {_short(declared, 20)}; only OpenQASM 3.0 and 3.1 can be read. "
            "Write the circuit in OpenQASM 3 and start it with: OPENQASM 3.0;"
        )


def _walk(node: Any) -> Iterator[Any]:
    """Every node of a syntax tree."""
    from openqasm3 import ast

    pending = [node]
    while pending:
        item = pending.pop()
        if isinstance(item, ast.QASMNode):
            yield item
            pending.extend(vars(item).values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)


def _plain_integer(node: Any) -> int | None:
    """The value of a whole number written out, with or without a minus sign; None for anything else."""
    from openqasm3 import ast

    if isinstance(node, ast.IntegerLiteral):
        return int(node.value)
    if (
        isinstance(node, ast.UnaryExpression)
        and node.op.name == "-"
        and isinstance(node.expression, ast.IntegerLiteral)
    ):
        return -int(node.expression.value)
    return None


def _check_size(program: Any) -> None:
    """Refuse a syntax tree that would become too large a circuit, before any of it is built.

    Building is what costs: a register of a billion qubits is allocated as it is declared, a gate
    definition that calls another twice doubles in size at every level, and a gate raised to a power
    has its whole matrix worked out. None of that is bounded by the length of the text, and all of it
    would happen before the run's limits are looked at. So three things are added up from the tree:

    * the qubits and classical bits declared, hardware qubits such as ``$7`` included, against
      :data:`MAX_BITS`;
    * the operations the circuit comes to, against :data:`MAX_OPERATIONS`: a call of a defined gate
      counts as its body does, a statement on a whole register counts once per qubit, and the body of
      a ``for`` loop counts once per pass;
    * the qubits of any gate under a ``pow`` modifier, against :data:`MAX_POW_QUBITS`, and the
      controls a ``ctrl`` or ``negctrl`` modifier asks for, against the qubits the gate is given:
      the controls are allocated before anything notices that there are too few qubits for them.

    Sizes, loop ranges and numbers of controls must be written as plain whole numbers so that they
    can be added up, and a ``while`` loop is refused because its number of passes is not known in
    advance.

    Raises:
        ParamError: one of the bounds is exceeded, or a size cannot be read.
    """
    from openqasm3 import ast

    def declared(size: Any, name: str) -> int:
        if size is None:
            return 1
        value = _plain_integer(size)
        if value is None or value < 0:
            raise ParamError(
                f'write the size of "{_short(name)}" in the circuit as a plain whole number, for example [4]'
            )
        return value

    def modified(gate: Any) -> None:
        controls = 0
        for modifier in gate.modifiers:
            if modifier.modifier is ast.GateModifierName.pow:
                if len(gate.qubits) > MAX_POW_QUBITS:
                    raise ParamError(
                        f"the circuit raises a gate on {len(gate.qubits)} qubits to a power; pow is supported "
                        f"on at most {MAX_POW_QUBITS} qubits. Write the repeated gate out instead"
                    )
            elif modifier.modifier is not ast.GateModifierName.inv:
                number = 1 if modifier.argument is None else _plain_integer(modifier.argument)
                if number is None or number < 0:
                    raise ParamError(
                        "write the number of controls of a gate in the circuit as a plain whole number, "
                        "for example: ctrl(2) @ x q[0], q[1], q[2];"
                    )
                controls += number
        if controls > len(gate.qubits):
            raise ParamError(
                f"the circuit puts {controls} controls on a gate that is given {len(gate.qubits)} qubits; "
                "a controlled gate needs one qubit for each control and its own qubits besides"
            )

    registers: dict[str, int] = {}  # qubit name -> how many qubits it stands for
    aliases: set[str] = set()
    bits = hardware = 0
    for node in _walk(program):
        if isinstance(node, ast.QubitDeclaration):
            registers[node.qubit.name] = declared(node.size, node.qubit.name)
            bits += registers[node.qubit.name]
        elif isinstance(node, ast.ClassicalDeclaration) and isinstance(node.type, ast.BitType):
            bits += declared(node.type.size, node.identifier.name)
        elif isinstance(node, ast.Identifier) and re.fullmatch(r"\$\d+", node.name):
            hardware = max(hardware, int(node.name[1:]) + 1 if len(node.name) < 12 else MAX_BITS + 1)
        elif isinstance(node, ast.AliasStatement):
            aliases.add(node.target.name)
        elif isinstance(node, ast.WhileLoop):
            raise ParamError(
                "the circuit has a while loop, which a sweep does not support because the number of times "
                "it runs is not known in advance; use a for loop over a fixed range"
            )
        elif isinstance(node, (ast.QuantumGate, ast.QuantumPhase)):
            modified(node)
        if bits + hardware > MAX_BITS:
            raise ParamError(
                f"the circuit declares more than {MAX_BITS} qubits and classical bits, "
                "which is more than a sweep circuit may have"
            )
    width = sum(registers.values()) + hardware

    def broadcast(operands: Sequence[Any]) -> int:
        """How many times a statement is applied: once per qubit when an operand is a whole register."""
        sizes = [1]
        for operand in operands:
            if isinstance(operand, ast.Identifier):
                sizes.append(width if operand.name in aliases else registers.get(operand.name, 1))
        return max(sizes)

    def passes(values: Any) -> int:
        if isinstance(values, ast.DiscreteSet):
            return len(values.values)
        if isinstance(values, ast.RangeDefinition):
            start, end = _plain_integer(values.start), _plain_integer(values.end)
            step = 1 if values.step is None else _plain_integer(values.step)
            if start is not None and end is not None and step:
                return max(0, (end - start) // step + 1)
        raise ParamError(
            "write the values of a for loop in the circuit as a set or a range of plain whole numbers, for example [0:9]"
        )

    gates: dict[str, int] = {}  # defined gate -> operations one call of it comes to

    def count(statements: Sequence[Any]) -> int:
        operations = 0
        for statement in statements:
            if isinstance(statement, ast.QuantumGateDefinition):
                # a definition is built once where it stands, whether or not it is ever called
                one = gates[statement.name.name] = max(1, count(statement.body))
            elif isinstance(statement, ast.QuantumGate):
                one = gates.get(statement.name.name, 1) * broadcast(statement.qubits)
            elif isinstance(statement, ast.ForInLoop):
                one = max(1, passes(statement.set_declaration)) * count(statement.block)
            elif isinstance(statement, ast.BranchingStatement):
                one = count(statement.if_block) + count(statement.else_block)
            elif isinstance(statement, ast.Box):
                one = count(statement.body)
            elif isinstance(statement, ast.QuantumMeasurementStatement):
                one = broadcast([getattr(statement.measure, "qubit", None)])
            elif isinstance(statement, ast.QuantumReset):
                one = broadcast([statement.qubits])
            elif isinstance(statement, ast.ClassicalDeclaration):
                one = broadcast([getattr(statement.init_expression, "qubit", None)])
            elif isinstance(statement, (ast.QubitDeclaration, ast.IODeclaration, ast.Include)):
                one = 0
            else:
                # anything else, counted as if it were applied to the widest register it mentions
                one = broadcast(list(_walk(statement)))
            # no need to count past the bound, and the numbers stay small whatever the text multiplies
            operations = min(operations + one, MAX_OPERATIONS + 1)
        return operations

    if count(program.statements) > MAX_OPERATIONS:
        raise ParamError(
            f"the circuit comes to more than {MAX_OPERATIONS} operations once its gate definitions are "
            "expanded and its loops are unrolled, which is more than a sweep circuit may have"
        )


def _plain_message(error: BaseException) -> str:
    """What an error says, on one line, with a parser's position spelled out and without anything like a path."""
    text = " ".join(str(error).split())
    cause = error.__cause__
    token = getattr(cause.args[0] if cause is not None and cause.args else None, "offendingToken", None)
    if getattr(token, "line", None) is not None:
        # a syntax error: the parser itself only says that parsing failed, the position is underneath
        where = "the end of the text" if token.text == "<EOF>" else f"'{token.text}'"
        text = f"line {token.line}, column {token.column + 1}: syntax error at {where}"
    else:
        for position in _POSITIONS:
            text, found = position.subn(lambda m: f"line {m.group(1)}, column {int(m.group(2)) + 1}: ", text)
            if found:
                break
    # anything that reads like a path goes: a word with a slash or a backslash in it
    text = _WORD.sub(
        lambda word: "<path>" if len(word.group()) > 1 and set(word.group()) & {"/", "\\"} else word.group(), text
    )
    if len(text) > _MAX_MESSAGE_CHARS:
        text = text[:_MAX_MESSAGE_CHARS] + " ..."
    return text or type(error).__name__


def _register_loose_bits(circuit: QuantumCircuit) -> None:
    """Give classical bits that are in no register one of their own, when the circuit has registers too.

    A measured bitstring has one character per classical bit only if every bit is in a register or
    none is: with a mixture, the result is cut to the total size of the registers.
    """
    from qiskit.circuit import ClassicalRegister

    registered = {bit for creg in circuit.cregs for bit in creg}
    loose = [bit for bit in circuit.clbits if bit not in registered]
    if not circuit.cregs or not loose:
        return
    taken = {one.name for one in (*circuit.cregs, *circuit.qregs)}
    name = next(
        name for name in ("loose", *(f"loose{number}" for number in range(len(taken) + 1))) if name not in taken
    )
    circuit.add_register(ClassicalRegister(bits=loose, name=name))


@functools.lru_cache(maxsize=4)
def _parsed(source: str) -> QuantumCircuit:
    refuse_foreign_includes(source)
    refuse_other_versions(source)
    from qiskit.exceptions import QiskitError

    try:
        import qiskit_qasm3_import
        from openqasm3 import parser
    except ImportError as error:
        # a matter of the installation, not of the circuit: it is not reported as a bad parameter
        raise ImportError(
            'reading an OpenQASM 3 circuit needs the "qiskit-qasm3-import" package and the parser of '
            '"openqasm3"; the "sim" extra of QBitBridge installs both'
        ) from error

    understood = (parser.QASM3ParsingError, qiskit_qasm3_import.ConversionError, QiskitError)
    try:
        # The two halves of qiskit.qasm3.loads, taken apart so that the size can be checked in between.
        program = parser.parse(source)
        _check_size(program)
        circuit = qiskit_qasm3_import.convert(program)
    except (ParamError, ImportError):
        raise
    except RecursionError:
        raise ParamError("the circuit could not be read: its brackets are nested too deeply") from None
    except understood as error:
        raise ParamError(f"the circuit is not valid OpenQASM 3: {_plain_message(error)}") from None
    except Exception as error:
        # a text the parser does not cope with; it reports that as an error of its own
        raise ParamError(
            f"the circuit could not be read as OpenQASM 3 ({type(error).__name__}: {_plain_message(error)})"
        ) from None
    _register_loose_bits(circuit)
    return circuit


def parse_circuit(source: str) -> QuantumCircuit:
    """Turn OpenQASM 3 source into a circuit, refusing a text that is not safe or not sensible to build.

    In this order: :func:`refuse_foreign_includes` and :func:`refuse_other_versions` on the text; the
    text is parsed into a syntax tree; the tree is checked for size (registers, operations, modified
    gates) before anything is allocated; the tree is converted to a circuit. Each input parameter the
    text declares, used or not, is a parameter of the circuit. Classical bits declared one at a time
    next to registers are put in a register of their own, so that every engine writes one character
    per classical bit.

    Parsing is slow, seconds for a long text, so the last few texts are remembered: the plan and the
    run of the same parameters parse once. Each call returns its own copy.

    Raises:
        ParamError: an include other than ``stdgates.inc``, a version other than 3.0 or 3.1, a
            circuit that is too large, or a text that is not valid OpenQASM 3. For the last of
            these the message carries the parser's own, with the line and column, and never a
            filesystem path.
        ImportError: the packages that read OpenQASM 3 are not installed; the message names them.
    """
    return _parsed(source).copy()


def _has_measurement(circuit: QuantumCircuit) -> bool:
    """Whether the circuit measures anything, also inside the blocks of ``if`` and ``for``."""
    for instruction in circuit.data:
        if instruction.operation.name == "measure":
            return True
        if any(_has_measurement(block) for block in getattr(instruction.operation, "blocks", ())):
            return True
    return False


def _quoted(names: Sequence[str]) -> str:
    return ", ".join(f'"{name}"' for name in names)


def check_circuit(circuit: QuantumCircuit, params: ParameterSweepParams) -> None:
    """Hold a circuit against the sweep that was asked of it.

    Raises:
        ParamError: a swept or fixed name is not an input parameter of the circuit; an input
            parameter is neither swept nor fixed; the circuit measures nothing; or ``observe`` does
            not have one character per classical bit. The message names what is wrong.
    """
    inputs = sorted(parameter.name for parameter in circuit.parameters)
    swept = [axis.name for axis in params.sweep]
    unknown = [name for name in (*swept, *sorted(params.fixed)) if name not in inputs]
    if unknown:
        declared = (
            f"its input parameters are: {_quoted(inputs)}"
            if inputs
            else "it declares none. Declare one with a line such as: input float theta;"
        )
        raise ParamError(f"the circuit has no input parameter named {_quoted(unknown)}: {declared}")
    unbound = [name for name in inputs if name not in swept and name not in params.fixed]
    if unbound:
        one = len(unbound) == 1
        raise ParamError(
            f"the circuit's input parameter{'' if one else 's'} {_quoted(unbound)} {'is' if one else 'are'} "
            f"neither swept nor fixed; sweep {'it' if one else 'them'}, or give {'it' if one else 'them'} "
            'a value in "fixed"'
        )
    if not _has_measurement(circuit):
        raise ParamError(
            "the circuit measures nothing; measure at least one qubit into a classical bit, "
            "for example: c[0] = measure q[0];"
        )
    if len(params.observe) != circuit.num_clbits:
        bits = "1 classical bit" if circuit.num_clbits == 1 else f"{circuit.num_clbits} classical bits"
        raise ParamError(
            f'observe "{_short(params.observe)}" has {len(params.observe)} characters but the circuit has {bits}; '
            "give one character (0 or 1) per classical bit"
        )


def load_circuit(params: ParameterSweepParams) -> QuantumCircuit:
    """The circuit of ``params``: :func:`parse_circuit`, then :func:`check_circuit`."""
    circuit = parse_circuit(params.circuit)
    check_circuit(circuit, params)
    return circuit


# --- the grid and its circuits ---------------------------------------------------------------


def axis_values(axis: SweepAxis) -> list[float]:
    """The ``points`` evenly spaced values of one swept parameter, from ``start`` to ``stop`` exactly."""
    last = axis.points - 1
    values = [axis.start + (axis.stop - axis.start) * index / last for index in range(axis.points)]
    values[-1] = float(axis.stop)
    return values


def grid_points(sweep: Sequence[SweepAxis]) -> list[tuple[float, ...]]:
    """Every point of the grid, one value per swept parameter.

    With two parameters this is every combination, with the first parameter outermost: all values of
    the second are run for the first value of the first, then for its second value, and so on.
    """
    points: list[tuple[float, ...]] = [()]
    for axis in sweep:
        points = [(*point, value) for point in points for value in axis_values(axis)]
    return points


def bind_circuit(circuit: QuantumCircuit, values: Mapping[str, float], name: str | None = None) -> QuantumCircuit:
    """A copy of ``circuit`` in which every parameter named in ``values`` has its number.

    Raises:
        ParamError: the circuit cannot be worked out at these values, for example because it divides
            by a parameter that is zero here.
    """
    from qiskit.exceptions import QiskitError

    try:
        bound = circuit.assign_parameters({str(key): float(value) for key, value in values.items()})
    except (ArithmeticError, QiskitError) as error:
        at = ", ".join(f"{key}={value:g}" for key, value in values.items())
        raise ParamError(f"the circuit cannot be worked out at {at}: {_plain_message(error)}") from None
    if name is not None:
        bound.name = name
    return bound


# --- the analysis ----------------------------------------------------------------------------


def outcome_probability(counts: Mapping[str, int], observe: str) -> tuple[float, int]:
    """The fraction of the shots that measured exactly ``observe``, and the number of shots.

    Spaces in a measured bitstring, which separate classical registers, are ignored.

    Raises:
        ValueError: a measured bitstring does not have as many bits as ``observe``.
    """
    shots = hits = 0
    for bitstring, count in counts.items():
        outcome = str(bitstring).replace(" ", "")
        if len(outcome) != len(observe):
            raise ValueError(
                f'the outcome "{_short(outcome)}" was measured, which has {len(outcome)} bits, '
                f'but the observed outcome "{_short(observe)}" has {len(observe)}'
            )
        shots += int(count)
        if outcome == observe:
            hits += int(count)
    return (hits / shots if shots else 0.0), shots


def _labels(values: Sequence[float]) -> list[str]:
    """The values written as briefly as still tells them apart."""
    for digits in range(6, 18):
        labels = [format(value, f".{digits}g") for value in values]
        if len(set(labels)) == len(labels):
            break
    return labels


def collect_counts(sweep: Sequence[SweepAxis], observe: str, counts: Sequence[Mapping[str, int]]) -> dict[str, Any]:
    """The probability of ``observe`` at every point of the grid, as curves and as rows.

    Args:
        sweep: the swept parameters.
        observe: the bitstring whose probability is wanted.
        counts: the counts of each circuit, in the order of :func:`grid_points`.

    Returns:
        ``{"names", "points", "probabilities", "shots", "x", "series", "rows"}``. ``series`` is a list
        of ``(name, probabilities along the first parameter)``: one called ``"measured"`` for a single
        swept parameter, and one per value of the second parameter, called ``"<name>=<value>"``, for
        two. ``rows`` has one row per grid point: the parameter values, the probability, the shots.
    """
    points = grid_points(sweep)
    if len(counts) != len(points):
        raise ValueError(f"there are {len(points)} grid points but {len(counts)} counts dictionaries")
    measured = [outcome_probability(one, observe) for one in counts]
    probabilities = [probability for probability, _ in measured]
    shots = [total for _, total in measured]
    if len(sweep) == 1:
        series = [("measured", probabilities)]
    else:
        second = sweep[1]
        series = [
            (f"{second.name}={label}", probabilities[index :: second.points])
            for index, label in enumerate(_labels(axis_values(second)))
        ]
    return {
        "names": [axis.name for axis in sweep],
        "points": points,
        "probabilities": probabilities,
        "shots": shots,
        "x": axis_values(sweep[0]),
        "series": series,
        "rows": [[*point, probability, total] for point, probability, total in zip(points, probabilities, shots)],
    }


# --- the template ----------------------------------------------------------------------------


def plan(params: ParameterSweepParams) -> RunPlan:
    """The circuit's own qubits; one circuit per point of the grid.

    The number of qubits is only known once the text has been read, so this parses it. That builds
    the one circuit the text describes and runs nothing; the grid is not built.
    """
    circuit = load_circuit(params)
    return RunPlan(
        num_qubits=circuit.num_qubits,
        num_circuits=math.prod(axis.points for axis in params.sweep),
        iterations=0,
    )


def run(params: ParameterSweepParams, ctx: FlowContext) -> dict[str, Any]:
    """Read the circuit, bind it at every point of the grid, run the circuits and collect the probability."""
    from qiskit.exceptions import QiskitError

    sweep, observe = list(params.sweep), params.observe
    names = [axis.name for axis in sweep]

    with ctx.step("parse", "Read the circuit") as step:
        circuit = load_circuit(params)
        step.update(
            num_qubits=int(circuit.num_qubits),
            num_clbits=int(circuit.num_clbits),
            parameters=sorted(parameter.name for parameter in circuit.parameters),
        )

    with ctx.step("bind", "Set the parameters at every point of the grid", swept=names) as step:
        circuits = []
        for index, point in enumerate(grid_points(sweep)):
            ctx.check_cancelled()
            circuits.append(bind_circuit(circuit, {**params.fixed, **dict(zip(names, point))}, name=f"sweep-{index}"))
        try:
            # written out now, so that a circuit that cannot be shown is refused before anything runs
            first_circuit = circuit_value(circuits[0])
        except QiskitError as error:
            raise ParamError(
                f"the circuit cannot be written back as OpenQASM 3 for the result: {_plain_message(error)}"
            ) from None
        step.update(circuits=len(circuits), depth=first_circuit["depth"])

    with ctx.step("run", "Run the circuits", kind="circuits"):
        all_counts = ctx.execute(circuits)

    with ctx.step("collect", "Work out the probability at every point") as step:
        collected = collect_counts(sweep, observe, all_counts)
        step.update(
            lowest_probability=min(collected["probabilities"]),
            highest_probability=max(collected["probabilities"]),
        )

    return {
        "curve": series_value(
            names[0],
            f'Probability of "{_short(observe)}"',
            [(name, collected["x"], values) for name, values in collected["series"]],
        ),
        "table": table_value([*names, *_RESERVED_NAMES], collected["rows"]),
        "circuit": first_circuit,
    }


SPEC = register(
    AlgorithmSpec(
        id="parameter-sweep",
        version="1.0.0",
        title="Parameter sweep",
        summary=(
            "Runs your own parametrised OpenQASM 3 circuit over a grid of parameter values and reports "
            "the probability of one measured bitstring at every point. One swept parameter gives a "
            "curve; a second one gives one curve per value. The circuit names its free parameters with "
            '"input float", and every one of them is either swept or given a fixed value.'
        ),
        category="sweep",
        params_model=ParameterSweepParams,
        outputs=(
            OutputSpec(
                "curve",
                "Probability against the swept parameter",
                "series",
                "The fraction of shots that measured the observed bitstring, against the first swept "
                'parameter: one curve ("measured"), or with two swept parameters one curve per value of '
                'the second, named "<name>=<value>".',
            ),
            OutputSpec(
                "table",
                "Grid points",
                "table",
                "One row per grid point: the value of each swept parameter, the probability of the "
                "observed bitstring, and the shots it was estimated from.",
            ),
            OutputSpec(
                "circuit",
                "Circuit",
                "circuit",
                "The circuit at the first grid point, with its parameter values set, as OpenQASM 3.",
            ),
        ),
        limits=LIMITS,
        run=run,
        plan=plan,
    )
)
