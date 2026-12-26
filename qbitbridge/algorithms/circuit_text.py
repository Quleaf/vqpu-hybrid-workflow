"""Turn a circuit text that somebody else wrote into circuits, or refuse it.

The text is OpenQASM 3 and comes from whoever starts a run, so it is held to a few rules before it
becomes a circuit: it is OpenQASM 3.0 or 3.1, the only file it may include is ``stdgates.inc``, and
its registers, the number of operations it comes to and the size of its angles are bounded. Each
bound is worked out from the text or its syntax tree, before anything is built. The rules are the
template's own: they do not depend on what the parser at hand would accept.

No list of rules covers every text that takes a parser, an importer or an algebra library very long,
and these libraries hold Python's global interpreter lock while they work, which stops every thread
of the process. So the functions here that parse or convert (:func:`convert_text` and
:func:`bind_circuit`) are not called in the process that runs a template. They are called by
:mod:`qbitbridge.algorithms.text_reader`, in a process of their own that is stopped when it takes
too long or too much memory. What comes back from there are :class:`CircuitFacts` and circuits in
which every angle is a number.

:func:`refuse_foreign_includes` and :func:`refuse_other_versions` only look at the text. They take
no time and may be called anywhere.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any
from dataclasses import dataclass
from collections.abc import Mapping, Iterator, Sequence

from qbitbridge.sim import PRESERVE_GATES

from .base import ParamError

if TYPE_CHECKING:  # pragma: no cover
    from qiskit import QuantumCircuit

__all__ = [
    "MAX_ANGLE_TERMS",
    "MAX_BITS",
    "MAX_OPERATIONS",
    "MAX_POW_QUBITS",
    "CircuitFacts",
    "bind_circuit",
    "check_size",
    "convert_text",
    "facts_of",
    "plain_message",
    "refuse_foreign_includes",
    "refuse_other_versions",
    "require_importer",
    "short",
]

# What a circuit text may come to, checked on its syntax tree before a circuit is built from it:
# qubits and classical bits declared; operations once gate definitions are expanded, modifiers applied and
# loops unrolled; the qubits of a gate raised to a power, whose matrix is worked out when it is read; and
# the terms (names and numbers) of one angle once gate definitions are expanded.
# A text of the longest length allowed that writes every gate out stays well below MAX_OPERATIONS:
# that bound is there for definitions and loops, which multiply. An angle written out by hand has a
# handful of terms, and the work of simplifying one grows with a high power of their number.
MAX_BITS = 10_000
MAX_OPERATIONS = 20_000
MAX_POW_QUBITS = 7
MAX_ANGLE_TERMS = 100

# What a control makes of one operation in the definition of a gate: about this many operations, and in the
# case of a rotation about this many for each of several controls.
_OPERATIONS_PER_CONTROL = 8

# The gates of the language and of stdgates.inc that act on more than one qubit; those that turn a qubit about
# an axis by an angle, or are built from such turns; those of which a power is a gate of the same kind; and
# those that are one gate with any number of controls.
_LIBRARY_QUBITS = {
    **dict.fromkeys(("cx", "CX", "cy", "cz", "cp", "cphase", "crx", "cry", "crz", "ch", "cu", "swap"), 2),
    **dict.fromkeys(("ccx", "cswap"), 3),
    "gphase": 0,
}
_TURNS = frozenset({"rx", "ry", "rz", "crx", "cry", "crz", "cu", "u2", "u3", "U", "id"})
_KEEPS_ITS_KIND = frozenset({"rx", "ry", "rz", "p", "phase", "cp", "cphase", "z", "s", "sdg", "t", "tdg"})
_TAKES_CONTROLS = frozenset({"x", "cx", "CX", "ccx", "p", "phase", "cp", "cphase", "u1", "gphase"})

# The gates of stdgates.inc, and those of the language itself.
_IN_THE_INCLUDE = frozenset(
    "p x y z h s sdg t tdg sx rx ry rz cx cy cz cp crx cry crz ch swap ccx cswap cu CX phase cphase id u1 u2 u3".split()
)
_IN_THE_LANGUAGE = frozenset({"U", "gphase"})

# Sizes kept apart for one gate definition; beyond that they are merged into one that is at least as large.
_MAX_KEPT_SIZES = 256


def short(text: str, limit: int = 40) -> str:
    """``text``, cut where it is too long to quote in a message."""
    return text if len(text) <= limit else text[:limit] + "..."


# --- rules on the text itself ------------------------------------------------------------------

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
            f"the circuit says it is OpenQASM {short(declared, 20)}; only OpenQASM 3.0 and 3.1 can be read. "
            "Write the circuit in OpenQASM 3 and start it with: OPENQASM 3.0;"
        )


# --- rules on the syntax tree --------------------------------------------------------------------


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


def check_size(program: Any) -> None:
    """Refuse a syntax tree that would become too large a circuit, before any of it is built.

    Building is what costs: a register of a billion qubits is allocated as it is declared, a gate
    definition that calls another twice doubles in size at every level, and a gate raised to a power
    has its whole matrix worked out. None of that is bounded by the length of the text, and all of it
    would happen before the run's limits are looked at. So these are added up from the tree:

    * the qubits and classical bits declared, hardware qubits such as ``$7`` included, against
      :data:`MAX_BITS`;
    * the operations the circuit comes to, against :data:`MAX_OPERATIONS`: a call of a defined gate
      counts as its body does, a statement on a whole register counts once per qubit, the body of
      a ``for`` loop counts once per pass, and modifiers count what they build (see below);
    * the qubits of any gate under a ``pow`` modifier, against :data:`MAX_POW_QUBITS`. They are the qubits
      the gate is defined on, plus the controls put on it before. How many qubits the statement names
      does not matter: the matrix is worked out before anything notices that they are too few;
    * the controls a ``ctrl`` or ``negctrl`` modifier asks for, against the qubits the gate is given:
      they are allocated before anything notices, too;
    * the terms of the largest angle, against :data:`MAX_ANGLE_TERMS` (see :func:`_check_angles`).

    Modifiers apply from the gate outwards, and each works on what the one before it has built:

    * ``pow`` makes a matrix, which counts as its number of entries: it takes about as many gates to run;
    * ``ctrl`` and ``negctrl`` put their controls on every operation of a defined gate, one by one. Each
      then counts :data:`_OPERATIONS_PER_CONTROL` times, and if the gate turns qubits by angles, that many
      times for each control. Another ``ctrl`` in front takes apart what this has built, which grows with
      the square of the controls that are there, and does the same to all of it: ``ctrl(3) @`` comes to far
      less than ``ctrl @ ctrl @ ctrl @``;
    * ``inv`` builds the gate once more. The first one is as large as the gate, so only the others add up.

    The gates of ``stdgates.inc`` that Qiskit has with any number of controls, such as ``x`` and ``p``, stay
    one operation. Of the others, those on one qubit are one operation with one control, or with several if
    they are no rotation. Controls on a power are refused, because Qiskit cannot write such a gate down; the
    other order works and means the same.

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
                f'write the size of "{short(name)}" in the circuit as a plain whole number, for example [4]'
            )
        return value

    gates: dict[str, int] = {}  # defined gate -> operations one call of it comes to
    qubits_of = dict(_LIBRARY_QUBITS)  # gate -> the qubits it acts on, where it is not one
    turning = set(_TURNS)  # gates with a rotation somewhere in them

    def modified(gate: Any, name: str) -> int:
        """The operations one call of a gate comes to, with its modifiers."""
        operations, qubits = gates.get(name, 1), qubits_of.get(name, 1)
        of_library, turns = name not in gates, name in turning
        controls = rebuilt = 0
        is_inverse = is_matrix = False
        for modifier in reversed(gate.modifiers):
            if modifier.modifier is ast.GateModifierName.inv:
                rebuilt += operations if is_inverse else 0
                is_inverse = True
            elif modifier.modifier is ast.GateModifierName.pow:
                if qubits == 0:
                    raise ParamError("the circuit raises gphase to a power; multiply its angle instead")
                if qubits > MAX_POW_QUBITS:
                    raise ParamError(
                        f"the circuit raises a gate on {qubits} qubits to a power; pow is supported "
                        f"on at most {MAX_POW_QUBITS} qubits. Write the repeated gate out instead"
                    )
                if not (of_library and name in _KEEPS_ITS_KIND):
                    operations, is_matrix, of_library = 4**qubits, True, False
            else:
                number = 1 if modifier.argument is None else _plain_integer(modifier.argument)
                if number is None or number < 0:
                    raise ParamError(
                        "write the number of controls of a gate in the circuit as a plain whole number, "
                        "for example: ctrl(2) @ x q[0], q[1], q[2];"
                    )
                if number == 0:
                    continue
                if is_matrix:
                    raise ParamError(
                        "the circuit puts a control on a power of a gate, which is not supported; "
                        "write pow first, which means the same: pow(2) @ ctrl @ x q[0], q[1];"
                    )
                if not (of_library and name in _TAKES_CONTROLS):
                    each = max(number if turns else 1, controls**2)
                    if of_library and controls == 0:
                        operations = _OPERATIONS_PER_CONTROL ** (qubits - 1 if each == 1 else qubits) * each
                    else:
                        operations *= _OPERATIONS_PER_CONTROL * each
                    turns = True
                qubits, controls = qubits + number, controls + number
            operations = min(operations, MAX_OPERATIONS + 1)
        if controls > len(gate.qubits):
            raise ParamError(
                f"the circuit puts {controls} controls on a gate that is given {len(gate.qubits)} qubits; "
                "a controlled gate needs one qubit for each control and its own qubits besides"
            )
        return operations + rebuilt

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

    def count(statements: Sequence[Any], in_definition: bool = False) -> int:
        operations = 0
        for statement in statements:
            if isinstance(statement, ast.QuantumGateDefinition):
                # a definition is built once where it stands, whether or not it is ever called
                name, one = statement.name.name, max(1, count(statement.body, in_definition=True))
                gates[name], qubits_of[name] = one, len(statement.qubits)
                calls = [node for node in _walk(statement.body) if isinstance(node, ast.QuantumGate)]
                if any(call.modifiers or call.name.name in turning for call in calls):
                    turning.add(name)
            elif isinstance(statement, (ast.QuantumGate, ast.QuantumPhase)):
                # inside a definition a name is one of its own qubits, also when a register is called the same
                times = 1 if in_definition else broadcast(statement.qubits)
                name = statement.name.name if isinstance(statement, ast.QuantumGate) else "gphase"
                one = modified(statement, name) * times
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
            "expanded, its modifiers applied and its loops unrolled, which is more than a sweep circuit may have"
        )
    _check_angles(program)


@dataclass(frozen=True)
class _Size:
    """How large an angle is: terms of its own, and how often it uses each parameter of its gate definition.

    ``a + a / 3 + theta`` in the body of ``gate g(a) q`` is ``fixed=2`` (the 3 and theta) and
    ``uses={"a": 2}``. A part made of numbers alone is worked out as it is read and counts as one term.
    """

    fixed: int
    uses: tuple[tuple[str, int], ...] = ()
    is_number: bool = False

    @property
    def terms(self) -> int:
        """The terms of the angle when every parameter it uses is one term."""
        return self.fixed + sum(times for _, times in self.uses)

    def put_together(self, other: _Size) -> _Size:
        """The size of an angle with these two parts."""
        if self.is_number and other.is_number:
            return self
        uses = dict(self.uses)
        for name, times in other.uses:
            uses[name] = uses.get(name, 0) + times
        return _Size(self.fixed + other.fixed, tuple(sorted(uses.items())))

    def given(self, arguments: Mapping[str, _Size]) -> _Size:
        """The size once every parameter is replaced by the angle it is called with."""
        fixed, uses = self.fixed, {}
        for name, times in self.uses:
            argument = arguments[name]
            fixed += times * argument.fixed
            for inner, inner_times in argument.uses:
                uses[inner] = uses.get(inner, 0) + times * inner_times
        return _Size(fixed, tuple(sorted(uses.items())))


def _check_angles(program: Any) -> None:
    """Refuse a syntax tree in which an angle grows beyond :data:`MAX_ANGLE_TERMS` terms.

    A gate definition that passes ``a + a / 3`` on to another one doubles the angle, so ten short
    definitions that call each other make one of a thousand terms, and simplifying that takes longer
    than anybody waits. Nothing is expanded to find out. Each definition is summed up by the sizes of
    the angles it leads to, as sums over its parameters, and a call puts the sizes of its arguments
    into those sums. Definitions come before their use, so one pass over the text is enough, and the
    first angle that is too large ends it: the numbers stay small whatever the text multiplies.

    Phases (``gphase``) that a definition or the circuit applies one after the other add up to one
    angle, so their terms are added up too.

    Raises:
        ParamError: an angle is too large.
    """
    from openqasm3 import ast

    numbers = (ast.IntegerLiteral, ast.FloatLiteral, ast.BooleanLiteral, ast.ImaginaryLiteral)
    constants = {"pi", "\u03c0", "tau", "\u03c4", "euler", "\u2107"}
    definitions: dict[str, tuple[list[str], list[_Size]]] = {}  # gate -> (its parameters, the sizes it leads to)

    def size_of(angle: Any, parameters: set[str]) -> _Size:
        if isinstance(angle, ast.BinaryExpression):
            return size_of(angle.lhs, parameters).put_together(size_of(angle.rhs, parameters))
        if isinstance(angle, ast.UnaryExpression):
            return size_of(angle.expression, parameters)
        if isinstance(angle, ast.Identifier):
            if angle.name in parameters:
                return _Size(0, ((angle.name, 1),))
            return _Size(1, is_number=angle.name in constants)
        if isinstance(angle, numbers):
            return _Size(1, is_number=True)
        # nothing else is an angle the importer reads; whatever it is, it is as large as it is written
        return _Size(sum(1 for _ in _walk(angle)))

    def allowed(size: _Size) -> _Size:
        if size.terms > MAX_ANGLE_TERMS:
            raise ParamError(
                f"an angle of the circuit comes to more than {MAX_ANGLE_TERMS} terms once its gate definitions "
                "are expanded, which is more than a sweep circuit may have"
            )
        return size

    def sizes_in(statements: Any, parameters: set[str]) -> list[_Size]:
        """The sizes of all angles that the statements lead to, each once."""
        sizes: dict[_Size, None] = {}
        phase = _Size(0)
        for node in _walk(statements):
            if isinstance(node, ast.QuantumPhase):
                applied = size_of(node.argument, parameters)
                if not applied.is_number:  # numbers are added up to one, however many there are
                    phase = allowed(phase.put_together(applied))
            elif isinstance(node, ast.QuantumGate):
                arguments = [allowed(size_of(argument, parameters)) for argument in node.arguments]
                sizes.update(dict.fromkeys(arguments))
                names, inner = definitions.get(node.name.name, ([], []))
                if len(names) == len(arguments):  # a call that does not fit is the importer's to report
                    values = dict(zip(names, arguments))
                    sizes.update(dict.fromkeys(allowed(size.given(values)) for size in inner))
        sizes[phase] = None
        if len(sizes) <= _MAX_KEPT_SIZES:
            return list(sizes)
        most: dict[str, int] = {}
        for size in sizes:
            for name, times in size.uses:
                most[name] = max(times, most.get(name, 0))
        return [_Size(max(size.fixed for size in sizes), tuple(sorted(most.items())))]

    for statement in program.statements:
        if isinstance(statement, ast.QuantumGateDefinition):
            parameters = [parameter.name for parameter in statement.arguments]
            definitions[statement.name.name] = (parameters, sizes_in(statement.body, set(parameters)))
    sizes_in([one for one in program.statements if not isinstance(one, ast.QuantumGateDefinition)], set())


def plain_message(error: BaseException) -> str:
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


@dataclass(frozen=True)
class _NewNames:
    """What :func:`_make_gates_unmistakable` called things.

    ``original`` maps every new name to the one in the text, and ``identity`` is the name of the gate that
    stands in for ``id``, or None when the text does not use it.
    """

    original: Mapping[str, str]
    identity: str | None = None

    def undo(self, message: str) -> str:
        """``message`` with the names the text uses."""
        return re.sub(r"\w+", lambda word: self.original.get(word[0], word[0]), message)


def _make_gates_unmistakable(program: Any) -> _NewNames:
    """Rewrite the gates of a text, in place, so that the importer and Qiskit cannot take them for something else.

    Three things go wrong without this, all of them without an error:

    * **Order of the angles.** Every published version of qiskit-qasm3-import (0.0.1 to 0.6.0) hands the
      angles of a call to the parameters of the gate in alphabetical order, not in the order they are
      declared in: ``gate my(z, a) q`` called as ``my(1, 2)`` gets ``a = 1`` and ``z = 2``. The parameters
      are therefore given names whose alphabetical order is the declared one, which is right for an importer
      with this defect and for one without. No two gates share such a name: Qiskit refuses to put an angle
      with a parameter ``a`` in the place of one half of ``z - a``.
    * **Names of the gates.** Qiskit's transpiler and the engines go by the name of a gate, and so does Qiskit
      when it puts a control on one. A gate the user calls ``rzz`` would be run as the rzz they know, whatever
      its body says. Every gate the text defines is given a name that ends in an underscore, which none of
      theirs does. A gate that ``stdgates.inc`` or the language has already keeps its name, so that the importer
      refuses the second definition.
    * **The identity.** The importer makes ``id`` a rotation by nothing, ``u(0, 0, 0)``. That is a gate with noise
      on it and not a native one everywhere. ``id`` becomes a gate of its own here, for which
      :func:`_restore_identities` puts Qiskit's identity. An inverse or a power of it is the identity itself.

    No new name can be one the text uses, because it ends in more underscores than any of those.
    """
    from openqasm3 import ast

    nodes = list(_walk(program))
    definitions = [node for node in nodes if isinstance(node, ast.QuantumGateDefinition)]
    calls = [node for node in nodes if isinstance(node, ast.QuantumGate)]
    used = [node.name for node in nodes if isinstance(node, ast.Identifier)]
    mark = "_" * (1 + max((len(name) - len(name.rstrip("_")) for name in used), default=0))
    includes = any(isinstance(node, ast.Include) for node in nodes)
    taken = _IN_THE_LANGUAGE | (_IN_THE_INCLUDE if includes else frozenset())

    original: dict[str, str] = {}
    for number, definition in enumerate(definitions):
        new = {
            parameter.name: f"_{index:05d}_{number}_{parameter.name}{mark}_"
            for index, parameter in enumerate(definition.arguments)
        }
        for node in (*definition.arguments, *_walk(definition.body)):
            if isinstance(node, ast.Identifier):
                node.name = new.get(node.name, node.name)
        original.update({renamed: name for name, renamed in new.items()})

    defined = {definition.name.name for definition in definitions} - taken
    original.update({name + mark: name for name in defined})
    for named in (*definitions, *calls):
        if named.name.name in defined:
            named.name.name += mark

    identity, found = "id" + mark, False
    controls = (ast.GateModifierName.ctrl, ast.GateModifierName.negctrl)
    for call in calls if includes else ():
        if call.name.name == "id" and not any(modifier.modifier in controls for modifier in call.modifiers):
            call.name.name, call.modifiers, found = identity, [], True
    if not found:
        return _NewNames(original)
    program.statements.insert(0, ast.QuantumGateDefinition(ast.Identifier(identity), [], [ast.Identifier("q")], []))
    return _NewNames({**original, identity: "id"}, identity)


def _restore_identities(circuit: QuantumCircuit, stand_in: str) -> QuantumCircuit:
    """Put Qiskit's identity for the gate called ``stand_in``, also in the definitions of gates and in blocks."""
    from qiskit.circuit import Gate
    from qiskit.circuit.library import IGate

    for position, instruction in enumerate(circuit.data):
        operation = instruction.operation
        if operation.name in (stand_in, f"{stand_in}_dg"):  # the second is what Qiskit calls its inverse
            operation = IGate()
        elif getattr(operation, "blocks", ()):
            operation = operation.replace_blocks([_restore_identities(block, stand_in) for block in operation.blocks])
        elif type(operation) is Gate and operation.definition is not None:
            operation.definition = _restore_identities(operation.definition, stand_in)
        else:
            continue
        circuit.data[position] = instruction.replace(operation=operation)
    return circuit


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


# --- from the tree to circuits -------------------------------------------------------------------


@dataclass(frozen=True)
class CircuitFacts:
    """What the template needs to know about a circuit before it runs it, as plain values.

    Attributes:
        num_qubits: the qubits the circuit declares.
        num_clbits: its classical bits, which is the length of a measured bitstring.
        parameters: the names of its input parameters, sorted.
        measures: whether it measures anything.
    """

    num_qubits: int
    num_clbits: int
    parameters: tuple[str, ...]
    measures: bool


def _has_measurement(circuit: QuantumCircuit) -> bool:
    """Whether the circuit measures anything, also inside the blocks of ``if`` and ``for``."""
    for instruction in circuit.data:
        if instruction.operation.name == "measure":
            return True
        if any(_has_measurement(block) for block in getattr(instruction.operation, "blocks", ())):
            return True
    return False


def facts_of(circuit: QuantumCircuit) -> CircuitFacts:
    """The :class:`CircuitFacts` of a circuit."""
    return CircuitFacts(
        num_qubits=int(circuit.num_qubits),
        num_clbits=int(circuit.num_clbits),
        parameters=tuple(sorted(parameter.name for parameter in circuit.parameters)),
        measures=_has_measurement(circuit),
    )


def _depends_on(circuit: QuantumCircuit, variable: Any) -> bool:
    """Whether an angle of the circuit, however deep, depends on ``variable``."""
    from qiskit.circuit import ParameterExpression

    phase = circuit.global_phase
    if isinstance(phase, ParameterExpression) and variable in phase.parameters:
        # The importer adds "variable - variable" to the phase of every loop body, so that a variable
        # nothing uses is known to the circuit all the same. That is zero whatever the variable is.
        if phase.parameters != {variable} or float(phase.assign(variable, 0.7390851332)) != 0.0:
            return True
    for instruction in circuit.data:
        operation = instruction.operation
        if any(isinstance(value, ParameterExpression) and variable in value.parameters for value in operation.params):
            return True
        if any(_depends_on(block, variable) for block in getattr(operation, "blocks", ())):
            return True
    return False


def _uses_a_loop_variable(circuit: QuantumCircuit) -> bool:
    """Whether a ``for`` loop of the circuit, however deep, has an angle that depends on its variable."""
    for instruction in circuit.data:
        operation = instruction.operation
        blocks = getattr(operation, "blocks", ())
        if operation.name == "for_loop" and operation.params[1] is not None:
            if any(_depends_on(block, operation.params[1]) for block in blocks):
                return True
        if any(_uses_a_loop_variable(block) for block in blocks):
            return True
    return False


def _drop_idle_loop_variables(circuit: QuantumCircuit) -> QuantumCircuit:
    """The circuit with the variable taken out of every ``for`` loop. No angle may depend on one."""
    from qiskit.circuit import ForLoopOp

    if not any(getattr(instruction.operation, "blocks", ()) for instruction in circuit.data):
        return circuit
    settled = circuit.copy_empty_like()
    for instruction in circuit.data:
        operation = instruction.operation
        if operation.name == "for_loop":
            passes, variable, body = operation.params
            if variable is not None:
                body = body.assign_parameters({variable: 0})
            operation = ForLoopOp(passes, None, _drop_idle_loop_variables(body), operation.label)
        elif getattr(operation, "blocks", ()):
            operation = operation.replace_blocks([_drop_idle_loop_variables(block) for block in operation.blocks])
        settled.append(operation, instruction.qubits, instruction.clbits)
    return settled


def _settle_loops(circuit: QuantumCircuit) -> QuantumCircuit:
    """The circuit without loop variables, its ``for`` loops written out if an angle depends on one.

    Such an angle is not a number even when every input parameter has its value, and no angle of a
    circuit that is handed on may be anything else (see the notes at the top of this module).
    """
    if _uses_a_loop_variable(circuit):
        from qiskit.transpiler import PassManager
        from qiskit.transpiler.passes import UnrollForLoops

        circuit = PassManager([UnrollForLoops()]).run(circuit)
        if _uses_a_loop_variable(circuit):
            raise ParamError(
                "a for loop of the circuit uses its variable in an angle and contains break or continue, "
                "which a sweep does not support; write the passes of the loop out instead"
            )
    return _drop_idle_loop_variables(circuit)


def require_importer() -> tuple[Any, Any]:
    """The importer and the parser module.

    Raises:
        ImportError: one of them is not installed; the message says what to install.
    """
    try:
        import qiskit_qasm3_import
        from openqasm3 import parser
    except ImportError as error:
        # a matter of the installation, not of the circuit: it is not reported as a bad parameter
        raise ImportError(
            'reading an OpenQASM 3 circuit needs the "qiskit-qasm3-import" package and the parser of '
            '"openqasm3"; the "sim" extra of QBitBridge installs both'
        ) from error
    return qiskit_qasm3_import, parser


def convert_text(source: str) -> QuantumCircuit:
    """Turn OpenQASM 3 source into a circuit, refusing a text that is not safe or not sensible to build.

    In this order: :func:`refuse_foreign_includes` and :func:`refuse_other_versions` on the text; the
    text is parsed into a syntax tree; the tree is checked for size (registers, operations, modified
    gates, angles) before anything is allocated; the gates it defines are renamed so that nothing takes
    them for others (:func:`_make_gates_unmistakable`); the tree is converted to a circuit. Each input
    parameter the text declares, used or not, is a parameter of the circuit. Classical bits declared
    one at a time next to registers are put in a register of their own, so that every engine writes
    one character per classical bit. Loops are written out where one uses its variable in an angle.

    This is the only place where OpenQASM 3 becomes a circuit. Do not call the importer, or
    ``qiskit.qasm3.loads``, which calls it, anywhere else.

    This works in the calling process and takes as long as it takes. For a text from somebody else
    use :mod:`qbitbridge.algorithms.text_reader`, which calls this where it can be stopped.

    Raises:
        ParamError: an include other than ``stdgates.inc``, a version other than 3.0 or 3.1, a
            circuit that is too large, or a text that is not valid OpenQASM 3. For the last of
            these the message carries the parser's own, with the line and column, and never a
            filesystem path.
        ImportError: the packages that read OpenQASM 3 are not installed; the message names them.
        MemoryError: there is not enough memory for the circuit.
    """
    refuse_foreign_includes(source)
    refuse_other_versions(source)
    qiskit_qasm3_import, parser = require_importer()
    from qiskit.exceptions import QiskitError

    understood = (parser.QASM3ParsingError, qiskit_qasm3_import.ConversionError, QiskitError)
    names = _NewNames({})
    try:
        # The two halves of qiskit.qasm3.loads, taken apart so that the size can be checked in between.
        program = parser.parse(source)
        check_size(program)
        names = _make_gates_unmistakable(program)
        circuit = qiskit_qasm3_import.convert(program)
        if names.identity is not None:
            circuit = _restore_identities(circuit, names.identity)
        circuit = _settle_loops(circuit)
    except (ParamError, ImportError, MemoryError):
        raise
    except RecursionError:
        raise ParamError(
            "the circuit could not be read: its brackets or gate definitions are nested too deeply"
        ) from None
    except understood as error:
        raise ParamError(f"the circuit is not valid OpenQASM 3: {names.undo(plain_message(error))}") from None
    except Exception as error:
        # a text the parser does not cope with; it reports that as an error of its own
        raise ParamError(
            f"the circuit could not be read as OpenQASM 3 ({type(error).__name__}: {names.undo(plain_message(error))})"
        ) from None
    _register_loose_bits(circuit)
    return circuit


def bind_circuit(circuit: QuantumCircuit, values: Mapping[str, float], name: str | None = None) -> QuantumCircuit:
    """A copy of ``circuit`` in which every parameter named in ``values`` has its number.

    The copy is marked to run gate for gate (see ``PRESERVE_GATES`` in :mod:`qbitbridge.sim`): whoever wrote
    the text may have repeated gates to see what the noise of the device makes of them.

    Raises:
        ParamError: the circuit cannot be worked out at these values, for example because it divides
            by a parameter that is zero here.
    """
    from qiskit.exceptions import QiskitError

    try:
        bound = circuit.assign_parameters({str(key): float(value) for key, value in values.items()})
    except (ArithmeticError, QiskitError) as error:
        at = ", ".join(f"{key}={value:g}" for key, value in values.items())
        raise ParamError(f"the circuit cannot be worked out at {at}: {plain_message(error)}") from None
    if name is not None:
        bound.name = name
    bound.metadata = {**(bound.metadata or {}), PRESERVE_GATES: True}
    return bound
