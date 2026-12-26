"""Read a circuit text in a process of its own, which is stopped when it takes too long or too much memory.

A text from somebody else can keep a parser, an importer or an algebra library busy for hours, and a
library that holds Python's global interpreter lock meanwhile stops every thread of the process it
runs in. So nothing that parses, converts or simplifies a user's text runs in the calling process.
Each request starts a short-lived Python process, the *reader*, which

* is a new program and not a copy of this process (``subprocess``, never ``fork``), so that it may
  be started from any thread, and from a Dask worker, whose processes may not have children of the
  ``multiprocessing`` kind;
* gets the text on its standard input and an environment of a few harmless variables
  (:data:`PASSED_ON`), so that no token or password of this process is within its reach;
* is stopped by the operating system once :data:`READ_SECONDS` for reading, or :data:`BIND_SECONDS`
  for setting the parameters, are used up. The time it takes to start and import Qiskit, which can
  be long on a cluster's shared file system, does not count and has a limit of its own;
* may use :data:`MEMORY_BYTES` of memory on top of what it needs to start (on Linux);
* answers with plain data: numbers, text, and circuits in Qiskit's own binary format (QPY). Nothing
  it sends is unpickled.

The circuits it sends have a number for every angle. The caller never holds an expression that a user
wrote: some with only a dozen terms keep Qiskit busy for minutes when they are loaded or bound.

The cost is that of starting Python and importing Qiskit, about half a second for a request.
:func:`read_facts` remembers its last few answers, so the plan and the run of the same parameters
ask once between them.
"""

from __future__ import annotations

import io
import os
import sys
import json
import time
import signal
import struct
import logging
import functools
import subprocess
from typing import TYPE_CHECKING, Any, BinaryIO
from dataclasses import asdict, dataclass
from collections.abc import Mapping, Callable, Sequence

from .base import ParamError
from .circuit_text import CircuitFacts

if TYPE_CHECKING:  # pragma: no cover
    from qiskit import QuantumCircuit

__all__ = [
    "BIND_SECONDS",
    "MAX_REPLY_BYTES",
    "MEMORY_BYTES",
    "PASSED_ON",
    "READ_SECONDS",
    "START_SECONDS",
    "BoundCircuits",
    "ReadTimeout",
    "read_bound",
    "read_facts",
]

logger = logging.getLogger(__name__)

# Wall-clock limits. The longest text allowed takes about four seconds to read.
READ_SECONDS = 30.0
BIND_SECONDS = 60.0
START_SECONDS = 120.0

MEMORY_BYTES = 2 * 1024**3

# What the reader may send back. A sweep of 256 points over a circuit of 20 000 gates comes to about
# 300 MB.
MAX_REPLY_BYTES = 512 * 1024**2

# A circuit that takes longer than this to load is not sent: the caller would have to load it too.
LOAD_SECONDS = 1.0

# The environment variables the reader gets, when they are set: how to find shared libraries and
# where to put temporary files. Everything else stays here.
PASSED_ON: tuple[str, ...] = (
    "PATH",
    "LD_LIBRARY_PATH",
    "LD_PRELOAD",
    "DYLD_LIBRARY_PATH",
    "SYSTEMROOT",
    "TMPDIR",
    "LANG",
    "LC_ALL",
)

# One thread for each library that would otherwise start one per core just to be imported.
_SINGLE_THREADED: Mapping[str, str] = {
    name: "1"
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "RAYON_NUM_THREADS")
}

# seconds between looks at the ``check`` of a caller while the reader works
_POLL_SECONDS = 0.2

# What the reader runs. "-I" keeps the environment and the current directory out of its import path;
# it gets this process's import path with the request instead, so that both use the same packages.
_PROGRAM = (
    "import sys, json; request = json.load(sys.stdin.buffer); sys.path[:] = request['path']; "
    "from qbitbridge.algorithms.text_reader import _answer; _answer(request)"
)

# The parts of an answer: one letter, the length, the content.
_FRAME = struct.Struct(">cQ")
_READY = b"R"  # the reader has started and looks at the text now
_FACTS = b"F"  # the circuit's CircuitFacts, as JSON
_SHOWN = b"S"  # the first circuit as an output value, as JSON
_DELAYS = b"D"  # how long the delays of the circuits are, as JSON (see _with_delays)
_CIRCUIT = b"C"  # one circuit, as QPY
_REFUSED = b"X"  # why the text is refused
_MISSING = b"M"  # which packages are not installed
_END = b"E"  # nothing is missing from the answer


@dataclass(frozen=True)
class BoundCircuits:
    """The circuits of a sweep.

    Attributes:
        circuits: one circuit per point, in the order of the points.
        shown: the first of them as a ``circuit`` output value.
    """

    circuits: list[QuantumCircuit]
    shown: dict


class ReadTimeout(ParamError):
    """Reading the text took too long. This is not remembered: on a machine that is less busy it may not."""


# --- the calling side ----------------------------------------------------------------------------


def _environment() -> dict[str, str]:
    """The environment of the reader: :data:`PASSED_ON`, and one thread per library."""
    return {**{name: os.environ[name] for name in PASSED_ON if name in os.environ}, **_SINGLE_THREADED}


def _run_reader(request: bytes, seconds: float, check: Callable[[], None] | None) -> tuple[int | None, bytes, bytes]:
    """Start a reader, give it ``request`` and collect ``(exit status, output, errors)``.

    The status is None when the reader had to be stopped from here because it was not done after
    ``seconds``. ``check`` is called a few times per second meanwhile; what it raises stops the
    reader and goes up.
    """
    if not sys.executable:
        raise RuntimeError("cannot start a process to read the circuit in: the Python executable is not known")
    process = subprocess.Popen(
        [sys.executable, "-I", "-c", _PROGRAM],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_environment(),
    )
    give_up = time.monotonic() + seconds
    to_send: bytes | None = request
    with process:
        try:
            while True:
                try:
                    output, errors = process.communicate(to_send, timeout=_POLL_SECONDS)
                    return process.returncode, output, errors
                except subprocess.TimeoutExpired as waited:
                    to_send = None  # it is on its way; only waiting is left
                    if check is not None:
                        check()
                    if time.monotonic() > give_up:
                        return None, waited.stdout or b"", waited.stderr or b""
        finally:
            if process.poll() is None:
                process.kill()


def _frames(output: bytes) -> list[tuple[bytes, memoryview]]:
    """The parts of an answer that arrived whole."""
    frames, position, view = [], 0, memoryview(output)
    while position + _FRAME.size <= len(output):
        kind, length = _FRAME.unpack_from(output, position)
        position += _FRAME.size
        if position + length > len(output):
            break
        frames.append((kind, view[position : position + length]))
        position += length
    return frames


def _ask(
    source: str, points: Sequence[Mapping[str, float]] | None, check: Callable[[], None] | None = None
) -> list[tuple[bytes, memoryview]]:
    """One request to a reader of its own: the parts of its answer, or the error the answer stands for.

    Raises:
        ParamError: the text is refused, takes too long or needs too much memory.
        ImportError: the packages that read OpenQASM 3 are not installed.
        RuntimeError: no reader could be started here, which is not the text's fault.
    """
    request = {
        "path": [os.path.abspath(entry) for entry in sys.path if isinstance(entry, str)],
        "source": source,
        "points": None if points is None else [dict(point) for point in points],
        "read_seconds": READ_SECONDS,
        "bind_seconds": BIND_SECONDS,
        "load_seconds": LOAD_SECONDS,
        "memory_bytes": MEMORY_BYTES,
        "reply_bytes": MAX_REPLY_BYTES,
    }
    working = READ_SECONDS + (BIND_SECONDS if points is not None else 0.0)
    status, output, errors = _run_reader(json.dumps(request).encode(), START_SECONDS + working, check)

    frames = _frames(output)
    kinds = [kind for kind, _ in frames]
    content = {kind: bytes(part) for kind, part in frames if kind in (_REFUSED, _MISSING)}
    if _REFUSED in content:
        raise ParamError(content[_REFUSED].decode())
    if _MISSING in content:
        raise ImportError(content[_MISSING].decode())
    if _END in kinds:
        return frames
    if _READY not in kinds:
        # it never got as far as looking at the text. The reason may name files, so it is for the log
        logger.warning("the process that reads circuits did not start: %s", errors.decode(errors="replace")[-2000:])
        raise RuntimeError("the process that reads circuits could not be started; the log of this process says why")
    if status is None or status == -getattr(signal, "SIGALRM", 0):
        if _FACTS in kinds:
            raise ReadTimeout(
                f"the circuits of the sweep could not be prepared within {BIND_SECONDS:g} seconds; "
                "use fewer points, a smaller circuit or simpler angles"
            )
        raise ReadTimeout(
            f"the circuit could not be read within {READ_SECONDS:g} seconds; "
            "give it simpler angles, gate definitions and loops"
        )
    # the text brought the process down: a library that is out of memory or stack may end it on the spot
    logger.warning("the process that reads circuits stopped with status %s", status)
    raise ParamError(
        f"the circuit could not be read: it needs more than {MEMORY_BYTES // 1024**2} MB of memory, or makes the "
        "program that reads it fail; give it simpler angles, gate definitions and loops"
    )


def _inner_circuits(operation: Any) -> list[QuantumCircuit]:
    """The blocks of a branch or a loop, or the definition of a gate."""
    inner = [*getattr(operation, "blocks", ()), getattr(operation, "_definition", None)]
    return [circuit for circuit in inner if circuit is not None]


def _has_delays(circuit: QuantumCircuit) -> bool:
    return "delay" in circuit.count_ops() or any(
        _has_delays(inner) for instruction in circuit.data for inner in _inner_circuits(instruction.operation)
    )


def _with_delays(circuit: QuantumCircuit, replace: Callable[[Any], Any]) -> QuantumCircuit:
    """The circuit with every ``delay``, also in branches, loops and gate definitions, passed through ``replace``.

    QPY keeps the number of a delay and drops its unit: ten nanoseconds come back as ten device
    ticks. So a delay travels as its place in a table, which holds the durations with their units.
    """
    if not _has_delays(circuit):
        return circuit
    replaced = circuit.copy_empty_like()
    for instruction in circuit.data:
        operation = instruction.operation
        if operation.name == "delay":
            operation = replace(operation)
        elif getattr(operation, "blocks", ()):
            operation = operation.replace_blocks([_with_delays(block, replace) for block in operation.blocks])
        elif getattr(operation, "_definition", None) is not None:
            definition = _with_delays(operation._definition, replace)
            if definition is not operation._definition:
                operation = operation.to_mutable()
                operation.definition = definition
        replaced.append(operation, instruction.qubits, instruction.clbits)
    return replaced


def _load(content: Any, delays: Sequence[Sequence[Any]]) -> QuantumCircuit:
    """The circuit of one answer."""
    from qiskit import qpy
    from qiskit.circuit import Delay

    (circuit,) = qpy.load(io.BytesIO(content))
    if not delays:
        return circuit

    def as_written(delay: Any) -> Any:
        duration, unit = delays[int(delay.params[0])]
        return Delay(duration, unit)

    return _with_delays(circuit, as_written)


@functools.lru_cache(maxsize=8)
def _facts_or_refusal(source: str) -> CircuitFacts | str:
    try:
        frames = _ask(source, None)
    except ReadTimeout:
        raise
    except ParamError as refusal:
        return str(refusal)
    facts = json.loads(bytes(next(part for kind, part in frames if kind == _FACTS)))
    return CircuitFacts(**{**facts, "parameters": tuple(facts["parameters"])})


def read_facts(source: str) -> CircuitFacts:
    """What the circuit text ``source`` describes, or why it is refused.

    The answers for the last few texts are remembered, refusals included.

    Raises:
        ParamError: the text is refused (see :func:`qbitbridge.algorithms.circuit_text.convert_text`),
            or could not be read within the limits of time and memory.
        ImportError: the packages that read OpenQASM 3 are not installed; the message names them.
        RuntimeError: no process could be started to read it in.
    """
    answer = _facts_or_refusal(source)
    if isinstance(answer, str):
        raise ParamError(answer)
    return answer


def read_bound(
    source: str, points: Sequence[Mapping[str, float]], *, check: Callable[[], None] | None = None
) -> BoundCircuits:
    """The circuit of the text ``source`` at every one of ``points``.

    Args:
        source: the circuit as OpenQASM 3.
        points: at least one mapping from the names of the circuit's input parameters to numbers.
        check: called a few times per second while the caller waits. What it raises ends the request.

    Raises:
        ParamError: as :func:`read_facts`, or the circuit cannot be worked out at one of the points,
            cannot be written back as OpenQASM 3, or comes to more than :data:`MAX_REPLY_BYTES` over
            all points.
        ImportError, RuntimeError: as :func:`read_facts`.
    """
    frames = _ask(source, points, check)
    circuits: list[QuantumCircuit] = []
    delays: list = []
    for kind, part in frames:
        if kind == _DELAYS:
            delays = json.loads(bytes(part))
        elif kind == _CIRCUIT:
            if check is not None:
                check()
            circuits.append(_load(part, delays))
            # Loading holds the interpreter lock and takes it back at once for the next circuit: with many
            # circuits other threads would not run for a second. This lets them in between two.
            time.sleep(0)
    return BoundCircuits(circuits, json.loads(bytes(next(part for kind, part in frames if kind == _SHOWN))))


# --- the reader's side: runs in the process that _PROGRAM starts -----------------------------------


def _stop_after(seconds: float) -> None:
    """Have the operating system end this process when ``seconds`` have passed, whatever it is doing."""
    if not hasattr(signal, "setitimer"):
        return  # no such timer here: the caller stops the process
    # a new program inherits a signal that its parent ignores or blocks; this one has to arrive, and
    # nothing in Python may have to run for it to take effect
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGALRM})
    signal.setitimer(signal.ITIMER_REAL, seconds)


def _allow_memory(extra: int) -> None:
    """Let this process take up to ``extra`` bytes more than it has now, where the system can tell."""
    try:
        import resource

        with open("/proc/self/statm") as sizes:
            now = int(sizes.read().split()[0]) * resource.getpagesize()
        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        most = now + int(extra)
        if hard != resource.RLIM_INFINITY:
            most = min(most, hard)
        resource.setrlimit(resource.RLIMIT_AS, (most, most))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except (ImportError, OSError, ValueError):
        pass  # not Linux: the limits on time and on the text itself remain


class _Reply:
    """The answer as it is written, held to its largest size."""

    def __init__(self, stream: BinaryIO, most: int) -> None:
        self._stream = stream
        self._left = most

    def add(self, kind: bytes, content: bytes = b"") -> None:
        self._left -= len(content)
        if self._left < 0:
            raise ParamError(
                "the circuits of the sweep are too large to handle together; use fewer points or a smaller circuit"
            )
        self._stream.write(_FRAME.pack(kind, len(content)))
        self._stream.write(content)
        self._stream.flush()


def _dump(circuit: QuantumCircuit, has_delays: bool) -> tuple[bytes, list]:
    """What :func:`_load` turns back into the circuit."""
    from qiskit import qpy
    from qiskit.circuit import Delay

    delays: list = []

    def as_place(delay: Any) -> Any:
        delays.append([delay.duration, delay.unit])
        return Delay(len(delays) - 1, "dt")

    stream = io.BytesIO()
    qpy.dump(_with_delays(circuit, as_place) if has_delays else circuit, stream)
    return stream.getvalue(), delays


def _add_circuits(reply: _Reply, request: dict, circuit: QuantumCircuit) -> None:
    """Set the parameters at every point and send the circuits."""
    from qiskit.exceptions import QiskitError

    from .outputs import circuit_value
    from .circuit_text import bind_circuit, plain_message

    has_delays = _has_delays(circuit)  # asked once: the circuits of a sweep differ in their numbers only
    for index, point in enumerate(request["points"]):
        bound = bind_circuit(circuit, point, name=f"sweep-{index}")
        content, delays = _dump(bound, has_delays)
        if index == 0:
            # What the caller is about to do with every circuit is done here once first, where it can
            # be stopped.
            started = time.monotonic()
            _load(content, delays)
            if time.monotonic() - started > request["load_seconds"]:
                raise ParamError("the circuit is too large to handle; give it fewer or simpler gate definitions")
            try:
                shown = circuit_value(bound)
            except QiskitError as error:
                raise ParamError(
                    f"the circuit cannot be written back as OpenQASM 3 for the result: {plain_message(error)}"
                ) from None
            reply.add(_SHOWN, json.dumps(shown).encode())
            if delays:  # a delay does not depend on the parameters, so this holds for every point
                reply.add(_DELAYS, json.dumps(delays).encode())
        reply.add(_CIRCUIT, content)


def _answer(request: dict[str, Any]) -> None:
    """Read the text of one request and write the answer to standard output."""
    # nothing a library prints may get between the parts of the answer
    stream = os.fdopen(os.dup(1), "wb")
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    reply = _Reply(stream, int(request["reply_bytes"]))

    from .circuit_text import facts_of, convert_text, plain_message, require_importer

    try:
        require_importer()
    except ImportError as error:
        reply.add(_MISSING, str(error).encode())
        return
    # everything needed is imported: from here on it is the text that takes time and memory
    _allow_memory(request["memory_bytes"])
    _stop_after(request["read_seconds"])
    reply.add(_READY)
    try:
        circuit = convert_text(request["source"])
        reply.add(_FACTS, json.dumps(asdict(facts_of(circuit))).encode())
        if request["points"] is not None:
            _stop_after(request["bind_seconds"])
            _add_circuits(reply, request, circuit)
        reply.add(_END)
        return
    except ParamError as error:
        refusal = str(error)
    except MemoryError:
        refusal = (
            f"the circuit needs more than {int(request['memory_bytes']) // 1024**2} MB of memory; "
            "give it simpler angles, gate definitions and loops"
        )
    except RecursionError:
        refusal = "the circuit could not be worked out: its gate definitions or loops are nested too deeply"
    except Exception as error:
        refusal = f"the circuit could not be worked out ({type(error).__name__}: {plain_message(error)})"
    _Reply(stream, sys.maxsize).add(_REFUSED, refusal.encode(errors="replace"))
