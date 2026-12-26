"""The process a circuit text is read in: what it answers, what stops it, and what it never does to its caller.

These tests start real processes, half a second each, and build circuits in them; nothing is run. The rules
a text is held to are tested in ``test_circuit_text.py``.
"""

import sys
import json
import time
import signal
import threading
import subprocess
import importlib.util
import multiprocessing
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("qiskit")
if importlib.util.find_spec("qiskit_qasm3_import") is None:
    pytest.skip("reading OpenQASM 3 needs the qiskit_qasm3_import package", allow_module_level=True)

from qbitbridge.sim import BackendSpec
from qbitbridge.algorithms import text_reader, circuit_text, parameter_sweep as sweep
from qbitbridge.sim.testing import fake_engine
from qbitbridge.algorithms.base import ParamError, RunCancelled, validate_params
from qbitbridge.algorithms.context import FlowContext
from qbitbridge.algorithms.outputs import circuit_value

HEADER = 'OPENQASM 3.0;\ninclude "stdgates.inc";\n'
START = HEADER + "input float theta;\ninput float phi;\nqubit[3] q;\nbit[2] c;\n"
END = "c[0] = measure q[0];\n"
ONE_GATE = START + "ry(theta) q[0];\nrx(phi) q[1];\n" + END

# Sixteen names and numbers, and more than ten seconds of work for Qiskit's symbol algebra, all of it with
# the interpreter lock held. No bound on the size of an angle that lets ordinary ones through refuses it.
SLOW_ANGLE = (
    "((theta*phi*theta + phi) * ((phi + (phi + theta)) * ((phi + theta*phi) + phi))"
    " * (0.7 + theta)) / ((theta + phi) + 3)"
)


@pytest.fixture(autouse=True)
def nothing_remembered():
    text_reader._facts_or_refusal.cache_clear()
    yield
    text_reader._facts_or_refusal.cache_clear()


@pytest.fixture
def processes(monkeypatch) -> list:
    """Every reader that is started during the test."""
    started = []
    popen = subprocess.Popen

    class Recorded(popen):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.environment = kwargs.get("env")
            started.append(self)

    monkeypatch.setattr(text_reader.subprocess, "Popen", Recorded)
    return started


# --- what it answers -----------------------------------------------------------------------------------


def test_facts_of_a_text():
    assert text_reader.read_facts(ONE_GATE) == circuit_text.CircuitFacts(3, 2, ("phi", "theta"), True)


# one circuit for every kind of statement that has a form of its own on the way back
TEXTS = {
    "gates": ONE_GATE,
    "an angle of both": START + "ry(theta / 2 + 3 * phi - pi / 4) q[0];\n" + END,
    "nested definitions": START
    + "gate low(a) x { rx(a / 2) x; }\ngate high(a, b) x, y { low(a + b) x; cp(b) x, y; low(-a) y; }\n"
    + "high(theta, phi) q[0], q[1];\nhigh(theta, 0.5) q[1], q[2];\n"
    + END,
    "modifiers": START + "ctrl @ rx(theta) q[0], q[1];\ninv @ ry(phi) q[0];\npow(2) @ x q[1];\n"
    "negctrl(2) @ x q[0], q[1], q[2];\n" + END,
    "branches": START + END + "if (c[0]) { ry(theta) q[1]; } else { rx(phi) q[1]; }\n",
    "loops": START + "for uint i in [0:3] { rx(theta) q[0]; }\nfor uint i in {2, 5} { ry(phi) q[1]; h q[0]; }\n"
    "for int i in [6:-2:0] { if (c[0]) { x q[0]; break; } }\n" + END,
    "loops with their variable": START + "for uint i in {2, 5} { ry(i * phi) q[1]; rx(theta) q[1]; }\n" + END,
    "times": START + "delay[10ns] q[0];\ndelay[2.5us] q;\ndelay[7dt] q[1];\ndelay[10ns] q[2];\nbox[1us] { x q[0]; }\n"
    "gate slow(a) w { rx(a) w; delay[3ms] w; }\nslow(theta) q[0];\nslow(phi) q[1];\n"
    + END
    + "if (c[0]) { delay[4ns] q[0]; }\nfor uint i in [0:1] { if (c[0]) { delay[5ns] q[1]; } }\n",
    "global phase": START + "gphase(theta);\nrx(phi) q[0];\n" + END,
    "an unused parameter": START + "ry(theta) q[0];\n" + END,
    "single bits": HEADER + "input float theta;\ninput float phi;\nqubit a;\nqubit[2] q;\nbit[1] c;\nbit d;\n"
    "ry(theta) a;\nrz(phi) q[1];\nd = measure a;\nc[0] = measure q[1];\n",
    "hardware qubits": HEADER
    + "input float theta;\ninput float phi;\nbit c;\nrx(theta) $2;\nrz(phi) $2;\nc = measure $2;\n",
    "the rest": START
    + "rx(theta + phi) q[2];\nbarrier q;\nreset q[2];\nh q;\nbox { x q[0]; }\n"
    + END
    + "if (c == 2) { x q[1]; }\nc = measure q[0:1];\n",
}


@pytest.mark.parametrize("name", TEXTS)
def test_the_circuits_are_the_ones_the_importer_builds(name):
    """What comes out of the other process is what reading and binding the text right here gives."""
    points = [{"theta": 0.5, "phi": 1.25}, {"theta": -2.0, "phi": 0.0}]
    bound = text_reader.read_bound(TEXTS[name], points)
    here = circuit_text.convert_text(TEXTS[name])
    expected = [circuit_text.bind_circuit(here, point) for point in points]
    assert bound.circuits == expected and bound.circuits[0] != bound.circuits[1]
    assert [circuit.name for circuit in bound.circuits] == ["sweep-0", "sweep-1"]
    assert bound.shown == circuit_value(expected[0]) == circuit_value(bound.circuits[0])
    for circuit in bound.circuits:
        assert not any(symbolic_angles(circuit))
        assert [(register.name, len(register)) for register in circuit.cregs] == [
            (register.name, len(register)) for register in here.cregs
        ]


def test_delays_keep_their_unit():
    """Qiskit's own format drops it, and then 10 ns read as 10 device ticks."""

    def delays(circuit):
        for one in circuit.data:
            if one.operation.name == "delay":
                yield one.operation.duration, one.operation.unit
            for inner in (*getattr(one.operation, "blocks", ()), getattr(one.operation, "_definition", None)):
                if inner is not None:
                    yield from delays(inner)

    points = [{"theta": 0.5, "phi": 1.25}, {"theta": 1.5, "phi": 1.25}]
    for circuit in text_reader.read_bound(TEXTS["times"], points).circuits:
        at_the_top = [(10, "ns"), *[(2.5, "us")] * 3, (7, "dt"), (10, "ns")]
        assert list(delays(circuit)) == [*at_the_top, (3, "ms"), (3, "ms"), (4, "ns"), (5, "ns")]


def symbolic_angles(circuit):
    """Every angle, at any depth, that is not a plain number."""
    from qiskit.circuit import ParameterExpression

    if isinstance(circuit.global_phase, ParameterExpression):
        yield circuit.global_phase
    for one in circuit.data:
        operation = one.operation
        yield from (value for value in operation.params if isinstance(value, ParameterExpression))
        for inner in (*getattr(operation, "blocks", ()), getattr(operation, "_definition", None)):
            if inner is not None:
                yield from symbolic_angles(inner)


def test_the_check_for_angles_that_are_not_numbers_looks_everywhere():
    assert len(list(symbolic_angles(circuit_text.convert_text(TEXTS["nested definitions"])))) >= 7


def test_parse_circuit_leaves_the_parameters_open():
    circuit = sweep.parse_circuit(ONE_GATE)
    assert sorted(parameter.name for parameter in circuit.parameters) == ["phi", "theta"]
    assert dict(circuit.count_ops()) == {"ry": 1, "rx": 1, "measure": 1}


def test_a_text_is_read_once_for_the_plan_and_the_run(processes):
    params = validate_params(
        sweep.SPEC,
        {
            "circuit": ONE_GATE,
            "sweep": [{"name": "theta", "start": 0, "stop": 1, "points": 3}],
            "fixed": {"phi": 0.5},
            "observe": "00",
        },
    )
    assert sweep.SPEC.plan(params).num_qubits == 3
    sweep.SPEC.plan(params)
    sweep.load_circuit(params)
    assert len(processes) == 1
    with fake_engine() as engine:
        sweep.SPEC.run(params, FlowContext(BackendSpec(), shots=10))
    assert len(processes) == 2  # one more, which sets the parameters at every point
    assert [round(float(one.data[1].operation.params[0]), 9) for one in engine.circuits] == [0.5] * 3


def test_refusals_are_the_same_sentences_and_are_remembered(processes):
    for text, words in (
        (ONE_GATE + "foo q[0];\n", "the circuit is not valid OpenQASM 3: line 10, column 1: gate 'foo' is not defined"),
        (ONE_GATE + "qubit[20000] w;\n", "the circuit declares more than 10000 qubits and classical bits"),
        (ONE_GATE + 'include "/etc/hostname";\n', 'the only file a circuit may include is "stdgates.inc"'),
    ):
        processes.clear()
        for _ in range(2):
            with pytest.raises(ParamError, match=words) as caught:
                text_reader.read_facts(text)
            assert "hostname" not in str(caught.value)
        assert len(processes) == 1


def test_a_point_where_the_circuit_cannot_be_worked_out_is_named():
    text = START + "rx(1 / theta) q[0];\n" + END
    with pytest.raises(ParamError, match="the circuit cannot be worked out at theta=0, phi=1: "):
        text_reader.read_bound(text, [{"theta": 1.0, "phi": 1.0}, {"theta": 0.0, "phi": 1.0}])


def test_a_circuit_that_cannot_be_written_back_is_refused(monkeypatch):
    from qiskit.qasm3 import QASM3ExporterError

    from qbitbridge.algorithms import outputs

    def unwritable(circuit):
        raise QASM3ExporterError("cannot write this to /srv/data/out.qasm")

    class Reply:
        def add(self, kind, content=b""):
            raise AssertionError("nothing is sent before the first circuit is written out")

    monkeypatch.setattr(outputs, "circuit_value", unwritable)
    circuit = circuit_text.convert_text(ONE_GATE)
    request = {"points": [{"theta": 1.0, "phi": 1.0}], "load_seconds": 60}
    with pytest.raises(ParamError, match="cannot be written back as OpenQASM 3 for the result") as caught:
        text_reader._add_circuits(Reply(), request, circuit)
    assert "srv" not in str(caught.value)


@pytest.mark.parametrize("missing", ["qiskit_qasm3_import", "openqasm3", "antlr4"])
def test_a_missing_package_is_not_blamed_on_the_text(monkeypatch, tmp_path, missing):
    # the reader looks for packages where this process does, so a broken one can be put first
    (tmp_path / f"{missing}.py").write_text(f"raise ImportError('no {missing} here')\n")
    monkeypatch.syspath_prepend(tmp_path)
    with pytest.raises(ImportError, match='needs the "qiskit-qasm3-import" package') as caught:
        text_reader.read_facts(ONE_GATE)
    assert 'the "sim" extra of QBitBridge installs both' in str(caught.value)


# --- hostile texts ----------------------------------------------------------------------------------------


def chain(levels: int, passed_on: str) -> str:
    text = START + "gate g0(a) x { rx(a) x; }\n"
    for level in range(1, levels):
        text += f"gate g{level}(a) x {{ g{level - 1}({passed_on}) x; }}\n"
    return text + f"g{levels - 1}(theta) q[0];\n" + END


def angle(text: str) -> str:
    return START + f"rx({text}) q[0];\n" + END


def doubling(levels: int) -> str:
    """Definitions of which each applies the one before twice: the last comes to ``2 ** levels`` gates."""
    definitions = "".join(f"gate g{n} w {{ g{n - 1} w; g{n - 1} w; }}\n" for n in range(1, levels + 1))
    return START + "gate g0 w { x w; }\n" + definitions + f"g{levels} q[0];\n" + END


HOSTILE = {
    "angles that grow through definitions": chain(10, "a + a / 3"),
    "angles that grow through many definitions": chain(300, "a + a / 3"),
    "a small angle that is hard to simplify": angle(SLOW_ANGLE),
    "the same with a loop variable": START
    + f"for uint i in [1:3] {{ rx({SLOW_ANGLE.replace('theta', 'i')}) q[0]; }}\n"
    + END,
    "brackets, very deep": angle("(" * 9000 + "theta" + ")" * 9000),
    "brackets, never closed": angle("(" * 9000 + "theta"),
    "a long sum of numbers": angle("+".join(["1"] * 9000)),
    "a long product of numbers": angle("*".join(["1.1"] * 4500)),
    "a long sum of names": angle("+".join(["theta"] * 3000)),
    "a huge power": angle("2 ** 999999999999"),
    "powers of powers": angle("9 ** 9 ** 9 ** 9 ** 9"),
    "a huge shift": angle("1 << 999999999999"),
    "a register sized by a shift": START + "qubit[1 << 40] w;\n" + END,
    "a huge number": angle("9" * 15000),
    "tiny gates that double": doubling(29),
    "tiny gates in loops": START + "for uint i in [0:9999] { for uint j in [0:9999] { x q[0]; } }\n" + END,
}


class Watcher(threading.Thread):
    """A thread that only wants to run every few milliseconds, and notes the longest time it could not."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.longest = 0.0
        self.ticks = 0
        self._done = threading.Event()

    def run(self) -> None:
        last = time.monotonic()
        while not self._done.wait(0.01):
            now = time.monotonic()
            self.longest = max(self.longest, now - last)
            self.ticks += 1
            last = now

    def __enter__(self) -> "Watcher":
        self.start()
        return self

    def __exit__(self, *details) -> None:
        self._done.set()
        self.join()


def test_no_text_keeps_the_other_threads_of_this_process_waiting(monkeypatch):
    """The texts are refused, each in a bounded time, while another thread of this process keeps running."""
    monkeypatch.setattr(text_reader, "READ_SECONDS", 4.0)

    def refusal(name: str) -> tuple[str, float]:
        assert len(HOSTILE[name]) <= sweep.MAX_CIRCUIT_CHARS
        started = time.monotonic()
        with pytest.raises(ParamError) as caught:
            text_reader.read_facts(HOSTILE[name])
        return str(caught.value), time.monotonic() - started

    with Watcher() as watcher, ThreadPoolExecutor(4) as pool:
        refusals = dict(zip(HOSTILE, pool.map(refusal, HOSTILE)))
    assert watcher.longest < 1.0, "another thread of this process had to wait"
    assert watcher.ticks > 50
    for name, (message, seconds) in refusals.items():
        assert message.startswith(("the circuit ", "an angle of the circuit ", "write the ")), (name, message)
        # the time allowed for reading, plus what it takes to start on a busy machine
        assert seconds < 4.0 + 20.0, name
    assert "more than 100 terms" in refusals["angles that grow through definitions"][0]
    assert "within 4 seconds" in refusals["a small angle that is hard to simplify"][0]
    assert "nested too deeply" in refusals["brackets, very deep"][0] or "within" in refusals["brackets, very deep"][0]


def test_setting_the_parameters_does_not_hold_the_caller_up_either(monkeypatch):
    monkeypatch.setattr(text_reader, "BIND_SECONDS", 2.0)
    points = [{"theta": 0.1 * number, "phi": 0.0} for number in range(256)]
    with Watcher() as watcher:
        # read in time, but too much work for every point of a large sweep
        with pytest.raises(text_reader.ReadTimeout, match="could not be prepared within 2 seconds; use fewer points"):
            text_reader.read_bound(doubling(12), points)
        # and an ordinary large sweep
        gates = START + "".join(f"rx(theta * {n}) q[{n % 3}];\ncx q[0], q[1];\n" for n in range(100)) + END
        monkeypatch.setattr(text_reader, "BIND_SECONDS", 60.0)
        assert len(text_reader.read_bound(gates, points).circuits) == 256
    assert watcher.longest < 1.0


def test_loading_many_large_circuits_lets_other_threads_in_between(monkeypatch):
    """Loading one takes milliseconds and holds the interpreter lock; hundreds in a row must not add up."""
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(8)
    for number in range(16_000):
        circuit.x(number % 8)
    content, _ = text_reader._dump(circuit, False)
    answer = [(text_reader._SHOWN, b"{}"), *[(text_reader._CIRCUIT, content)] * 256]
    monkeypatch.setattr(text_reader, "_ask", lambda *request: answer)
    with Watcher() as watcher:
        started = time.monotonic()
        assert len(text_reader.read_bound("", [{}] * 256).circuits) == 256
        took = time.monotonic() - started
    assert watcher.longest < took / 4


def test_a_text_that_takes_too_long_is_not_remembered_as_refused(monkeypatch, processes):
    monkeypatch.setattr(text_reader, "READ_SECONDS", 0.5)
    for _ in range(2):
        with pytest.raises(text_reader.ReadTimeout, match="could not be read within 0.5 seconds"):
            text_reader.read_facts(HOSTILE["a small angle that is hard to simplify"])
    assert len(processes) == 2
    assert [process.returncode for process in processes] == [-signal.SIGALRM] * 2  # the system ended them


def test_the_reader_is_stopped_also_when_this_process_ignores_and_blocks_the_alarm(monkeypatch, processes):
    """Both are inherited by a new program, and either would leave the reader without its time limit."""
    monkeypatch.setattr(text_reader, "READ_SECONDS", 0.5)
    previous = signal.signal(signal.SIGALRM, signal.SIG_IGN)
    mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
    try:
        with pytest.raises(text_reader.ReadTimeout):
            text_reader.read_facts(HOSTILE["a small angle that is hard to simplify"])
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, mask)
        signal.signal(signal.SIGALRM, previous)
    assert processes[0].returncode == -signal.SIGALRM


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the limit on memory is set on Linux")
def test_a_text_that_needs_too_much_memory_is_refused(monkeypatch):
    monkeypatch.setattr(text_reader, "MEMORY_BYTES", 16 * 1024**2)
    with pytest.raises(ParamError, match="needs more than 16 MB of memory"):
        text_reader.read_facts(doubling(12))


def test_a_sweep_whose_circuits_are_too_much_to_hand_over_is_refused(monkeypatch):
    monkeypatch.setattr(text_reader, "MAX_REPLY_BYTES", 3000)
    with pytest.raises(ParamError, match="too large to handle together; use fewer points or a smaller circuit"):
        text_reader.read_bound(ONE_GATE, [{"theta": 0.1, "phi": 0.2}] * 50)


# --- the process itself -------------------------------------------------------------------------------------


def test_the_reader_gets_no_secret_of_this_process(monkeypatch, processes):
    monkeypatch.setenv("SOME_API_TOKEN", "canary-token")
    monkeypatch.setenv("PREFECT_API_KEY", "canary-key")
    monkeypatch.setattr(
        text_reader,
        "_PROGRAM",
        "import os, sys, json; sys.stdin.read(); print(json.dumps([dict(os.environ), sys.argv, sys.orig_argv]))",
    )
    status, output, _ = text_reader._run_reader(b"{}", 60, None)
    environment, arguments, command = json.loads(output)
    assert status == 0 and arguments == ["-c"]
    allowed = {*text_reader.PASSED_ON, *text_reader._SINGLE_THREADED}
    assert set(environment) - {"LC_CTYPE"} <= allowed  # Python itself may set LC_CTYPE
    assert "canary" not in json.dumps([environment, arguments, command])
    assert processes[0].environment.keys() <= allowed


def test_a_reader_that_does_not_start_is_not_blamed_on_the_text(monkeypatch, caplog):
    monkeypatch.setattr(text_reader, "_PROGRAM", "raise SystemExit('no /srv/data/python here')")
    with pytest.raises(RuntimeError, match="the process that reads circuits could not be started") as caught:
        text_reader.read_facts(ONE_GATE)
    assert not isinstance(caught.value, ParamError) and "srv" not in str(caught.value)
    assert "no /srv/data/python here" in caplog.text  # whoever runs this process can find out why


def test_a_reader_that_dies_is_a_refusal(monkeypatch):
    dies = "import os, sys; sys.stdin.read(); os.write(1, b'R' + bytes(8)); os.abort()"
    monkeypatch.setattr(text_reader, "_PROGRAM", dies)
    with pytest.raises(ParamError, match="needs more than 2048 MB of memory, or makes the program that reads it fail"):
        text_reader.read_facts(ONE_GATE)


def test_what_the_caller_checks_meanwhile_stops_the_reader(processes):
    calls = []

    def check():
        calls.append(time.monotonic())
        if len(calls) == 3:
            raise RunCancelled("the run was cancelled")

    started = time.monotonic()
    with pytest.raises(RunCancelled):
        text_reader.read_bound(HOSTILE["a small angle that is hard to simplify"], [{"theta": 1, "phi": 1}], check=check)
    assert time.monotonic() - started < 10
    assert processes[0].returncode == -signal.SIGKILL  # nothing is left behind


def test_a_run_that_is_cancelled_while_its_circuits_are_prepared_stops(recorder):
    text = HOSTILE["a small angle that is hard to simplify"]
    params = validate_params(
        sweep.SPEC,
        {
            "circuit": text,
            "sweep": [{"name": "theta", "start": 0, "stop": 1, "points": 3}],
            "fixed": {"phi": 0.5},
            "observe": "00",
        },
    )
    cancelled = threading.Event()
    ctx = FlowContext(BackendSpec(), shots=10, reporter=recorder, is_cancelled=cancelled.is_set)
    facts = circuit_text.CircuitFacts(3, 2, ("phi", "theta"), True)
    with pytest.MonkeyPatch.context() as patch, pytest.raises(RunCancelled), fake_engine() as engine:
        patch.setattr(sweep, "read_facts", lambda source: facts)
        threading.Timer(1.0, cancelled.set).start()
        sweep.SPEC.run(params, ctx)
    assert engine.calls == []
    assert recorder.steps == [(1, "parse", "classical", "completed"), (2, "bind", "classical", "cancelled")]


def test_a_process_that_may_have_no_children_of_its_own_can_read_too():
    """The workers of a ``multiprocessing`` pool are daemons, like the worker processes Dask starts."""
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        assert pool.apply_async(text_reader.read_facts, (ONE_GATE,)).get(timeout=60).num_qubits == 3


@pytest.mark.slow
def test_a_dask_worker_process_can_read_too():
    distributed = pytest.importorskip("distributed")
    with distributed.LocalCluster(n_workers=1, threads_per_worker=2, dashboard_address=None) as cluster:
        with distributed.Client(cluster) as client:
            good = client.submit(text_reader.read_facts, ONE_GATE)
            bad = client.submit(text_reader.read_facts, chain(10, "a + a / 3"))
            assert good.result(timeout=120).num_qubits == 3
            assert isinstance(bad.exception(timeout=120), ParamError)
