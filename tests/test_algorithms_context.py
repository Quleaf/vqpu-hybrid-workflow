"""FlowContext: step reporting, cancellation, and executing circuits in bounded parallel batches.

The engine is the stand-in from ``qbitbridge.sim.testing``; nothing is simulated.
"""

import gc
import time
import logging
import weakref
import threading
import dataclasses
from types import SimpleNamespace

import pytest

from qbitbridge.sim import BackendSpec, EngineRunError
from qbitbridge.algorithms import batches, context as context_module, progress
from qbitbridge.sim.testing import fake_engine
from qbitbridge.algorithms.base import (
    Limits,
    OutputSpec,
    OutputError,
    RunCancelled,
    LimitExceeded,
)
from qbitbridge.algorithms.context import (
    Reporter,
    StepHandle,
    FlowContext,
    NullReporter,
    LoggingReporter,
)

qiskit = pytest.importorskip("qiskit")
from qiskit import QuantumCircuit


def named_circuit(name: str) -> QuantumCircuit:
    circuit = QuantumCircuit(1, 1, name=name)
    circuit.measure(0, 0)
    return circuit


def circuits(how_many: int) -> list[QuantumCircuit]:
    return [named_circuit(f"c{index}") for index in range(how_many)]


def name_as_counts(circuit, shots, seed):
    """The stand-in 'measures' the circuit's position, so order mix-ups show."""
    return {format(int(circuit.name[1:]), "04b"): shots}


def limits(max_parallel: int = 1, max_circuits: int = 100, max_run_seconds: int = 600) -> Limits:
    return Limits(
        max_qubits=8,
        max_circuits=max_circuits,
        max_iterations=0,
        max_parallel=max_parallel,
        max_run_seconds=max_run_seconds,
    )


class Switch:
    """A cancellation flag that can be flipped, or that flips itself after a number of engine calls."""

    def __init__(self, engine=None, after_calls: int | None = None) -> None:
        self.on = False
        self.engine = engine
        self.after_calls = after_calls

    def __call__(self) -> bool:
        if self.after_calls is not None and self.engine is not None:
            return len(self.engine.calls) >= self.after_calls
        return self.on


@pytest.fixture(autouse=True)
def one_circuit_per_batch(monkeypatch):
    """What follows is about batches, whatever is in them. How they are filled is in test_batch_sizes.py."""
    monkeypatch.setattr(FlowContext, "batch_size", 1)


# --- construction --------------------------------------------------------------------------------


def test_defaults_match_the_contract():
    ctx = FlowContext(backend=BackendSpec(), shots=100)
    assert isinstance(ctx.reporter, NullReporter)
    assert ctx.is_cancelled() is False
    assert ctx.limits is None
    assert ctx.usage == {"circuits": 0, "shots": 0, "engine_seconds": 0.0}
    assert ctx.flow_run_id is None
    assert [f.name for f in dataclasses.fields(FlowContext) if f.init] == [
        "backend",
        "shots",
        "reporter",
        "is_cancelled",
        "limits",
        "usage",
    ]


def test_usage_is_not_shared_between_contexts():
    first, second = FlowContext(BackendSpec(), 1), FlowContext(BackendSpec(), 1)
    assert first.usage is not second.usage


def test_reporters_satisfy_the_protocol(recorder, batch_recorder):
    assert isinstance(NullReporter(), Reporter)
    assert isinstance(LoggingReporter(), Reporter)
    # batch_updated is optional: a reporter is one with it and without it
    assert not hasattr(recorder, "batch_updated") and isinstance(recorder, Reporter)
    assert isinstance(batch_recorder, Reporter)


def test_null_reporter_ignores_everything():
    reporter = NullReporter()
    assert reporter.step_started(1, "build", "Build", "classical", {}) is None
    assert reporter.step_updated(1, {}) is None
    assert reporter.step_finished(1, "completed", {}, 0.1) is None
    assert reporter.output("counts", {}) is None
    assert reporter.batch_updated({}) is None


def test_logging_reporter_logs_each_call(caplog):
    reporter = LoggingReporter()
    with caplog.at_level(logging.INFO, logger="qbitbridge.algorithms"):
        reporter.step_started(1, "build", "Build the circuit", "classical", {"qubits": 3})
        reporter.step_updated(1, {"qubits": 3, "done": 1})
        reporter.step_finished(1, "completed", {"qubits": 3}, 0.25)
        reporter.output("counts", {"counts": {"0": 1}, "shots": 1})
    text = caplog.text
    assert len(caplog.records) == 4
    assert "Build the circuit" in text and "build" in text
    assert "completed" in text and "0.25" in text
    assert "counts" in text


def test_logging_reporter_keeps_the_batches_to_the_debug_level(caplog):
    ctx = FlowContext(BackendSpec(), shots=10, reporter=LoggingReporter())
    with caplog.at_level(logging.INFO, logger="qbitbridge.algorithms"), fake_engine(name_as_counts):
        ctx.execute(circuits(1))
    assert caplog.records == []
    with caplog.at_level(logging.DEBUG, logger="qbitbridge.algorithms"), fake_engine(name_as_counts):
        ctx.execute(circuits(1))
    said = [record.getMessage() for record in caplog.records if record.getMessage().startswith("batch 2: ")]
    assert "waiting" in said[0] and "running" in said[1] and "completed" in said[-1]


# --- steps ---------------------------------------------------------------------------------------


def test_steps_are_numbered_from_one_and_reported(recorder):
    ctx = FlowContext(BackendSpec(), 100, reporter=recorder)
    with ctx.step("build", "Build the circuit", qubits=3) as first:
        assert isinstance(first, StepHandle) and first.seq == 1
    with ctx.step("run", "Run it", kind="circuits") as second:
        assert second.seq == 2

    started = recorder.named("step_started")
    assert started == [
        ("step_started", 1, "build", "Build the circuit", "classical", {"qubits": 3}),
        ("step_started", 2, "run", "Run it", "circuits", {}),
    ]
    finished = recorder.named("step_finished")
    assert [(event[1], event[2], event[3]) for event in finished] == [
        (1, "completed", {"qubits": 3}),
        (2, "completed", {}),
    ]
    assert all(event[4] >= 0.0 for event in finished)
    # each step finishes before the next one starts
    assert [event[0] for event in recorder.events] == ["step_started", "step_finished"] * 2


def test_step_seconds_measure_the_body(recorder):
    ctx = FlowContext(BackendSpec(), 100, reporter=recorder)
    with ctx.step("wait", "Wait"):
        time.sleep(0.05)
    assert 0.04 <= recorder.named("step_finished")[0][4] < 5.0


def test_update_merges_detail_and_reports_all_of_it(recorder):
    ctx = FlowContext(BackendSpec(), 100, reporter=recorder)
    with ctx.step("optimise", "Optimise", iteration=0) as step:
        step.update(iteration=1, cost=-0.5)
        step.update(cost=-0.75)
    assert recorder.named("step_updated") == [
        ("step_updated", 1, {"iteration": 1, "cost": -0.5}),
        ("step_updated", 1, {"iteration": 1, "cost": -0.75}),
    ]
    assert recorder.named("step_finished")[0][3] == {"iteration": 1, "cost": -0.75}


def test_a_failing_step_is_reported_failed_and_the_error_re_raised(recorder):
    ctx = FlowContext(BackendSpec(), 100, reporter=recorder)
    boom = RuntimeError("the oracle is empty")
    with pytest.raises(RuntimeError) as caught, ctx.step("build", "Build"):
        raise boom
    assert caught.value is boom
    (finished,) = recorder.named("step_finished")
    assert finished[1:3] == (1, "failed")
    assert "the oracle is empty" in finished[3]["error"]
    # the next step still gets the next number
    with ctx.step("again", "Again") as step:
        assert step.seq == 2


def test_cancellation_inside_a_step_is_reported_cancelled(recorder):
    switch = Switch()
    ctx = FlowContext(BackendSpec(), 100, reporter=recorder, is_cancelled=switch)
    with pytest.raises(RunCancelled), ctx.step("run", "Run", kind="circuits"):
        switch.on = True
        ctx.check_cancelled()
    assert recorder.steps == [(1, "run", "circuits", "cancelled")]
    assert "error" not in recorder.named("step_finished")[0][3]


def test_a_cancelled_run_does_not_start_another_step(recorder):
    switch = Switch()
    switch.on = True
    ctx = FlowContext(BackendSpec(), 100, reporter=recorder, is_cancelled=switch)
    entered = []
    with pytest.raises(RunCancelled), ctx.step("build", "Build"):
        entered.append(True)
    assert not entered and recorder.events == []


def test_check_cancelled():
    switch = Switch()
    ctx = FlowContext(BackendSpec(), 100, is_cancelled=switch)
    ctx.check_cancelled()
    switch.on = True
    with pytest.raises(RunCancelled):
        ctx.check_cancelled()


def test_unknown_step_kind_is_refused(recorder):
    ctx = FlowContext(BackendSpec(), 100, reporter=recorder)
    with pytest.raises(ValueError, match="kind"):
        with ctx.step("x", "X", kind="quantum"):
            pass
    assert recorder.events == []


def test_a_broken_reporter_does_not_break_the_run(caplog):
    class Broken:
        def step_started(self, *args):
            raise ConnectionError("server unreachable")

        step_updated = step_finished = output = step_started

    ctx = FlowContext(BackendSpec(), 100, reporter=Broken())
    with caplog.at_level(logging.WARNING, logger="qbitbridge.algorithms"):
        with ctx.step("build", "Build") as step:
            step.update(done=1)
        ctx.output("anything", {"text": "x"})
    assert "server unreachable" in caplog.text


def test_output_goes_to_the_reporter(recorder):
    ctx = FlowContext(BackendSpec(), 100, reporter=recorder)
    ctx.output("note", {"text": "first"})
    ctx.output("note", {"text": "second"})
    assert recorder.outputs == {"note": {"text": "second"}}


def test_output_is_validated_once_the_context_knows_the_declared_outputs(recorder):
    ctx = FlowContext(BackendSpec(), 100, reporter=recorder)
    ctx._bind(limits(), (OutputSpec("note", "Note", "text"),))
    ctx.output("note", {"text": "fine"})
    with pytest.raises(OutputError, match="note"):
        ctx.output("note", {"text": 5})
    with pytest.raises(OutputError, match="undeclared"):
        ctx.output("other", {"text": "x"})
    assert recorder.outputs == {"note": {"text": "fine"}}


# --- execute, without a flow: batches run one after another in this thread ---------------------------


def test_execute_returns_counts_in_input_order():
    ctx = FlowContext(BackendSpec(), shots=30)
    with fake_engine(name_as_counts) as engine:
        counts = ctx.execute(circuits(5))
    assert counts == [{format(index, "04b"): 30} for index in range(5)]
    assert [circuit.name for circuit in engine.circuits] == [f"c{index}" for index in range(5)]


def test_execute_accounts_for_what_it_ran():
    ctx = FlowContext(BackendSpec(), shots=30)
    with fake_engine(name_as_counts, delay=0.01):
        ctx.execute(circuits(3))
        assert ctx.usage["circuits"] == 3 and ctx.usage["shots"] == 90
        assert ctx.usage["engine_seconds"] >= 0.03
        ctx.execute(circuits(2), shots=5)
    assert ctx.usage["circuits"] == 5 and ctx.usage["shots"] == 100
    assert isinstance(ctx.usage["engine_seconds"], float)


def test_execute_uses_the_context_shots_unless_told_otherwise():
    ctx = FlowContext(BackendSpec(), shots=30)
    with fake_engine(name_as_counts) as engine:
        ctx.execute(circuits(1))
        ctx.execute(circuits(1), shots=7)
    assert [call.shots for call in engine.calls] == [30, 7]


def test_execute_with_no_circuits_returns_an_empty_list():
    ctx = FlowContext(BackendSpec(), shots=30)
    with fake_engine() as engine:
        assert ctx.execute([]) == []
    assert engine.calls == [] and ctx.usage["circuits"] == 0


def test_every_circuit_of_a_run_gets_its_own_seed():
    ctx = FlowContext(BackendSpec(seed=500), shots=10)
    with fake_engine(lambda circuit, shots, seed: {"0": seed}):
        first = ctx.execute(circuits(3))
        second = ctx.execute(circuits(2))
    assert [counts["0"] for counts in first + second] == [500, 501, 502, 503, 504]


def test_without_a_seed_none_reaches_the_engine():
    ctx = FlowContext(BackendSpec(), shots=10)
    with fake_engine() as engine:
        ctx.execute(circuits(2))
    assert [seed for call in engine.calls for seed in call.seeds] == [None, None]


def test_execute_records_the_engine_that_ran():
    ctx = FlowContext(BackendSpec(device="GPU", precision="single"), shots=10)
    assert ctx.engine_info == {}
    with fake_engine(version="4.5.6"):
        ctx.execute(circuits(1))
    assert ctx.engine_info["id"] == "aer"
    assert ctx.engine_info["version"] == "4.5.6"
    assert ctx.engine_info["device"] == "GPU"
    assert ctx.engine_info["precision"] == "single"
    assert "hostname" not in ctx.engine_info
    # what the process that ran the circuits said about itself comes along, its host name does not
    assert ctx.engine_info["qiskit_version"] == qiskit.__version__
    assert "batch_job_id" in ctx.engine_info


def test_the_engine_info_covers_every_circuit_of_the_run_and_not_only_the_last():
    ran_with = {"c0": "stabilizer", "c1": "statevector", "c2": "stabilizer"}

    def reports(circuit):
        return {"method": ran_with[circuit.name], "device": "CPU"}

    ctx = FlowContext(BackendSpec(device="GPU"), shots=10)
    with fake_engine(name_as_counts, reports=reports, precision="double"):
        ctx.execute(circuits(1))
        assert ctx.engine_info["method"] == "stabilizer" and ctx.engine_info["reported_by_engine"] is True
        ctx.execute(circuits(3))
    assert ctx.engine_info["method"] == "stabilizer+statevector"
    assert ctx.engine_info["device"] == "CPU" and ctx.engine_info["precision"] == "double"
    assert ctx.engine_info["reported_by_engine"] is True

    with fake_engine():  # an engine that does not say how it ran one of them
        ctx.execute(circuits(1))
    assert ctx.engine_info["device"] == "CPU+GPU"
    assert ctx.engine_info["reported_by_engine"] is False
    with fake_engine(name_as_counts, reports=reports):
        ctx.execute(circuits(1))
    assert ctx.engine_info["reported_by_engine"] is False


def test_larger_batches_keep_order_seeds_and_accounting(recorder):
    ctx = FlowContext(BackendSpec(engine="qsimadv", seed=100), shots=10, reporter=recorder)
    ctx.batch_size = 3

    def seed_as_count(circuit, shots, seed):
        return {format(int(circuit.name[1:]), "04b"): seed}

    with fake_engine(seed_as_count, engine_id="qsimadv") as engine:
        with ctx.step("run", "Run", kind="circuits"):
            counts = ctx.execute(circuits(7))
    # qsimadv takes a whole batch in one call
    assert [len(call.circuits) for call in engine.calls] == [3, 3, 1]
    assert counts == [{format(index, "04b"): 100 + index} for index in range(7)]
    assert ctx.usage["circuits"] == 7 and ctx.usage["shots"] == 70
    assert [event[2]["circuits_done"] for event in recorder.named("step_updated")] == [3, 6, 7]


def test_cancellation_before_submitting_runs_nothing():
    switch = Switch()
    switch.on = True
    ctx = FlowContext(BackendSpec(), shots=10, is_cancelled=switch)
    with fake_engine() as engine, pytest.raises(RunCancelled):
        ctx.execute(circuits(3))
    assert engine.calls == [] and ctx.usage["circuits"] == 0


def test_cancellation_between_batches_stops_the_rest():
    with fake_engine(name_as_counts) as engine:
        ctx = FlowContext(BackendSpec(), shots=10, is_cancelled=Switch(engine, after_calls=2), limits=limits(1))
        with pytest.raises(RunCancelled):
            ctx.execute(circuits(6))
    assert [circuit.name for circuit in engine.circuits] == ["c0", "c1"]
    assert ctx.usage["circuits"] == 2 and ctx.usage["shots"] == 20


def test_cancellation_during_the_last_batch_is_noticed():
    """A run cancelled while its last batch computes stops there instead of going on to its next stage."""
    with fake_engine(name_as_counts) as engine:
        ctx = FlowContext(BackendSpec(), shots=10, is_cancelled=Switch(engine, after_calls=3), limits=limits(1))
        with pytest.raises(RunCancelled):
            ctx.execute(circuits(3))
    assert [circuit.name for circuit in engine.circuits] == ["c0", "c1", "c2"]
    # the batch did run, and is accounted for
    assert ctx.usage["circuits"] == 3 and ctx.usage["shots"] == 30
    assert ctx.in_flight_keys() == []


def test_cancellation_during_the_only_batch_is_noticed():
    with fake_engine() as engine:
        ctx = FlowContext(BackendSpec(), shots=10, is_cancelled=Switch(engine, after_calls=1))
        with pytest.raises(RunCancelled):
            ctx.execute(circuits(1))
    assert len(engine.calls) == 1 and ctx.usage["circuits"] == 1


def test_execute_refuses_to_exceed_max_circuits():
    ctx = FlowContext(BackendSpec(), shots=10, limits=limits(max_circuits=4))
    with fake_engine() as engine:
        ctx.execute(circuits(3))
        with pytest.raises(LimitExceeded, match="4"):
            ctx.execute(circuits(2))
    assert len(engine.circuits) == 3


# --- the time budget ---------------------------------------------------------------------------------


class Clock:
    """Stands in for the ``time`` module inside the context: time passes only when a test says so."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(context_module, "time", clock)
    return clock


def test_time_before_the_first_circuit_does_not_count_towards_the_budget(clock, recorder):
    ctx = FlowContext(BackendSpec(), shots=10, reporter=recorder)
    ctx._bind(limits(max_run_seconds=10), ())
    clock.now += 500  # reading, building, waiting: nothing has run yet
    with ctx.step("build", "Build"):
        clock.now += 500
    with fake_engine(name_as_counts):
        assert len(ctx.execute(circuits(2))) == 2
    assert recorder.steps == [(1, "build", "classical", "completed")]


def test_the_budget_counts_from_the_start_of_the_first_circuit(clock):
    ctx = FlowContext(BackendSpec(), shots=10)
    ctx._bind(limits(max_run_seconds=10), ())
    clock.now += 500

    def six_seconds(circuit, shots, seed):
        clock.now += 6
        return {"0": shots}

    message = "the run used up its time budget of 10 s, counted from the start of its first circuit"
    with fake_engine(six_seconds) as engine, pytest.raises(LimitExceeded) as caught:
        ctx.execute(circuits(5))
    assert str(caught.value) == message
    # the second began after 6 s and was let finish; after 12 s no third was started
    assert len(engine.calls) == 2


def test_a_result_that_is_in_is_kept_however_late_it_is(clock, recorder):
    ctx = FlowContext(BackendSpec(), shots=10, reporter=recorder)
    ctx._bind(limits(max_run_seconds=10), ())

    def very_slow(circuit, shots, seed):
        clock.now += 1000
        return {"0": shots}

    with fake_engine(very_slow) as engine:
        assert ctx.execute(circuits(1)) == [{"0": 10}]
        # the last circuit has returned: what follows works on results that exist
        with ctx.step("analyse", "Analyse"):
            clock.now += 1000
        assert ctx.execute([]) == []
        # another circuit would be more of the run, and there is no time left for that
        with pytest.raises(LimitExceeded, match="budget"):
            ctx.execute(circuits(1))
    assert len(engine.calls) == 1
    assert recorder.steps == [(1, "analyse", "classical", "completed")]


def test_a_context_that_is_bound_again_starts_a_new_budget(clock):
    ctx = FlowContext(BackendSpec(), shots=10)
    for _ in range(2):
        ctx._bind(limits(max_run_seconds=10), ())
        with fake_engine(name_as_counts):
            ctx.execute(circuits(1))
        clock.now += 100


# --- will it fit? --------------------------------------------------------------------------------------


class TooLarge(Exception):
    """What a device hook raises for a circuit it does not accept."""


def test_check_circuit_calls_the_hook_with_the_circuit_and_the_shots_and_runs_nothing():
    seen = []

    def hook(circuit, shots):
        seen.append((circuit.name, shots))
        return QuantumCircuit(circuit.num_qubits + 5, 1), None  # placing it took five more qubits

    ctx = FlowContext(BackendSpec(prepare=hook), shots=10, limits=limits())
    with fake_engine() as engine:
        assert ctx.check_circuit(named_circuit("c0"), shots=40) == 6
        assert ctx.check_circuit(named_circuit("c1")) == 6
    assert seen == [("c0", 40), ("c1", 10)]
    assert engine.specs == [] and ctx.usage["circuits"] == 0


def test_check_circuit_lets_the_exception_of_the_hook_through_unchanged():
    refusal = TooLarge("28 qubits are too many for this device")

    def hook(circuit, shots):
        raise refusal

    with pytest.raises(TooLarge) as caught:
        FlowContext(BackendSpec(prepare=hook), shots=10).check_circuit(named_circuit("c0"))
    assert caught.value is refusal


def test_check_circuit_without_a_hook_holds_the_circuit_against_the_limits():
    assert FlowContext(BackendSpec(), shots=10).check_circuit(QuantumCircuit(30)) == 30
    ctx = FlowContext(BackendSpec(), shots=10, limits=limits())
    assert ctx.check_circuit(QuantumCircuit(8)) == 8
    with pytest.raises(LimitExceeded, match="this run needs 9 qubits; the limit is 8"):
        ctx.check_circuit(QuantumCircuit(9))


# --- execute, continued -------------------------------------------------------------------------------


def test_engine_errors_come_through_execute():
    def explode(circuit, shots, seed):
        raise MemoryError("out of memory")

    ctx = FlowContext(BackendSpec(), shots=10)
    with fake_engine(explode), pytest.raises(EngineRunError, match="out of memory"):
        ctx.execute(circuits(2))
    assert ctx.usage["circuits"] == 0


def test_execute_reports_progress_on_the_open_circuits_step(recorder):
    ctx = FlowContext(BackendSpec(), shots=10, reporter=recorder)
    with fake_engine(name_as_counts), ctx.step("run", "Run", kind="circuits"):
        ctx.execute(circuits(3))
    progress = [event[2] for event in recorder.named("step_updated")]
    assert progress == [
        {"circuits_total": 3, "circuits_done": 1},
        {"circuits_total": 3, "circuits_done": 2},
        {"circuits_total": 3, "circuits_done": 3},
    ]
    assert recorder.named("step_finished")[0][3] == {"circuits_total": 3, "circuits_done": 3}


def test_execute_leaves_a_classical_step_alone(recorder):
    ctx = FlowContext(BackendSpec(), shots=10, reporter=recorder)
    with fake_engine(name_as_counts), ctx.step("mixed", "Mixed"):
        ctx.execute(circuits(2))
    assert recorder.named("step_updated") == []


# --- execute, inside a Prefect flow: batches go through the task runner ------------------------------


def run_in_flow(body, task_runner=None):
    from prefect import flow

    options = {"task_runner": task_runner} if task_runner is not None else {}

    @flow(name="context-test", validate_parameters=False, **options)
    def harness():
        return body()

    return harness()


def test_flow_execute_keeps_input_order(prefect_harness):
    ctx = FlowContext(BackendSpec(), shots=30, limits=limits(max_parallel=4))
    # later circuits finish first, so order must come from bookkeeping and not from timing
    delays = {f"c{index}": 0.02 * (8 - index) for index in range(8)}

    def slow_counts(circuit, shots, seed):
        time.sleep(delays[circuit.name])
        return name_as_counts(circuit, shots, seed)

    with fake_engine(slow_counts):
        counts = run_in_flow(lambda: ctx.execute(circuits(8)))
    assert counts == [{format(index, "04b"): 30} for index in range(8)]
    assert ctx.usage == {"circuits": 8, "shots": 240, "engine_seconds": ctx.usage["engine_seconds"]}
    assert ctx.usage["engine_seconds"] > 0.0


def gathering(expected: int):
    """Counts for the stand-in that hold each call until ``expected`` calls are in flight together.

    If batches really overlap, the first ``expected`` calls release each other at once. If they do
    not, each waits out the timeout alone and the peak the engine records stays below ``expected``.
    """
    state = {"now": 0, "peak": 0}
    changed = threading.Condition()

    def counts(circuit, shots, seed):
        with changed:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
            changed.notify_all()
            # generous: it only runs out if the batches do not overlap at all
            changed.wait_for(lambda: state["peak"] >= expected, timeout=60)
            state["now"] -= 1
        return name_as_counts(circuit, shots, seed)

    return counts


@pytest.mark.parametrize("max_parallel", [1, 3])
def test_flow_execute_respects_max_parallel(prefect_harness, max_parallel):
    ctx = FlowContext(BackendSpec(), shots=10, limits=limits(max_parallel=max_parallel))
    with fake_engine(gathering(max_parallel)) as engine:
        counts = run_in_flow(lambda: ctx.execute(circuits(7)))
    assert counts == [{format(index, "04b"): 10} for index in range(7)]
    assert len(engine.calls) == 7
    assert all(len(call.circuits) == 1 for call in engine.calls)
    # never more than max_parallel batches at once, and that many do run together
    assert engine.max_in_flight == max_parallel


def test_flow_execute_runs_one_batch_at_a_time_without_limits(prefect_harness):
    ctx = FlowContext(BackendSpec(), shots=10)
    with fake_engine(name_as_counts, delay=0.05) as engine:
        run_in_flow(lambda: ctx.execute(circuits(3)))
    assert engine.max_in_flight == 1


def test_flow_execute_seeds_are_the_same_as_without_a_flow(prefect_harness):
    ctx = FlowContext(BackendSpec(seed=500), shots=10, limits=limits(max_parallel=3))
    with fake_engine(lambda circuit, shots, seed: {"0": seed}):
        counts = run_in_flow(lambda: ctx.execute(circuits(3)) + ctx.execute(circuits(2)))
    assert [one["0"] for one in counts] == [500, 501, 502, 503, 504]


def test_flow_cancellation_before_submitting(prefect_harness):
    switch = Switch()
    switch.on = True
    ctx = FlowContext(BackendSpec(), shots=10, is_cancelled=switch, limits=limits(max_parallel=2))
    with fake_engine() as engine, pytest.raises(RunCancelled):
        run_in_flow(lambda: ctx.execute(circuits(4)))
    assert engine.calls == []


def test_flow_cancellation_between_batches(prefect_harness):
    # Neither of the first two batches returns before both are in the engine. So by the time
    # execute() gets a batch back, the flag (two engine calls) is up, and it submits no third.
    both_computing = threading.Barrier(2, timeout=60)

    def counts(circuit, shots, seed):
        both_computing.wait()
        return name_as_counts(circuit, shots, seed)

    with fake_engine(counts) as engine:
        ctx = FlowContext(
            BackendSpec(), shots=10, is_cancelled=Switch(engine, after_calls=2), limits=limits(max_parallel=2)
        )
        with pytest.raises(RunCancelled):
            run_in_flow(lambda: ctx.execute(circuits(8)))
    # the two batches in flight when the flag flipped are all that was ever submitted
    assert sorted(circuit.name for circuit in engine.circuits) == ["c0", "c1"]
    assert ctx.usage["circuits"] <= 2


def test_flow_cancellation_during_the_last_batch(prefect_harness):
    with fake_engine(name_as_counts) as engine:
        ctx = FlowContext(
            BackendSpec(), shots=10, is_cancelled=Switch(engine, after_calls=4), limits=limits(max_parallel=1)
        )
        with pytest.raises(RunCancelled):
            run_in_flow(lambda: ctx.execute(circuits(4)))
    # the flag flipped while the last batch, alone in flight, was computing
    assert len(engine.calls) == 4 and ctx.usage["circuits"] == 4


def test_flow_cancellation_while_a_batch_is_running_does_not_wait_for_it(prefect_harness):
    release = threading.Event()
    switch = Switch()
    noticed_after: list[float] = []

    def blocked(circuit, shots, seed):
        switch.on = True
        release.wait(timeout=30)
        return {"0": shots}

    ctx = FlowContext(BackendSpec(), shots=10, is_cancelled=switch, limits=limits(max_parallel=1))

    def body():
        started = time.monotonic()
        try:
            return ctx.execute(circuits(3))
        except RunCancelled:
            noticed_after.append(time.monotonic() - started)
            raise
        finally:
            release.set()  # let the stuck batch go, whatever happened

    with fake_engine(blocked) as engine, pytest.raises(RunCancelled):
        run_in_flow(body)
    # execute gave up while the batch was still held, long before its 30 s would have run out
    assert noticed_after and noticed_after[0] < 15
    assert len(engine.calls) == 1


def test_flow_budget_ends_a_batch_that_is_still_running(prefect_harness):
    release = threading.Event()
    gave_up_after: list[float] = []

    def held(circuit, shots, seed):
        release.wait(timeout=30)
        return {"0": shots}

    ctx = FlowContext(BackendSpec(), shots=10)
    ctx._bind(limits(max_run_seconds=1), ())

    def body():
        started = time.monotonic()
        try:
            return ctx.execute(circuits(1))
        finally:
            gave_up_after.append(time.monotonic() - started)
            release.set()

    with fake_engine(held), pytest.raises(LimitExceeded, match="time budget of 1 s"):
        run_in_flow(body)
    assert 1 <= gave_up_after[0] < 15
    assert ctx.usage["circuits"] == 0


def test_flow_waiting_for_a_free_thread_does_not_use_up_the_budget(prefect_harness):
    """One thread runs the circuits and something else keeps it busy for longer than the whole budget."""
    from prefect import task
    from prefect.task_runners import ThreadPoolTaskRunner

    @task(name="somebody-else")
    def busy():
        time.sleep(2.0)

    ctx = FlowContext(BackendSpec(), shots=10)
    ctx._bind(limits(max_run_seconds=1), ())

    def body():
        busy.submit()
        return ctx.execute(circuits(1))

    with fake_engine(name_as_counts):
        assert run_in_flow(body, ThreadPoolTaskRunner(max_workers=1)) == [{"0000": 10}]


def test_flow_engine_error_keeps_its_type_and_fields(prefect_harness):
    class QsimadvRunError(RuntimeError):
        exit_code = 5
        code = "E_ENGINE_QUBIT_RANGE"
        family = "engine"
        reason = "too many qubits"
        hint = "use fewer"

    def explode(circuit, shots, seed):
        raise QsimadvRunError("raw")

    ctx = FlowContext(BackendSpec(engine="qsimadv"), shots=10, limits=limits(max_parallel=2))
    with fake_engine(explode, engine_id="qsimadv"):
        with pytest.raises(EngineRunError) as caught:
            run_in_flow(lambda: ctx.execute(circuits(2)))
    assert caught.value.code == "E_ENGINE_QUBIT_RANGE" and caught.value.hint == "use fewer"


# --- in-flight batches: keys and cancellation, with stand-in futures -----------------------------------


class FutureCancelledError(Exception):
    """Stands in for the error Dask raises from a future that was cancelled."""


class KilledWorker(Exception):
    """Stands in for the error Dask raises when the worker computing a task is gone."""


class FakeDaskFuture:
    """The part of a ``distributed.Future`` the context touches."""

    def __init__(self, key, finished: bool = False) -> None:
        self.key = key
        self.finished = finished
        self.cancel_calls = 0
        self.client = object()

    def cancel(self, force: bool = False) -> None:
        self.cancel_calls += 1

    def done(self) -> bool:
        return self.finished or self.cancel_calls > 0

    def cancelled(self) -> bool:
        return self.cancel_calls > 0


class FakePrefectFuture:
    """A Prefect future wrapping a :class:`FakeDaskFuture`. It finishes when ``release`` is set."""

    def __init__(self, key, outcome, release: threading.Event | None = None) -> None:
        self.wrapped_future = FakeDaskFuture(key, finished=release is None)
        self._outcome = outcome
        self._release = release

    def wait(self, timeout=None) -> None:
        if self._release is not None and self._release.wait(timeout):
            self.wrapped_future.finished = True

    def result(self):
        if self.wrapped_future.cancel_calls:
            raise FutureCancelledError(f"{self.wrapped_future.key} cancelled")
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome


def run_result(how_many: int = 1):
    from qbitbridge.sim import RunResult

    return RunResult(
        counts=[{"0": 10}] * how_many,
        seconds=0.01,
        engine="aer",
        engine_version="0.0-fake",
        device="CPU",
        precision="double",
        metadata={},
    )


class FakeRunner:
    """Hands out stand-in futures in place of the Prefect task; remembers them in order."""

    def __init__(self, outcomes=None, release: threading.Event | None = None) -> None:
        self.futures: list = []
        self.reports_as: list = []
        self.key_of = "run-circuits-{}".format
        self._outcomes = list(outcomes) if outcomes is not None else None
        self._release = release

    def install(self, ctx: FlowContext) -> "FakeRunner":
        ctx._submitter = lambda: self.submit
        return self

    def submit(self, spec, batch, shots, report_as=None):
        self.reports_as.append(report_as)
        outcome = self._outcomes.pop(0) if self._outcomes else run_result(len(batch))
        future = FakePrefectFuture(self.key_of(len(self.futures)), outcome, self._release)
        self.futures.append(future)
        return future


def in_thread(function):
    """Run ``function`` in a thread; returns (thread, box) where box gets 'result' or 'error'."""
    box: dict = {}

    def target():
        try:
            box["result"] = function()
        except BaseException as error:
            box["error"] = error

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread, box


def wait_until(condition, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out waiting for the test condition"
        time.sleep(0.01)


def test_no_keys_at_rest_and_cancel_is_harmless():
    ctx = FlowContext(BackendSpec(), shots=10)
    assert ctx.in_flight_keys() == []
    assert ctx.cancel_in_flight() is None


def test_no_keys_when_the_task_runner_is_not_dask():
    class ThreadFuture:
        """Like a future of the thread pool runner: the wrapped future has no key."""

        def __init__(self, release):
            self.wrapped_future = type(
                "Wrapped", (), {"done": lambda self: release.is_set(), "cancel": lambda self: None}
            )()
            self._release = release

        def wait(self, timeout=None):
            self._release.wait(timeout)

        def result(self):
            return run_result()

    release = threading.Event()
    ctx = FlowContext(BackendSpec(), shots=10, limits=limits(max_parallel=2))
    ctx._submitter = lambda: lambda spec, batch, shots: ThreadFuture(release)
    thread, box = in_thread(lambda: ctx.execute(circuits(2)))
    wait_until(lambda: len(ctx._in_flight) == 2)
    assert ctx.in_flight_keys() == []
    release.set()
    thread.join(timeout=10)
    assert box.get("result") == [{"0": 10}, {"0": 10}]


def test_keys_of_batches_that_are_submitted_and_not_finished():
    release = threading.Event()
    ctx = FlowContext(BackendSpec(), shots=10, limits=limits(max_parallel=2))
    runner = FakeRunner(release=release).install(ctx)

    thread, box = in_thread(lambda: ctx.execute(circuits(3)))
    wait_until(lambda: len(runner.futures) == 2)
    # two batches fill the window; the third is not submitted yet
    assert ctx.in_flight_keys() == ["run-circuits-0", "run-circuits-1"]
    assert all(isinstance(key, str) for key in ctx.in_flight_keys())

    release.set()
    thread.join(timeout=10)
    assert box.get("result") == [{"0": 10}] * 3
    assert ctx.in_flight_keys() == []


def test_a_finished_batch_is_not_listed_even_before_it_is_collected():
    release = threading.Event()
    ctx = FlowContext(BackendSpec(), shots=10, limits=limits(max_parallel=2))
    runner = FakeRunner(release=release).install(ctx)
    thread, _ = in_thread(lambda: ctx.execute(circuits(2)))
    wait_until(lambda: len(runner.futures) == 2)
    runner.futures[1].wrapped_future.finished = True  # done, while execute still waits on the first
    assert ctx.in_flight_keys() == ["run-circuits-0"]
    release.set()
    thread.join(timeout=10)


def test_non_string_keys_are_returned_as_strings():
    release = threading.Event()
    ctx = FlowContext(BackendSpec(), shots=10)
    runner = FakeRunner(release=release).install(ctx)
    runner.key_of = lambda index: ("run-circuits", index)
    thread, _ = in_thread(lambda: ctx.execute(circuits(1)))
    wait_until(lambda: len(runner.futures) == 1)
    assert ctx.in_flight_keys() == ["('run-circuits', 0)"]
    release.set()
    thread.join(timeout=10)


def test_cancel_in_flight_cancels_the_futures_and_execute_raises_promptly(recorder):
    release = threading.Event()  # never set: the batches would run "forever"
    ctx = FlowContext(BackendSpec(), shots=10, reporter=recorder, limits=limits(max_parallel=2))
    runner = FakeRunner(release=release).install(ctx)

    def body():
        with ctx.step("run", "Run", kind="circuits"):
            return ctx.execute(circuits(5))

    thread, box = in_thread(body)
    wait_until(lambda: len(runner.futures) == 2)
    started = time.monotonic()
    ctx.cancel_in_flight()
    thread.join(timeout=10)

    assert not thread.is_alive()
    assert time.monotonic() - started < 5
    assert isinstance(box.get("error"), RunCancelled)
    assert [future.wrapped_future.cancel_calls >= 1 for future in runner.futures] == [True, True]
    assert len(runner.futures) == 2  # the three batches still queued never started
    assert ctx.in_flight_keys() == []
    assert ctx.usage["circuits"] == 0
    assert recorder.steps == [(1, "run", "circuits", "cancelled")]
    release.set()


def test_after_cancel_in_flight_the_run_is_cancelled():
    ctx = FlowContext(BackendSpec(), shots=10)
    ctx.cancel_in_flight()
    with pytest.raises(RunCancelled):
        ctx.check_cancelled()
    with fake_engine() as engine, pytest.raises(RunCancelled):
        ctx.execute(circuits(1))
    assert engine.calls == []
    with pytest.raises(RunCancelled), ctx.step("build", "Build"):
        pass


def test_cancel_in_flight_never_raises():
    release = threading.Event()
    ctx = FlowContext(BackendSpec(), shots=10)
    runner = FakeRunner(release=release).install(ctx)
    thread, box = in_thread(lambda: ctx.execute(circuits(1)))
    wait_until(lambda: len(runner.futures) == 1)

    def refuse():
        raise ConnectionError("the scheduler has gone away")

    runner.futures[0].wrapped_future.cancel = refuse
    assert ctx.cancel_in_flight() is None
    thread.join(timeout=10)
    assert isinstance(box.get("error"), RunCancelled)
    release.set()


def test_is_cancelled_turning_true_stops_a_waiting_execute_and_cancels_its_batches():
    release = threading.Event()
    switch = Switch()
    ctx = FlowContext(BackendSpec(), shots=10, is_cancelled=switch, limits=limits(max_parallel=3))
    runner = FakeRunner(release=release).install(ctx)
    thread, box = in_thread(lambda: ctx.execute(circuits(4)))
    wait_until(lambda: len(runner.futures) == 3)
    switch.on = True
    thread.join(timeout=10)
    assert isinstance(box.get("error"), RunCancelled)
    assert all(future.wrapped_future.cancel_calls == 1 for future in runner.futures)
    assert len(runner.futures) == 3 and ctx.in_flight_keys() == []
    release.set()


@pytest.mark.parametrize("error_type", [FutureCancelledError, KilledWorker])
def test_a_batch_failing_after_cancellation_is_reported_as_cancelled(error_type):
    switch = Switch()
    switch_on_submit = FakeRunner(outcomes=[error_type("run-circuits-0")])
    ctx = FlowContext(BackendSpec(), shots=10, is_cancelled=switch)
    switch_on_submit.install(ctx)
    original = switch_on_submit.submit

    def submit(spec, batch, shots):
        future = original(spec, batch, shots)
        switch.on = True  # the cancellation arrives while the batch is out
        return future

    ctx._submitter = lambda: submit
    with pytest.raises(RunCancelled) as caught:
        ctx.execute(circuits(1))
    assert isinstance(caught.value.__cause__, error_type)


@pytest.mark.parametrize("error_type", [FutureCancelledError, KilledWorker])
def test_the_same_failure_without_a_cancellation_propagates_unchanged(error_type):
    failure = error_type("run-circuits-0")
    ctx = FlowContext(BackendSpec(), shots=10)
    runner = FakeRunner(outcomes=[failure]).install(ctx)
    with pytest.raises(error_type) as caught:
        ctx.execute(circuits(2))
    assert caught.value is failure
    assert len(runner.futures) == 1 and ctx.in_flight_keys() == []


def test_a_minimal_future_with_only_key_cancel_and_result():
    """Nothing but ``wrapped_future.key``, ``wrapped_future.cancel()`` and a ``result()`` that raises."""

    class Wrapped:
        key = "run-circuits-minimal"
        cancelled = False

        def cancel(self):
            type(self).cancelled = True

    class Minimal:
        wrapped_future = Wrapped()

        def result(self):
            assert ctx.in_flight_keys() == ["run-circuits-minimal"]
            ctx.cancel_in_flight()
            raise FutureCancelledError("run-circuits-minimal")

    ctx = FlowContext(BackendSpec(), shots=10)
    ctx._submitter = lambda: lambda spec, batch, shots: Minimal()
    with pytest.raises(RunCancelled):
        ctx.execute(circuits(1))
    assert Wrapped.cancelled is True
    assert ctx.in_flight_keys() == []


def test_keys_can_be_read_from_another_thread_while_execute_runs():
    ctx = FlowContext(BackendSpec(), shots=10, limits=limits(max_parallel=4, max_circuits=500))
    FakeRunner().install(ctx)  # every batch is finished as soon as it is submitted
    stop = threading.Event()
    problems: list = []

    def reader():
        while not stop.is_set():
            try:
                assert isinstance(ctx.in_flight_keys(), list)
            except BaseException as error:
                problems.append(error)
                return

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    try:
        counts = ctx.execute(circuits(300))
    finally:
        stop.set()
        thread.join(timeout=10)
    assert len(counts) == 300 and not problems


# --- what is guaranteed once a run is cancelled: a batch not yet submitted is never submitted -----------


class WatchedLock:
    """Wraps the context's lock and says when a thread arrives to find it taken."""

    def __init__(self, lock) -> None:
        self._lock = lock
        self.contended = threading.Event()

    def __enter__(self) -> "WatchedLock":
        if not self._lock.acquire(blocking=False):
            self.contended.set()
            self._lock.acquire()
        return self

    def __exit__(self, *exc_info) -> None:
        self._lock.release()


def test_nothing_is_submitted_after_cancel_in_flight_lands_between_two_submissions():
    """Four batches fit the window, and the cancellation arrives right after the first was handed over."""
    held = threading.Event()  # never set: a batch that was submitted stays out
    ctx = FlowContext(BackendSpec(), shots=10, limits=limits(max_parallel=4))
    runner = FakeRunner(release=held).install(ctx)
    cancelled_with: list[int] = []

    def another_party_cancels_now() -> bool:
        # Called by execute in its own thread, so this is an exact point in its progress: the first
        # time it looks with a batch out, somebody else cancels the in-flight batches.
        if runner.futures and not cancelled_with:
            cancelled_with.append(len(runner.futures))
            ctx.cancel_in_flight()
        return False  # the caller's own flag never turns true

    ctx.is_cancelled = another_party_cancels_now
    with pytest.raises(RunCancelled):
        ctx.execute(circuits(8))

    assert cancelled_with == [1]
    assert len(runner.futures) == 1, "a batch was handed to the task runner after cancel_in_flight() had returned"
    assert runner.futures[0].wrapped_future.cancel_calls >= 1
    assert ctx.in_flight_keys() == [] and ctx.usage["circuits"] == 0


def test_nothing_is_submitted_once_is_cancelled_has_been_seen_true():
    held = threading.Event()
    ctx = FlowContext(BackendSpec(), shots=10, limits=limits(max_parallel=4))
    runner = FakeRunner(release=held).install(ctx)
    ctx.is_cancelled = lambda: len(runner.futures) >= 2  # turns true once two batches are out

    with pytest.raises(RunCancelled):
        ctx.execute(circuits(8))

    assert len(runner.futures) == 2, "a batch was submitted although is_cancelled() was already true"
    assert [future.wrapped_future.cancel_calls for future in runner.futures] == [1, 1]
    assert ctx.in_flight_keys() == []


def test_a_submission_in_progress_when_cancel_in_flight_is_called_is_cancelled_with_the_rest():
    """cancel_in_flight() called in the middle of a submission waits for it, then cancels it like the others."""
    held = threading.Event()
    in_second_submission = threading.Event()
    let_it_finish = threading.Event()
    cancel_returned = threading.Event()
    submitted_after_cancel_returned: list[str] = []
    cancel_calls_when_cancel_returned: list[int] = []

    ctx = FlowContext(BackendSpec(), shots=10, limits=limits(max_parallel=4))
    lock = ctx._lock = WatchedLock(ctx._lock)
    runner = FakeRunner(release=held)

    def submit(spec, batch, shots):
        if cancel_returned.is_set():
            submitted_after_cancel_returned.append(batch[0].name)
        if batch[0].name == "c1":
            in_second_submission.set()
            assert let_it_finish.wait(timeout=30)
        return runner.submit(spec, batch, shots)

    ctx._submitter = lambda: submit

    def cancel():
        ctx.cancel_in_flight()
        cancel_calls_when_cancel_returned.extend(future.wrapped_future.cancel_calls for future in runner.futures)
        cancel_returned.set()

    running, box = in_thread(lambda: ctx.execute(circuits(8)))
    assert in_second_submission.wait(timeout=30)  # execute is inside submit() for the second batch
    canceller = threading.Thread(target=cancel, daemon=True)
    canceller.start()
    assert lock.contended.wait(timeout=30)  # cancel_in_flight() has arrived and is waiting its turn
    assert not cancel_returned.is_set()
    let_it_finish.set()
    canceller.join(timeout=30)
    running.join(timeout=30)

    assert not canceller.is_alive() and not running.is_alive()
    assert isinstance(box.get("error"), RunCancelled)
    # every batch that existed when cancel_in_flight() returned had been asked to cancel by it,
    # the one whose submission it had to wait for included
    assert len(cancel_calls_when_cancel_returned) >= 2
    assert all(calls >= 1 for calls in cancel_calls_when_cancel_returned)
    # and from then on nothing was submitted
    assert submitted_after_cancel_returned == []
    assert len(runner.futures) == len(cancel_calls_when_cancel_returned) <= 4
    assert ctx.in_flight_keys() == []


def test_cancelling_from_inside_a_submission_cancels_that_batch_too():
    """The same thread may come back in, for instance from a hook of the task runner: it must not deadlock."""
    held = threading.Event()
    ctx = FlowContext(BackendSpec(), shots=10, limits=limits(max_parallel=4))
    runner = FakeRunner(release=held)

    def submit(spec, batch, shots):
        future = runner.submit(spec, batch, shots)
        if batch[0].name == "c1":
            ctx.cancel_in_flight()
        return future

    ctx._submitter = lambda: submit
    thread, box = in_thread(lambda: ctx.execute(circuits(8)))
    thread.join(timeout=30)

    assert not thread.is_alive(), "cancel_in_flight() from inside a submission deadlocked"
    assert isinstance(box.get("error"), RunCancelled)
    assert len(runner.futures) == 2
    assert all(future.wrapped_future.cancel_calls >= 1 for future in runner.futures)


def test_outside_a_flow_no_batch_starts_after_cancel_in_flight():
    """Without a flow the batches run in the calling thread: the one computing finishes, the next never starts."""
    ctx = FlowContext(BackendSpec(), shots=10, limits=limits(max_parallel=4))

    def cancel_while_computing(circuit, shots, seed):
        ctx.cancel_in_flight()
        return {"0": shots}

    with fake_engine(cancel_while_computing) as engine, pytest.raises(RunCancelled):
        ctx.execute(circuits(8))
    assert [circuit.name for circuit in engine.circuits] == ["c0"]


def test_cancel_in_flight_does_not_wait_for_a_batch_computing_in_the_calling_thread():
    """Outside a flow a batch computes inside execute(); cancelling from another thread must not block on it."""
    computing = threading.Event()
    finish = threading.Event()

    def slow(circuit, shots, seed):
        computing.set()
        assert finish.wait(timeout=30)
        return {"0": shots}

    ctx = FlowContext(BackendSpec(), shots=10, limits=limits(max_parallel=4))
    with fake_engine(slow) as engine:
        thread, box = in_thread(lambda: ctx.execute(circuits(8)))
        assert computing.wait(timeout=30)
        ctx.cancel_in_flight()  # returns although the first batch is still computing
        assert ctx.in_flight_keys() == []
        finish.set()
        thread.join(timeout=30)
    assert isinstance(box.get("error"), RunCancelled)
    assert [circuit.name for circuit in engine.circuits] == ["c0"]


# --- how the start of a batch is learned, with stand-in futures -------------------------------------------


class FakeDaskClient:
    """The part of a ``distributed.Client`` the context touches."""

    def __init__(self) -> None:
        self.handlers: dict = {}

    def subscribe_topic(self, topic, handler) -> None:
        assert topic not in self.handlers
        self.handlers[topic] = handler


class DaskLike:
    """A task runner with a Dask client."""

    def __init__(self) -> None:
        self.client = FakeDaskClient()

    def worker_says(self, event: str, batch, worker: str = "tcp://worker-0") -> None:
        """An event as the scheduler passes it on: ``batch`` has ``"started"`` or ``"ended"`` on ``worker``."""
        assert self.client.handlers == {batches.TOPIC: batches.hear}
        batches.hear((0.0, {"batch": batch, "event": event, "worker": worker}))


def test_a_queued_batch_uses_no_budget_and_a_started_one_does(clock):
    ctx = FlowContext(BackendSpec(), shots=10)
    ctx.poll_seconds = 0.01
    ctx._bind(limits(max_run_seconds=10), ())
    runner = FakeRunner(release=threading.Event()).install(ctx)
    dask = DaskLike()
    ctx._listen(dask)
    ctx._listen(dask)  # one subscription for the whole run: the stand-in refuses a second

    thread, box = in_thread(lambda: ctx.execute(circuits(1)))
    wait_until(lambda: runner.futures)
    clock.now += 500  # nothing says that the batch computes: it waits for a worker
    time.sleep(0.2)
    assert thread.is_alive() and "error" not in box

    dask.worker_says("started", runner.reports_as[0])  # a worker takes it up
    clock.now += 9
    time.sleep(0.2)
    assert thread.is_alive() and "error" not in box
    clock.now += 2
    thread.join(timeout=10)
    assert isinstance(box.get("error"), LimitExceeded)


def test_without_any_word_from_the_worker_the_start_follows_from_the_result(clock):
    ctx = FlowContext(BackendSpec(), shots=10)
    ctx._bind(limits(max_run_seconds=10), ())
    finished = dataclasses.replace(run_result(), metadata={"task_seconds": 11.0})
    runner = FakeRunner(outcomes=[finished, run_result()]).install(ctx)
    # the first batch came back 11 s after it had started, which is past the budget: no second one
    with pytest.raises(LimitExceeded, match="budget"):
        ctx.execute(circuits(2))
    assert len(runner.futures) == 1
    assert "task_seconds" not in ctx.engine_info


def test_a_task_runner_without_a_dask_client_is_not_listened_to():
    ctx = FlowContext(BackendSpec(), shots=10)
    ctx._listen(object())
    assert ctx._listening is None

    class Unwilling(DaskLike):
        def __init__(self) -> None:
            super().__init__()
            self.client.subscribe_topic = self.refuse

        def refuse(self, topic, handler):
            raise RuntimeError("not connected")

    ctx._listen(Unwilling())
    assert ctx._listening is None


# --- batches that outlive the run, with stand-in futures ---------------------------------------------------


class Follower:
    """The small client that follows what a run left behind, and the cluster it is connected to."""

    def __init__(self) -> None:
        self.status = "running"
        self.closed = threading.Event()
        self.states: dict = {}  # what the scheduler says about a key; nothing about one it has forgotten
        self.workers = {"tcp://worker-0": 1}
        self.computing: dict = {"tcp://worker-0": None}  # what a worker says it computes; None: no answer
        self.scheduler = SimpleNamespace(get_task_status=None)
        self.connections = 0
        self.forgotten: list = []
        self.looks = 0

    def connect(self, run_client):
        self.connections += 1
        self.closed.clear()
        return self

    def forget(self, client, wanted) -> None:
        for batch in wanted:
            self.forgotten.append(batch.key)
            self.states.pop(batch.key, None)

    def sync(self, what, keys, callback_timeout):
        self.looks += 1
        return {key: self.states.get(key) for key in keys}

    def nthreads(self) -> dict:
        return dict(self.workers)

    def run(self, function, workers, on_error, callback_timeout) -> dict:
        return {worker: self.computing[worker] for worker in workers}

    def close(self) -> None:
        self.closed.set()

    def look_again(self) -> None:
        """Return after the batches were looked at once more, from the first question to what follows from it."""
        looks = self.looks
        wait_until(lambda: self.looks >= looks + 2)


@pytest.fixture
def follower(monkeypatch) -> Follower:
    stand_in = Follower()
    monkeypatch.setattr(batches, "_connect", stand_in.connect)
    monkeypatch.setattr(batches, "_forget", stand_in.forget)
    monkeypatch.setattr(batches, "LOOK_SECONDS", 0.01)
    return stand_in


class Abandoned:
    """A run with three batches out, the second of them computing. ``end`` makes it give up on them."""

    def __init__(self, follower: Follower, clock: Clock | None = None, reporter=None) -> None:
        self.follower = follower
        self.clock = clock
        self.switch = Switch()
        self.interrupt = False
        self.ctx = FlowContext(
            BackendSpec(), shots=10, reporter=reporter or NullReporter(), is_cancelled=self._is_cancelled
        )
        self.ctx.poll_seconds = 0.01
        self.ctx._bind(limits(max_parallel=3, max_run_seconds=10), ())
        self.runner = FakeRunner(release=threading.Event()).install(self.ctx)
        self.dask = DaskLike()
        self.ctx._listen(self.dask)
        self.thread, self.box = in_thread(lambda: self.ctx.execute(circuits(5)))
        wait_until(lambda: len(self.runner.futures) == 3)
        self.says("started", 1)
        follower.states["run-circuits-1"] = "processing"

    def _is_cancelled(self) -> bool:
        if self.interrupt:
            raise KeyboardInterrupt
        return self.switch.on

    def says(self, event: str, index: int, worker: str = "tcp://worker-0") -> None:
        batches.hear((0.0, {"batch": self.runner.reports_as[index], "event": event, "worker": worker}))

    def end(self, how: str) -> BaseException:
        if how == "its time is spent":
            self.clock.now += 11
        elif how == "is_cancelled":
            self.switch.on = True
        elif how == "cancel_in_flight":
            self.follower.states.clear()  # the scheduler forgets what is cancelled
            self.ctx.cancel_in_flight()
        elif how == "another batch failed":
            first = self.runner.futures[0]
            first._outcome = EngineRunError("no memory")
            first.wrapped_future.finished = True
        elif how == "an interrupt":
            self.interrupt = True
        self.thread.join(timeout=30)
        assert not self.thread.is_alive()
        self.interrupt = False
        return self.box["error"]


WAYS_TO_END = {
    "its time is spent": LimitExceeded,
    "is_cancelled": RunCancelled,
    "cancel_in_flight": RunCancelled,
    "another batch failed": EngineRunError,
    "an interrupt": KeyboardInterrupt,
}


@pytest.mark.parametrize("how", WAYS_TO_END)
def test_a_computing_batch_is_listed_until_it_ends_whatever_ended_the_run(how, follower, clock):
    run = Abandoned(follower, clock)
    ctx, futures = run.ctx, run.runner.futures
    assert ctx.in_flight_keys() == ["run-circuits-0", "run-circuits-1", "run-circuits-2"]

    assert type(run.end(how)) is WAYS_TO_END[how]
    # what had not started is cancelled, and what computes is not, or the scheduler would forget where
    assert [future.wrapped_future.cancel_calls > 0 for future in futures] == [True, how == "cancel_in_flight", True]
    assert ctx.in_flight_keys() == ["run-circuits-1"]
    follower.look_again()
    thread, box = in_thread(ctx.in_flight_keys)
    thread.join(timeout=10)
    assert box["result"] == ["run-circuits-1"]

    # neither the future of the run nor the Dask client of its flow is held on to
    held = [weakref.ref(futures[1]), weakref.ref(run.dask.client)]
    futures.clear()
    run.box.clear()
    run.dask = None
    gc.collect()
    assert [one() for one in held] == [None, None]

    run.says("ended", 1)
    assert ctx.in_flight_keys() == []


def test_nothing_stays_open_once_the_last_batch_has_ended(follower, clock, monkeypatch):
    monkeypatch.setattr(batches, "LATE_START_SECONDS", 0.05)
    run = Abandoned(follower, clock)
    run.end("its time is spent")
    time.sleep(0.2)
    assert follower.connections == 1 and not follower.closed.is_set()
    run.says("ended", 1)
    assert follower.closed.wait(timeout=10)
    # should the scheduler hold a result by now, it is told to drop it
    assert "run-circuits-1" in follower.forgotten
    assert run.ctx._leftovers._batches == [] and run.ctx._leftovers._client is None


def test_the_connection_closes_as_soon_as_the_last_batch_has_ended(follower, clock, monkeypatch):
    """The word of the worker is enough; nobody has to look."""
    monkeypatch.setattr(batches, "LOOK_SECONDS", 60)
    monkeypatch.setattr(batches, "LATE_START_SECONDS", 0)
    run = Abandoned(follower, clock)
    run.end("its time is spent")
    run.says("ended", 1)
    assert follower.closed.wait(timeout=10)


def test_no_connection_is_opened_when_nothing_was_left_behind(follower):
    ctx = FlowContext(BackendSpec(), shots=10)
    FakeRunner(outcomes=[EngineRunError("no memory")]).install(ctx)
    ctx._listen(dask := DaskLike())
    with pytest.raises(EngineRunError):
        ctx.execute(circuits(3))
    assert dask and follower.connections == 0 and ctx.in_flight_keys() == []


@pytest.mark.parametrize("how", WAYS_TO_END)
def test_a_cancelled_batch_that_starts_all_the_same_is_listed_again(how, follower, clock):
    """A worker had it already, and took it up before its cancellation arrived, or before it was heard to."""
    run = Abandoned(follower, clock)
    run.end(how)
    follower.look_again()
    run.says("ended", 1)
    assert run.ctx.in_flight_keys() == []
    run.says("started", 2)
    assert run.ctx.in_flight_keys() == ["run-circuits-2"]
    follower.look_again()
    assert run.ctx.in_flight_keys() == ["run-circuits-2"]
    run.says("ended", 2)
    assert run.ctx.in_flight_keys() == []


def test_cancel_in_flight_reaches_what_a_run_has_left_behind(follower, clock):
    run = Abandoned(follower, clock)
    run.end("its time is spent")
    assert "run-circuits-1" not in follower.forgotten
    run.ctx.cancel_in_flight()
    assert "run-circuits-1" in follower.forgotten
    follower.look_again()
    assert run.ctx.in_flight_keys() == ["run-circuits-1"]  # which does not make its worker stop
    run.says("ended", 1)
    assert run.ctx.in_flight_keys() == []


@pytest.mark.parametrize("how", ["its time is spent", "cancel_in_flight"])
def test_a_batch_ends_with_its_worker(how, follower, clock):
    run = Abandoned(follower, clock)
    run.end(how)
    follower.look_again()
    assert run.ctx.in_flight_keys() == ["run-circuits-1"]
    follower.workers.clear()
    wait_until(lambda: run.ctx.in_flight_keys() == [])
    assert "run-circuits-1" in follower.forgotten  # so that Dask does not start it on another worker


def test_a_worker_that_says_it_computes_something_else_settles_it(follower, clock):
    """The word that the batch ended can be lost with the worker, and a new worker can have its address."""
    run = Abandoned(follower, clock)
    run.end("cancel_in_flight")
    follower.computing["tcp://worker-0"] = ["run-circuits-1", "somebody-else"]
    follower.look_again()
    assert run.ctx.in_flight_keys() == ["run-circuits-1"]
    follower.computing["tcp://worker-0"] = OSError("not now")
    follower.look_again()
    assert run.ctx.in_flight_keys() == ["run-circuits-1"]
    follower.computing["tcp://worker-0"] = ["somebody-else"]
    wait_until(lambda: run.ctx.in_flight_keys() == [])


def test_a_batch_that_moved_to_another_worker_is_not_ended_by_the_first(follower, clock):
    run = Abandoned(follower, clock)
    run.end("its time is spent")
    follower.workers["tcp://worker-1"] = 1
    run.says("started", 1, "tcp://worker-1")
    run.says("ended", 1, "tcp://worker-0")
    assert run.ctx.in_flight_keys() == ["run-circuits-1"]
    run.says("ended", 1, "tcp://worker-1")
    assert run.ctx.in_flight_keys() == []


def test_what_was_left_on_a_cluster_is_gone_with_its_scheduler(follower, clock):
    run = Abandoned(follower, clock)
    run.end("its time is spent")
    assert run.ctx.in_flight_keys() == ["run-circuits-1"]
    follower.status = "connecting"
    wait_until(lambda: run.ctx.in_flight_keys() == [])
    assert follower.closed.wait(timeout=10)


def test_a_scheduler_that_is_too_busy_to_answer_changes_nothing(follower, clock):
    run = Abandoned(follower, clock)

    def no_answer(what, keys, callback_timeout):
        follower.looks += 1
        raise TimeoutError

    follower.sync = no_answer
    run.end("its time is spent")
    follower.look_again()
    assert run.ctx.in_flight_keys() == ["run-circuits-1"]


def test_without_a_connection_of_its_own_a_batch_is_listed_for_as_long_as_its_future_says(clock, monkeypatch):
    monkeypatch.setattr(batches, "_connect", lambda run_client: None)
    run = Abandoned(Follower(), clock)
    run.end("its time is spent")
    assert run.ctx.in_flight_keys() == ["run-circuits-1"]
    run.runner.futures[1].wrapped_future.finished = True
    assert run.ctx.in_flight_keys() == []


def test_two_calls_that_failed_share_one_connection(follower, clock):
    run = Abandoned(follower, clock)
    run.end("another batch failed")
    thread, box = in_thread(lambda: run.ctx.execute(circuits(2)))
    wait_until(lambda: len(run.runner.futures) == 5)
    follower.states["run-circuits-3"] = "processing"
    run.says("started", 3)
    clock.now += 11
    thread.join(timeout=30)
    assert isinstance(box["error"], LimitExceeded)
    assert run.ctx.in_flight_keys() == ["run-circuits-1", "run-circuits-3"]
    assert follower.connections == 1
    run.says("ended", 1)
    run.says("ended", 3)
    assert run.ctx.in_flight_keys() == []


def test_an_event_that_makes_no_sense_is_ignored():
    for event in (None, (0.0, "started"), (0.0, {"batch": "unknown", "event": "started", "worker": "w"}), (0.0, {})):
        batches.hear(event)


def test_a_scheduler_that_cannot_be_reached_is_no_error(monkeypatch, caplog):
    pytest.importorskip("distributed")
    monkeypatch.setattr(batches, "CONNECT_SECONDS", 0.3)
    nowhere = SimpleNamespace(scheduler=SimpleNamespace(address="tcp://127.0.0.1:9"), security=None)
    with caplog.at_level(logging.WARNING, logger="qbitbridge.algorithms"):
        assert batches._connect(nowhere) is None
    assert "cannot follow the circuits that are still computing" in caplog.text


# --- what the reporter is told about each batch ------------------------------------------------------------


KEYS = {
    "n": int,
    "step": (int, type(None)),
    "first_circuit": int,
    "circuits": int,
    "qubits": int,
    "shots": int,
    "status": str,
    "submitted_at": float,
    "started_at": (float, type(None)),
    "finished_at": (float, type(None)),
    "worker": (str, type(None)),
    "starts": int,
    "engine_seconds": (float, type(None)),
}


class WallClock:
    """Stands in for the ``time`` module where batches are given their times."""

    def __init__(self) -> None:
        self.now = 5000.0

    def time(self) -> float:
        return self.now


@pytest.fixture
def wall(monkeypatch) -> WallClock:
    wall = WallClock()
    monkeypatch.setattr(progress, "time", wall)
    return wall


class OnDask:
    """``execute`` in a thread of its own, on a stand-in for Dask whose workers say what a test has them say."""

    def __init__(self, reporter, how_many: int = 1, max_parallel: int = 1, outcomes=None) -> None:
        self.ctx = FlowContext(BackendSpec(), shots=10, reporter=reporter, limits=limits(max_parallel=max_parallel))
        self.ctx.poll_seconds = 0.01
        self.release = threading.Event()
        self.runner = FakeRunner(outcomes=outcomes, release=self.release).install(self.ctx)
        self.dask = DaskLike()
        self.ctx._listen(self.dask)
        self.stamp = 0.0
        self.thread, self.box = in_thread(lambda: self.ctx.execute(circuits(how_many)))
        wait_until(lambda: len(self.ctx._in_flight) == max_parallel)
        self.held = list(self.ctx._in_flight)  # or an event that is late would find no batch

    def says(self, event: str, index: int = 0, worker: str = "tcp://worker-0", again: bool = False) -> None:
        self.stamp += 0 if again else 1
        message = {"batch": self.runner.reports_as[index], "event": event, "worker": worker}
        batches.hear((self.stamp, message))

    def finish(self) -> None:
        self.release.set()
        self.thread.join(timeout=30)
        assert not self.thread.is_alive()


def said(updates: list[dict], *names: str) -> list[tuple]:
    return [tuple(update[name] for name in names) for update in updates]


def test_without_a_flow_every_batch_is_reported(batch_recorder, wall):
    ctx = FlowContext(BackendSpec(), shots=30, reporter=batch_recorder)

    def three_seconds(circuit, shots, seed):
        wall.now += 3
        return {"0": shots}

    with fake_engine(three_seconds):
        with ctx.step("build", "Build"):
            pass
        with ctx.step("run", "Run", kind="circuits"):
            ctx.execute(circuits(2))
        ctx.execute(circuits(1), shots=7)

    assert said(batch_recorder.updates(1), "status", "submitted_at", "started_at", "finished_at") == [
        ("waiting", 5000.0, None, None),
        ("running", 5000.0, 5000.0, None),
        ("running", 5000.0, 5000.0, 5003.0),  # through, and its result not taken in yet
        ("completed", 5000.0, 5000.0, 5003.0),
    ]
    assert said(batch_recorder.batches, "n", "step", "first_circuit", "circuits", "qubits", "shots") == [
        (1, 2, 0, 1, 1, 30),
        (2, 2, 1, 1, 1, 30),
        (3, None, 2, 1, 1, 7),
    ]
    assert said(batch_recorder.batches, "status", "worker", "starts") == [("completed", None, 1)] * 3
    for _, batch in batch_recorder.named("batch_updated"):
        assert list(batch) == list(KEYS)
        assert all(isinstance(batch[key], kind) for key, kind in KEYS.items())
        assert (batch["engine_seconds"] is not None) == (batch["status"] == "completed")
    # what a step computed is settled when the step ends
    names = [event[0] for event in batch_recorder.events]
    last_of_step = max(i for i, e in enumerate(batch_recorder.events) if e[0] == "batch_updated" and e[1]["n"] == 2)
    assert last_of_step < len(names) - 1 - names[::-1].index("step_finished")


def test_a_batch_says_which_circuits_it_holds_and_how_wide_they_are(batch_recorder):
    ctx = FlowContext(BackendSpec(), shots=10, reporter=batch_recorder)
    ctx.batch_size = 2
    made = [QuantumCircuit(width, 1) for width in (2, 5, 3)]
    for circuit in made:
        circuit.measure(0, 0)
    with fake_engine({"0": 10}):
        ctx.execute(made)
    assert said(batch_recorder.batches, "first_circuit", "circuits", "qubits") == [(0, 2, 5), (2, 1, 3)]


def test_every_update_is_a_dictionary_of_its_own(batch_recorder):
    ctx = FlowContext(BackendSpec(), shots=10, reporter=batch_recorder)
    with fake_engine(name_as_counts):
        ctx.execute(circuits(1))
    updates = batch_recorder.updates(1)
    assert len({id(update) for update in updates}) == len(updates) > 2


def test_a_reporter_that_fails_on_batches_does_not_break_the_run(batch_recorder, caplog):
    def refuse(batch):
        raise ConnectionError("server unreachable")

    batch_recorder.batch_updated = refuse
    ctx = FlowContext(BackendSpec(), shots=10, reporter=batch_recorder)
    with caplog.at_level(logging.WARNING, logger="qbitbridge.algorithms"), fake_engine(name_as_counts):
        assert len(ctx.execute(circuits(2))) == 2
    assert "batch_updated" in caplog.text and "server unreachable" in caplog.text


def test_without_a_flow_a_batch_that_fails_and_one_that_is_given_up(batch_recorder, wall):
    def second_fails(circuit, shots, seed):
        wall.now += 1
        if circuit.name == "c1":
            raise RuntimeError("no memory")
        return {"0": shots}

    ctx = FlowContext(BackendSpec(), shots=10, reporter=batch_recorder, limits=limits(max_parallel=4))
    with fake_engine(second_fails), pytest.raises(EngineRunError):
        ctx.execute(circuits(3))
    # the counts of the first were in, and were dropped with the run: "completed" are those the run used
    assert said(batch_recorder.batches, "status", "started_at", "finished_at", "engine_seconds") == [
        ("cancelled", 5000.0, 5001.0, None),
        ("failed", 5001.0, 5002.0, None),
    ]
    assert ctx.usage["circuits"] == 0


def test_under_dask_the_workers_say_where_and_when(batch_recorder, wall):
    run = OnDask(batch_recorder)
    wall.now += 100
    run.says("started", worker="tcp://worker-7")
    wall.now += 20
    run.says("ended", worker="tcp://worker-7")
    wall.now += 5  # the result is collected later than the worker was through
    run.finish()
    assert run.box["result"] == [{"0": 10}]
    assert said(batch_recorder.updates(1), "status", "started_at", "finished_at", "worker", "starts") == [
        ("waiting", None, None, None, 0),
        ("running", 5100.0, None, "tcp://worker-7", 1),
        ("running", 5100.0, 5120.0, "tcp://worker-7", 1),
        ("completed", 5100.0, 5120.0, "tcp://worker-7", 1),
    ]
    assert batch_recorder.batches[0]["engine_seconds"] == 0.01


def test_a_batch_whose_worker_is_lost_starts_again(batch_recorder, wall):
    run = OnDask(batch_recorder)
    run.says("started", worker="tcp://worker-0")
    wall.now += 10
    run.says("started", worker="tcp://worker-1")
    run.says("ended", worker="tcp://worker-0")  # the one it was taken from: its word no longer counts
    wall.now += 10
    run.says("ended", worker="tcp://worker-1")
    wall.now += 10
    run.says("started", worker="tcp://worker-1")  # the result was lost before the run had it
    wall.now += 10
    run.says("ended", worker="tcp://worker-1")
    run.finish()
    assert said(batch_recorder.updates(1), "status", "started_at", "finished_at", "worker", "starts") == [
        ("waiting", None, None, None, 0),
        ("running", 5000.0, None, "tcp://worker-0", 1),
        ("running", 5010.0, None, "tcp://worker-1", 2),
        ("running", 5010.0, 5020.0, "tcp://worker-1", 2),
        ("running", 5030.0, None, "tcp://worker-1", 3),
        ("running", 5030.0, 5040.0, "tcp://worker-1", 3),
        ("completed", 5030.0, 5040.0, "tcp://worker-1", 3),
    ]


def test_an_event_that_reaches_the_process_twice_counts_once(batch_recorder):
    """Every Dask client of the process that listens passes on the events of all runs on its cluster."""
    run = OnDask(batch_recorder)
    run.says("started")
    run.says("started", again=True)
    run.says("ended")
    run.says("ended", again=True)
    run.finish()
    assert said(batch_recorder.updates(1), "status", "starts") == [
        ("waiting", 0),
        ("running", 1),
        ("running", 1),
        ("completed", 1),
    ]


@pytest.mark.parametrize("heard", ["nothing", "the start"])
def test_what_was_not_heard_follows_from_the_time_at_work(heard, batch_recorder, wall):
    result = dataclasses.replace(run_result(), metadata={"task_seconds": 7.0})
    run = OnDask(batch_recorder, outcomes=[result])
    wall.now += 100
    if heard == "the start":
        run.says("started")
        wall.now += 9
    run.finish()
    (batch,) = batch_recorder.batches
    # with the start heard the end is 7 s after it; with neither, the end is when the result was collected
    expected = (5100.0, 5107.0) if heard == "the start" else (5093.0, 5100.0)
    assert (batch["started_at"], batch["finished_at"]) == expected
    assert (batch["status"], batch["starts"]) == ("completed", 1)

    for event in ("started", "ended"):  # too late: the batch is settled
        run.says(event, worker="tcp://worker-3")
    assert batch_recorder.batches == [batch]


def test_a_start_nobody_can_tell_is_left_out(batch_recorder, wall):
    run = OnDask(batch_recorder)
    wall.now += 100
    run.finish()
    (batch,) = batch_recorder.batches
    assert (batch["status"], batch["started_at"], batch["finished_at"]) == ("completed", None, 5100.0)


@pytest.mark.parametrize("how", WAYS_TO_END)
def test_a_run_that_ends_early_settles_its_batches(how, batch_recorder, follower, clock, wall):
    run = Abandoned(follower, clock, reporter=batch_recorder)
    wall.now += 50
    run.end(how)
    first = "failed" if how == "another batch failed" else "cancelled"
    assert said(batch_recorder.batches, "n", "status", "started_at", "finished_at", "worker", "starts") == [
        (1, first, None, 5050.0, None, 0),
        (2, "cancelled", 5000.0, 5050.0, "tcp://worker-0", 1),
        (3, "cancelled", None, 5050.0, None, 0),
    ]
    settled = batch_recorder.batches
    wall.now += 50
    run.says("ended", 1)  # it computed on, for nobody
    run.says("started", 2)
    assert batch_recorder.batches == settled


def test_a_limit_the_worker_ran_into_is_a_failure_of_that_batch(batch_recorder):
    """The same exception from the time budget says nothing against the batch that was awaited."""
    run = OnDask(batch_recorder, how_many=2, max_parallel=2, outcomes=[LimitExceeded("too wide"), run_result()])
    run.finish()
    assert isinstance(run.box["error"], LimitExceeded)
    assert said(batch_recorder.batches, "status") == [("failed",), ("cancelled",)]


def test_an_error_that_is_not_of_the_batch_does_not_make_it_a_failed_one(batch_recorder):
    run = OnDask(batch_recorder)

    def broken() -> bool:
        raise OSError("the flag cannot be read")

    run.ctx.is_cancelled = broken
    run.thread.join(timeout=30)
    assert isinstance(run.box["error"], OSError)
    assert said(batch_recorder.batches, "status") == [("cancelled",)]


def test_a_batch_the_task_runner_refuses_has_failed(batch_recorder):
    def refuse(spec, batch, shots):
        raise ConnectionError("the scheduler has gone away")

    ctx = FlowContext(BackendSpec(), shots=10, reporter=batch_recorder)
    ctx._submitter = lambda: refuse
    with pytest.raises(ConnectionError):
        ctx.execute(circuits(2))
    assert said(batch_recorder.updates(1), "status", "starts") == [("waiting", 0), ("failed", 0)]
    assert len(batch_recorder.batches) == 1


def test_a_batch_that_is_never_submitted_is_not_reported(batch_recorder):
    ctx = FlowContext(BackendSpec(), shots=10, reporter=batch_recorder, limits=limits(max_parallel=2))
    runner = FakeRunner(release=threading.Event()).install(ctx)

    def cancelled_by_somebody() -> bool:
        if runner.futures:
            ctx.cancel_in_flight()
        return False

    ctx.is_cancelled = cancelled_by_somebody
    with pytest.raises(RunCancelled):
        ctx.execute(circuits(4))
    assert said(batch_recorder.batches, "n", "status") == [(1, "cancelled")]


def test_a_worker_heard_during_the_submission_waits_for_nothing(batch_recorder):
    """Its word can be there before the submission returns, which goes on under the lock of the context."""
    ctx = FlowContext(BackendSpec(), shots=10, reporter=batch_recorder)
    runner = FakeRunner()
    ctx._listen(DaskLike())
    ctx._listening = lambda: True
    returned = []

    def submit(spec, batch, shots, report_as):
        event = (1.0, {"batch": report_as, "event": "started", "worker": "tcp://worker-0"})
        thread, _ = in_thread(lambda: batches.hear(event))
        thread.join(timeout=10)
        returned.append(not thread.is_alive())
        return runner.submit(spec, batch, shots, report_as)

    ctx._submitter = lambda: submit
    ctx.execute(circuits(1))
    assert returned == [True]
    assert said(batch_recorder.updates(1), "status") == [("waiting",), ("running",), ("completed",)]


class SlowReporter:
    """Takes until ``go_on`` is set to handle the update with ``status``; notes the updates it is through with."""

    def __init__(self, status: str) -> None:
        self.status = status
        self.busy, self.go_on = threading.Event(), threading.Event()
        self.updates: list[dict] = []
        self.at_once = self.most_at_once = 0

    def batch_updated(self, batch: dict) -> None:
        self.at_once += 1
        self.most_at_once = max(self.most_at_once, self.at_once)
        if batch["status"] == self.status and not self.busy.is_set():
            self.busy.set()
            assert self.go_on.wait(timeout=30)
        self.updates.append(batch)
        self.at_once -= 1


def test_the_event_loop_does_not_wait_for_a_reporter_that_is_busy_in_another_thread():
    reporter = SlowReporter("waiting")
    ctx = FlowContext(BackendSpec(), shots=10, reporter=reporter)
    runner = FakeRunner().install(ctx)
    ctx._listen(dask := DaskLike())
    thread, box = in_thread(lambda: ctx.execute(circuits(1)))
    assert reporter.busy.wait(timeout=10)
    hearing, _ = in_thread(lambda: dask.worker_says("started", runner.reports_as[0]))
    hearing.join(timeout=10)
    assert not hearing.is_alive() and reporter.updates == []
    reporter.go_on.set()
    thread.join(timeout=10)
    assert box["result"] == [{"0": 10}]
    assert said(reporter.updates, "status") == [("waiting",), ("running",), ("completed",)]
    assert reporter.most_at_once == 1


def test_execute_returns_once_the_last_word_on_its_batches_was_said():
    reporter = SlowReporter("running")
    run = OnDask(reporter)
    in_thread(lambda: run.says("started"))
    assert reporter.busy.wait(timeout=10)  # the event loop is with the reporter while the result comes in
    run.release.set()
    run.thread.join(timeout=0.3)
    assert run.thread.is_alive()
    reporter.go_on.set()
    run.thread.join(timeout=10)
    assert run.box["result"] == [{"0": 10}]
    assert said(reporter.updates, "status") == [("waiting",), ("running",), ("completed",)]


def test_a_reporter_that_never_comes_back_does_not_keep_the_result(monkeypatch):
    monkeypatch.setattr(progress, "LAST_WORD_SECONDS", 0.1)
    reporter = SlowReporter("running")
    run = OnDask(reporter)
    in_thread(lambda: run.says("started"))
    assert reporter.busy.wait(timeout=10)
    run.finish()
    assert run.box["result"] == [{"0": 10}]
    reporter.go_on.set()


def test_a_reporter_can_cancel_the_run_when_it_hears_of_a_batch(batch_recorder):
    class CancelAtOnce(type(batch_recorder)):
        def batch_updated(self, batch):
            super().batch_updated(batch)
            ctx.cancel_in_flight()

    reporter = CancelAtOnce()
    ctx = FlowContext(BackendSpec(), shots=10, reporter=reporter)
    runner = FakeRunner(release=threading.Event()).install(ctx)
    thread, box = in_thread(lambda: ctx.execute(circuits(3)))
    thread.join(timeout=30)
    assert not thread.is_alive() and isinstance(box["error"], RunCancelled)
    assert len(runner.futures) == 1
    assert said(reporter.updates(1), "status") == [("waiting",), ("cancelled",)]


def test_events_from_many_threads_leave_every_batch_in_order(batch_recorder):
    run = OnDask(batch_recorder, how_many=40, max_parallel=40)
    events = [
        (float(stamp), {"batch": run.runner.reports_as[index], "event": event, "worker": f"w{index}"})
        for stamp, (event, index) in enumerate((event, index) for event in ("started", "ended") for index in range(40))
    ]
    # three clients, each of which passes on every event in order
    clients = [in_thread(lambda: [batches.hear(event) for event in events])[0] for _ in range(3)]
    for client in clients:
        client.join(timeout=30)
    run.finish()
    for n in range(1, 41):
        assert said(batch_recorder.updates(n), "status", "starts") == [
            ("waiting", 0),
            ("running", 1),
            ("running", 1),
            ("completed", 1),
        ]


def test_flow_batches_in_threads_are_reported(prefect_harness, batch_recorder):
    ctx = FlowContext(BackendSpec(), shots=10, reporter=batch_recorder, limits=limits(max_parallel=2))

    def counts(circuit, shots, seed):
        if circuit.name == "c0":  # goes on until the one behind it is through, and that was reported
            wait_until(lambda: [b for b in batch_recorder.batches if b["n"] == 2 and b["finished_at"]], timeout=60)
            time.sleep(0.5)
        else:
            time.sleep(0.5)  # long enough for the look a few times a second
        return {"0": shots}

    with fake_engine(counts):
        run_in_flow(lambda: ctx.execute(circuits(2)))
    first, second = batch_recorder.batches
    assert said([first, second], "status", "worker", "starts") == [("completed", None, 1)] * 2
    for batch in (first, second):
        assert batch["submitted_at"] <= batch["started_at"] < batch["finished_at"]
        assert "running" in [update["status"] for update in batch_recorder.updates(batch["n"])]
        assert batch["finished_at"] - batch["started_at"] >= 0.45
    # collected after the first, but known to have ended before it
    assert second["finished_at"] < first["finished_at"] - 0.4


def test_flow_a_batch_that_waited_for_a_thread_and_never_ran_is_cancelled(prefect_harness, batch_recorder):
    from prefect.task_runners import ThreadPoolTaskRunner

    switch, release = Switch(), threading.Event()

    def held(circuit, shots, seed):
        switch.on = True
        release.wait(timeout=30)
        return {"0": shots}

    ctx = FlowContext(
        BackendSpec(), shots=10, reporter=batch_recorder, is_cancelled=switch, limits=limits(max_parallel=2)
    )

    def body():
        try:
            return ctx.execute(circuits(3))
        finally:
            release.set()

    with fake_engine(held), pytest.raises(RunCancelled):
        run_in_flow(body, ThreadPoolTaskRunner(max_workers=1))
    waited = batch_recorder.batches[-1]
    assert (waited["status"], waited["started_at"], waited["starts"]) == ("cancelled", None, 0)
    assert all(batch["status"] == "cancelled" for batch in batch_recorder.batches)
