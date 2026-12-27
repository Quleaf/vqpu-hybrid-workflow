"""run_algorithm: validation, limits, the Prefect flow around a template, and output checking.

A small template is registered for these tests. The engine is the stand-in; nothing is simulated.
"""

import pytest
import pydantic

from qbitbridge.sim import BackendSpec, EngineRunError
from qbitbridge.algorithms import registry
from qbitbridge.sim.testing import fake_engine
from qbitbridge.algorithms.base import (
    Limits,
    RunPlan,
    OutputSpec,
    ParamError,
    OutputError,
    RunCancelled,
    AlgorithmSpec,
    LimitExceeded,
)
from qbitbridge.algorithms.context import FlowContext

qiskit = pytest.importorskip("qiskit")
pytest.importorskip("prefect")
from qiskit import QuantumCircuit

from qbitbridge.algorithms.runner import run_algorithm

LIMITS = Limits(max_qubits=6, max_circuits=8, max_iterations=0, max_parallel=2, max_run_seconds=120)

# what the probe template saw the last time it ran
SEEN: dict = {}


class ProbeParams(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid")

    width: int = pydantic.Field(default=2, ge=1, le=10, title="Width", description="Qubits per circuit.")
    copies: int = pydantic.Field(default=1, ge=0, le=50, title="Copies", description="Circuits to run.")
    behaviour: str = pydantic.Field(default="ok", title="Behaviour", description="What the template should do.")

    @pydantic.model_validator(mode="after")
    def _no_width_three(self):
        if self.width == 3:
            raise ParamError("width 3 is reserved; choose another width")
        return self


def probe_plan(params: ProbeParams) -> RunPlan:
    SEEN["planned"] = SEEN.get("planned", 0) + 1
    return RunPlan(num_qubits=params.width, num_circuits=params.copies, iterations=0)


def probe_run(params: ProbeParams, ctx: FlowContext) -> dict:
    from prefect.context import FlowRunContext

    flow_context = FlowRunContext.get()
    SEEN["in_flow"] = flow_context is not None
    SEEN["task_runner"] = type(flow_context.task_runner).__name__ if flow_context else None
    SEEN["flow_name"] = flow_context.flow.name if flow_context else None
    SEEN["flow_run_id"] = str(flow_context.flow_run.id) if flow_context else None
    SEEN["flow_run_id_on_context"] = ctx.flow_run_id
    SEEN["limits"] = ctx._limits_in_effect()

    with ctx.step("build", "Build", width=params.width):
        circuits = []
        for index in range(params.copies):
            circuit = QuantumCircuit(params.width, params.width, name=f"probe-{index}")
            circuit.measure(range(params.width), range(params.width))
            circuits.append(circuit)
    with ctx.step("run", "Run", kind="circuits"):
        counts = ctx.execute(circuits)
    with ctx.step("analyse", "Analyse"):
        if params.behaviour == "cancel":
            raise RunCancelled("stopped by the template")
        if params.behaviour == "crash":
            raise ZeroDivisionError("the template divided by zero")
    total = sum(sum(one.values()) for one in counts)
    outputs = {"total": {"value": total, "unit": "shots"}, "note": {"text": f"{len(counts)} circuits"}}
    if params.behaviour == "malformed":
        outputs["total"] = {"value": total}
    if params.behaviour == "undeclared":
        outputs["surprise"] = {"text": "not declared"}
    if params.behaviour == "partial":
        del outputs["note"]
    if params.behaviour == "not-a-dict":
        return [outputs]
    if params.behaviour == "interim":
        ctx.output("note", {"text": "halfway"})
    return outputs


@pytest.fixture(autouse=True)
def probe_template():
    SEEN.clear()
    spec = registry.register(
        AlgorithmSpec(
            id="probe",
            version="1.2.3",
            title="Probe",
            summary="A template for the runner tests.",
            category="sweep",
            params_model=ProbeParams,
            outputs=(OutputSpec("total", "Total", "scalar", "Shots counted."), OutputSpec("note", "Note", "text")),
            limits=LIMITS,
            run=probe_run,
            plan=probe_plan,
        )
    )
    yield spec
    registry.unregister("probe")


def context(recorder=None, **changes) -> FlowContext:
    values = {"backend": BackendSpec(), "shots": 10}
    if recorder is not None:
        values["reporter"] = recorder
    values.update(changes)
    return FlowContext(**values)


# --- refused before anything runs ------------------------------------------------------------------


def test_unknown_algorithm_lists_the_known_ids(recorder):
    with pytest.raises(KeyError, match="probe"):
        run_algorithm("no-such-template", {}, context(recorder))
    assert recorder.events == []


def test_schema_violation_raises_param_error_and_nothing_runs(recorder):
    with fake_engine() as engine, pytest.raises(ParamError, match="width"):
        run_algorithm("probe", {"width": 99}, context(recorder))
    assert engine.calls == [] and recorder.events == [] and "in_flow" not in SEEN


def test_semantic_violation_raises_param_error_with_the_template_message(recorder):
    with pytest.raises(ParamError, match="width 3 is reserved; choose another width"):
        run_algorithm("probe", {"width": 3}, context(recorder))
    assert recorder.events == [] and "planned" not in SEEN


def test_unknown_parameter_raises_param_error():
    with pytest.raises(ParamError, match="colour"):
        run_algorithm("probe", {"colour": "red"}, context())


def test_plan_beyond_the_template_limits_raises_limit_exceeded(recorder):
    with fake_engine() as engine:
        with pytest.raises(LimitExceeded, match="qubits"):
            run_algorithm("probe", {"width": 7}, context(recorder))
        with pytest.raises(LimitExceeded, match="circuits"):
            run_algorithm("probe", {"copies": 9}, context(recorder))
    assert engine.calls == [] and recorder.events == [] and "in_flow" not in SEEN


def test_the_context_limits_replace_the_template_limits(recorder):
    tighter = Limits(max_qubits=2, max_circuits=1, max_iterations=0, max_parallel=1, max_run_seconds=60)
    with pytest.raises(LimitExceeded, match="the limit is 2"):
        run_algorithm("probe", {"width": 4}, context(recorder, limits=tighter))
    with pytest.raises(LimitExceeded, match="the limit is 1"):
        run_algorithm("probe", {"copies": 2}, context(recorder, limits=tighter))
    assert recorder.events == []


def test_a_cancelled_run_does_not_start(recorder):
    ctx = context(recorder, is_cancelled=lambda: True)
    with fake_engine() as engine, pytest.raises(RunCancelled):
        run_algorithm("probe", {}, ctx)
    assert engine.calls == [] and recorder.events == [] and "in_flow" not in SEEN
    assert ctx.flow_run_id is None  # no flow was started, so there is no flow run to name


# --- running ---------------------------------------------------------------------------------------


def test_a_run_returns_validated_outputs_and_reports_them(prefect_harness, recorder):
    ctx = context(recorder)
    with fake_engine(lambda circuit, shots, seed: {"00": shots}) as engine:
        outputs = run_algorithm("probe", {"copies": 3}, ctx)

    assert outputs == {"total": {"value": 30, "unit": "shots"}, "note": {"text": "3 circuits"}}
    assert list(outputs) == ["total", "note"]
    assert len(engine.circuits) == 3
    assert recorder.steps == [
        (1, "build", "classical", "completed"),
        (2, "run", "circuits", "completed"),
        (3, "analyse", "classical", "completed"),
    ]
    assert recorder.outputs == outputs
    assert ctx.usage["circuits"] == 3 and ctx.usage["shots"] == 30


def test_the_template_runs_inside_a_prefect_flow_named_after_it(prefect_harness, recorder):
    import uuid

    seen_by_reporter = []

    class IdReadingReporter(type(recorder)):
        def step_started(self, seq, key, title, kind, detail):
            seen_by_reporter.append(ctx.flow_run_id)

    ctx = context(IdReadingReporter())
    assert ctx.flow_run_id is None
    with fake_engine():
        run_algorithm("probe", {}, ctx)
    assert SEEN["in_flow"] is True
    # the caller can tell which Prefect flow run this was: during the run, from the first step on, and after it
    assert ctx.flow_run_id == SEEN["flow_run_id"] == SEEN["flow_run_id_on_context"]
    assert str(uuid.UUID(ctx.flow_run_id)) == ctx.flow_run_id
    assert seen_by_reporter == [ctx.flow_run_id] * 3
    assert SEEN["flow_name"] == "qbitbridge-probe"
    assert SEEN["task_runner"] == "ThreadPoolTaskRunner"


def test_the_given_task_runner_is_used(prefect_harness):
    from prefect.task_runners import ThreadPoolTaskRunner

    class MarkedRunner(ThreadPoolTaskRunner):
        pass

    with fake_engine():
        outputs = run_algorithm("probe", {"copies": 2}, context(), task_runner=MarkedRunner(max_workers=2))
    assert SEEN["task_runner"] == "MarkedRunner"
    assert outputs["total"]["value"] == 20


def test_the_template_limits_are_in_effect_when_the_context_has_none(prefect_harness):
    ctx = context()
    with fake_engine():
        run_algorithm("probe", {}, ctx)
    assert SEEN["limits"] == LIMITS
    assert ctx.limits is None  # the caller's context still says "the template's own"


def test_the_context_limits_are_in_effect_when_given(prefect_harness):
    own = Limits(max_qubits=6, max_circuits=3, max_iterations=0, max_parallel=1, max_run_seconds=60)
    with fake_engine():
        run_algorithm("probe", {"copies": 3}, context(limits=own))
    assert SEEN["limits"] == own


def test_circuits_go_through_the_task_runner_in_parallel_up_to_the_limit(prefect_harness):
    import time
    import threading

    arrived = threading.Barrier(2, timeout=5)

    def meet(circuit, shots, seed):
        arrived.wait()  # passes only if two batches are in flight together
        time.sleep(0.02)
        return {"00": shots}

    with fake_engine(meet) as engine:
        run_algorithm("probe", {"copies": 4}, context())
    assert engine.max_in_flight == LIMITS.max_parallel == 2


def test_an_interim_output_is_replaced_by_the_final_one(prefect_harness, recorder):
    with fake_engine():
        outputs = run_algorithm("probe", {"behaviour": "interim"}, context(recorder))
    notes = [event[2] for event in recorder.named("output") if event[1] == "note"]
    assert notes == [{"text": "halfway"}, {"text": "1 circuits"}]
    assert recorder.outputs == outputs


def test_a_declared_output_may_be_left_out(prefect_harness, recorder):
    with fake_engine():
        outputs = run_algorithm("probe", {"behaviour": "partial"}, context(recorder))
    assert list(outputs) == ["total"]


# --- failing -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "behaviour, complaint", [("malformed", "total"), ("undeclared", "surprise"), ("not-a-dict", "list")]
)
def test_a_malformed_result_never_leaves_the_runner(prefect_harness, recorder, behaviour, complaint):
    with fake_engine(), pytest.raises(OutputError, match=complaint):
        run_algorithm("probe", {"behaviour": behaviour}, context(recorder))
    assert recorder.named("output") == []


def test_cancellation_raised_by_the_template_comes_out_as_run_cancelled(prefect_harness, recorder):
    with fake_engine():
        with pytest.raises(RunCancelled, match="stopped by the template"):
            run_algorithm("probe", {"behaviour": "cancel"}, context(recorder))
    assert recorder.steps[-1] == (3, "analyse", "classical", "cancelled")
    assert recorder.named("output") == []


def test_cancellation_during_execute_comes_out_as_run_cancelled(prefect_harness, recorder, monkeypatch):
    import threading

    monkeypatch.setattr(FlowContext, "batch_size", 1)

    # The template runs two batches at a time. Neither of the first two returns before both are in
    # the engine, so the flag (two engine calls) is up before execute() gets a batch back, and the
    # other four are never submitted.
    both_computing = threading.Barrier(2, timeout=60)

    def counts(circuit, shots, seed):
        both_computing.wait()
        return {"00": shots}

    with fake_engine(counts) as engine:
        ctx = context(recorder, is_cancelled=lambda: len(engine.calls) >= 2)
        with pytest.raises(RunCancelled):
            run_algorithm("probe", {"copies": 6}, ctx)
    assert sorted(circuit.name for circuit in engine.circuits) == ["probe-0", "probe-1"]
    assert recorder.steps == [(1, "build", "classical", "completed"), (2, "run", "circuits", "cancelled")]


def test_an_engine_failure_comes_out_as_engine_run_error(prefect_harness, recorder):
    def explode(circuit, shots, seed):
        raise MemoryError("not enough memory for this circuit")

    with fake_engine(explode):
        with pytest.raises(EngineRunError, match="not enough memory"):
            run_algorithm("probe", {}, context(recorder))
    assert recorder.steps == [(1, "build", "classical", "completed"), (2, "run", "circuits", "failed")]


def test_any_other_error_from_the_template_comes_out_unchanged(prefect_harness, recorder):
    with fake_engine(), pytest.raises(ZeroDivisionError, match="divided by zero"):
        run_algorithm("probe", {"behaviour": "crash"}, context(recorder))
    assert recorder.steps[-1] == (3, "analyse", "classical", "failed")


def test_the_run_budget_is_enforced(prefect_harness, recorder, monkeypatch):
    monkeypatch.setattr(FlowContext, "batch_size", 1)
    spent = Limits(max_qubits=6, max_circuits=8, max_iterations=0, max_parallel=1, max_run_seconds=0)
    with fake_engine(delay=0.02) as engine:
        with pytest.raises(LimitExceeded, match="budget"):
            run_algorithm("probe", {"copies": 4}, context(recorder, limits=spent))
    # the first circuit starts the clock, so with no time at all it is the only one
    assert len(engine.calls) == 1


def test_a_run_that_ends_with_its_budget_spent_is_a_result(prefect_harness, recorder):
    spent = Limits(max_qubits=6, max_circuits=8, max_iterations=0, max_parallel=1, max_run_seconds=0)
    with fake_engine():
        outputs = run_algorithm("probe", {"copies": 1}, context(recorder, limits=spent))
    assert outputs["note"] == {"text": "1 circuits"}
    assert [step[3] for step in recorder.steps] == ["completed"] * 3


@pytest.fixture
def prefect_lost_at_the_end(prefect_harness, monkeypatch):
    """Prefect answers until the run is over; the last state of the flow run cannot be sent to it."""
    from prefect import flow_engine

    propose = flow_engine.propose_state_sync

    def lost(client, state, **kwargs):
        if state.is_final():
            raise ConnectionError("all connection attempts failed")
        return propose(client, state, **kwargs)

    monkeypatch.setattr(flow_engine, "propose_state_sync", lost)


def test_a_result_is_returned_when_prefect_is_lost_at_the_end(prefect_lost_at_the_end, recorder, caplog):
    ctx = context(recorder)
    with fake_engine() as engine:
        outputs = run_algorithm("probe", {"copies": 2}, ctx)
    assert outputs == {"total": {"value": 20, "unit": "shots"}, "note": {"text": "2 circuits"}} == recorder.outputs
    assert len(engine.calls) == 2 and ctx.usage["circuits"] == 2
    (warning,) = [record for record in caplog.records if record.name == "qbitbridge.algorithms"]
    assert warning.levelname == "WARNING"
    message = warning.getMessage()
    assert "probe" in message and ctx.flow_run_id in message
    assert "ConnectionError: all connection attempts failed" in message


@pytest.mark.parametrize(
    "behaviour, error, words",
    [
        ("cancel", RunCancelled, "stopped by the template"),
        ("crash", ZeroDivisionError, "the template divided by zero"),
        ("malformed", OutputError, "unit"),
    ],
)
def test_the_error_of_the_template_comes_out_when_prefect_is_lost_at_the_end(
    prefect_lost_at_the_end, behaviour, error, words
):
    with fake_engine(), pytest.raises(error, match=words):
        run_algorithm("probe", {"behaviour": behaviour}, context())


def test_prefect_lost_before_the_template_has_run_is_an_error(prefect_harness, monkeypatch, recorder):
    from prefect import flow_engine

    def lost(client, state, **kwargs):
        raise ConnectionError("all connection attempts failed")

    monkeypatch.setattr(flow_engine, "propose_state_sync", lost)
    with fake_engine() as engine, pytest.raises(ConnectionError):
        run_algorithm("probe", {}, context(recorder))
    assert engine.calls == [] and recorder.outputs == {}


def test_an_interrupt_at_the_end_is_not_held_back(prefect_harness, monkeypatch):
    from prefect import flow_engine

    propose = flow_engine.propose_state_sync

    def interrupted(client, state, **kwargs):
        if state.is_completed():
            raise KeyboardInterrupt
        return propose(client, state, **kwargs)

    monkeypatch.setattr(flow_engine, "propose_state_sync", interrupted)
    with fake_engine(), pytest.raises(KeyboardInterrupt):
        run_algorithm("probe", {}, context())


def test_run_algorithm_is_exported_lazily():
    from qbitbridge import algorithms

    assert algorithms.run_algorithm is run_algorithm
