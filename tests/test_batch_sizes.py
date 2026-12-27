"""How circuits are put into batches, and what becomes of a batch whose time is up.

The engine is the stand-in from ``qbitbridge.sim.testing``; nothing is simulated.
"""

import dataclasses
from types import SimpleNamespace

import pytest

from qbitbridge import sim
from qbitbridge.sim import RunResult, BackendSpec, EngineRunError
from qbitbridge.sim.testing import fake_engine
from qbitbridge.algorithms.base import Limits, RunCancelled
from qbitbridge.algorithms.context import FlowContext

qiskit = pytest.importorskip("qiskit")
pytest.importorskip("prefect")
from qiskit import QuantumCircuit

from qbitbridge.algorithms.tasks import run_circuits_task

BODY: dict = {}  # not a closure of the flow: Dask sends the flow along with every task


def run_body():
    return BODY["run"]()


def circuits(how_many: int) -> list[QuantumCircuit]:
    made = []
    for index in range(how_many):
        circuit = QuantumCircuit(1, 1, name=f"c{index}")
        circuit.measure(0, 0)
        made.append(circuit)
    return made


def name_as_counts(circuit, shots, seed):
    return {format(int(circuit.name[1:]), "010b"): shots}


def in_order(how_many: int, shots: int) -> list[dict]:
    return [{format(index, "010b"): shots} for index in range(how_many)]


class Cluster:
    """Stands in for the task runner: a circuit takes ``seconds`` of a worker, which nobody waits for.

    Like the real task it starts no further circuit once ``most_seconds`` are over.
    """

    def __init__(self, ctx: FlowContext, seconds) -> None:
        self.seconds = seconds if callable(seconds) else lambda index: seconds
        self.asked: list[int] = []  # how many circuits each batch held
        self.ran: list[int] = []  # and how many of them were run
        self.seeds: list[int | None] = []
        self.options: list[dict] = []
        ctx._submitter = lambda: self.submit

    def submit(self, spec, batch, shots, **options):
        most = options.get("most_seconds")
        spent, counts = 0.0, []
        for circuit in batch:
            if counts and most is not None and spent >= most:
                break
            took = self.seconds(int(circuit.name[1:]))
            spent += took
            counts.append(name_as_counts(circuit, shots, None))
        self.asked.append(len(batch))
        self.ran.append(len(counts))
        self.seeds.append(spec.seed)
        self.options.append(options)
        metadata = {"task_seconds": spent, "circuit_seconds": took}
        if most is None:
            del metadata["circuit_seconds"]
        result = RunResult(counts, spent, "aer", "0.0-fake", "CPU", "double", metadata)
        return SimpleNamespace(result=lambda: result)


def context(max_parallel: int, reporter=None, **options) -> FlowContext:
    limits = Limits(max_qubits=8, max_circuits=5000, max_iterations=0, max_parallel=max_parallel, max_run_seconds=600)
    if reporter is not None:
        options["reporter"] = reporter
    return FlowContext(BackendSpec(seed=options.pop("seed", None)), shots=10, limits=limits, **options)


# --- how many circuits a batch holds -------------------------------------------------------------


def test_the_circuits_of_a_call_are_shared_out_over_the_workers():
    ctx = context(max_parallel=8)
    cluster = Cluster(ctx, seconds=0.007)
    assert ctx.execute(circuits(40)) == in_order(40, 10)
    assert cluster.asked == cluster.ran == [5] * 8
    assert ctx.usage["circuits"] == 40 and ctx.usage["shots"] == 400


def test_no_more_circuits_than_workers_are_a_batch_each_until_their_time_is_known():
    ctx = context(max_parallel=4)
    cluster = Cluster(ctx, seconds=0.007)
    ctx.execute(circuits(2))
    assert cluster.asked == [1, 1]
    ctx.execute(circuits(2))  # known to be small: no reason to occupy two workers
    ctx.execute(circuits(3))
    assert cluster.asked == [1, 1, 2, 3]


def test_circuits_known_to_be_large_get_a_batch_each():
    ctx = context(max_parallel=2)
    cluster = Cluster(ctx, seconds=30.0)
    assert ctx.execute(circuits(12)) == in_order(12, 10)
    # two batches were out before anything was known; each came back with one circuit
    assert cluster.asked[:2] == [6, 6] and set(cluster.asked[2:]) == {1}
    assert cluster.ran == [1] * 12


def test_a_batch_holds_no_more_work_than_a_worker_does_in_one_go():
    ctx = context(max_parallel=2)
    cluster = Cluster(ctx, seconds=0.2)
    ctx.execute(circuits(1))
    ctx.execute(circuits(40))
    assert max(cluster.asked) == 5


def test_a_batch_has_a_largest_size_however_small_the_circuits():
    ctx = context(max_parallel=1)
    cluster = Cluster(ctx, seconds=0.0)
    assert ctx.execute(circuits(250)) == in_order(250, 10)
    assert cluster.asked == [100, 100, 50]


def test_without_limits_one_batch_is_out_at_a_time():
    ctx = FlowContext(BackendSpec(), shots=10)
    cluster = Cluster(ctx, seconds=0.007)
    ctx.execute(circuits(6))
    assert cluster.asked == [6]


def test_a_size_that_was_set_is_kept_however_long_the_circuits_take():
    ctx = context(max_parallel=2)
    ctx.batch_size = 4
    cluster = Cluster(ctx, seconds=30.0)
    ctx.execute(circuits(10))
    assert cluster.asked == cluster.ran == [4, 4, 2]
    assert all("most_seconds" not in options for options in cluster.options)


# --- a batch that came back early ----------------------------------------------------------------


def test_what_a_batch_did_not_get_to_is_submitted_again_with_its_own_seeds(batch_recorder):
    ctx = context(max_parallel=2, reporter=batch_recorder, seed=100)
    # the first half is small, and in the second every circuit takes longer than a batch may
    cluster = Cluster(ctx, seconds=lambda index: 0.3 if index < 5 else 2.0)
    with ctx.step("run", "Run", kind="circuits"):
        assert ctx.execute(circuits(10)) == in_order(10, 10)
    assert ctx.usage["circuits"] == 10
    done = [(batch["first_circuit"], batch["circuits"]) for batch in batch_recorder.batches]
    # every circuit was run once, and each batch says which ones it ran
    assert sorted(n for first, how_many in done for n in range(first, first + how_many)) == list(range(10))
    assert cluster.seeds == [100 + first for first, _ in done]
    assert cluster.ran != cluster.asked
    # until a batch is completed it says what it was given
    assert [batch_recorder.updates(n)[0]["circuits"] for n in range(1, len(done) + 1)] == cluster.asked
    steps = [event[2] for event in batch_recorder.named("step_updated")]
    assert steps[-1]["circuits_done"] == steps[-1]["circuits_total"] == 10


def test_a_run_cancelled_after_a_batch_came_back_early_submits_no_rest():
    ctx = context(max_parallel=1)
    ctx.is_cancelled = lambda: ctx.usage["circuits"] >= 1
    cluster = Cluster(ctx, seconds=30.0)
    with pytest.raises(RunCancelled):
        ctx.execute(circuits(5))
    assert cluster.ran == [1]


# --- the worker's side ---------------------------------------------------------------------------


def test_a_worker_stops_between_two_circuits_when_its_time_is_up():
    with fake_engine(name_as_counts, delay=0.05) as engine:
        result = run_circuits_task.fn(BackendSpec(), circuits(50), 10, most_seconds=0.2)
    assert 1 < len(result.counts) < 12
    assert result.counts == in_order(len(result.counts), 10)
    assert len(engine.circuits) == len(result.counts)
    assert 0.04 < result.metadata["circuit_seconds"] < 0.2


def test_a_worker_runs_one_circuit_at_least():
    with fake_engine(name_as_counts, delay=0.02):
        result = run_circuits_task.fn(BackendSpec(), circuits(3), 10, most_seconds=0.0)
    assert result.counts == in_order(1, 10)


def test_an_engine_that_starts_a_process_per_call_is_called_a_few_times_only():
    with fake_engine(lambda circuit, shots, seed: {"0": seed}, engine_id="qsimadv") as engine:
        result = run_circuits_task.fn(BackendSpec(engine="qsimadv", seed=7), circuits(20), 10, most_seconds=60.0)
    assert [len(call.circuits) for call in engine.calls] == [1, 2, 4, 8, 5]
    assert [one["0"] for one in result.counts] == list(range(7, 27))
    assert result.seconds >= 0.0


def test_without_a_time_the_task_runs_all_it_was_given_in_one_go():
    with fake_engine(name_as_counts, engine_id="qsimadv", delay=0.01) as engine:
        result = run_circuits_task.fn(BackendSpec(engine="qsimadv"), circuits(5), 10)
    assert len(engine.calls) == 1 and len(result.counts) == 5
    assert "circuit_seconds" not in result.metadata


def test_a_circuit_that_fails_leaves_the_results_before_it():
    def third_fails(circuit, shots, seed):
        if circuit.name == "c2":
            raise RuntimeError("out of memory")
        return {"0": shots}

    with fake_engine(third_fails):
        result = run_circuits_task.fn(BackendSpec(), circuits(5), 10, most_seconds=60.0)
        assert len(result.counts) == 1 and isinstance(result.metadata["error"], EngineRunError)
        with pytest.raises(EngineRunError, match="out of memory"):  # nothing to return
            run_circuits_task.fn(BackendSpec(), circuits(5)[2:], 10, most_seconds=60.0)


def test_what_a_worker_ran_before_a_circuit_failed_is_accounted_for(prefect_harness, batch_recorder):
    from prefect import flow

    def third_fails(circuit, shots, seed):
        if circuit.name == "c2":
            raise RuntimeError("out of memory")
        return {"0": shots}

    ctx = context(max_parallel=1, reporter=batch_recorder)
    BODY["run"] = lambda: ctx.execute(circuits(5))
    with fake_engine(third_fails) as engine, pytest.raises(EngineRunError, match="out of memory"):
        flow(run_body, name="batch-sizes", validate_parameters=False)()
    # the engine is called for one circuit, then for two of which the second fails; nothing runs twice
    assert [circuit.name for circuit in engine.circuits] == ["c0", "c1", "c2"][: len(engine.circuits)]
    assert ctx.usage["circuits"] == 1 and ctx.usage["shots"] == 10
    (batch,) = batch_recorder.batches
    assert batch["status"] == "failed" and batch["finished_at"] is not None


def test_the_facts_of_several_calls_are_put_together():
    def reports(circuit):
        return {"method": "stabilizer" if circuit.name == "c0" else "statevector", "device": "CPU"}

    with fake_engine(name_as_counts, reports=reports):
        parts = [sim.run_circuits(BackendSpec(device="GPU"), [one], 10) for one in circuits(3)]
        whole = sim.run_circuits(BackendSpec(device="GPU"), circuits(3), 10)
    joined = sim.join_results(parts)
    assert joined.counts == whole.counts and joined.seconds == pytest.approx(sum(part.seconds for part in parts))
    assert joined.metadata == whole.metadata and joined.metadata["method"] == "stabilizer+statevector"
    assert (joined.device, joined.precision, joined.engine) == (whole.device, whole.precision, whole.engine)
    parts[1] = dataclasses.replace(parts[1], metadata={**parts[1].metadata, "reported_by_engine": False})
    assert sim.join_results(parts).metadata["reported_by_engine"] is False


def test_placing_a_circuit_does_not_depend_on_the_batch_it_is_in(monkeypatch):
    from qbitbridge.sim import run

    seeds = []
    monkeypatch.setattr(run, "_to_target", lambda spec, circuit: seeds.append((circuit.name, spec.seed)) or circuit)
    spec = BackendSpec(seed=5, basis_gates=["cx"])
    with fake_engine(name_as_counts):
        sim.run_circuits(spec, circuits(3), 10)
    assert seeds == [("c0", 5), ("c1", 6), ("c2", 7)]


# --- all of it together, on a Dask cluster inside this process ---------------------------------------


@pytest.mark.parametrize(("delay", "batches"), [(0.0, 1), (0.03, 3)], ids=["small", "large"])
def test_on_dask_the_batches_follow_the_time_a_circuit_takes(
    prefect_harness, monkeypatch, batch_recorder, delay, batches
):
    pytest.importorskip("prefect_dask")
    from prefect import flow
    from prefect_dask import DaskTaskRunner

    ctx = context(max_parallel=1, reporter=batch_recorder)
    ctx.most_seconds = 0.1 if delay else 60.0
    options = {"n_workers": 1, "threads_per_worker": 1, "processes": False, "dashboard_address": None}

    task_runner = DaskTaskRunner(cluster_kwargs=options)
    monkeypatch.setitem(BODY, "run", lambda: ctx.execute(circuits(12)))
    harness = flow(run_body, name="batch-sizes", validate_parameters=False, task_runner=task_runner)
    with fake_engine(name_as_counts, delay=delay):
        assert harness() == in_order(12, 10)
    said = batch_recorder.batches
    assert len(said) == batches if not delay else len(said) >= batches
    assert sum(batch["circuits"] for batch in said) == 12
    assert {batch["status"] for batch in said} == {"completed"} and {batch["starts"] for batch in said} == {1}
