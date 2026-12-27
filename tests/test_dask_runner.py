"""FlowContext.execute and run_algorithm under a Dask task runner.

The first group uses a Dask cluster that lives inside the test process (threads, no worker
processes), so the stand-in engine is what its worker runs and nothing is simulated. The tests
marked ``sim`` start a one-worker local cluster and run real circuits; they belong on a cluster.
"""

import os
import sys
import time
import pickle
import signal
import functools
import threading
import dataclasses

import pytest

from qbitbridge.sim import RunResult, BackendSpec, EngineRunError
from qbitbridge.algorithms import batches
from qbitbridge.sim.testing import fake_engine
from qbitbridge.algorithms.base import (
    Limits,
    RunCancelled,
    LimitExceeded,
    validate_output,
)
from qbitbridge.algorithms.context import FlowContext
from qbitbridge.algorithms.registry import get_algorithm

pytest.importorskip("qiskit")
pytest.importorskip("prefect_dask")
from qiskit import QuantumCircuit


@pytest.fixture(autouse=True)
def one_circuit_per_batch(monkeypatch):
    """What follows is about batches, whatever is in them. How they are filled is in test_batch_sizes.py."""
    monkeypatch.setattr(FlowContext, "batch_size", 1)


def in_process_dask_runner():
    """A temporary Dask cluster with one single-threaded worker, all inside this process."""
    from prefect_dask import DaskTaskRunner

    return DaskTaskRunner(
        cluster_kwargs={"n_workers": 1, "threads_per_worker": 1, "processes": False, "dashboard_address": None}
    )


def one_worker_dask_runner():
    """A temporary local Dask cluster with one worker process running one task at a time."""
    from prefect_dask import DaskTaskRunner

    return DaskTaskRunner(cluster_kwargs={"n_workers": 1, "threads_per_worker": 1, "dashboard_address": None})


def circuits(how_many: int) -> list[QuantumCircuit]:
    made = []
    for index in range(how_many):
        circuit = QuantumCircuit(1, 1, name=f"c{index}")
        circuit.measure(0, 0)
        made.append(circuit)
    return made


def limits(max_parallel: int, max_run_seconds: int = 600) -> Limits:
    return Limits(
        max_qubits=8,
        max_circuits=100,
        max_iterations=0,
        max_parallel=max_parallel,
        max_run_seconds=max_run_seconds,
    )


# A Dask task runner pickles the flow and sends it along with every task, so the flow function has to
# be importable and must not close over the test's objects. It finds the body to run here instead.
BODY: dict = {}


def harness_flow_body():
    return BODY["run"]()


def run_in_flow(body, task_runner):
    from prefect import flow

    BODY["run"] = body
    try:
        harness = flow(harness_flow_body, name="dask-test", validate_parameters=False, task_runner=task_runner)
        return harness()
    finally:
        BODY.clear()


class SubmissionLog:
    """Notes every batch the context hands to the task runner, in order.

    It wraps the context's own way of submitting, so the real Prefect task and the real Dask client
    are still what runs. ``out[n]`` is set once ``n`` batches have been handed over, which lets a
    test wait for an exact point in ``execute`` instead of guessing at it with a sleep.
    """

    def __init__(self, ctx: FlowContext, announce: tuple[int, ...] = ()) -> None:
        self.names: list[str] = []
        self.after_cancel: list[str] = []
        self.cancel_returned = threading.Event()
        self.out = {count: threading.Event() for count in announce}
        real_submitter = ctx._submitter

        def submitter():
            submit = real_submitter()

            def logged(spec, batch, shots, **report):
                if self.cancel_returned.is_set():
                    self.after_cancel.extend(circuit.name for circuit in batch)
                future = submit(spec, batch, shots, **report)
                self.names.extend(circuit.name for circuit in batch)
                if len(self.names) in self.out:
                    self.out[len(self.names)].set()
                return future

            return logged

        ctx._submitter = submitter


def left_by(seconds: float, condition) -> bool:
    """True as soon as ``condition()`` holds, False if it does not within ``seconds``."""
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.02)
    return True


# --- what travels to a worker must pickle -------------------------------------------------------------


def test_the_task_and_its_arguments_survive_pickling():
    cloudpickle = pytest.importorskip("cloudpickle")
    from qbitbridge.algorithms.tasks import run_circuits_task

    restored = pickle.loads(cloudpickle.dumps(run_circuits_task))
    assert restored.name == "qbitbridge-run-circuits"

    spec = BackendSpec(engine="qsimadv", device="GPU", seed=3, options={"sampling_mode": "per_trajectory"})
    spec_again, circuits_again, shots_again = pickle.loads(cloudpickle.dumps((spec, circuits(2), 100)))
    assert spec_again == spec and shots_again == 100
    assert [circuit.name for circuit in circuits_again] == ["c0", "c1"]

    result = RunResult([{"0": 100}], 0.5, "aer", "0.17.2", "CPU", "double", {"hostname": "node"})
    assert pickle.loads(cloudpickle.dumps(result)) == result


def test_the_task_does_not_cache_or_persist():
    from prefect.cache_policies import NO_CACHE

    from qbitbridge.algorithms.tasks import run_circuits_task

    assert run_circuits_task.cache_policy is NO_CACHE
    assert run_circuits_task.persist_result is False
    assert run_circuits_task.retries == 0


# --- an in-process Dask cluster with the stand-in engine ------------------------------------------------


def test_dask_execute_returns_counts_in_order_with_seeds_and_usage(prefect_harness):
    ctx = FlowContext(BackendSpec(seed=40), shots=25, limits=limits(max_parallel=4))
    keys_while_computing: list[list[str]] = []

    def counts(circuit, shots, seed):
        # asked from the worker, while this very batch is computing: it is out, and not finished
        keys_while_computing.append(ctx.in_flight_keys())
        return {format(int(circuit.name[1:]), "03b"): seed}

    with fake_engine(counts) as engine:
        result = run_in_flow(lambda: ctx.execute(circuits(6)), in_process_dask_runner())

    assert result == [{format(index, "03b"): 40 + index} for index in range(6)]
    assert ctx.usage["circuits"] == 6 and ctx.usage["shots"] == 150 and ctx.usage["engine_seconds"] >= 0.0
    assert len(engine.calls) == 6
    assert ctx.engine_info["id"] == "aer"
    # the batches were Dask tasks: their keys were visible while they were out, and are gone now
    assert len(keys_while_computing) == 6
    for keys in keys_while_computing:
        assert 1 <= len(keys) <= 4 and all(isinstance(key, str) and key for key in keys)
    assert ctx.in_flight_keys() == []


def test_dask_execute_keeps_at_most_max_parallel_batches_out(prefect_harness):
    ctx = FlowContext(BackendSpec(), shots=10, limits=limits(max_parallel=2))
    most_out = []

    def counts(circuit, shots, seed):
        with ctx._lock:
            most_out.append(len(ctx._in_flight))
        return {"0": shots}

    with fake_engine(counts):
        run_in_flow(lambda: ctx.execute(circuits(6)), in_process_dask_runner())
    assert len(most_out) == 6 and all(1 <= out <= 2 for out in most_out)


def test_dask_engine_error_keeps_its_type_and_fields(prefect_harness):
    class QsimadvRunError(RuntimeError):
        exit_code = 8
        code = "E_RESOURCE_MEMORY"
        family = "resource"
        reason = "not enough memory for 40 qubits"
        hint = "use fewer qubits"

    def explode(circuit, shots, seed):
        raise QsimadvRunError("raw")

    ctx = FlowContext(BackendSpec(engine="qsimadv"), shots=10, limits=limits(max_parallel=2))
    with fake_engine(explode, engine_id="qsimadv"):
        with pytest.raises(EngineRunError) as caught:
            run_in_flow(lambda: ctx.execute(circuits(2)), in_process_dask_runner())
    assert (caught.value.code, caught.value.family) == ("E_RESOURCE_MEMORY", "resource")
    assert caught.value.reason == "not enough memory for 40 qubits" and caught.value.hint == "use fewer qubits"
    assert left_by(10, lambda: ctx.in_flight_keys() == [])


@pytest.mark.parametrize("how", ["cancel_in_flight", "is_cancelled"])
def test_dask_cancelled_run_raises_promptly_and_submits_nothing_more(prefect_harness, how):
    """Four batches are with Dask and the first is computing when the run is cancelled.

    Guaranteed, and asserted: execute() raises without waiting for the computing batch, and the four
    batches it had not submitted yet never are, so they cannot reach the engine. Not guaranteed, and
    not asserted: that the three queued batches stay unstarted. Dask cancels them, but it had
    already dispatched them to the worker, and one may start there before its cancellation arrives.
    """
    first_is_computing = threading.Event()
    release = threading.Event()
    cancelled = threading.Event()
    noticed_after: list[float] = []
    seen: dict = {}

    def held(circuit, shots, seed):
        first_is_computing.set()
        release.wait(timeout=60)  # a batch that is computing cannot be interrupted
        return {"0": shots}

    ctx = FlowContext(BackendSpec(), shots=10, is_cancelled=cancelled.is_set, limits=limits(max_parallel=4))
    log = SubmissionLog(ctx, announce=(4,))

    def cancel_once_the_window_is_full_and_the_first_batch_computes():
        # Both are events of the run itself, so the cancellation lands at one exact point: four
        # batches handed over, execute() waiting for the first of them, which is in the engine.
        seen["ready"] = first_is_computing.wait(timeout=60) and log.out[4].wait(timeout=60)
        seen["keys"] = ctx.in_flight_keys()
        if how == "cancel_in_flight":
            ctx.cancel_in_flight()
        else:
            cancelled.set()
        log.cancel_returned.set()

    def body():
        started = time.monotonic()
        try:
            return ctx.execute(circuits(8))
        except RunCancelled:
            noticed_after.append(time.monotonic() - started)
            raise
        finally:
            release.set()

    canceller = threading.Thread(target=cancel_once_the_window_is_full_and_the_first_batch_computes, daemon=True)
    canceller.start()
    with fake_engine(held) as engine, pytest.raises(RunCancelled):
        run_in_flow(body, in_process_dask_runner())
    canceller.join(timeout=60)

    assert not canceller.is_alive() and seen["ready"]
    # the four batches were Dask tasks, none finished, when the cancellation landed
    assert len(seen["keys"]) == 4 and all(isinstance(key, str) and key for key in seen["keys"])
    # execute() gave up while the first batch was still held; that batch's 60 s never ran out
    assert noticed_after and noticed_after[0] < 30
    # by construction: nothing was submitted after the cancellation
    assert log.names == ["c0", "c1", "c2", "c3"]
    assert log.after_cancel == []
    # so only those four can have reached the engine. The computing one did; whether a queued one
    # still started is up to Dask, and either outcome is correct.
    reached = [circuit.name for circuit in engine.circuits]
    assert 1 <= len(reached) <= 4 and set(reached) <= {"c0", "c1", "c2", "c3"}
    assert ctx.usage["circuits"] == 0
    assert left_by(10, lambda: ctx.in_flight_keys() == [])  # the batch was released, and its cluster is gone


def test_dask_waiting_for_a_worker_does_not_use_up_the_time_budget(prefect_harness):
    """The cluster has no worker until twice the run's whole time budget has passed."""
    distributed = pytest.importorskip("distributed")
    from prefect_dask import DaskTaskRunner

    ctx = FlowContext(BackendSpec(), shots=10)
    ctx._bind(limits(max_parallel=2, max_run_seconds=2), ())
    with distributed.LocalCluster(
        n_workers=0, threads_per_worker=1, processes=False, dashboard_address=":0"
    ) as cluster:

        def body():
            threading.Timer(4.0, cluster.scale, args=(1,)).start()
            started = time.monotonic()
            counts = ctx.execute(circuits(2))
            return counts, time.monotonic() - started

        with fake_engine({"0": 10}):
            counts, waited = run_in_flow(body, DaskTaskRunner(address=cluster.scheduler_address))
    assert counts == [{"0": 10}] * 2
    assert waited > 3.5  # it really did wait for longer than the budget


def test_dask_time_budget_ends_a_batch_that_is_still_computing(prefect_harness):
    """The worker says when it starts, so the budget can end while the first batch is still out."""
    release = threading.Event()
    gave_up_after: list[float] = []

    def held(circuit, shots, seed):
        release.wait(timeout=60)
        return {"0": shots}

    ctx = FlowContext(BackendSpec(), shots=10)
    ctx._bind(limits(max_parallel=2, max_run_seconds=1), ())

    def body():
        started = time.monotonic()
        try:
            return ctx.execute(circuits(4))
        finally:
            gave_up_after.append(time.monotonic() - started)
            release.set()

    with fake_engine(held), pytest.raises(LimitExceeded, match="time budget of 1 s"):
        run_in_flow(body, in_process_dask_runner())
    assert 1 <= gave_up_after[0] < 30
    assert ctx.usage["circuits"] == 0
    assert left_by(10, lambda: ctx.in_flight_keys() == [])


@pytest.mark.parametrize("how", ["its time is spent", "is_cancelled", "cancel_in_flight"])
def test_dask_a_computing_batch_is_listed_until_it_ends_also_after_the_flow(prefect_harness, monkeypatch, how):
    """The cluster outlives the flow, as one that somebody else owns does, and so does the batch on its worker."""
    distributed = pytest.importorskip("distributed")
    from prefect_dask import DaskTaskRunner

    monkeypatch.setattr(batches, "LATE_START_SECONDS", 0.5)
    monkeypatch.setattr(batches, "LOOK_SECONDS", 0.1)
    computing, release, cancelled = threading.Event(), threading.Event(), threading.Event()

    def held(circuit, shots, seed):
        computing.set()
        release.wait(timeout=60)
        return {"0": shots}

    ctx = FlowContext(BackendSpec(), shots=10, is_cancelled=cancelled.is_set)
    ctx._bind(limits(max_parallel=3, max_run_seconds=1 if how == "its time is spent" else 600), ())
    log = SubmissionLog(ctx, announce=(3,))

    def cancel():
        if computing.wait(timeout=60) and log.out[3].wait(timeout=60):
            cancelled.set() if how == "is_cancelled" else ctx.cancel_in_flight()

    if how != "its time is spent":
        threading.Thread(target=cancel, daemon=True).start()
    with (
        distributed.LocalCluster(n_workers=1, threads_per_worker=1, processes=False, dashboard_address=":0") as cluster,
        fake_engine(held),
    ):
        scheduler = cluster.scheduler
        try:
            with pytest.raises(LimitExceeded if how == "its time is spent" else RunCancelled):
                run_in_flow(lambda: ctx.execute(circuits(5)), DaskTaskRunner(address=cluster.scheduler_address))
            assert left_by(5, lambda: not any("Prefect" in client for client in scheduler.clients))
            (worker,) = cluster.workers.values()
            for _ in range(10):  # long enough for a few looks at the batches
                (key,) = ctx.in_flight_keys()
                assert key in worker.active_keys
                if how != "cancel_in_flight":  # the owner can ask the scheduler where the batch computes
                    assert scheduler.tasks[key].processing_on.address == worker.address
                time.sleep(0.1)
        finally:
            release.set()
        assert left_by(5, lambda: ctx.in_flight_keys() == [])
        # nothing stays behind: no connection, and no result on the cluster
        assert left_by(5, lambda: not any("leftovers" in client for client in scheduler.clients))
        assert left_by(5, lambda: not scheduler.tasks)


def test_dask_every_batch_is_reported_with_its_worker(prefect_harness, batch_recorder):
    """Two workers, and a second client of this process that listens too, as that of another run would."""
    distributed = pytest.importorskip("distributed")
    from prefect_dask import DaskTaskRunner

    def counts(circuit, shots, seed):
        time.sleep(0.05)
        return {"0": shots}

    ctx = FlowContext(BackendSpec(), shots=10, reporter=batch_recorder, limits=limits(max_parallel=4))
    with (
        distributed.LocalCluster(n_workers=2, threads_per_worker=1, processes=False, dashboard_address=":0") as cluster,
        distributed.Client(cluster.scheduler_address, set_as_default=False) as other,
        fake_engine(counts),
    ):
        other.subscribe_topic(batches.TOPIC, batches.hear)
        addresses = {worker.address for worker in cluster.workers.values()}
        run_in_flow(lambda: ctx.execute(circuits(8)), DaskTaskRunner(address=cluster.scheduler_address))

    assert [batch["n"] for batch in batch_recorder.batches] == list(range(1, 9))
    for batch in batch_recorder.batches:
        assert (batch["status"], batch["starts"]) == ("completed", 1)
        assert batch["worker"] in addresses
        assert batch["submitted_at"] <= batch["started_at"] < batch["finished_at"] <= time.time()
        assert 0.05 <= batch["engine_seconds"]
        said = [(update["status"], update["finished_at"] is not None) for update in batch_recorder.updates(batch["n"])]
        assert said == [("waiting", False), ("running", False), ("running", True), ("completed", True)]


def test_dask_a_batch_whose_worker_is_lost_is_reported_to_start_again(prefect_harness, batch_recorder):
    distributed = pytest.importorskip("distributed")
    from prefect_dask import DaskTaskRunner

    release = threading.Event()
    computing = threading.Semaphore(0)

    def held(circuit, shots, seed):
        computing.release()
        release.wait(timeout=60)
        return {"0": shots}

    ctx = FlowContext(BackendSpec(), shots=10, reporter=batch_recorder)
    outcome: dict = {}

    def lose_the_worker(cluster):
        try:
            assert computing.acquire(timeout=60)
            assert left_by(10, lambda: batch_recorder.batches[0]["worker"] is not None)
            outcome["lost"] = batch_recorder.batches[0]["worker"]
            cluster.sync(cluster.scheduler.remove_worker, outcome["lost"], stimulus_id="test")
            assert computing.acquire(timeout=60)
            assert left_by(10, lambda: batch_recorder.batches[0]["starts"] == 2)
        finally:
            release.set()

    with (
        distributed.LocalCluster(n_workers=2, threads_per_worker=1, processes=False, dashboard_address=":0") as cluster,
        fake_engine(held),
    ):
        thread = threading.Thread(target=lose_the_worker, args=(cluster,), daemon=True)
        thread.start()
        counts = run_in_flow(lambda: ctx.execute(circuits(1)), DaskTaskRunner(address=cluster.scheduler_address))
        thread.join(timeout=60)
    assert counts == [{"0": 10}]
    (batch,) = batch_recorder.batches
    assert (batch["status"], batch["starts"]) == ("completed", 2)
    assert batch["worker"] not in (None, outcome["lost"])
    first_start = batch_recorder.updates(1)[1]["started_at"]
    assert first_start < batch["started_at"] < batch["finished_at"]


def test_dask_run_algorithm_with_the_stand_in_engine(prefect_harness, recorder):
    from qbitbridge.algorithms.runner import run_algorithm

    spec = get_algorithm("bernstein-vazirani")
    ctx = FlowContext(BackendSpec(), shots=50, reporter=recorder)
    with fake_engine({"1011": 50}):
        outputs = run_algorithm("bernstein-vazirani", {"secret": "1011"}, ctx, task_runner=in_process_dask_runner())
    for output in spec.outputs:
        validate_output(output, outputs[output.key])
    assert outputs["recovered"]["value"] == "1011"
    assert [step[3] for step in recorder.steps] == ["completed"] * 3


# --- a worker process that computes something else than circuits --------------------------------------


def wait_for_a_file(circuit, shots, directory):
    """A ``prepare`` hook. On a worker it takes until the test creates a file, and no engine is ever reached."""
    from distributed import get_worker

    try:
        get_worker()
    except ValueError:  # the driver, which asks whether the circuit fits
        return circuit, None
    (directory / f"started-{time.monotonic_ns()}").write_text(str(os.getpid()))
    deadline = time.monotonic() + 120
    while not (directory / "release").exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    raise RuntimeError("that was all")


@pytest.mark.slow
@pytest.mark.parametrize("stopped", [False, True], ids=["ends by itself", "worker stopped by the owner"])
def test_a_batch_on_a_worker_process_is_listed_until_it_ends_after_the_budget(prefect_harness, tmp_path, stopped):
    distributed = pytest.importorskip("distributed")
    cloudpickle = pytest.importorskip("cloudpickle")
    from prefect_dask import DaskTaskRunner

    from qbitbridge.algorithms.runner import run_algorithm

    spec = get_algorithm("bernstein-vazirani")
    hook = functools.partial(wait_for_a_file, directory=tmp_path)
    ctx = FlowContext(BackendSpec(prepare=hook), shots=10, limits=dataclasses.replace(spec.limits, max_run_seconds=1))
    cloudpickle.register_pickle_by_value(sys.modules[__name__])  # the worker cannot import this file
    try:
        with distributed.LocalCluster(n_workers=1, threads_per_worker=1, dashboard_address=None) as cluster:
            scheduler = cluster.scheduler
            with pytest.raises(LimitExceeded, match="time budget of 1 s"):
                run_algorithm(
                    "bernstein-vazirani",
                    {"secret": "1011"},
                    ctx,
                    task_runner=DaskTaskRunner(address=cluster.scheduler_address),
                )
            time.sleep(3)
            (key,) = ctx.in_flight_keys()
            holder = scheduler.tasks[key].processing_on
            (started,) = tmp_path.iterdir()
            assert holder.address in scheduler.workers
            if stopped:
                # as described in FlowContext.cancel_in_flight: ask who holds the keys, cancel, stop the workers
                ctx.cancel_in_flight()
                time.sleep(1)
                assert ctx.in_flight_keys() == [key]
                os.kill(int(started.read_text()), signal.SIGKILL)
                assert left_by(20, lambda: ctx.in_flight_keys() == [])
                assert left_by(60, lambda: scheduler.workers)  # its nanny starts another one
                time.sleep(2)
                assert list(tmp_path.iterdir()) == [started]  # which is not given the batch
            else:
                (tmp_path / "release").touch()
                assert left_by(20, lambda: ctx.in_flight_keys() == [])
            assert left_by(20, lambda: not any("leftovers" in client for client in scheduler.clients))
            assert left_by(20, lambda: not scheduler.tasks)
    finally:
        cloudpickle.unregister_pickle_by_value(sys.modules[__name__])


# --- a real engine on a one-worker local cluster (cluster only) ---------------------------------------


@pytest.mark.sim
@pytest.mark.slow
def test_grover_range_through_a_dask_worker_process(prefect_harness, sim_spec, recorder):
    import math

    from qbitbridge.algorithms.runner import run_algorithm

    shots = 1000
    spec = get_algorithm("grover")
    keys_seen: list[str] = []

    def never_cancelled() -> bool:
        # execute() asks before every submission, in its own thread: a look at what is out so far
        keys_seen.extend(ctx.in_flight_keys())
        return False

    ctx = FlowContext(
        backend=dataclasses.replace(sim_spec, seed=31), shots=shots, reporter=recorder, is_cancelled=never_cancelled
    )
    outputs = run_algorithm(
        "grover",
        {"num_qubits": 3, "marked": ["011"], "iterations": {"min": 1, "max": 4}},
        ctx,
        task_runner=one_worker_dask_runner(),
    )

    for output in spec.outputs:
        validate_output(output, outputs[output.key])
    measured, ideal = outputs["success_curve"]["series"]
    assert measured["x"] == [1, 2, 3, 4]
    for got, expected in zip(measured["y"], ideal["y"]):
        assert abs(got - expected) <= 4 * math.sqrt(expected * (1 - expected) / shots) + 0.02
    assert outputs["best_iterations"]["value"] == 2
    counts = outputs["counts"]["counts"]
    assert max(counts, key=counts.get) == "011"
    assert ctx.usage["circuits"] == 4 and ctx.usage["shots"] == 4 * shots and ctx.usage["engine_seconds"] > 0
    assert ctx.engine_info["id"] == sim_spec.engine
    assert [step[3] for step in recorder.steps] == ["completed"] * 3
    # Whatever was out when execute() looked had a Dask key. How much was still out at those
    # moments depends on how fast the worker is, so no number of keys is asserted.
    assert all(isinstance(key, str) and key for key in keys_seen)
    assert ctx.in_flight_keys() == []


@pytest.mark.sim
@pytest.mark.slow
def test_cancelling_a_run_on_a_dask_worker_process(prefect_harness, sim_spec, recorder):
    """The run is cancelled, from its own reporter, the moment its first batch has come back.

    At that point the other batches of the first window are with Dask, on a worker process that
    runs one at a time. Guaranteed, and asserted: the run stops as cancelled, exactly one batch is
    counted, and nothing more is submitted. Whether the batches still with Dask start before their
    cancellation reaches the worker is not guaranteed, and is not asserted.
    """
    from qbitbridge.algorithms.runner import run_algorithm

    keys_at_cancel: list[list[str]] = []

    class CancelAfterTheFirstBatch(type(recorder)):
        def step_updated(self, seq, detail):
            super().step_updated(seq, detail)
            if detail.get("circuits_done") == 1:
                keys_at_cancel.append(ctx.in_flight_keys())
                ctx.cancel_in_flight()

    reporter = CancelAfterTheFirstBatch()
    ctx = FlowContext(backend=dataclasses.replace(sim_spec, seed=32), shots=200, reporter=reporter)
    log = SubmissionLog(ctx)
    started = time.monotonic()
    with pytest.raises(RunCancelled):
        run_algorithm(
            "grover",
            {"num_qubits": 3, "marked": ["011"], "iterations": {"min": 1, "max": 24}},
            ctx,
            task_runner=one_worker_dask_runner(),
        )
    assert time.monotonic() - started < 300
    assert len(keys_at_cancel) == 1 and len(keys_at_cancel[0]) <= 7
    assert all(isinstance(key, str) and key for key in keys_at_cancel[0])
    # the first window of eight was out; the sixteen batches behind it were never submitted
    assert len(log.names) == 8
    assert ctx.usage["circuits"] == 1
    assert reporter.steps[-1] == (2, "run", "circuits", "cancelled")
    assert left_by(30, lambda: ctx.in_flight_keys() == [])
