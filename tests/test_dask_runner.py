"""FlowContext.execute and run_algorithm under a Dask task runner.

The first group uses a Dask cluster that lives inside the test process (threads, no worker
processes), so the stand-in engine is what its worker runs and nothing is simulated. The tests
marked ``sim`` start a one-worker local cluster and run real circuits; they belong on a cluster.
"""

import time
import pickle
import threading
import dataclasses

import pytest

from qbitbridge.sim import RunResult, BackendSpec, EngineRunError
from qbitbridge.sim.testing import fake_engine
from qbitbridge.algorithms.base import Limits, RunCancelled, validate_output
from qbitbridge.algorithms.context import FlowContext
from qbitbridge.algorithms.registry import get_algorithm

pytest.importorskip("qiskit")
pytest.importorskip("prefect_dask")
from typing import Self

from qiskit import QuantumCircuit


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


def limits(max_parallel: int) -> Limits:
    return Limits(max_qubits=8, max_circuits=100, max_iterations=0, max_parallel=max_parallel, max_run_seconds=600)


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


class KeyWatcher:
    """Polls ``ctx.in_flight_keys()`` from another thread and keeps every key it saw."""

    def __init__(self, ctx: FlowContext, on_first_keys=None) -> None:
        self.ctx = ctx
        self.seen: list = []
        self.problems: list = []
        self._on_first_keys = on_first_keys
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def _watch(self) -> None:
        while not self._stop.is_set():
            try:
                keys = self.ctx.in_flight_keys()
            except BaseException as error:
                self.problems.append(error)
                return
            if keys and not self.seen and self._on_first_keys is not None:
                self._on_first_keys()
            self.seen.extend(key for key in keys if key not in self.seen)
            time.sleep(0.002)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self._stop.set()
        self._thread.join(timeout=10)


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

    def counts(circuit, shots, seed):
        return {format(int(circuit.name[1:]), "03b"): seed}

    with fake_engine(counts) as engine, KeyWatcher(ctx) as watcher:
        result = run_in_flow(lambda: ctx.execute(circuits(6)), in_process_dask_runner())

    assert result == [{format(index, "03b"): 40 + index} for index in range(6)]
    assert ctx.usage["circuits"] == 6 and ctx.usage["shots"] == 150 and ctx.usage["engine_seconds"] >= 0.0
    assert len(engine.calls) == 6
    assert ctx.engine_info["id"] == "aer"
    # the batches were Dask tasks: their keys were visible while they were out, and are gone now
    assert not watcher.problems
    assert watcher.seen and all(isinstance(key, str) and key for key in watcher.seen)
    assert ctx.in_flight_keys() == []


def test_dask_execute_keeps_at_most_max_parallel_batches_out(prefect_harness):
    ctx = FlowContext(BackendSpec(), shots=10, limits=limits(max_parallel=2))
    most_out = []

    def counts(circuit, shots, seed):
        most_out.append(len(ctx._in_flight))
        time.sleep(0.02)
        return {"0": shots}

    with fake_engine(counts):
        run_in_flow(lambda: ctx.execute(circuits(6)), in_process_dask_runner())
    assert max(most_out) <= 2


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
    assert ctx.in_flight_keys() == []


def test_dask_cancel_in_flight_stops_execute_promptly_and_queued_batches_never_start(prefect_harness):
    release = threading.Event()
    noticed_after: list[float] = []

    def held(circuit, shots, seed):
        release.wait(timeout=60)  # the batch that is computing cannot be interrupted
        return {"0": shots}

    ctx = FlowContext(BackendSpec(), shots=10, limits=limits(max_parallel=4))

    def body():
        started = time.monotonic()
        try:
            return ctx.execute(circuits(8))
        except RunCancelled:
            noticed_after.append(time.monotonic() - started)
            raise
        finally:
            release.set()

    with fake_engine(held) as engine, KeyWatcher(ctx, on_first_keys=ctx.cancel_in_flight) as watcher:
        with pytest.raises(RunCancelled):
            run_in_flow(body, in_process_dask_runner())

    assert not watcher.problems and watcher.seen
    assert noticed_after and noticed_after[0] < 30
    # one worker thread: at most the batch it had already picked up ever reached the engine
    assert len(engine.calls) <= 1
    assert ctx.usage["circuits"] == 0
    assert ctx.in_flight_keys() == []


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


# --- a real engine on a one-worker local cluster (cluster only) ---------------------------------------


@pytest.mark.sim
@pytest.mark.slow
def test_grover_range_through_a_dask_worker_process(prefect_harness, sim_spec, recorder):
    import math

    from qbitbridge.algorithms.runner import run_algorithm

    shots = 1000
    spec = get_algorithm("grover")
    ctx = FlowContext(backend=dataclasses.replace(sim_spec, seed=31), shots=shots, reporter=recorder)
    with KeyWatcher(ctx) as watcher:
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
    assert not watcher.problems
    assert watcher.seen and all(isinstance(key, str) and key for key in watcher.seen)
    assert ctx.in_flight_keys() == []


@pytest.mark.sim
@pytest.mark.slow
def test_cancelling_a_run_on_a_dask_worker_process(prefect_harness, sim_spec, recorder):
    from qbitbridge.algorithms.runner import run_algorithm

    ctx = FlowContext(backend=dataclasses.replace(sim_spec, seed=32), shots=200, reporter=recorder)
    started = time.monotonic()
    with KeyWatcher(ctx, on_first_keys=ctx.cancel_in_flight) as watcher:
        with pytest.raises(RunCancelled):
            run_algorithm(
                "grover",
                {"num_qubits": 3, "marked": ["011"], "iterations": {"min": 1, "max": 24}},
                ctx,
                task_runner=one_worker_dask_runner(),
            )
    assert not watcher.problems and watcher.seen
    assert time.monotonic() - started < 300
    assert ctx.usage["circuits"] < 24
    assert recorder.steps[-1] == (2, "run", "circuits", "cancelled")
    assert ctx.in_flight_keys() == []
