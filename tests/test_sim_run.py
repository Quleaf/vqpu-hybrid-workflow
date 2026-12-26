"""run_circuits: the device hook, the generic transpile, seeds and error mapping.

The engine is a stand-in everywhere except in the tests marked ``sim``.
"""

import types
import dataclasses

import pytest

from qbitbridge.sim import (
    PRESERVE_GATES,
    RunResult,
    BackendSpec,
    EngineRunError,
    EngineUnavailable,
    engines,
    run_circuits,
)
from qbitbridge.sim.run import _sampling_facts
from qbitbridge.sim.testing import fake_engine

qiskit = pytest.importorskip("qiskit")
from qiskit import QuantumCircuit


def bell(name: str = "bell") -> QuantumCircuit:
    circuit = QuantumCircuit(2, 2, name=name)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    return circuit


def ghz(num_qubits: int) -> QuantumCircuit:
    circuit = QuantumCircuit(num_qubits, num_qubits, name=f"ghz{num_qubits}")
    circuit.h(0)
    for qubit in range(1, num_qubits):
        circuit.cx(0, qubit)
    circuit.measure(range(num_qubits), range(num_qubits))
    return circuit


def gate_names(circuit) -> set[str]:
    return set(circuit.count_ops()) - {"measure", "barrier"}


# --- device hooks used below; module level so they pickle by reference -------------------------

HOOK_LOG: list = []
NOISE_A = types.SimpleNamespace(name="noise-a", basis_gates=["cx", "rz", "sx"])
NOISE_B = types.SimpleNamespace(name="noise-b", basis_gates=["cx", "rz", "sx"])


def recording_hook(circuit, shots):
    HOOK_LOG.append((circuit.name, shots))
    prepared = circuit.copy(name=f"prepared-{circuit.name}")
    return prepared, None


def alternating_noise_hook(circuit, shots):
    model = NOISE_A if circuit.name.endswith(("0", "2")) else NOISE_B
    return circuit.copy(name=f"prepared-{circuit.name}"), model


_DEVICE_NOISE: dict = {}


def noisy_device_hook(circuit, shots):
    """A small 'device': its gates are rz, sx, x and cx, and every cx is strongly depolarising."""
    from qiskit import transpile
    from qiskit_aer import noise

    if "model" not in _DEVICE_NOISE:
        model = noise.NoiseModel(basis_gates=["rz", "sx", "x", "cx"])
        model.add_all_qubit_quantum_error(noise.depolarizing_error(0.2, 2), ["cx"])
        _DEVICE_NOISE["model"] = model
    return transpile(circuit, basis_gates=["rz", "sx", "x", "cx"], optimization_level=0), _DEVICE_NOISE["model"]


class DeviceRefusal(Exception):
    pass


def refusing_hook(circuit, shots):
    raise DeviceRefusal(f"{circuit.name} is too wide for this device")


# --- shape of the result -----------------------------------------------------------------------


def test_returns_one_counts_dictionary_per_circuit_in_input_order():
    circuits = [ghz(2), ghz(3), ghz(4)]
    with fake_engine(lambda circuit, shots, seed: {"1" * circuit.num_qubits: shots}, version="1.2.3") as engine:
        result = run_circuits(BackendSpec(), circuits, shots=50)

    assert isinstance(result, RunResult)
    assert result.counts == [{"11": 50}, {"111": 50}, {"1111": 50}]
    assert all(type(counts) is dict for counts in result.counts)
    assert result.engine == "aer"
    assert result.engine_version == "1.2.3"
    assert result.device == "CPU"
    assert result.precision == "double"
    assert result.seconds >= 0.0
    assert isinstance(result.metadata["hostname"], str)
    assert result.metadata["noisy"] is False
    assert [circuit.name for circuit in engine.circuits] == ["ghz2", "ghz3", "ghz4"]


def test_run_result_fields_match_the_contract():
    assert [f.name for f in dataclasses.fields(RunResult)] == [
        "counts",
        "seconds",
        "engine",
        "engine_version",
        "device",
        "precision",
        "metadata",
    ]


def test_metadata_says_which_qiskit_ran_the_circuits_and_in_which_batch_job(monkeypatch):
    """The process that ran the circuits reports on itself: a driver cannot know a worker's versions."""
    monkeypatch.setenv("SLURM_JOB_ID", "4217")
    with fake_engine():
        metadata = run_circuits(BackendSpec(), [bell()], shots=10).metadata
    assert metadata["qiskit_version"] == qiskit.__version__
    assert metadata["batch_job_id"] == "4217"


@pytest.mark.parametrize("value", [None, "", "   "])
def test_outside_a_batch_job_there_is_no_batch_job_id(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    else:
        monkeypatch.setenv("SLURM_JOB_ID", value)
    with fake_engine():
        assert run_circuits(BackendSpec(), [bell()], shots=10).metadata["batch_job_id"] is None


def test_the_facts_about_the_process_are_reported_even_when_nothing_ran(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "4218")
    with fake_engine():
        metadata = run_circuits(BackendSpec(), [], shots=10).metadata
    assert (metadata["qiskit_version"], metadata["batch_job_id"]) == (qiskit.__version__, "4218")


# --- what ran, as the engine tells it --------------------------------------------------------------


@pytest.mark.parametrize("seed", [None, 7])
def test_the_result_says_what_the_engine_ran_and_not_what_was_asked_for(seed):
    asked = BackendSpec(method="automatic", device="GPU", precision="single", seed=seed)
    with fake_engine(reports={"method": "stabilizer", "device": "CPU"}, precision="double"):
        result = run_circuits(asked, [bell(), ghz(3)], shots=10)
    assert (result.device, result.metadata["method"], result.precision) == ("CPU", "stabilizer", "double")
    assert result.metadata["reported_by_engine"] is True


def test_an_engine_that_does_not_say_what_it_ran_leaves_the_request_marked_as_such():
    asked = BackendSpec(method="statevector", device="GPU", precision="single")
    with fake_engine():
        result = run_circuits(asked, [bell()], shots=10)
    assert (result.device, result.metadata["method"], result.precision) == ("GPU", "statevector", "single")
    assert result.metadata["reported_by_engine"] is False


@pytest.mark.parametrize("reports", [{"method": "stabilizer"}, {"device": "CPU"}])
def test_half_an_answer_from_the_engine_is_not_marked_as_reported(reports):
    with fake_engine(reports=reports):
        result = run_circuits(BackendSpec(device="GPU"), [bell()], shots=10)
    assert result.metadata["reported_by_engine"] is False
    assert (result.metadata["method"], result.device) == (
        reports.get("method", "automatic"),
        reports.get("device", "GPU"),
    )


@pytest.mark.parametrize("seed", [None, 7])
def test_circuits_that_ran_differently_are_all_reported_in_a_stable_order(seed):
    def reports(circuit):
        if circuit.num_qubits == 2:
            return {"method": "statevector", "device": "gpu"}
        return {"method": "stabilizer", "device": "CPU"}

    spec = BackendSpec(device="GPU", seed=seed)
    for circuits in ([bell(), ghz(3), ghz(4)], [ghz(3), bell()]):
        with fake_engine(reports=reports):
            result = run_circuits(spec, circuits, shots=10)
        assert (result.metadata["method"], result.device) == ("stabilizer+statevector", "CPU+GPU")
        assert result.metadata["reported_by_engine"] is True


def test_what_ran_is_collected_from_every_back_end_the_hook_needs():
    methods = {"prepared-ghz2": "statevector", "prepared-ghz3": "density_matrix"}
    with fake_engine(reports=lambda circuit: {"method": methods[circuit.name], "device": "CPU"}) as engine:
        result = run_circuits(BackendSpec(prepare=alternating_noise_hook), [ghz(2), ghz(3)], shots=10)
    assert len(engine.specs) == 2
    assert result.metadata["method"] == "density_matrix+statevector"


def test_nothing_ran_so_nothing_is_reported_by_the_engine():
    with fake_engine(reports={"method": "stabilizer", "device": "CPU"}):
        result = run_circuits(BackendSpec(device="GPU"), [], shots=10)
    assert (result.device, result.metadata["reported_by_engine"]) == ("GPU", False)


def test_the_default_precision_is_that_of_the_engine_when_the_options_leave_it_open():
    with fake_engine(engine_id="qsimadv"):
        result = run_circuits(BackendSpec(engine="qsimadv", device="GPU"), [bell()], shots=10)
    assert result.precision == "single"


def test_what_aer_says_is_read_from_its_experiment_metadata(monkeypatch):
    """The place is the one Aer writes to: ``Result.results[i].metadata``."""
    monkeypatch.setitem(engines._FACTORIES, "aer", lambda spec: ByHandBackend({"0x0": 10}, METADATA_OF_AER))
    result = run_circuits(BackendSpec(device="GPU"), [bell()], shots=10)
    assert (result.device, result.metadata["method"]) == ("CPU", "stabilizer")
    assert result.metadata["reported_by_engine"] is True


def test_no_circuits_runs_nothing():
    with fake_engine() as engine:
        result = run_circuits(BackendSpec(), [], shots=10)
    assert result.counts == [] and engine.calls == []


def test_shots_must_be_positive():
    with fake_engine(), pytest.raises(ValueError, match="shots"):
        run_circuits(BackendSpec(), [bell()], shots=0)


def test_unknown_engine_is_unavailable():
    with pytest.raises(EngineUnavailable, match="abacus"):
        run_circuits(BackendSpec(engine="abacus"), [bell()], shots=10)


# --- stand-alone mode: no hook -------------------------------------------------------------------


def test_without_a_target_the_circuit_reaches_the_engine_unchanged():
    circuit = bell()
    with fake_engine() as engine:
        run_circuits(BackendSpec(), [circuit], shots=10)
    assert engine.circuits == [circuit]
    assert engine.circuits[0] is circuit
    assert len(engine.specs) == 1 and engine.specs[0].noise_model is None


def test_basis_gates_are_transpiled_to():
    spec = BackendSpec(basis_gates=("rz", "sx", "cx"))
    with fake_engine() as engine:
        run_circuits(spec, [bell()], shots=10)
    assert gate_names(bell()) == {"h", "cx"}
    assert gate_names(engine.circuits[0]) <= {"rz", "sx", "cx"}
    assert "h" not in gate_names(engine.circuits[0])


def test_coupling_map_is_transpiled_to():
    circuit = QuantumCircuit(3, 3, name="far")
    circuit.h(0)
    circuit.cx(0, 2)
    circuit.measure(range(3), range(3))
    line = ((0, 1), (1, 0), (1, 2), (2, 1))
    with fake_engine() as engine:
        run_circuits(BackendSpec(coupling_map=line, seed=1), [circuit], shots=10)
    allowed = {frozenset(edge) for edge in line}
    two_qubit = [
        frozenset(engine.circuits[0].find_bit(qubit).index for qubit in instruction.qubits)
        for instruction in engine.circuits[0].data
        if instruction.operation.num_qubits == 2
    ]
    assert two_qubit and all(pair in allowed for pair in two_qubit)


def test_transpile_to_target_false_leaves_the_circuit_alone():
    circuit = bell()
    with fake_engine() as engine:
        run_circuits(BackendSpec(basis_gates=("rz", "sx", "cx")), [circuit], shots=10, transpile_to_target=False)
    assert engine.circuits[0] is circuit


def test_all_circuits_share_one_back_end_built_with_the_spec_noise_model():
    model = types.SimpleNamespace(basis_gates=["cx", "h", "rz", "sx"])
    with fake_engine() as engine:
        result = run_circuits(BackendSpec(noise_model=model), [bell("a"), bell("b")], shots=10)
    assert len(engine.specs) == 1
    assert engine.specs[0].noise_model is model
    assert result.metadata["noisy"] is True


@pytest.mark.parametrize("engine_id", ["aer", "qsimadv"])
def test_a_noisy_run_is_decomposed_to_the_model_basis(engine_id):
    model = types.SimpleNamespace(basis_gates=["cx", "id", "rz", "sx"])
    with fake_engine(engine_id=engine_id) as engine:
        run_circuits(BackendSpec(engine=engine_id, noise_model=model), [bell()], shots=10)
    assert gate_names(engine.circuits[0]) <= {"cx", "rz", "sx"}


def test_a_noisy_circuit_already_in_the_model_basis_is_not_touched():
    model = types.SimpleNamespace(basis_gates=["cx", "h", "rz", "sx"])
    circuit = bell()
    with fake_engine(engine_id="qsimadv") as engine:
        run_circuits(BackendSpec(engine="qsimadv", noise_model=model), [circuit], shots=10)
    assert engine.circuits[0] is circuit


# --- a circuit that is to run gate for gate -------------------------------------------------------------

LINE = ((0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2))
NATIVE = ("rz", "sx", "x", "cx", "id")


def folded(preserve: bool) -> QuantumCircuit:
    """Nothing but gates that undo each other, and long repetitions: an optimiser leaves next to nothing of it."""
    circuit = QuantumCircuit(3, 3, name="folded")
    for _ in range(4):
        circuit.x(0)
    for _ in range(40):
        circuit.sx(2)
    circuit.rz(0.3, 0)
    circuit.rz(-0.3, 0)
    for _ in range(3):
        circuit.cx(0, 1)
        circuit.cx(0, 1)
    circuit.measure(range(3), range(3))
    if preserve:
        circuit.metadata = {"preserve_gates": True, "kept": "along"}
    return circuit


def ran(spec: BackendSpec, circuit: QuantumCircuit) -> QuantumCircuit:
    with fake_engine() as engine:
        run_circuits(spec, [circuit], shots=10)
    return engine.circuits[0]


def test_a_circuit_marked_to_keep_its_gates_is_only_translated():
    circuit = folded(preserve=True)
    for _ in range(2):
        circuit.h(1)
    circuit.swap(0, 1)
    circuit.swap(0, 1)
    out = ran(BackendSpec(basis_gates=NATIVE, seed=1), circuit)
    # every h is one sx between two rz, every swap three cx
    assert out.count_ops() == {"x": 4, "sx": 40 + 2, "rz": 2 + 2 * 2, "cx": 6 + 2 * 3, "measure": 3}
    assert out.metadata == {"preserve_gates": True, "kept": "along"}


def test_a_circuit_marked_to_keep_its_gates_is_placed_and_routed():
    circuit = folded(preserve=True)
    for _ in range(4):
        circuit.cx(0, 2)
        circuit.cx(1, 2)  # with the pair 0, 1 a triangle, which no line has
    out = ran(BackendSpec(basis_gates=NATIVE, coupling_map=LINE, seed=1), circuit)
    pairs = [
        tuple(out.find_bit(qubit).index for qubit in one.qubits) for one in out.data if one.operation.num_qubits == 2
    ]
    assert pairs and set(pairs) <= set(LINE)
    counted = out.count_ops()
    assert (counted["x"], counted["sx"], counted["rz"], counted["measure"]) == (4, 40, 2, 3)
    swaps, rest = divmod(counted["cx"] - 14, 3)
    assert swaps >= 1 and rest == 0


def test_a_coupling_map_alone_leaves_the_gates_as_they_are():
    circuit = folded(preserve=True)
    circuit.cx(0, 2)
    circuit.cx(0, 2)
    counted = ran(BackendSpec(coupling_map=LINE, seed=1), circuit).count_ops()
    assert (counted["x"], counted["sx"], counted["rz"], counted["cx"]) == (4, 40, 2, 8)


@pytest.mark.parametrize(
    "target",
    [{}, {"basis_gates": NATIVE}, {"coupling_map": LINE}, {"basis_gates": NATIVE, "coupling_map": LINE}],
    ids=["no target", "gates", "map", "both"],
)
def test_a_marked_circuit_that_is_on_the_target_already_is_not_transpiled(target):
    circuit = folded(preserve=True)
    circuit.barrier()
    circuit.barrier(0, 2)
    assert ran(BackendSpec(seed=1, **target), circuit) is circuit


@pytest.mark.parametrize("off", ["a pair", "a direction", "a qubit", "a direction in a block"])
def test_a_marked_circuit_that_the_map_does_not_allow_is_transpiled(off):
    line = ((0, 1), (1, 2))  # one way only
    circuit = QuantumCircuit(3, 1, metadata={"preserve_gates": True})
    for _ in range(10):
        circuit.sx(0)
    if off == "a pair":
        circuit.cx(0, 2)
    elif off == "a direction":
        circuit.cx(1, 0)
    elif off == "a qubit":
        line = ((1, 2), (2, 3))
    else:
        block = QuantumCircuit(2)
        block.cx(1, 0)
        circuit.if_test((circuit.clbits[0], 1), block, [0, 1], [])
    out = ran(BackendSpec(coupling_map=line, seed=1), circuit)
    assert out is not circuit and out.count_ops()["sx"] == 10


def test_gates_are_kept_on_the_way_to_the_gates_of_a_noise_model():
    circuit = folded(preserve=True)
    circuit.h(1)
    circuit.h(1)
    model = types.SimpleNamespace(basis_gates=["cx", "id", "rz", "sx", "x"])
    counted = ran(BackendSpec(engine="aer", noise_model=model), circuit).count_ops()
    assert counted == {"x": 4, "sx": 42, "rz": 6, "cx": 6, "measure": 3}


def test_a_circuit_without_the_mark_is_optimised_as_before():
    from qiskit import transpile

    for metadata in ({}, {"preserve_gates": False}):
        circuit = folded(preserve=False)
        circuit.metadata = metadata
        out = ran(BackendSpec(basis_gates=NATIVE, coupling_map=LINE, seed=1), circuit)
        assert out == transpile(
            circuit,
            basis_gates=list(NATIVE),
            coupling_map=[list(edge) for edge in LINE],
            optimization_level=1,
            seed_transpiler=1,
        )
        assert "cx" not in out.count_ops() and "x" not in out.count_ops()


def test_the_hook_is_given_the_mark():
    seen = []

    def hook(circuit, shots):
        seen.append(circuit.metadata[PRESERVE_GATES])
        return circuit, None

    circuit = folded(preserve=True)
    assert ran(BackendSpec(prepare=hook, basis_gates=("rz",)), circuit) is circuit
    assert seen == [True]


# --- hook mode -----------------------------------------------------------------------------------


def test_hook_is_called_once_per_circuit_with_the_shots():
    HOOK_LOG.clear()
    with fake_engine() as engine:
        result = run_circuits(BackendSpec(prepare=recording_hook), [bell("a"), bell("b")], shots=77)
    assert HOOK_LOG == [("a", 77), ("b", 77)]
    assert [circuit.name for circuit in engine.circuits] == ["prepared-a", "prepared-b"]
    assert len(result.counts) == 2


def test_with_the_hook_set_nothing_else_is_transpiled():
    # basis_gates and the spec's own noise model would both trigger a transpile in stand-alone mode
    ignored_model = types.SimpleNamespace(basis_gates=["cx", "rz", "sx"])
    spec = BackendSpec(prepare=recording_hook, basis_gates=("rz", "sx", "cx"), noise_model=ignored_model)
    with fake_engine() as engine:
        run_circuits(spec, [bell()], shots=10)
    assert gate_names(engine.circuits[0]) == {"h", "cx"}
    assert [instruction.operation.name for instruction in engine.circuits[0].data] == [
        instruction.operation.name for instruction in bell().data
    ]


def test_hook_noise_model_replaces_the_spec_noise_model():
    ignored_model = types.SimpleNamespace(name="ignored", basis_gates=["cx"])
    circuits = [bell(f"c{i}") for i in range(4)]
    with fake_engine(lambda circuit, shots, seed: {circuit.name: shots}) as engine:
        result = run_circuits(BackendSpec(prepare=alternating_noise_hook, noise_model=ignored_model), circuits, 10)

    # one back end per noise model the hook returned, each given the circuits prepared for it
    merged: dict = {}
    for call in engine.calls:
        merged.setdefault(call.spec.noise_model.name, []).extend(c.name for c in call.circuits)
    assert merged == {"noise-a": ["prepared-c0", "prepared-c2"], "noise-b": ["prepared-c1", "prepared-c3"]}
    assert sorted(spec.noise_model.name for spec in engine.specs) == ["noise-a", "noise-b"]
    assert all(spec.prepare is None for spec in engine.specs)
    # and the counts still come back in input order
    assert result.counts == [{f"prepared-c{i}": 10} for i in range(4)]
    assert result.metadata["noisy"] is True


def test_hook_exception_propagates_unchanged():
    with fake_engine() as engine:
        with pytest.raises(DeviceRefusal, match="bell is too wide"):
            run_circuits(BackendSpec(prepare=refusing_hook), [bell()], shots=10)
    assert engine.calls == []


# --- seeds ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("engine_id", ["aer", "qsimadv"])
def test_circuit_i_runs_with_seed_plus_i(engine_id):
    circuits = [bell(f"c{i}") for i in range(3)]
    with fake_engine(lambda circuit, shots, seed: {"00": seed}, engine_id=engine_id) as engine:
        result = run_circuits(BackendSpec(engine=engine_id, seed=100), circuits, shots=10)
    assert result.counts == [{"00": 100}, {"00": 101}, {"00": 102}]
    assert [seed for call in engine.calls for seed in call.seeds] == [100, 101, 102]


def test_seeds_follow_the_circuit_through_the_hook_groups():
    circuits = [bell(f"c{i}") for i in range(4)]
    with fake_engine(lambda circuit, shots, seed: {"00": seed}):
        result = run_circuits(BackendSpec(prepare=alternating_noise_hook, seed=40), circuits, shots=10)
    assert result.counts == [{"00": 40}, {"00": 41}, {"00": 42}, {"00": 43}]


def test_without_a_seed_none_is_passed():
    with fake_engine() as engine:
        run_circuits(BackendSpec(), [bell(), bell()], shots=10)
    assert [seed for call in engine.calls for seed in call.seeds] == [None, None]


def test_qsimadv_gets_all_circuits_in_one_call():
    with fake_engine(engine_id="qsimadv") as engine:
        run_circuits(BackendSpec(engine="qsimadv", seed=5), [bell(), bell(), bell()], shots=10)
    assert len(engine.calls) == 1 and len(engine.calls[0].circuits) == 3


def test_qsimadv_seeds_stay_in_the_range_the_engine_accepts():
    with fake_engine(engine_id="qsimadv") as engine:
        run_circuits(BackendSpec(engine="qsimadv", seed=2**31 - 1), [bell(), bell()], shots=10)
    assert engine.calls[0].seeds == [2**31 - 1, 0]


# --- errors and metadata ---------------------------------------------------------------------


def test_an_engine_failure_becomes_engine_run_error():
    def explode(circuit, shots, seed):
        raise MemoryError("insufficient memory for 40 qubits")

    with fake_engine(explode), pytest.raises(EngineRunError) as caught:
        run_circuits(BackendSpec(), [bell()], shots=10)
    error = caught.value
    assert "insufficient memory for 40 qubits" in error.reason
    assert error.code is None and error.family is None and error.hint == ""
    assert isinstance(error.__cause__, MemoryError)


def test_a_structured_engine_error_keeps_its_code_and_hides_host_details():
    class QsimadvRunError(RuntimeError):
        def __init__(self):
            super().__init__(
                "qsimadv simulation failed (exit 5): E_ENGINE_QUBIT_RANGE\ncommand: /private/bin/qsimadv --input x"
            )
            self.exit_code = 5
            self.code = "E_ENGINE_QUBIT_RANGE"
            self.family = "engine"
            self.reason = "engine 'density_matrix' supports N in [2..17]; got N=20"
            self.hint = "use the dense engine"

    def explode(circuit, shots, seed):
        raise QsimadvRunError()

    with fake_engine(explode, engine_id="qsimadv"):
        with pytest.raises(EngineRunError) as caught:
            run_circuits(BackendSpec(engine="qsimadv"), [bell()], shots=10)
    error = caught.value
    assert error.code == "E_ENGINE_QUBIT_RANGE"
    assert error.family == "engine"
    assert error.reason == "engine 'density_matrix' supports N in [2..17]; got N=20"
    assert error.hint == "use the dense engine"
    assert "E_ENGINE_QUBIT_RANGE" in str(error)
    assert "/private/bin" not in str(error)


def test_a_structured_error_without_details_still_says_something():
    class QsimadvRunError(RuntimeError):
        exit_code = 9
        code = None
        family = None
        reason = None
        hint = None

    def explode(circuit, shots, seed):
        raise QsimadvRunError("qsimadv result /private/tmp/c.json is not readable JSON")

    with fake_engine(explode, engine_id="qsimadv"):
        with pytest.raises(EngineRunError) as caught:
            run_circuits(BackendSpec(engine="qsimadv"), [bell()], shots=10)
    assert caught.value.code is None
    assert "9" in caught.value.reason
    assert "/private/tmp" not in str(caught.value)


def test_a_missing_executable_at_run_time_is_unavailable():
    class QsimadvBinaryNotFound(RuntimeError):
        pass

    def explode(circuit, shots, seed):
        raise QsimadvBinaryNotFound("could not find 'qsimadv'. Searched: /private/build")

    with fake_engine(explode, engine_id="qsimadv"):
        with pytest.raises(EngineUnavailable) as caught:
            run_circuits(BackendSpec(engine="qsimadv"), [bell()], shots=10)
    assert "/private/build" not in str(caught.value)


@pytest.mark.parametrize(
    "reported, asked, expected",
    [
        # a Clifford circuit: the tableau runs one trajectory per shot but keeps the label "average"
        ({"noise_present": True, "trajectories": 100, "sampling_mode": "average"}, "per_trajectory", "per_trajectory"),
        (
            {"noise_present": True, "trajectories": 100, "sampling_mode": "per_trajectory"},
            "per_trajectory",
            "per_trajectory",
        ),
        # asked for one per shot and did not get it: the simulator's word stands
        ({"noise_present": True, "trajectories": 1060, "sampling_mode": "average"}, "per_trajectory", "average"),
        ({"noise_present": True, "trajectories": 1060, "sampling_mode": "average"}, None, "average"),
        ({"noise_present": False, "trajectories": 1, "sampling_mode": "average"}, "per_trajectory", "per_trajectory"),
        ({}, "per_trajectory", "per_trajectory"),
        ({}, None, "average"),
    ],
)
def test_sampling_facts_say_what_ran(reported, asked, expected):
    facts = _sampling_facts(reported, asked, 100)
    assert facts["sampling_mode"] == expected
    assert facts.get("trajectories") == reported.get("trajectories")


def test_qsimadv_metadata_reports_the_sampling_mode():
    with fake_engine(engine_id="qsimadv"):
        asked = run_circuits(
            BackendSpec(engine="qsimadv", options={"sampling_mode": "per_trajectory"}), [bell()], shots=10
        )
        default = run_circuits(BackendSpec(engine="qsimadv"), [bell()], shots=10)
    assert asked.metadata["sampling_mode"] == "per_trajectory"
    assert default.metadata["sampling_mode"] == "average"
    with fake_engine():
        assert "sampling_mode" not in run_circuits(BackendSpec(), [bell()], shots=10).metadata


def test_run_result_survives_pickling():
    import pickle

    with fake_engine():
        result = run_circuits(BackendSpec(seed=1), [bell()], shots=10)
    assert pickle.loads(pickle.dumps(result)) == result


# --- counts keys: full width, declared order ------------------------------------------------------


def loose_bits_circuit(name: str = "loose") -> QuantumCircuit:
    """Three classical bits in declared order: a register ``c`` of two, then one bit in no register."""
    from qiskit.circuit import Clbit, QuantumRegister, ClassicalRegister

    circuit = QuantumCircuit(QuantumRegister(3, "q"), ClassicalRegister(2, "c"), [Clbit()], name=name)
    circuit.x(2)
    circuit.measure([0, 1, 2], [0, 1, 2])
    return circuit


# the form in which Aer describes a circuit it has run, here a Clifford circuit
METADATA_OF_AER = {"method": "stabilizer", "device": "CPU", "noise": "ideal", "num_qubits": 2, "parallel_shots": 1}


def qiskit_result(circuits: list, raw_counts: list[dict], metadata: dict | None = None) -> object:
    """A genuine ``qiskit.result.Result`` holding ``raw_counts`` (hexadecimal keys), built by hand.

    Its headers are the ones an engine writes for these circuits: the sizes of the classical registers
    and the number of classical bits. Nothing is simulated.
    """
    from qiskit.result import Result

    return Result.from_dict(
        {
            "backend_name": "by-hand",
            "backend_version": "0",
            "qobj_id": "by-hand",
            "job_id": "by-hand",
            "success": True,
            "results": [
                {
                    "shots": sum(counts.values()),
                    "success": True,
                    "data": {"counts": dict(counts)},
                    "header": {
                        "name": circuit.name,
                        "creg_sizes": [[register.name, register.size] for register in circuit.cregs],
                        "memory_slots": circuit.num_clbits,
                    },
                    **({} if metadata is None else {"metadata": dict(metadata)}),
                }
                for circuit, counts in zip(circuits, raw_counts)
            ],
        }
    )


class ByHandBackend:
    """An engine that answers every circuit with a ``qiskit.result.Result`` built by hand."""

    backend_version = "by-hand"

    def __init__(self, raw_counts: dict, metadata: dict | None = None) -> None:
        self._raw_counts = raw_counts
        self._metadata = metadata

    def run(self, run_input, shots=1024, **options):
        circuits = list(run_input) if isinstance(run_input, (list, tuple)) else [run_input]
        result = qiskit_result(circuits, [self._raw_counts] * len(circuits), self._metadata)
        return types.SimpleNamespace(result=lambda: result)


def test_qiskit_itself_cuts_the_keys_of_a_circuit_with_loose_bits():
    """What run_circuits has to make up for: the formatted keys lose a bit, and not even the loose one."""
    circuit = loose_bits_circuit()
    # bit 2 (the loose one) is 1, the register reads 01: memory 0b101
    formatted = qiskit_result([circuit], [{"0x5": 100}]).get_counts(0)
    assert formatted == {"10": 100}


@pytest.mark.parametrize(
    "counts, width, expected",
    [
        ({"0x5": 60, "0x2": 40}, 3, {"101": 60, "010": 40}),  # hexadecimal, as engines store them
        ({"0x0": 7}, 4, {"0000": 7}),
        ({5: 60, 0: 40}, 3, {"101": 60, "000": 40}),  # integers
        ({"1 01": 9}, 3, {"101": 9}),  # Qiskit's space between registers
        ({"1": 9}, 3, {"001": 9}),  # short keys are padded on the left
        ({"101": 3}, 3, {"101": 3}),  # already right
        ({"0x5": 2, "101": 3, "1 01": 4}, 3, {"101": 9}),  # keys that turn out equal are added up
        ({"0101": 5}, 1, {"0101": 5}),  # a key wider than the circuit is left as it is
        ({}, 3, {}),
    ],
)
def test_normalise_counts(counts, width, expected):
    from qbitbridge.sim.run import normalise_counts

    normalised = normalise_counts(counts, width)
    assert normalised == expected
    assert all(type(key) is str and type(value) is int for key, value in normalised.items())


def test_normalise_counts_refuses_a_key_that_is_not_a_bitstring():
    from qbitbridge.sim.run import normalise_counts

    with pytest.raises(ValueError, match="not a bitstring"):
        normalise_counts({"0b12": 1}, 3)


def test_a_circuit_with_loose_bits_gets_full_width_keys_in_declared_order(monkeypatch):
    circuit = loose_bits_circuit()
    monkeypatch.setitem(engines._FACTORIES, "aer", lambda spec: ByHandBackend({"0x5": 60, "0x4": 40}))
    result = run_circuits(BackendSpec(), [circuit, loose_bits_circuit("again")], shots=100)
    # three characters each; the leftmost is the bit declared last, the loose one
    assert result.counts == [{"101": 60, "100": 40}, {"101": 60, "100": 40}]


def test_registers_no_longer_put_spaces_in_the_keys(monkeypatch):
    from qiskit.circuit import QuantumRegister, ClassicalRegister

    circuit = QuantumCircuit(QuantumRegister(3, "q"), ClassicalRegister(2, "low"), ClassicalRegister(1, "high"))
    circuit.measure([0, 1, 2], [0, 1, 2])
    monkeypatch.setitem(engines._FACTORIES, "aer", lambda spec: ByHandBackend({"0x6": 10}))
    assert qiskit_result([circuit], [{"0x6": 10}]).get_counts(0) == {"1 10": 10}
    assert run_circuits(BackendSpec(), [circuit], shots=10).counts == [{"110": 10}]


def test_seeded_aer_runs_one_circuit_per_call_and_still_gets_full_width_keys(monkeypatch):
    monkeypatch.setitem(engines._FACTORIES, "aer", lambda spec: ByHandBackend({"0x4": 5}))
    result = run_circuits(BackendSpec(seed=3), [loose_bits_circuit("a"), loose_bits_circuit("b")], shots=5)
    assert result.counts == [{"100": 5}, {"100": 5}]


def test_a_result_without_raw_data_is_normalised_from_its_formatted_counts():
    """The stand-in engine has no raw data: its keys lose their spaces and are padded to the width."""
    with fake_engine({"1 0": 4}):
        assert run_circuits(BackendSpec(), [loose_bits_circuit()], shots=4).counts == [{"010": 4}]


# --- the real engine (cluster only) ------------------------------------------------------------


@pytest.mark.sim
def test_real_engine_bell_counts(sim_spec):
    shots = 1000
    result = run_circuits(dataclasses.replace(sim_spec, seed=11), [bell()], shots=shots)
    (counts,) = result.counts
    assert set(counts) <= {"00", "11"}
    assert sum(counts.values()) == shots
    assert abs(counts.get("00", 0) / shots - 0.5) < 0.1
    assert result.engine == sim_spec.engine
    # a Clifford circuit may run on the CPU whatever was asked for, and the result says so
    assert result.device in ("CPU", sim_spec.device)
    assert result.engine_version[0].isdigit()
    assert result.seconds > 0.0


@pytest.mark.sim
def test_real_aer_result_says_what_aer_ran(sim_spec):
    """A Clifford circuit on ``automatic`` is not a state-vector run on the GPU, whatever was asked for."""
    if sim_spec.engine != "aer":
        pytest.skip("this is about what Aer says in its result")
    qiskit_aer = pytest.importorskip("qiskit_aer")
    rotated = QuantumCircuit(1, 1, name="rotated")
    rotated.ry(0.3, 0)
    rotated.measure(0, 0)

    simulator = qiskit_aer.AerSimulator(method="automatic", device=sim_spec.device)
    says = {}
    for circuit in (bell(), rotated):
        (experiment,) = simulator.run(circuit, shots=100).result().results
        says[circuit.name] = (experiment.metadata["method"], experiment.metadata["device"])
        result = run_circuits(BackendSpec(device=sim_spec.device), [circuit], shots=100)
        assert (result.metadata["method"], result.device) == says[circuit.name]
        assert result.metadata["reported_by_engine"] is True
        assert result.precision == simulator.options.precision
    # Aer picked a method of its own for the Clifford circuit, so "automatic" would have said nothing
    assert says["bell"][0] == "stabilizer" and says["rotated"][0] not in ("stabilizer", "automatic")

    both = run_circuits(BackendSpec(device=sim_spec.device), [bell(), rotated], shots=100)
    assert both.metadata["method"] == "+".join(sorted(method for method, _ in says.values()))
    assert both.device == "+".join(sorted({device for _, device in says.values()}))


@pytest.mark.sim
def test_real_engine_keeps_input_order_and_bit_order(sim_spec):
    # x on qubit 0 only: the rightmost character of the key is classical bit 0
    flipped = QuantumCircuit(3, 3)
    flipped.x(0)
    flipped.measure(range(3), range(3))
    untouched = QuantumCircuit(3, 3)
    untouched.measure(range(3), range(3))
    result = run_circuits(sim_spec, [flipped, untouched, flipped], shots=100)
    assert result.counts == [{"001": 100}, {"000": 100}, {"001": 100}]


@pytest.mark.sim
def test_real_engine_gives_full_width_keys_when_loose_bits_sit_beside_a_register(sim_spec):
    # x on qubit 2 only, measured into the loose bit, which is declared last: the leftmost character
    circuit = loose_bits_circuit()
    plain = QuantumCircuit(3, 3)
    plain.x(2)
    plain.measure(range(3), range(3))
    result = run_circuits(sim_spec, [circuit, plain], shots=100)
    assert result.counts == [{"100": 100}, {"100": 100}]


@pytest.mark.sim
def test_real_engine_keys_have_no_spaces_between_registers(sim_spec):
    from qiskit.circuit import QuantumRegister, ClassicalRegister

    circuit = QuantumCircuit(QuantumRegister(3, "q"), ClassicalRegister(2, "low"), ClassicalRegister(1, "high"))
    circuit.x(1)
    circuit.measure([0, 1, 2], [0, 1, 2])
    assert run_circuits(sim_spec, [circuit], shots=50).counts == [{"010": 50}]


@pytest.mark.sim
def test_real_engine_seeds_are_reproducible_and_offset_by_index(sim_spec):
    shots = 500
    spec = dataclasses.replace(sim_spec, seed=1234)
    first = run_circuits(spec, [ghz(3), ghz(3)], shots=shots)
    again = run_circuits(spec, [ghz(3), ghz(3)], shots=shots)
    assert first.counts == again.counts

    # circuit 1 of a call seeded with s runs exactly as circuit 0 of a call seeded with s + 1
    shifted = run_circuits(dataclasses.replace(sim_spec, seed=1235), [ghz(3)], shots=shots)
    assert first.counts[1] == shifted.counts[0]
    for counts in first.counts:
        assert set(counts) <= {"000", "111"} and sum(counts.values()) == shots


@pytest.mark.sim
def test_real_engine_transpiles_to_basis_gates(sim_spec):
    spec = dataclasses.replace(sim_spec, basis_gates=("rz", "sx", "x", "cx"), seed=3)
    (counts,) = run_circuits(spec, [ghz(4)], shots=400).counts
    assert set(counts) <= {"0000", "1111"} and sum(counts.values()) == 400


@pytest.mark.sim
def test_real_engine_runs_gates_outside_its_native_set(sim_spec):
    # a multi-controlled X on five qubits and an iSWAP: between them, each engine meets a gate it
    # has to have decomposed before it can run the circuit
    circuit = QuantumCircuit(7, 7)
    circuit.x(range(4))
    circuit.mcx([0, 1, 2, 3], 4)  # all four controls are 1 -> qubit 4 flips to 1
    circuit.x(5)
    circuit.iswap(5, 6)  # moves the 1 from qubit 5 to qubit 6
    circuit.measure(range(7), range(7))
    (counts,) = run_circuits(sim_spec, [circuit], shots=100).counts
    assert counts == {"1011111": 100}


@pytest.mark.sim
def test_real_engine_with_a_noise_model(sim_spec):
    noise = pytest.importorskip("qiskit_aer.noise")
    model = noise.NoiseModel(basis_gates=["rz", "sx", "x", "cx"])
    model.add_all_qubit_quantum_error(noise.depolarizing_error(0.2, 2), ["cx"])
    options = dict(sim_spec.options)
    if sim_spec.engine == "qsimadv":
        options["sampling_mode"] = "per_trajectory"
    spec = dataclasses.replace(sim_spec, noise_model=model, seed=5, options=options)
    shots = 2000
    result = run_circuits(spec, [ghz(3)], shots=shots)
    (counts,) = result.counts
    assert sum(counts.values()) == shots
    # strong two-qubit depolarising noise must put a visible share of shots outside the GHZ outcomes
    leaked = shots - counts.get("000", 0) - counts.get("111", 0)
    assert 0.05 * shots < leaked < 0.6 * shots
    assert result.metadata["noisy"] is True


@pytest.mark.sim
def test_real_engine_failure_is_an_engine_run_error(sim_spec):
    from qiskit.circuit import Parameter

    # a circuit with a parameter that was never given a value cannot be simulated by either engine
    unbound = QuantumCircuit(1, 1)
    unbound.rx(Parameter("theta"), 0)
    unbound.measure(0, 0)
    with pytest.raises(EngineRunError) as caught:
        run_circuits(sim_spec, [unbound], shots=10)
    assert caught.value.reason
    assert caught.value.hint == "" or isinstance(caught.value.hint, str)


@pytest.mark.sim
def test_real_engine_runs_what_the_hook_returns_with_the_noise_model_it_returns(sim_spec):
    pytest.importorskip("qiskit_aer")
    shots = 2000
    options = dict(sim_spec.options)
    if sim_spec.engine == "qsimadv":
        options["sampling_mode"] = "per_trajectory"

    ideal = run_circuits(dataclasses.replace(sim_spec, prepare=recording_hook, seed=8), [ghz(3)], shots)
    assert set(ideal.counts[0]) <= {"000", "111"} and ideal.metadata["noisy"] is False

    spec = dataclasses.replace(sim_spec, prepare=noisy_device_hook, seed=8, options=options)
    noisy = run_circuits(spec, [ghz(3), ghz(3)], shots)
    assert noisy.metadata["noisy"] is True
    for counts in noisy.counts:
        assert sum(counts.values()) == shots
        leaked = shots - counts.get("000", 0) - counts.get("111", 0)
        assert 0.05 * shots < leaked < 0.6 * shots
    # two circuits, two seeds: the samples differ
    assert noisy.counts[0] != noisy.counts[1]


def test_engine_native_unroll_is_decided_from_what_the_back_end_lists():
    from qbitbridge.sim.run import _engine_native

    class Configuration:
        basis_gates = ("h", "cx", "mcx")
        custom_instructions = ("save_statevector", "if_else")

    class Backend:
        def configuration(self):
            return Configuration()

    circuits = [bell(), ghz(3)]
    # every gate is one the back end lists: the very same circuits come back, untouched
    assert _engine_native(BackendSpec(), Backend(), circuits) is circuits
    # the other engine decomposes for itself, so nothing is done for it here
    assert _engine_native(BackendSpec(engine="qsimadv"), Backend(), circuits) is circuits
    # a back end that cannot say what it takes is left to refuse the circuit itself
    assert _engine_native(BackendSpec(), object(), circuits) is circuits
