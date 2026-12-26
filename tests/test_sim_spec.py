"""BackendSpec: the plain-data description of a back end that travels to a worker."""

import pickle
import dataclasses

import pytest

from qbitbridge.sim import BackendSpec


def passthrough_prepare(circuit, shots):
    """A module-level device hook: picklable by reference, as a real one must be."""
    return circuit, None


def test_defaults_match_the_contract():
    spec = BackendSpec()
    assert spec.engine == "aer"
    assert spec.method == "automatic"
    assert spec.device == "CPU"
    assert spec.precision is None
    assert spec.noise_model is None
    assert spec.basis_gates is None
    assert spec.coupling_map is None
    assert spec.seed is None
    assert spec.options == {}
    assert spec.prepare is None


def test_field_order_and_names_match_the_contract():
    assert [f.name for f in dataclasses.fields(BackendSpec)] == [
        "engine",
        "method",
        "device",
        "precision",
        "noise_model",
        "basis_gates",
        "coupling_map",
        "seed",
        "options",
        "prepare",
    ]


def test_is_frozen():
    spec = BackendSpec()
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.engine = "qsimadv"


def test_options_are_not_shared_between_instances():
    first, second = BackendSpec(), BackendSpec()
    assert first.options is not second.options


def test_sequences_are_normalised_to_tuples():
    spec = BackendSpec(basis_gates=["rz", "sx", "cx"], coupling_map=[[0, 1], [1, 2]])
    assert spec.basis_gates == ("rz", "sx", "cx")
    assert spec.coupling_map == ((0, 1), (1, 2))


def test_options_are_copied_from_the_caller():
    options = {"sampling_mode": "per_trajectory"}
    spec = BackendSpec(engine="qsimadv", options=options)
    options["timeout"] = 5
    assert spec.options == {"sampling_mode": "per_trajectory"}


def test_replace_gives_a_modified_copy():
    spec = BackendSpec(seed=3)
    other = dataclasses.replace(spec, seed=4, device="GPU")
    assert (spec.seed, spec.device) == (3, "CPU")
    assert (other.seed, other.device) == (4, "GPU")


def test_pickle_round_trip_plain():
    spec = BackendSpec(
        engine="qsimadv",
        method="statevector",
        device="GPU",
        precision="single",
        basis_gates=("rz", "sx", "cx"),
        coupling_map=((0, 1),),
        seed=11,
        options={"sampling_mode": "per_trajectory", "timeout": 600},
    )
    assert pickle.loads(pickle.dumps(spec)) == spec


def test_pickle_round_trip_with_module_level_prepare_hook():
    spec = BackendSpec(prepare=passthrough_prepare)
    restored = pickle.loads(pickle.dumps(spec))
    assert restored.prepare is passthrough_prepare
    assert restored == spec


def test_cloudpickle_round_trip_with_prepare_hook():
    cloudpickle = pytest.importorskip("cloudpickle")
    spec = BackendSpec(prepare=passthrough_prepare, seed=5)
    restored = pickle.loads(cloudpickle.dumps(spec))
    assert restored.prepare is passthrough_prepare
    assert restored.seed == 5


def test_pickle_round_trip_with_noise_model():
    noise = pytest.importorskip("qiskit_aer.noise")
    model = noise.NoiseModel(basis_gates=["rz", "sx", "x", "cx"])
    model.add_all_qubit_quantum_error(noise.depolarizing_error(0.01, 1), ["sx", "x"])
    model.add_all_qubit_quantum_error(noise.depolarizing_error(0.05, 2), ["cx"])
    spec = BackendSpec(noise_model=model, basis_gates=("rz", "sx", "x", "cx"), seed=1)

    restored = pickle.loads(pickle.dumps(spec))

    assert restored.basis_gates == spec.basis_gates
    assert restored.seed == 1
    assert sorted(restored.noise_model.basis_gates) == sorted(model.basis_gates)
    assert sorted(restored.noise_model.noise_instructions) == sorted(model.noise_instructions)
    assert sorted(restored.noise_model.noise_instructions) == ["cx", "sx", "x"]
