"""The engine factory and probe. Engines are replaced by stand-ins here: nothing is simulated."""

import os
import sys
import json
import types
import pickle
from typing import ClassVar

import pytest

from qbitbridge.sim import (
    ENGINE_IDS,
    EngineInfo,
    BackendSpec,
    EngineRunError,
    EngineUnavailable,
    make_backend,
    probe_engines,
)


class RecordingSimulator:
    """Stands in for an ``AerSimulator`` class: remembers how it was constructed."""

    instances: ClassVar[list] = []

    def __init__(self, **options):
        self.options = options
        type(self).instances.append(self)

    def available_devices(self):
        return ("CPU", "GPU")

    def available_methods(self):
        return ("automatic", "statevector", "density_matrix")


@pytest.fixture
def fake_aer(monkeypatch):
    """A stand-in ``qiskit_aer`` module."""

    class Simulator(RecordingSimulator):
        instances: ClassVar[list] = []

    module = types.SimpleNamespace(AerSimulator=Simulator, __version__="9.9.9")
    monkeypatch.setitem(sys.modules, "qiskit_aer", module)
    return module


class BinaryNotFound(RuntimeError):
    pass


@pytest.fixture
def fake_qsimadv(monkeypatch):
    """A stand-in ``qsimadv_aer`` module whose executable is 'found' in a GPU build directory."""

    class Simulator(RecordingSimulator):
        instances: ClassVar[list] = []

    module = types.SimpleNamespace(
        AerSimulator=Simulator,
        __version__="7.7.7",
        QsimadvBinaryNotFound=BinaryNotFound,
        find_binary=lambda explicit=None: os.path.join(os.sep, "somewhere", "private", "build", "gpu", "qsimadv"),
    )
    monkeypatch.setitem(sys.modules, "qsimadv_aer", module)
    monkeypatch.delenv("QBB_QSIMADV_DEVICES", raising=False)
    return module


def test_engine_ids():
    assert ENGINE_IDS == ("aer", "qsimadv")


def test_engine_info_to_dict_is_json_friendly():
    info = EngineInfo(
        id="aer",
        version="0.17.2",
        devices=("CPU", "GPU"),
        methods=("automatic", "statevector"),
        default_precision={"CPU": "double", "GPU": "double"},
    )
    assert json.loads(json.dumps(info.to_dict())) == {
        "id": "aer",
        "version": "0.17.2",
        "devices": ["CPU", "GPU"],
        "methods": ["automatic", "statevector"],
        "default_precision": {"CPU": "double", "GPU": "double"},
    }


def test_unknown_engine_is_unavailable_and_names_the_known_ones():
    with pytest.raises(EngineUnavailable) as caught:
        make_backend(BackendSpec(engine="abacus"))
    message = str(caught.value)
    assert "abacus" in message and "aer" in message and "qsimadv" in message


def test_engine_unavailable_is_a_runtime_error():
    assert issubclass(EngineUnavailable, RuntimeError)
    assert issubclass(EngineRunError, RuntimeError)


# --- aer -------------------------------------------------------------------------------------


def test_make_backend_aer_passes_only_what_is_set(fake_aer):
    backend = make_backend(BackendSpec())
    assert isinstance(backend, fake_aer.AerSimulator)
    assert backend.options == {"method": "automatic", "device": "CPU"}


def test_make_backend_aer_passes_every_field(fake_aer):
    noise_model = object()
    spec = BackendSpec(
        method="statevector",
        device="GPU",
        precision="single",
        noise_model=noise_model,
        seed=42,
        options={"max_parallel_threads": 2},
    )
    backend = make_backend(spec)
    assert backend.options == {
        "method": "statevector",
        "device": "GPU",
        "precision": "single",
        "noise_model": noise_model,
        "seed_simulator": 42,
        "max_parallel_threads": 2,
    }


def test_explicit_fields_win_over_options(fake_aer):
    backend = make_backend(BackendSpec(method="statevector", options={"method": "stabilizer", "device": "GPU"}))
    assert backend.options["method"] == "statevector"
    assert backend.options["device"] == "CPU"


def test_aer_missing_is_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "qiskit_aer", None)
    with pytest.raises(EngineUnavailable, match="qiskit-aer"):
        make_backend(BackendSpec(engine="aer"))


def test_aer_refusing_its_options_is_unavailable(fake_aer):
    def refuse(**options):
        raise ValueError("Invalid simulation device GPU. Available devices are: ['CPU']")

    fake_aer.AerSimulator = refuse
    with pytest.raises(EngineUnavailable, match="Invalid simulation device GPU"):
        make_backend(BackendSpec(device="GPU"))


# --- qsimadv ---------------------------------------------------------------------------------


def test_qsimadv_package_missing_is_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "qsimadv_aer", None)
    with pytest.raises(EngineUnavailable, match="qsimadv_aer"):
        make_backend(BackendSpec(engine="qsimadv"))


def test_qsimadv_binary_missing_is_unavailable_and_leaks_no_path(fake_qsimadv):
    def not_found(explicit=None):
        raise BinaryNotFound("could not find 'qsimadv'. Searched: /somewhere/private/build/cpu")

    fake_qsimadv.find_binary = not_found
    with pytest.raises(EngineUnavailable) as caught:
        make_backend(BackendSpec(engine="qsimadv"))
    assert "QSIMADV_BIN" in str(caught.value)
    assert "/somewhere/private" not in str(caught.value)


def test_make_backend_qsimadv_passes_fields_and_options(fake_qsimadv):
    spec = BackendSpec(
        engine="qsimadv",
        device="GPU",
        precision="double",
        seed=9,
        options={"sampling_mode": "per_trajectory", "timeout": 600},
    )
    backend = make_backend(spec)
    assert isinstance(backend, fake_qsimadv.AerSimulator)
    assert backend.options == {
        "method": "automatic",
        "device": "GPU",
        "precision": "double",
        "seed_simulator": 9,
        "sampling_mode": "per_trajectory",
        "timeout": 600,
    }


def test_make_backend_qsimadv_checks_the_binary_named_in_options(fake_qsimadv):
    asked = []
    fake_qsimadv.find_binary = lambda explicit=None: asked.append(explicit) or "qsimadv"
    make_backend(BackendSpec(engine="qsimadv", options={"binary": "custom-qsimadv"}))
    assert asked == ["custom-qsimadv"]


# --- probe -----------------------------------------------------------------------------------


def test_probe_reports_nothing_when_no_engine_imports(monkeypatch):
    monkeypatch.setitem(sys.modules, "qiskit_aer", None)
    monkeypatch.setitem(sys.modules, "qsimadv_aer", None)
    assert probe_engines() == []


def test_probe_reports_aer_from_the_simulator_itself(fake_aer, monkeypatch):
    monkeypatch.setitem(sys.modules, "qsimadv_aer", None)
    assert probe_engines() == [
        EngineInfo(
            id="aer",
            version="9.9.9",
            devices=("CPU", "GPU"),
            methods=("automatic", "statevector", "density_matrix"),
            default_precision={"CPU": "double", "GPU": "double"},
        )
    ]


def test_probe_reports_qsimadv_only_with_package_and_binary(fake_aer, fake_qsimadv):
    infos = {info.id: info for info in probe_engines()}
    assert list(infos) == ["aer", "qsimadv"]
    qsimadv = infos["qsimadv"]
    assert qsimadv.version == "7.7.7"
    assert qsimadv.devices == ("CPU", "GPU")
    assert qsimadv.default_precision == {"CPU": "double", "GPU": "single"}
    assert "automatic" in qsimadv.methods and "statevector" in qsimadv.methods

    def not_found(explicit=None):
        raise BinaryNotFound("nothing here")

    fake_qsimadv.find_binary = not_found
    assert [info.id for info in probe_engines()] == ["aer"]


def test_probe_never_returns_a_filesystem_path(fake_aer, fake_qsimadv):
    report = json.dumps([info.to_dict() for info in probe_engines()])
    assert "somewhere" not in report and "private" not in report and os.sep + "build" not in report


def test_probe_qsimadv_cpu_build_reports_cpu_only(fake_aer, fake_qsimadv):
    fake_qsimadv.find_binary = lambda explicit=None: os.path.join(os.sep, "opt", "build", "cpu", "qsimadv")
    qsimadv = {info.id: info for info in probe_engines()}["qsimadv"]
    assert qsimadv.devices == ("CPU",)
    assert qsimadv.default_precision == {"CPU": "double"}


def test_probe_qsimadv_devices_can_be_declared(fake_aer, fake_qsimadv, monkeypatch):
    fake_qsimadv.find_binary = lambda explicit=None: os.path.join(os.sep, "usr", "bin", "qsimadv")
    monkeypatch.setenv("QBB_QSIMADV_DEVICES", "gpu, cpu")
    qsimadv = {info.id: info for info in probe_engines()}["qsimadv"]
    assert qsimadv.devices == ("CPU", "GPU")


def test_probe_skips_an_engine_whose_probe_breaks(fake_aer, monkeypatch):
    monkeypatch.setitem(sys.modules, "qsimadv_aer", None)

    def broken(**options):
        raise RuntimeError("no controller")

    fake_aer.AerSimulator = broken
    assert probe_engines() == []


# --- errors ----------------------------------------------------------------------------------


def test_engine_run_error_carries_structured_fields():
    error = EngineRunError(
        "qsimadv: E_ENGINE_QUBIT_RANGE: too many qubits",
        code="E_ENGINE_QUBIT_RANGE",
        family="engine",
        reason="too many qubits",
        hint="use fewer qubits",
    )
    assert (error.code, error.family, error.reason, error.hint) == (
        "E_ENGINE_QUBIT_RANGE",
        "engine",
        "too many qubits",
        "use fewer qubits",
    )
    assert "E_ENGINE_QUBIT_RANGE" in str(error)


def test_engine_run_error_defaults():
    error = EngineRunError("the simulator ran out of memory")
    assert error.code is None and error.family is None
    assert error.reason == "the simulator ran out of memory"
    assert error.hint == ""


def test_engine_run_error_survives_pickling():
    error = EngineRunError("boom", code="E_X", family="engine", reason="because", hint="try less")
    restored = pickle.loads(pickle.dumps(error))
    assert isinstance(restored, EngineRunError)
    assert str(restored) == "boom"
    assert (restored.code, restored.family, restored.reason, restored.hint) == ("E_X", "engine", "because", "try less")


def test_engine_unavailable_survives_pickling():
    restored = pickle.loads(pickle.dumps(EngineUnavailable("no engine here")))
    assert isinstance(restored, EngineUnavailable) and str(restored) == "no engine here"


# --- the real engine (cluster only) ------------------------------------------------------------


@pytest.mark.sim
def test_real_engine_is_probed_and_builds(sim_spec):
    infos = {info.id: info for info in probe_engines()}
    assert sim_spec.engine in infos, f"engine {sim_spec.engine!r} is not usable here: {sorted(infos)}"
    info = infos[sim_spec.engine]
    assert info.version and info.version[0].isdigit()
    assert sim_spec.device in info.devices
    assert "automatic" in info.methods
    assert set(info.default_precision) == set(info.devices)
    assert os.sep not in json.dumps(info.to_dict())

    backend = make_backend(sim_spec)
    assert callable(backend.run)
