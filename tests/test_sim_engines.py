"""The engine factory and probe. Engines are replaced by stand-ins here: nothing is simulated."""

import os
import sys
import json
import types
import pickle
import logging
from typing import ClassVar

import pytest

from qbitbridge.sim import engines  # noqa: F401 - the tests reach into its probe cache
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


class ProbeRunError(RuntimeError):
    """Like ``qsimadv_aer.QsimadvRunError``: a code, and a message that names host paths."""

    def __init__(self, code: str) -> None:
        super().__init__(
            f"qsimadv simulation failed (exit 4): {code}\ncommand: /somewhere/private/bin/qsimadv --engine gpu"
        )
        self.exit_code = 4
        self.code = code
        self.family = "gpu"
        self.reason = "no usable GPU is visible to this process"
        self.hint = ""


@pytest.fixture
def fake_qsimadv(monkeypatch, tmp_path):
    """A stand-in ``qsimadv_aer`` module with an executable 'found' in a directory that says nothing.

    Its simulator records every ``run`` in ``module.runs`` and fails on the devices listed in
    ``module.failing`` (device -> exception), which is how a test decides what the probe will find.
    """
    binary = tmp_path / "private-install" / "run-qsimadv.sh"
    binary.parent.mkdir()
    binary.write_text("#!/bin/sh\n")
    runs: list = []
    failing: dict = {}

    class Result:
        def __init__(self, shots):
            self._shots = shots

        def get_counts(self, experiment=None):
            return {"00": self._shots}

    class Job:
        def __init__(self, shots):
            self._shots = shots

        def result(self):
            return Result(self._shots)

    class Simulator(RecordingSimulator):
        instances: ClassVar[list] = []

        def run(self, run_input, **run_options):
            device = self.options.get("device", "CPU")
            runs.append(
                {"device": device, "options": dict(self.options), "run_options": run_options, "input": run_input}
            )
            if device in failing:
                raise failing[device]
            return Job(run_options.get("shots", 1024))

    module = types.SimpleNamespace(
        AerSimulator=Simulator,
        __version__="7.7.7",
        QsimadvBinaryNotFound=BinaryNotFound,
        find_binary=lambda explicit=None: str(binary),
        binary=binary,
        runs=runs,
        failing=failing,
    )
    monkeypatch.setitem(sys.modules, "qsimadv_aer", module)
    if not isinstance(sys.modules.get("qiskit_aer"), types.SimpleNamespace):
        # no stand-in Aer was asked for: keep the real one out, so that no test here builds a simulator
        monkeypatch.setitem(sys.modules, "qiskit_aer", None)
    monkeypatch.delenv("QBB_QSIMADV_DEVICES", raising=False)
    engines._QSIMADV_DEVICE_CACHE.clear()
    yield module
    engines._QSIMADV_DEVICE_CACHE.clear()


def qsimadv_info():
    """The probe's report for qsimadv, or None when the engine is not reported."""
    return {info.id: info for info in probe_engines()}.get("qsimadv")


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
    pytest.importorskip("qiskit")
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


def test_probe_proves_each_device_with_a_small_run_through_the_bridge(fake_qsimadv):
    pytest.importorskip("qiskit")
    assert qsimadv_info().devices == ("CPU", "GPU")

    assert [run["device"] for run in fake_qsimadv.runs] == ["CPU", "GPU"]
    for run in fake_qsimadv.runs:
        circuit = run["input"]
        assert circuit.num_qubits <= 2 and circuit.count_ops()["measure"] == circuit.num_qubits
        assert 1 <= run["run_options"]["shots"] <= 100
        assert 0 < run["options"]["timeout"] <= 60
        assert run["options"]["binary"] == str(fake_qsimadv.binary)


def test_probe_lists_only_the_devices_whose_run_succeeded(fake_qsimadv):
    pytest.importorskip("qiskit")
    fake_qsimadv.failing["GPU"] = ProbeRunError("E_GPU_NO_DEVICE")
    info = qsimadv_info()
    assert info.devices == ("CPU",)
    assert info.default_precision == {"CPU": "double"}

    engines._QSIMADV_DEVICE_CACHE.clear()
    fake_qsimadv.failing.clear()
    fake_qsimadv.failing["CPU"] = ProbeRunError("E_ENGINE_UNAVAILABLE")
    info = qsimadv_info()
    assert info.devices == ("GPU",)
    assert info.default_precision == {"GPU": "single"}


def test_probe_leaves_qsimadv_out_when_no_device_runs(fake_aer, fake_qsimadv):
    pytest.importorskip("qiskit")
    fake_qsimadv.failing["CPU"] = ProbeRunError("E_INTERNAL")
    fake_qsimadv.failing["GPU"] = ProbeRunError("E_GPU_NO_DEVICE")
    assert [info.id for info in probe_engines()] == ["aer"]
    assert len(fake_qsimadv.runs) == 2


def test_probe_counts_a_run_without_counts_as_a_failure(fake_qsimadv):
    pytest.importorskip("qiskit")

    class Empty:
        def result(self):
            return self

        def get_counts(self, experiment=None):
            return {}

    fake_qsimadv.AerSimulator.run = lambda self, run_input, **run_options: Empty()
    assert qsimadv_info() is None


def test_declared_devices_win_and_nothing_is_run(fake_qsimadv, monkeypatch):
    fake_qsimadv.failing["GPU"] = ProbeRunError("E_GPU_NO_DEVICE")
    monkeypatch.setenv("QBB_QSIMADV_DEVICES", "gpu, cpu")
    info = qsimadv_info()
    assert info.devices == ("CPU", "GPU")
    assert info.default_precision == {"CPU": "double", "GPU": "single"}
    monkeypatch.setenv("QBB_QSIMADV_DEVICES", "GPU")
    assert qsimadv_info().devices == ("GPU",)
    assert fake_qsimadv.runs == []


def test_a_declaration_that_names_no_device_is_ignored(fake_qsimadv, monkeypatch):
    pytest.importorskip("qiskit")
    monkeypatch.setenv("QBB_QSIMADV_DEVICES", "TPU")
    assert qsimadv_info().devices == ("CPU", "GPU")
    assert len(fake_qsimadv.runs) == 2


def test_no_executable_means_no_run_is_attempted(fake_qsimadv):
    def not_found(explicit=None):
        raise BinaryNotFound("could not find 'qsimadv'. Searched: /somewhere/private/build/cpu")

    fake_qsimadv.find_binary = not_found
    assert qsimadv_info() is None
    assert fake_qsimadv.runs == [] and fake_qsimadv.AerSimulator.instances == []


def test_the_probe_outcome_is_cached_for_the_process(fake_qsimadv):
    pytest.importorskip("qiskit")
    fake_qsimadv.failing["GPU"] = ProbeRunError("E_GPU_NO_DEVICE")
    first = qsimadv_info()
    assert len(fake_qsimadv.runs) == 2

    fake_qsimadv.failing.clear()  # the GPU would work now, but the executable has not changed
    for _ in range(3):
        assert qsimadv_info() == first
    assert len(fake_qsimadv.runs) == 2


def test_a_failed_outcome_is_cached_too(fake_qsimadv):
    pytest.importorskip("qiskit")
    fake_qsimadv.failing["CPU"] = ProbeRunError("E_INTERNAL")
    fake_qsimadv.failing["GPU"] = ProbeRunError("E_GPU_NO_DEVICE")
    assert qsimadv_info() is None
    assert qsimadv_info() is None
    assert len(fake_qsimadv.runs) == 2


def test_the_cache_is_dropped_when_the_executable_changes(fake_qsimadv):
    pytest.importorskip("qiskit")
    fake_qsimadv.failing["GPU"] = ProbeRunError("E_GPU_NO_DEVICE")
    assert qsimadv_info().devices == ("CPU",)

    # a rebuilt executable: same path, newer modification time
    fake_qsimadv.failing.clear()
    stat = fake_qsimadv.binary.stat()
    os.utime(fake_qsimadv.binary, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    assert qsimadv_info().devices == ("CPU", "GPU")
    assert len(fake_qsimadv.runs) == 4


def test_the_cache_is_keyed_by_the_resolved_executable(fake_qsimadv, tmp_path):
    pytest.importorskip("qiskit")
    assert qsimadv_info().devices == ("CPU", "GPU")

    link = tmp_path / "qsimadv-link"
    link.symlink_to(fake_qsimadv.binary)
    fake_qsimadv.find_binary = lambda explicit=None: str(link)
    assert qsimadv_info().devices == ("CPU", "GPU")
    assert len(fake_qsimadv.runs) == 2  # the link resolves to the executable already proven

    other = tmp_path / "another-qsimadv"
    other.write_text("#!/bin/sh\n")
    fake_qsimadv.failing["GPU"] = ProbeRunError("E_GPU_NO_DEVICE")
    fake_qsimadv.find_binary = lambda explicit=None: str(other)
    assert qsimadv_info().devices == ("CPU",)
    assert len(fake_qsimadv.runs) == 4


def test_a_failed_device_probe_logs_one_debug_line_with_the_error_code(fake_aer, fake_qsimadv, caplog):
    pytest.importorskip("qiskit")
    fake_qsimadv.failing["GPU"] = ProbeRunError("E_GPU_NO_DEVICE")
    with caplog.at_level(logging.DEBUG, logger="qbitbridge.sim.engines"):
        assert qsimadv_info().devices == ("CPU",)
    records = [record for record in caplog.records if record.name == "qbitbridge.sim.engines"]
    assert [record.levelno for record in records] == [logging.DEBUG]
    assert "E_GPU_NO_DEVICE" in records[0].getMessage() and "GPU" in records[0].getMessage()


def test_the_probe_never_logs_a_path(fake_aer, fake_qsimadv, caplog):
    pytest.importorskip("qiskit")
    fake_qsimadv.failing["CPU"] = ProbeRunError("E_INTERNAL")
    fake_qsimadv.failing["GPU"] = OSError(f"cannot execute {fake_qsimadv.binary}")
    with caplog.at_level(logging.DEBUG, logger="qbitbridge.sim.engines"):
        probe_engines()

        def broken(**options):
            raise RuntimeError(f"cannot load {fake_qsimadv.binary}")

        fake_aer.AerSimulator = broken
        probe_engines()
    assert caplog.records
    for record in caplog.records:
        text = record.getMessage()
        assert str(fake_qsimadv.binary) not in text and "private" not in text and os.sep not in text
    assert all(record.exc_info is None for record in caplog.records if record.levelno >= logging.INFO)


def test_probe_never_returns_a_filesystem_path(fake_aer, fake_qsimadv):
    pytest.importorskip("qiskit")
    report = json.dumps([info.to_dict() for info in probe_engines()])
    assert "qsimadv" in report
    assert str(fake_qsimadv.binary) not in report and "private" not in report and os.sep not in report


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

    # asking again gives the same answer (for qsimadv, from the cache: the devices are proven once)
    assert {again.id: again for again in probe_engines()}[sim_spec.engine] == info
