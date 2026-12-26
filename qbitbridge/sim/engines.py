"""Engines: build an Aer-compatible back end from a :class:`BackendSpec`, and report which engines can run here.

Two engines are known: ``aer`` (``qiskit_aer.AerSimulator``) and ``qsimadv``
(``qsimadv_aer.AerSimulator``, a front end that drives the ``qsimadv``
executable). Both are imported inside the functions that need them, so this
module can be imported where neither is installed. Nothing here imports Prefect.
"""

from __future__ import annotations

import os
import logging
import threading
from typing import Any
from dataclasses import dataclass
from collections.abc import Mapping, Callable

from .spec import BackendSpec

__all__ = [
    "ENGINE_IDS",
    "EngineInfo",
    "EngineRunError",
    "EngineUnavailable",
    "make_backend",
    "probe_engines",
]

logger = logging.getLogger(__name__)

ENGINE_IDS: tuple[str, ...] = ("aer", "qsimadv")

_DEVICES: tuple[str, ...] = ("CPU", "GPU")

# Methods qsimadv_aer maps onto a qsimadv engine without an optional library.
# "tensor_network" is left out: it needs a build with cuTensorNet, which cannot be told from outside.
_QSIMADV_METHODS: tuple[str, ...] = (
    "automatic",
    "statevector",
    "density_matrix",
    "matrix_product_state",
    "stabilizer",
    "extended_stabilizer",
    "superop",
)

# The environment variable with which an operator declares the devices the qsimadv executable runs
# on ("CPU", "GPU" or "CPU,GPU"). When it is set, the probe reports it and runs nothing.
QSIMADV_DEVICES_ENV = "QBB_QSIMADV_DEVICES"

# What qsimadv's state-vector engines use when no precision is asked for: double in the dense
# (CPU) engine, single in the gpu engine.
_QSIMADV_DEFAULT_PRECISION: Mapping[str, str] = {"CPU": "double", "GPU": "single"}

# The run that proves a device: a few shots of a two-qubit circuit, given up on after this many seconds.
_QSIMADV_PROBE_SHOTS = 8
_QSIMADV_PROBE_TIMEOUT = 60.0

# (resolved path of the executable, its modification time) -> the devices it was proven to run on
_QSIMADV_DEVICE_CACHE: dict[tuple[str, int], tuple[str, ...]] = {}
_QSIMADV_DEVICE_LOCK = threading.Lock()


@dataclass(frozen=True)
class EngineInfo:
    """What one engine offers in this environment. Never carries a filesystem path."""

    id: str
    version: str
    devices: tuple[str, ...]
    methods: tuple[str, ...]
    default_precision: Mapping[str, str]

    def to_dict(self) -> dict:
        """The JSON form used in a catalogue report."""
        return {
            "id": self.id,
            "version": self.version,
            "devices": list(self.devices),
            "methods": list(self.methods),
            "default_precision": dict(self.default_precision),
        }


class EngineUnavailable(RuntimeError):
    """The engine cannot run here; the message says why."""


class EngineRunError(RuntimeError):
    """A run the engine refused or that died.

    Attributes:
        code: the engine's stable error name when it has one, for example qsimadv's ``"E_ENGINE_QUBIT_RANGE"``.
        family: the engine's error family when it has one, for example ``"engine"`` or ``"resource"``.
        reason: the sentence naming what went wrong.
        hint: what to do about it; ``""`` when the reason says it.
    """

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        family: str | None = None,
        reason: str | None = None,
        hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.family = family
        self.reason = reason if reason is not None else message
        self.hint = hint or ""


# --- aer -------------------------------------------------------------------------------------


def _import_aer():
    try:
        import qiskit_aer
    except ImportError as exc:
        raise EngineUnavailable("engine 'aer' needs the qiskit-aer package, which is not installed here") from exc
    return qiskit_aer


def _backend_options(spec: BackendSpec) -> dict[str, Any]:
    """Constructor options for an AerSimulator-compatible class. The spec's own fields win over ``options``."""
    options: dict[str, Any] = dict(spec.options)
    options["method"] = spec.method
    options["device"] = spec.device
    for name, value in (
        ("precision", spec.precision),
        ("noise_model", spec.noise_model),
        ("seed_simulator", spec.seed),
    ):
        if value is not None:
            options[name] = value
        else:
            options.pop(name, None)
    return options


def _make_aer(spec: BackendSpec) -> Any:
    qiskit_aer = _import_aer()
    try:
        return qiskit_aer.AerSimulator(**_backend_options(spec))
    except Exception as exc:
        raise EngineUnavailable(f"engine 'aer' cannot be set up as asked: {exc}") from exc


def _probe_aer() -> EngineInfo:
    qiskit_aer = _import_aer()
    backend = qiskit_aer.AerSimulator()
    available = {str(device).upper() for device in backend.available_devices()}
    devices = tuple(device for device in _DEVICES if device in available)
    methods = tuple(str(method) for method in backend.available_methods())
    return EngineInfo(
        id="aer",
        version=str(qiskit_aer.__version__),
        devices=devices,
        methods=methods,
        default_precision={device: "double" for device in devices},
    )


# --- qsimadv ---------------------------------------------------------------------------------


def _import_qsimadv():
    try:
        import qsimadv_aer
    except ImportError as exc:
        raise EngineUnavailable("engine 'qsimadv' needs the qsimadv_aer package, which is not installed here") from exc
    return qsimadv_aer


def _find_qsimadv_binary(qsimadv_aer: Any, explicit: str | None = None) -> str:
    """Locate the qsimadv executable the way the bridge will. The path stays inside this module."""
    try:
        return str(qsimadv_aer.find_binary(explicit))
    except qsimadv_aer.QsimadvBinaryNotFound as exc:
        # The bridge's message lists the places it searched; those are host paths and stay in the cause.
        raise EngineUnavailable(
            "engine 'qsimadv' found no qsimadv executable: build one, put it on PATH, "
            "or point the QSIMADV_BIN environment variable at it"
        ) from exc


def _make_qsimadv(spec: BackendSpec) -> Any:
    qsimadv_aer = _import_qsimadv()
    _find_qsimadv_binary(qsimadv_aer, spec.options.get("binary"))
    try:
        return qsimadv_aer.AerSimulator(**_backend_options(spec))
    except Exception as exc:
        raise EngineUnavailable(f"engine 'qsimadv' cannot be set up as asked: {exc}") from exc


def _binary_identity(binary: str) -> tuple[str, int] | None:
    """What tells one executable from another: where it really is and when it last changed."""
    try:
        resolved = os.path.realpath(binary)
        return resolved, os.stat(resolved).st_mtime_ns
    except OSError:
        return None


def _qsimadv_runs_on(qsimadv_aer: Any, binary: str, device: str) -> bool:
    """Whether a minimal circuit really runs on ``device``: the only proof that a device works here."""
    try:
        from qiskit import QuantumCircuit

        # Two qubits, and a rotation so the circuit is not Clifford: a Clifford circuit would be
        # answered by the stabilizer tableau and prove nothing about the device.
        circuit = QuantumCircuit(2, 2, name="device-probe")
        circuit.ry(0.6, 0)
        circuit.cx(0, 1)
        circuit.measure([0, 1], [0, 1])
        backend = qsimadv_aer.AerSimulator(device=device, binary=binary, timeout=_QSIMADV_PROBE_TIMEOUT)
        counts = backend.run(circuit, shots=_QSIMADV_PROBE_SHOTS, seed_simulator=0).result().get_counts(0)
        if sum(int(count) for count in counts.values()) < 1:
            raise RuntimeError("no counts")
        return True
    except Exception as exc:
        # The engine's error code, or failing that the kind of error. Never its message: that names
        # the command line and the files of the run, which are host paths.
        logger.debug("qsimadv did not run on %s: %s", device, getattr(exc, "code", None) or type(exc).__name__)
        return False


def _qsimadv_devices(qsimadv_aer: Any, binary: str) -> tuple[str, ...]:
    """The devices the qsimadv executable really runs on.

    ``QBB_QSIMADV_DEVICES`` wins when it names a device: it is the operator's own statement. Otherwise
    each device is proven by running a minimal circuit through the bridge, and is listed only if
    that run succeeds. Nothing is inferred from where the executable lives or what it is called: it
    may be a wrapper script. The outcome is remembered for the life of the process, per executable
    and its modification time, so the proof is paid for once.
    """
    declared = {item.strip().upper() for item in os.environ.get(QSIMADV_DEVICES_ENV, "").split(",")}
    devices = tuple(device for device in _DEVICES if device in declared)
    if devices:
        return devices
    identity = _binary_identity(binary)
    with _QSIMADV_DEVICE_LOCK:
        if identity is not None and identity in _QSIMADV_DEVICE_CACHE:
            return _QSIMADV_DEVICE_CACHE[identity]
        devices = tuple(device for device in _DEVICES if _qsimadv_runs_on(qsimadv_aer, binary, device))
        if identity is not None:
            _QSIMADV_DEVICE_CACHE[identity] = devices
        return devices


def _probe_qsimadv() -> EngineInfo:
    qsimadv_aer = _import_qsimadv()
    binary = _find_qsimadv_binary(qsimadv_aer)
    devices = _qsimadv_devices(qsimadv_aer, binary)
    if not devices:
        raise EngineUnavailable("engine 'qsimadv' has an executable, but a test circuit ran on neither CPU nor GPU")
    return EngineInfo(
        id="qsimadv",
        version=str(qsimadv_aer.__version__),
        devices=devices,
        methods=_QSIMADV_METHODS,
        default_precision={device: _QSIMADV_DEFAULT_PRECISION[device] for device in devices},
    )


# --- public ----------------------------------------------------------------------------------

# engine id -> (spec -> back end). qbitbridge.sim.testing swaps an entry for a stand-in.
_FACTORIES: dict[str, Callable[[BackendSpec], Any]] = {"aer": _make_aer, "qsimadv": _make_qsimadv}
_PROBES: dict[str, Callable[[], EngineInfo]] = {"aer": _probe_aer, "qsimadv": _probe_qsimadv}


def default_precision(engine: str, method: str, device: str) -> str | None:
    """The precision an engine uses when the spec leaves it unset, or None when that is not known."""
    if engine == "aer":
        return "double"
    if engine == "qsimadv":
        method = (method or "automatic").lower()
        if method in ("density_matrix", "superop", "dm"):
            return "single"
        if method in ("automatic", "statevector", "stabilizer", "extended_stabilizer"):
            return "single" if (device or "CPU").upper() == "GPU" else "double"
        if method == "gpu":
            return "single"
        return "double"
    return None


def probe_engines() -> list[EngineInfo]:
    """The engines that can really run in this environment, in the order of :data:`ENGINE_IDS`.

    ``aer`` is reported when ``qiskit_aer`` imports, with the devices and methods the simulator itself
    lists. ``qsimadv`` is reported when ``qsimadv_aer`` imports, a ``qsimadv`` executable is found and
    a minimal circuit really runs on at least one device; only the devices it ran on are listed
    (or those named by ``QBB_QSIMADV_DEVICES``, when that is set). That proof takes about a second
    and is done once per executable per process. Without an executable nothing is run.
    An engine that cannot run is left out; nothing is guessed in its place.
    """
    engines: list[EngineInfo] = []
    for engine_id in ENGINE_IDS:
        try:
            engines.append(_PROBES[engine_id]())
        except EngineUnavailable as exc:
            logger.debug("engine %s is not available: %s", engine_id, exc)
        except Exception as exc:  # a broken install must not take the whole report down
            # the kind of error only: its message may name files on this host
            logger.warning("probing engine %s failed: %s", engine_id, type(exc).__name__)
    return engines


def make_backend(spec: BackendSpec) -> Any:
    """Build the back end ``spec`` describes: an object with the ``AerSimulator.run`` interface.

    Raises:
        EngineUnavailable: the engine is unknown, not installed, has no executable, or refuses the
            method, device or options asked for.
    """
    factory = _FACTORIES.get(spec.engine)
    if factory is None:
        known = ", ".join(ENGINE_IDS)
        raise EngineUnavailable(f"unknown engine {spec.engine!r}; the known engines are: {known}")
    return factory(spec)
