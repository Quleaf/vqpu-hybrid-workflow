"""Engines: build an Aer-compatible back end from a :class:`BackendSpec`, and report which engines can run here.

Two engines are known: ``aer`` (``qiskit_aer.AerSimulator``) and ``qsimadv``
(``qsimadv_aer.AerSimulator``, a front end that drives the ``qsimadv``
executable). Both are imported inside the functions that need them, so this
module can be imported where neither is installed. Nothing here imports Prefect.
"""

from __future__ import annotations

import os
import logging
from typing import Any
from pathlib import Path
from dataclasses import dataclass
from collections.abc import Mapping, Callable

from .spec import BackendSpec

__all__ = [
    "ENGINE_IDS",
    "EngineInfo",
    "EngineUnavailable",
    "EngineRunError",
    "probe_engines",
    "make_backend",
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

# The environment variable that declares which devices the qsimadv executable supports, for an
# executable that does not sit in a build directory named after its device ("CPU", "GPU" or "CPU,GPU").
QSIMADV_DEVICES_ENV = "QBB_QSIMADV_DEVICES"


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


def _qsimadv_devices(binary: str) -> tuple[str, ...]:
    """The devices a qsimadv executable supports.

    The executable has no cheap way to say whether it is a GPU build, and running a circuit to find
    out is not a probe. A GPU build is recognised by the build tree's own convention, a directory
    named ``gpu``; anything else is declared with the ``QBB_QSIMADV_DEVICES`` environment variable.
    """
    declared = {item.strip().upper() for item in os.environ.get(QSIMADV_DEVICES_ENV, "").split(",")}
    devices = tuple(device for device in _DEVICES if device in declared)
    if devices:
        return devices
    return _DEVICES if Path(binary).parent.name.lower() == "gpu" else ("CPU",)


def _probe_qsimadv() -> EngineInfo:
    qsimadv_aer = _import_qsimadv()
    binary = _find_qsimadv_binary(qsimadv_aer)
    devices = _qsimadv_devices(binary)
    # The state-vector engines default to double precision on the CPU and single on the GPU.
    precision = {"CPU": "double", "GPU": "single"}
    return EngineInfo(
        id="qsimadv",
        version=str(qsimadv_aer.__version__),
        devices=devices,
        methods=_QSIMADV_METHODS,
        default_precision={device: precision[device] for device in devices},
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
    lists. ``qsimadv`` is reported when ``qsimadv_aer`` imports and a ``qsimadv`` executable is found.
    An engine that cannot run is left out; nothing is guessed in its place.
    """
    engines: list[EngineInfo] = []
    for engine_id in ENGINE_IDS:
        try:
            engines.append(_PROBES[engine_id]())
        except EngineUnavailable as exc:
            logger.debug("engine %s is not available: %s", engine_id, exc)
        except Exception as exc:  # a broken install must not take the whole report down
            logger.warning("probing engine %s failed: %s: %s", engine_id, type(exc).__name__, exc)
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
