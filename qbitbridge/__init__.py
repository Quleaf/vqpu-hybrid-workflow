# qbitbridge/__init__.py
"""QBitBridge: hybrid workflows for (v)QPUs, GPUs and CPUs.

The names below are loaded on first use (PEP 562) rather than when the package
is imported. ``import qbitbridge`` followed by ``qbitbridge.vqpuflow``,
``from qbitbridge import vqpubase`` and ``from qbitbridge import *`` behave as
they always have; what changes is that importing a sub-package which does not
need Prefect, such as ``qbitbridge.sim``, no longer imports Prefect and every
back end on the way in.
"""

import importlib

# sub-modules that are always available
_SUBMODULES = ("clusters", "options", "utils", "launcher", "vqpubase", "vqpuflow")

# sub-modules that need an optional dependency, and the flag that reports whether they loaded
_OPTIONAL_SUBMODULES = {
    "vqpubraket": "HAS_BRAKET",
    "vqpuquera": "HAS_QUERA",
    "vqpuqiskit": "HAS_QISKIT",
    "vqpucudaq": "HAS_CUDAQ",
}
_FLAGS = {flag: name for name, flag in _OPTIONAL_SUBMODULES.items()}

__all__ = [
    "clusters",
    "options",
    "utils",
    "vqpubase",
    "vqpuflow",
    "vqpubraket",
    "HAS_BRAKET",
    "vqpuquera",
    "HAS_QUERA",
    "vqpuqiskit",
    "HAS_QISKIT",
    "vqpucudaq",
    "HAS_CUDAQ",
]


def _load_optional(name: str):
    """Import an optional sub-module once; bind it (or None) and its flag in the package namespace."""
    flag = _OPTIONAL_SUBMODULES[name]
    try:
        module = importlib.import_module(f".{name}", __name__)
        available = True
    except ImportError:
        module = None
        available = False
    globals()[name] = module
    globals()[flag] = available
    return module


def __getattr__(name: str):
    if name in _SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    if name in _OPTIONAL_SUBMODULES:
        return _load_optional(name)
    if name in _FLAGS:
        _load_optional(_FLAGS[name])
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_SUBMODULES) | set(_OPTIONAL_SUBMODULES) | set(_FLAGS))
