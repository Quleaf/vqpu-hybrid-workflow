"""The registry of algorithm templates.

A template module calls :func:`register` on its :class:`AlgorithmSpec` when it
is imported. The templates that ship with QBitBridge are listed in
``_BUILTIN_MODULES`` and are imported the first time the registry is read.
"""

from __future__ import annotations

import re
import typing
import importlib
import threading

import pydantic

from .base import CATEGORIES, OUTPUT_TYPES, Limits, OutputSpec, AlgorithmSpec

__all__ = ["catalogue", "get_algorithm", "list_algorithms", "register", "unregister"]

# One module per template, each registering its spec on import. Add new templates here.
_BUILTIN_MODULES: tuple[str, ...] = (
    "bernstein_vazirani",
    "grover",
    "qpe",
    "parameter_sweep",
    "qaoa_maxcut",
    "vqe_h2",
)

_REGISTRY: dict[str, AlgorithmSpec] = {}
_builtins_loaded = False
_load_lock = threading.RLock()

_ID = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
_VERSION = re.compile(r"\d+\.\d+\.\d+")


def _models_in(annotation: typing.Any) -> list[type[pydantic.BaseModel]]:
    """The pydantic models an annotation mentions, however deeply it is nested in unions and lists."""
    if isinstance(annotation, type) and issubclass(annotation, pydantic.BaseModel):
        return [annotation]
    found: list[type[pydantic.BaseModel]] = []
    for argument in typing.get_args(annotation):
        found.extend(_models_in(argument))
    return found


def _undocumented_fields(model: type[pydantic.BaseModel], seen: set | None = None) -> list[str]:
    """Fields of ``model``, and of the models it nests, that lack a title or a description."""
    seen = seen if seen is not None else set()
    if model in seen:
        return []
    seen.add(model)
    missing = []
    for name, info in model.model_fields.items():
        if not info.title or not info.description:
            missing.append(f"{model.__name__}.{name}")
        for nested in _models_in(info.annotation):
            missing.extend(_undocumented_fields(nested, seen))
    return missing


def _check_spec(spec: AlgorithmSpec) -> None:
    """Refuse a spec that does not keep the template contract, with a message that says what to fix."""
    if not isinstance(spec, AlgorithmSpec):
        raise TypeError(f"register() takes an AlgorithmSpec; got {type(spec).__name__}")
    problems: list[str] = []
    if not isinstance(spec.id, str) or not _ID.fullmatch(spec.id):
        problems.append(f"id {spec.id!r} is not kebab-case (lower-case letters and digits joined by '-')")
    if not isinstance(spec.version, str) or not _VERSION.fullmatch(spec.version):
        problems.append(f"version {spec.version!r} is not a semantic version such as '1.0.0'")
    if spec.category not in CATEGORIES:
        problems.append(f"category {spec.category!r} is not one of {list(CATEGORIES)}")
    for name in ("title", "summary"):
        if not isinstance(getattr(spec, name), str) or not getattr(spec, name).strip():
            problems.append(f"{name} is empty")
    if not isinstance(spec.limits, Limits):
        problems.append("limits is not a Limits")
    if not (isinstance(spec.params_model, type) and issubclass(spec.params_model, pydantic.BaseModel)):
        problems.append("params_model is not a pydantic model class")
    else:
        undocumented = _undocumented_fields(spec.params_model)
        if undocumented:
            problems.append(f"parameter fields without a title and a description: {', '.join(undocumented)}")
    outputs = tuple(spec.outputs) if isinstance(spec.outputs, (tuple, list)) else ()
    if not outputs or not all(isinstance(output, OutputSpec) for output in outputs):
        problems.append("outputs must be a non-empty tuple of OutputSpec")
    else:
        keys = [output.key for output in outputs]
        if len(set(keys)) != len(keys):
            problems.append(f"output keys are not unique: {keys}")
        for output in outputs:
            if output.type not in OUTPUT_TYPES:
                problems.append(f"output {output.key!r} has the unknown type {output.type!r}")
            if not output.title:
                problems.append(f"output {output.key!r} has no title")
    for name in ("run", "plan"):
        if not callable(getattr(spec, name)):
            problems.append(f"{name} is not callable")
    if problems:
        raise ValueError(f"algorithm {spec.id!r} cannot be registered: " + "; ".join(problems))


def _load_builtins() -> None:
    global _builtins_loaded
    if _builtins_loaded:
        return
    # Several runs may start at once in one process: whoever arrives while the templates are still
    # being imported waits here instead of reading a half-filled registry.
    with _load_lock:
        if _builtins_loaded:
            return
        for module in _BUILTIN_MODULES:
            importlib.import_module(f"{__package__}.{module}")
        _builtins_loaded = True


def register(spec: AlgorithmSpec) -> AlgorithmSpec:
    """Add a template to the registry and return it, so a module can write ``SPEC = register(AlgorithmSpec(...))``.

    Raises:
        ValueError: the spec breaks the template contract, or another template already has its id.
    """
    _check_spec(spec)
    existing = _REGISTRY.get(spec.id)
    if existing is not None and existing is not spec:
        raise ValueError(f"an algorithm with the id {spec.id!r} is already registered")
    _REGISTRY[spec.id] = spec
    return spec


def unregister(algorithm_id: str) -> None:
    """Remove a template from the registry; unknown ids are ignored. Meant for tests."""
    _REGISTRY.pop(algorithm_id, None)


def get_algorithm(algorithm_id: str) -> AlgorithmSpec:
    """The template with this id.

    Raises:
        KeyError: no such template; the message lists the known ids.
    """
    _load_builtins()
    try:
        return _REGISTRY[algorithm_id]
    except KeyError:
        known = ", ".join(sorted(_REGISTRY)) or "none"
        raise KeyError(f"unknown algorithm {algorithm_id!r}; the known ids are: {known}") from None


def list_algorithms() -> list[AlgorithmSpec]:
    """Every registered template, sorted by category, then id."""
    _load_builtins()
    return sorted(_REGISTRY.values(), key=lambda spec: (spec.category, spec.id))


def catalogue() -> list[dict]:
    """The catalogue entry of every registered template, in the order of :func:`list_algorithms`."""
    return [spec.describe() for spec in list_algorithms()]
