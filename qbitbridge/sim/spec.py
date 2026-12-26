"""The back-end spec: plain data that says how circuits are to be simulated.

A :class:`BackendSpec` is built on the driver and sent to the worker that runs
the circuits, so everything in it has to survive pickling. This module imports
neither Qiskit nor Prefect.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from dataclasses import field, dataclass
from collections.abc import Mapping, Callable

if TYPE_CHECKING:  # pragma: no cover
    from qiskit import QuantumCircuit

__all__ = ["BackendSpec"]


# A circuit whose ``metadata`` has a true value under this key runs gate for gate: it is placed, routed and
# translated to the gates of its target, and nothing may cancel or merge gates on the way. It is for a
# circuit whose repetitions are the point, such as pairs of gates that undo each other and are there to
# collect noise.
PRESERVE_GATES = "preserve_gates"


@dataclass(frozen=True)
class BackendSpec:
    """How a batch of circuits is to be run.

    Attributes:
        engine: ``"aer"`` (Qiskit Aer) or ``"qsimadv"``.
        method: simulation method, as Qiskit Aer names them (``"automatic"``, ``"statevector"``, ...).
        device: ``"CPU"`` or ``"GPU"``.
        precision: ``"single"``, ``"double"``, or None for the engine's default.
        noise_model: a ``qiskit_aer.noise.NoiseModel``, or None for an ideal run. Sent to workers by pickle.
        basis_gates: gate names to transpile to, or None.
        coupling_map: directed qubit pairs to transpile to, or None.
        seed: simulator seed. Circuit ``i`` of one call runs with ``seed + i``. None draws a fresh seed.
        options: engine-specific options, passed to the engine's back end as they are, for example
            ``{"sampling_mode": "per_trajectory"}`` or ``{"timeout": 600}`` for ``qsimadv``.
        prepare: device hook ``(logical circuit, shots) -> (circuit ready for the engine, noise model for it)``.
            It must be picklable, because it travels to the worker. When set it replaces the generic
            transpile and ``noise_model``: the noise model depends on the layout the routing chose, so it
            is built per circuit by whoever owns the device model. This package never interprets what the
            hook does. A circuit marked with :data:`PRESERVE_GATES` is to come back with every one of
            its gates, translated but neither cancelled nor merged with others.
    """

    engine: str = "aer"
    method: str = "automatic"
    device: str = "CPU"
    precision: str | None = None
    noise_model: Any | None = None
    basis_gates: tuple[str, ...] | None = None
    coupling_map: tuple[tuple[int, int], ...] | None = None
    seed: int | None = None
    options: Mapping[str, Any] = field(default_factory=dict)
    prepare: Callable[[QuantumCircuit, int], tuple[QuantumCircuit, Any | None]] | None = None

    def __post_init__(self) -> None:
        # Lists arrive from JSON and YAML; store the immutable forms the type hints promise,
        # and a private copy of the options so a later change by the caller cannot leak in.
        if self.basis_gates is not None:
            object.__setattr__(self, "basis_gates", tuple(str(gate) for gate in self.basis_gates))
        if self.coupling_map is not None:
            object.__setattr__(self, "coupling_map", tuple((int(a), int(b)) for a, b in self.coupling_map))
        object.__setattr__(self, "options", dict(self.options or {}))
