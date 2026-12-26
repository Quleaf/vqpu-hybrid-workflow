"""Run circuits on the engine a :class:`BackendSpec` names.

:func:`run_circuits` is what a worker executes. It has two modes, chosen by
``spec.prepare``:

* **Hook set.** Each circuit goes through ``spec.prepare(circuit, shots)``; the
  circuit it returns runs as it is, with the noise model it returns, on a back
  end built for that noise model. Nothing else is transpiled, and an exception
  from the hook propagates unchanged.
* **Hook unset.** The generic path: transpile to ``spec.basis_gates`` /
  ``spec.coupling_map`` when asked to and either is set, otherwise decompose only
  as far as the engine needs, then run everything on one back end built with
  ``spec.noise_model``.

Either way the counts come back keyed by one bitstring per outcome, as wide as
the circuit has classical bits and with the rightmost character being classical
bit 0, whatever registers those bits are in (see :func:`normalise_counts`).

Qiskit is imported inside the functions that need it; Prefect is not imported.
"""

from __future__ import annotations

import os
import time
import socket
from typing import TYPE_CHECKING, Any
from dataclasses import replace, dataclass
from collections.abc import Mapping, Sequence

from . import engines
from .spec import BackendSpec
from .engines import EngineRunError, EngineUnavailable

if TYPE_CHECKING:  # pragma: no cover
    from qiskit import QuantumCircuit

__all__ = ["RunResult", "normalise_counts", "run_circuits"]

# Instructions that are not gates: they never decide whether a circuit needs decomposing.
_NON_GATE_OPS = frozenset({"measure", "barrier", "reset", "delay", "snapshot"})

# qsimadv accepts a seed in [0, 2**31 - 1].
_QSIMADV_SEED_MODULUS = 2**31

_MAX_REASON_CHARS = 2000


@dataclass
class RunResult:
    """What one :func:`run_circuits` call produced.

    Attributes:
        counts: one counts dictionary per circuit, in input order. Every key is one bitstring with a
            character per classical bit of the circuit, in Qiskit's order: the rightmost character is
            classical bit 0, the first bit the circuit declares. There are no spaces between registers.
        seconds: wall time of the engine call(s), without the device hook or any transpile.
        engine: the engine that ran, ``"aer"`` or ``"qsimadv"``.
        engine_version: the version the engine reports.
        device: ``"CPU"`` or ``"GPU"``.
        precision: ``"single"`` or ``"double"``; None when the engine's default is not known.
        metadata: further facts about the run and about the process that ran it, which on a cluster is
            a worker and not the caller: ``hostname``, ``qiskit_version`` (the Qiskit that process
            imported, or None), ``batch_job_id`` (the Slurm job it runs in, or None outside one),
            ``method``, ``noisy``, and for ``qsimadv`` ``sampling_mode``, ``trajectories`` and
            ``dispatch_path``.
    """

    counts: list[dict[str, int]]
    seconds: float
    engine: str
    engine_version: str
    device: str
    precision: str | None
    metadata: dict


# --- preparing circuits ------------------------------------------------------------------------


def _gate_names(circuit: Any) -> set[str]:
    return {str(name) for name in circuit.count_ops()} - _NON_GATE_OPS


def _decompose_to(circuits: list, basis_gates: Sequence[str], seed: int | None) -> list:
    """Rewrite the circuits that use a gate outside ``basis_gates``; leave the others alone."""
    basis = {str(gate) for gate in basis_gates}
    if all(_gate_names(circuit) <= basis for circuit in circuits):
        return circuits
    from qiskit import transpile

    return [
        (
            circuit
            if _gate_names(circuit) <= basis
            else transpile(circuit, basis_gates=sorted(basis), optimization_level=0, seed_transpiler=seed)
        )
        for circuit in circuits
    ]


def _generic_transpile(spec: BackendSpec, circuits: list, transpile_to_target: bool) -> list:
    """The stand-alone path: to the caller's target if there is one, else only what a noisy run needs."""
    if transpile_to_target and (spec.basis_gates or spec.coupling_map):
        from qiskit import transpile

        return [
            transpile(
                circuit,
                basis_gates=list(spec.basis_gates) if spec.basis_gates else None,
                coupling_map=[list(edge) for edge in spec.coupling_map] if spec.coupling_map else None,
                optimization_level=1,
                seed_transpiler=spec.seed,
            )
            for circuit in circuits
        ]
    model_basis = getattr(spec.noise_model, "basis_gates", None)
    if model_basis:
        # A noise model is keyed on gate names, so the circuit has to be written in the model's gates
        # for the noise to apply. qsimadv refuses a noisy circuit that is not; Aer would run the
        # other gates silently noise-free. Both engines therefore get the same decomposed circuit.
        return _decompose_to(circuits, model_basis, spec.seed)
    return circuits


def _engine_native(spec: BackendSpec, backend: Any, circuits: list) -> list:
    """Decompose gates the engine cannot take directly; stand-alone mode only.

    qsimadv_aer does this itself for an ideal run. Aer runs a circuit as given and rejects a gate it
    has no kernel for, so such a circuit is unrolled against the back end's own target first.
    """
    if spec.engine != "aer":
        return circuits
    try:
        configuration = backend.configuration()
        native = {str(gate) for gate in configuration.basis_gates}
        native |= {str(name) for name in getattr(configuration, "custom_instructions", None) or ()}
    except Exception:
        return circuits
    if all(_gate_names(circuit) <= native for circuit in circuits):
        return circuits
    from qiskit import transpile

    return [
        (
            circuit
            if _gate_names(circuit) <= native
            else transpile(circuit, backend=backend, optimization_level=0, seed_transpiler=spec.seed)
        )
        for circuit in circuits
    ]


# --- running ---------------------------------------------------------------------------------


def _qiskit_version() -> str | None:
    try:
        import qiskit
    except ImportError:
        return None
    return str(getattr(qiskit, "__version__", "") or "") or None


def _batch_job_id() -> str | None:
    """The id of the Slurm job this process runs in; None outside one.

    It names where a batch ran without naming a host, which is what a caller that has to find or stop
    the worker behind a result needs.
    """
    return os.environ.get("SLURM_JOB_ID", "").strip() or None


def _engine_error(engine: str, exc: Exception) -> Exception:
    """Turn whatever the engine raised into EngineRunError (or EngineUnavailable), without host details."""
    kind = type(exc).__name__
    if kind == "QsimadvBinaryNotFound":
        return EngineUnavailable(
            f"engine {engine!r} found no qsimadv executable: build one, put it on PATH, "
            "or point the QSIMADV_BIN environment variable at it"
        )
    if hasattr(exc, "exit_code") and hasattr(exc, "code"):
        # qsimadv_aer.QsimadvRunError: the simulator's own structured report. Its message also holds the
        # command line and the output tails, which name host paths; they stay in the chained cause.
        code = getattr(exc, "code", None)
        family = getattr(exc, "family", None)
        reason = getattr(exc, "reason", None)
        hint = getattr(exc, "hint", None) or ""
        if not reason:
            exit_code = getattr(exc, "exit_code", None)
            reason = (
                f"the simulator exited with status {exit_code} and no error report"
                if exit_code is not None
                else "the simulator returned no usable result"
            )
        message = f"{engine}: {code}: {reason}" if code else f"{engine}: {reason}"
        if hint:
            message += f" ({hint})"
        return EngineRunError(message, code=code, family=family, reason=reason, hint=hint)
    reason = str(exc).strip() or kind
    if len(reason) > _MAX_REASON_CHARS:
        reason = reason[:_MAX_REASON_CHARS] + " ..."
    return EngineRunError(f"{engine}: {kind}: {reason}", reason=reason)


def normalise_counts(counts: Mapping[Any, int], num_clbits: int) -> dict[str, int]:
    """Counts keyed by one bitstring of ``num_clbits`` characters, the rightmost being classical bit 0.

    Engines and Qiskit hand counts back in several spellings, and this accepts all of them:
    hexadecimal keys (``"0x5"``, how a result stores them), integers, and bitstrings with or without
    the spaces Qiskit puts between classical registers. Each becomes a plain bitstring, padded with
    zeros on the left to ``num_clbits`` characters. Keys that turn out to be the same outcome are
    added up. A bitstring that is already wider than ``num_clbits`` is kept as it is.

    Raises:
        ValueError: a key is none of the above.
    """
    width = max(0, int(num_clbits))
    normalised: dict[str, int] = {}
    for key, value in counts.items():
        if isinstance(key, int) and not isinstance(key, bool):
            bits = format(key, "b")
        else:
            text = str(key).replace(" ", "")
            if text[:2].lower() == "0x":
                try:
                    bits = format(int(text, 16), "b")
                except ValueError:
                    raise ValueError(f"counts key {key!r} is not a bitstring") from None
            elif text and set(text) <= {"0", "1"}:
                bits = text
            else:
                raise ValueError(f"counts key {key!r} is not a bitstring")
        bits = bits.zfill(width)
        normalised[bits] = normalised.get(bits, 0) + int(value)
    return normalised


def _stored_counts(result: Any, index: int) -> Mapping[Any, int] | None:
    """The counts of experiment ``index`` as the result stores them, before Qiskit formats the keys.

    ``Result.get_counts`` cuts each key into one piece per classical register. A circuit that also
    has classical bits in no register loses characters that way, and not the ones of the loose bits.
    The stored counts, with hexadecimal keys, are complete. None when the result does not expose them.
    """
    data = getattr(result, "data", None)
    if not callable(data):
        return None
    try:
        stored = data(index).get("counts")
    except Exception:
        return None
    return stored if isinstance(stored, Mapping) else None


def _counts_of(result: Any, circuits: Sequence[Any]) -> list[dict[str, int]]:
    """One counts dictionary per circuit, with full-width keys (see :func:`normalise_counts`)."""
    if getattr(result, "success", True) is False:
        statuses = [str(getattr(result, "status", "") or "")]
        statuses += [
            str(getattr(experiment, "status", "") or "")
            for experiment in getattr(result, "results", [])
            if not getattr(experiment, "success", True)
        ]
        detail = "; ".join(dict.fromkeys(status for status in statuses if status))
        raise RuntimeError(detail or "the simulator reported that the run failed")
    counts: list[dict[str, int]] = []
    for index, circuit in enumerate(circuits):
        width = getattr(circuit, "num_clbits", 0)
        stored = _stored_counts(result, index)
        if stored is not None:
            counts.append(normalise_counts(stored, width))
            continue
        # No stored counts to go by (a result that is not Qiskit's): the formatted ones are all there
        # is. Keys that are not bitstrings at all are handed on as the engine gave them.
        formatted = result.get_counts(index)
        try:
            counts.append(normalise_counts(formatted, width))
        except ValueError:
            counts.append({str(key): int(value) for key, value in formatted.items()})
    return counts


def _reported_run_info(job: Any) -> dict:
    """What a qsimadv run says about itself (sampling mode and so on), when the job exposes it."""
    try:
        experiments = getattr(job, "_experiments", None) or []
        info = getattr(experiments[0]["counts"], "run_info", None) if experiments else None
        return dict(info) if info else {}
    except Exception:
        return {}


def _sampling_facts(reported: dict, asked: str | None, shots: int) -> dict:
    """How a qsimadv run drew its shots: the mode in force, and the facts behind it.

    The simulator labels a run ``average`` whenever it did not need the option, also on routes that
    run one noise trajectory per shot whatever was asked (a Clifford circuit on the tableau). A
    caller who asked for ``per_trajectory`` and got one trajectory per shot got what they asked for,
    so that is what is reported; ``trajectories`` and ``dispatch_path`` are the simulator's own words.
    """
    trajectories = reported.get("trajectories")
    mode = reported.get("sampling_mode") or asked or "average"
    if asked == "per_trajectory" and (trajectories in (None, shots) or not reported.get("noise_present", True)):
        mode = asked
    facts = {key: reported[key] for key in ("trajectories", "dispatch_path") if reported.get(key) is not None}
    return {"sampling_mode": mode, **facts}


def _execute(
    engine: str, backend: Any, circuits: list, shots: int, seeds: list[int] | None
) -> tuple[list[dict[str, int]], float, dict]:
    """Run one group of circuits on one back end. Returns (counts, engine seconds, reported run info)."""
    counts: list[dict[str, int]] = []
    info: dict = {}
    started = time.perf_counter()
    try:
        if seeds is None:
            job = backend.run(circuits, shots=shots)
            counts = _counts_of(job.result(), circuits)
            info = _reported_run_info(job)
        elif engine == "qsimadv":
            # one call, one seed per circuit: the simulator starts once for the whole group
            per_circuit = [seed % _QSIMADV_SEED_MODULUS for seed in seeds]
            job = backend.run(circuits, shots=shots, seed_simulator=per_circuit)
            counts = _counts_of(job.result(), circuits)
            info = _reported_run_info(job)
        else:
            # Aer takes one seed per call, so each circuit is its own call and gets exactly seed + i
            for circuit, seed in zip(circuits, seeds):
                job = backend.run(circuit, shots=shots, seed_simulator=seed)
                counts.extend(_counts_of(job.result(), [circuit]))
    except (EngineRunError, EngineUnavailable):
        raise
    except Exception as exc:
        raise _engine_error(engine, exc) from exc
    return counts, time.perf_counter() - started, info


def run_circuits(
    spec: BackendSpec,
    circuits: Sequence[QuantumCircuit],
    shots: int,
    *,
    transpile_to_target: bool = True,
) -> RunResult:
    """Run ``circuits`` for ``shots`` shots each on the back end ``spec`` describes.

    Circuit ``i`` runs with seed ``spec.seed + i`` when a seed is set.

    Args:
        spec: the engine, device, noise and target to use.
        circuits: the circuits, each with its measurements.
        shots: shots per circuit.
        transpile_to_target: in stand-alone mode, transpile to ``spec.basis_gates`` / ``spec.coupling_map``
            when either is set. Pass False for circuits that are already on the target. Ignored when
            ``spec.prepare`` is set.

    Raises:
        EngineUnavailable: the engine cannot run here.
        EngineRunError: the engine refused the run or died.
        Exception: whatever ``spec.prepare`` raises, unchanged.
    """
    circuits = list(circuits)
    shots = int(shots)
    if shots < 1:
        raise ValueError(f"shots must be at least 1; got {shots}")
    seeds = None if spec.seed is None else [int(spec.seed) + index for index in range(len(circuits))]

    # (noise model, positions in the input, circuits ready for the engine)
    groups: list[tuple[Any, list[int], list]] = []
    if spec.prepare is not None:
        by_model: dict[int, int] = {}
        for index, circuit in enumerate(circuits):
            ready, noise_model = spec.prepare(circuit, shots)
            key = id(noise_model)
            if key not in by_model:
                by_model[key] = len(groups)
                groups.append((noise_model, [], []))
            groups[by_model[key]][1].append(index)
            groups[by_model[key]][2].append(ready)
    elif circuits:
        groups.append(
            (spec.noise_model, list(range(len(circuits))), _generic_transpile(spec, circuits, transpile_to_target))
        )

    counts: list[Any] = [None] * len(circuits)
    seconds = 0.0
    engine_version = ""
    reported: dict = {}
    for noise_model, positions, ready in groups:
        backend = engines.make_backend(replace(spec, noise_model=noise_model, prepare=None))
        engine_version = str(getattr(backend, "backend_version", "") or engine_version)
        if spec.prepare is None:
            ready = _engine_native(spec, backend, ready)
        group_seeds = None if seeds is None else [seeds[index] for index in positions]
        group_counts, elapsed, info = _execute(spec.engine, backend, ready, shots, group_seeds)
        seconds += elapsed
        reported = reported or info
        for index, one in zip(positions, group_counts):
            counts[index] = one
    if not groups:
        # nothing to run, but still say which engine would have run it (and fail if none can)
        backend = engines.make_backend(replace(spec, prepare=None))
        engine_version = str(getattr(backend, "backend_version", "") or "")

    metadata: dict[str, Any] = {
        "hostname": socket.gethostname(),
        # Facts only the process that ran the circuits can give. On a cluster that is a worker: its
        # Qiskit is the one that transpiled and ran them, whatever the caller has installed.
        "qiskit_version": _qiskit_version(),
        "batch_job_id": _batch_job_id(),
        "method": spec.method,
        "noisy": any(noise_model is not None for noise_model, _, _ in groups),
    }
    if spec.engine == "qsimadv":
        metadata.update(_sampling_facts(reported, spec.options.get("sampling_mode"), shots))

    return RunResult(
        counts=counts,
        seconds=seconds,
        engine=spec.engine,
        engine_version=engine_version,
        device=spec.device,
        precision=spec.precision or engines.default_precision(spec.engine, spec.method, spec.device),
        metadata=metadata,
    )
