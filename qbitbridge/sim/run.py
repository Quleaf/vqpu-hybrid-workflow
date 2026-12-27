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
  ``spec.noise_model``. The transpile may cancel and merge gates, except in a
  circuit whose ``metadata["preserve_gates"]`` is true: that one is placed, routed
  and translated only.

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
from .spec import PRESERVE_GATES, BackendSpec
from .engines import EngineRunError, EngineUnavailable

if TYPE_CHECKING:  # pragma: no cover
    from qiskit import QuantumCircuit

__all__ = ["RunResult", "join_results", "normalise_counts", "run_circuits"]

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
        seconds: wall time of the engine call(s) added up, without the device hook or any transpile.
            It includes whatever the engine does before it simulates, such as starting a process or
            setting up a device.
        engine: the engine that ran, ``"aer"`` or ``"qsimadv"``.
        engine_version: the version the engine reports.
        device: the device the circuits ran on, ``"CPU"`` or ``"GPU"``, as the engine reports it for each
            circuit. It can differ from the one asked for: a simulation method may exist on one device
            only. Circuits that ran on different devices give both, ``"CPU+GPU"``.
        precision: ``"single"`` or ``"double"``, from the options the back end ran with; None when the
            engine's default is not known.
        metadata: further facts about the run and about the process that ran it, which on a cluster is
            a worker and not the caller: ``hostname``, ``qiskit_version`` (the Qiskit that process
            imported, or None), ``batch_job_id`` (the Slurm job it runs in, or None outside one),
            ``method`` (the simulation method the engine reports, joined by ``+`` in alphabetical order
            when circuits ran with different ones), ``reported_by_engine`` (False when the engine does
            not say which method and device ran a circuit; what was asked for is then given in their
            place), ``noisy``, and for ``qsimadv`` ``sampling_mode``, ``trajectories`` and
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
    """Rewrite the circuits that use a gate outside ``basis_gates``, gate by gate; leave the others alone."""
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


def _is_on_target(spec: BackendSpec, circuit: Any) -> bool:
    """True if ``circuit`` can run on the target of ``spec`` as it is, qubit ``i`` being the target's qubit ``i``."""
    if spec.basis_gates and not _gate_names(circuit) <= set(spec.basis_gates):
        return False
    if not spec.coupling_map:
        return True
    pairs = set(spec.coupling_map)
    qubits = {qubit for pair in pairs for qubit in pair}
    for instruction in circuit.data:
        on = tuple(circuit.find_bit(qubit).index for qubit in instruction.qubits)
        if not qubits.issuperset(on) or getattr(instruction.operation, "blocks", ()):
            return False
        if len(on) > 1 and instruction.operation.name not in _NON_GATE_OPS and on not in pairs:
            return False
    return True


def _to_target(spec: BackendSpec, circuit: Any) -> Any:
    """``circuit`` on the caller's target: placed, routed, translated to its gates and lightly optimised.

    A circuit marked with ``PRESERVE_GATES`` is not optimised, and not touched if it is on the target already.
    """
    target = {
        "basis_gates": list(spec.basis_gates) if spec.basis_gates else None,
        "coupling_map": [list(edge) for edge in spec.coupling_map] if spec.coupling_map else None,
        "seed_transpiler": spec.seed,
    }
    if not (circuit.metadata or {}).get(PRESERVE_GATES):
        from qiskit import transpile

        return transpile(circuit, optimization_level=1, **target)
    if _is_on_target(spec, circuit):
        return circuit
    from qiskit.transpiler import generate_preset_pass_manager

    stages = generate_preset_pass_manager(optimization_level=1, **target)
    # Gates are cancelled and merged in the last stage, but in the first one as well. The first stage of
    # level 0 has nothing of the kind: it only takes apart what acts on more than two qubits.
    stages.init = generate_preset_pass_manager(optimization_level=0, **target).init
    stages.optimization = None
    return stages.run(circuit)


def _generic_transpile(spec: BackendSpec, circuits: list, transpile_to_target: bool) -> list:
    """The stand-alone path: to the caller's target if there is one, else only what a noisy run needs."""
    if transpile_to_target and (spec.basis_gates or spec.coupling_map):
        # each with the seed it runs with, so that it does not matter which circuits share a call
        seeds = [None if spec.seed is None else spec.seed + index for index in range(len(circuits))]
        return [_to_target(replace(spec, seed=seed), circuit) for circuit, seed in zip(circuits, seeds)]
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


def _experiment_metadata(result: Any, how_many: int) -> list[dict]:
    """What the engine says about each circuit it ran; an empty dictionary where it says nothing.

    Aer describes every circuit in the ``metadata`` of its experiment result, with the ``method`` and
    the ``device`` it really used among it.
    """
    said: list[dict] = []
    experiments = getattr(result, "results", None) or []
    for index in range(how_many):
        metadata = getattr(experiments[index], "metadata", None) if index < len(experiments) else None
        said.append(dict(metadata) if isinstance(metadata, Mapping) else {})
    return said


def _joined(values: Sequence[str]) -> str:
    """The value all circuits share, or the different ones joined by ``+`` in alphabetical order."""
    return "+".join(sorted(set(values)))


def _what_ran(spec: BackendSpec, experiments: Sequence[Mapping[str, Any]], precisions: Sequence[str]) -> dict:
    """The method, device and precision that ran, and whether the engine is the one that says so.

    Args:
        spec: what was asked for.
        experiments: the engine's own description of every circuit (:func:`_experiment_metadata`).
        precisions: the precision option of every back end that ran, where it is set.
    """
    methods = [str(one.get("method") or spec.method) for one in experiments] or [str(spec.method)]
    devices = [str(one.get("device") or spec.device).upper() for one in experiments] or [str(spec.device).upper()]
    return {
        "method": _joined(methods),
        "device": _joined(devices),
        "precision": _joined(precisions) if precisions else spec.precision,
        "reported_by_engine": bool(experiments) and all(one.get("method") and one.get("device") for one in experiments),
    }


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
) -> tuple[list[dict[str, int]], float, dict, list[dict]]:
    """Run one group of circuits on one back end.

    Returns ``(counts, engine seconds, reported run info, what the engine says about each circuit)``.
    """
    counts: list[dict[str, int]] = []
    said: list[dict] = []
    info: dict = {}

    def collect(job: Any, ran: list) -> None:
        result = job.result()
        counts.extend(_counts_of(result, ran))
        said.extend(_experiment_metadata(result, len(ran)))

    started = time.perf_counter()
    try:
        if seeds is None:
            job = backend.run(circuits, shots=shots)
            collect(job, circuits)
            info = _reported_run_info(job)
        elif engine == "qsimadv":
            # one call, one seed per circuit: the simulator starts once for the whole group
            per_circuit = [seed % _QSIMADV_SEED_MODULUS for seed in seeds]
            job = backend.run(circuits, shots=shots, seed_simulator=per_circuit)
            collect(job, circuits)
            info = _reported_run_info(job)
        else:
            # Aer takes one seed per call, so each circuit is its own call and gets exactly seed + i
            for circuit, seed in zip(circuits, seeds):
                collect(backend.run(circuit, shots=shots, seed_simulator=seed), [circuit])
    except (EngineRunError, EngineUnavailable):
        raise
    except Exception as exc:
        raise _engine_error(engine, exc) from exc
    return counts, time.perf_counter() - started, info, said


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
        circuits: the circuits, each with its measurements. One whose ``metadata["preserve_gates"]`` is
            true runs gate for gate: it is placed, routed and translated to the gates of its target, and
            no gate is cancelled or merged with another. In stand-alone mode this function sees to it;
            a ``spec.prepare`` hook is expected to do the same.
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
    experiments: list[dict] = []
    precisions: list[str] = []
    for noise_model, positions, ready in groups:
        backend = engines.make_backend(replace(spec, noise_model=noise_model, prepare=None))
        engine_version = str(getattr(backend, "backend_version", "") or engine_version)
        if spec.prepare is None:
            ready = _engine_native(spec, backend, ready)
        group_seeds = None if seeds is None else [seeds[index] for index in positions]
        group_counts, elapsed, info, said = _execute(spec.engine, backend, ready, shots, group_seeds)
        experiments.extend(said)
        if precision := getattr(getattr(backend, "options", None), "precision", None):
            precisions.append(str(precision))
        seconds += elapsed
        reported = reported or info
        for index, one in zip(positions, group_counts):
            counts[index] = one
    if not groups:
        # nothing to run, but still say which engine would have run it (and fail if none can)
        backend = engines.make_backend(replace(spec, prepare=None))
        engine_version = str(getattr(backend, "backend_version", "") or "")

    ran = _what_ran(spec, experiments, precisions)
    metadata: dict[str, Any] = {
        "hostname": socket.gethostname(),
        # Facts only the process that ran the circuits can give. On a cluster that is a worker: its
        # Qiskit is the one that transpiled and ran them, whatever the caller has installed.
        "qiskit_version": _qiskit_version(),
        "batch_job_id": _batch_job_id(),
        "method": ran["method"],
        "reported_by_engine": ran["reported_by_engine"],
        "noisy": any(noise_model is not None for noise_model, _, _ in groups),
    }
    if spec.engine == "qsimadv":
        metadata.update(_sampling_facts(reported, spec.options.get("sampling_mode"), shots))

    return RunResult(
        counts=counts,
        seconds=seconds,
        engine=spec.engine,
        engine_version=engine_version,
        device=ran["device"],
        precision=ran["precision"] or engines.default_precision(spec.engine, spec.method, spec.device),
        metadata=metadata,
    )


# What a result says about each circuit. Where circuits differ, all that occurred is given.
_SAID_PER_CIRCUIT = ("method", "sampling_mode")


def join_results(results: Sequence[RunResult]) -> RunResult:
    """One result for circuits that one process ran in several calls of :func:`run_circuits`, in this order.

    The counts follow one another and the engine seconds are added up. What can differ from circuit to circuit
    is joined by ``+``, as in a single call; the other facts are those of the last call.
    """
    last = results[-1]
    if len(results) == 1:
        return last

    def said(values: Sequence[Any]) -> str | None:
        return _joined([part for value in values if value is not None for part in str(value).split("+")]) or None

    metadata = dict(last.metadata)
    for key in _SAID_PER_CIRCUIT:
        if any(key in result.metadata for result in results):
            metadata[key] = said([result.metadata.get(key) for result in results])
    metadata["reported_by_engine"] = all(result.metadata.get("reported_by_engine") for result in results)
    metadata["noisy"] = any(result.metadata.get("noisy") for result in results)
    return replace(
        last,
        counts=[one for result in results for one in result.counts],
        seconds=sum(result.seconds for result in results),
        device=said([result.device for result in results]) or last.device,
        precision=said([result.precision for result in results]),
        metadata=metadata,
    )
