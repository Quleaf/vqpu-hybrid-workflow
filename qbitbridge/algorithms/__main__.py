"""Command line for the algorithm templates.

    python -m qbitbridge.algorithms list [--json]
    python -m qbitbridge.algorithms describe <id>
    python -m qbitbridge.algorithms run <id> --params '<json>' [--engine aer|qsimadv] [--device CPU|GPU]
            [--shots N] [--seed N] [--noise depolarizing:<p1>,<p2>] [--out result.json]
            [--cluster <name-or-yaml> [--runner circuit]]

``run`` prints the steps as they happen and writes
``{"outputs": {...}, "usage": {...}, "engine": {...}}``, to the file named by
``--out`` or to standard output. Without ``--cluster`` it runs on this machine;
with it, circuits run on the Dask workers of a QBitBridge cluster specification.
"""

from __future__ import annotations

import sys
import json
import logging
import argparse
from typing import Any
from pathlib import Path
from contextlib import ExitStack, contextmanager
from collections.abc import Iterator, Sequence

from qbitbridge.sim import ENGINE_IDS, BackendSpec, EngineRunError, EngineUnavailable

from .base import ParamError, OutputError, RunCancelled, LimitExceeded
from .context import FlowContext, LoggingReporter
from .registry import catalogue, get_algorithm, list_algorithms

__all__ = ["build_parser", "main"]

DEVICES = ("CPU", "GPU")

# The gates the --noise model is written in. sx and x carry the one-qubit error and cx the two-qubit
# error; rz is a frame change and carries none.
NOISE_BASIS_GATES = ("rz", "sx", "x", "cx")

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2


class UsageError(Exception):
    """Something on the command line cannot be used; the message says what."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qbitbridge.algorithms",
        description="List, describe and run the QBitBridge algorithm templates.",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="{list,describe,run}")

    listing = commands.add_parser("list", help="list the templates")
    listing.add_argument("--json", action="store_true", help="print the whole catalogue as JSON")

    describing = commands.add_parser("describe", help="print one template's catalogue entry as JSON")
    describing.add_argument("id", help="template id, as shown by 'list'")

    running = commands.add_parser(
        "run",
        help="run a template",
        description="Run a template and write its outputs, usage and engine as JSON.",
    )
    running.add_argument("id", help="template id, as shown by 'list'")
    running.add_argument(
        "--params",
        default="{}",
        metavar="JSON",
        help="the template's parameters as a JSON object, or @FILE to read them from a file (default: {})",
    )
    running.add_argument(
        "--engine", choices=ENGINE_IDS, default=ENGINE_IDS[0], help="simulation engine (default: %(default)s)"
    )
    running.add_argument(
        "--device", type=str.upper, choices=DEVICES, default="CPU", help="device (default: %(default)s)"
    )
    running.add_argument("--shots", type=int, default=1024, metavar="N", help="shots per circuit (default: 1024)")
    running.add_argument("--seed", type=int, default=None, metavar="N", help="simulator seed, for repeatable counts")
    running.add_argument(
        "--noise",
        default=None,
        metavar="depolarizing:P1,P2",
        help="depolarising noise with probability P1 after each one-qubit gate and P2 after each two-qubit gate; "
        "circuits are then transpiled to " + ", ".join(NOISE_BASIS_GATES),
    )
    running.add_argument(
        "--precision",
        choices=("single", "double"),
        default=None,
        help="floating-point precision (default: the engine's)",
    )
    running.add_argument(
        "--option",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="an engine-specific option, VALUE as JSON or plain text; may be repeated",
    )
    running.add_argument("--out", default=None, metavar="FILE", help="write the result here instead of standard output")
    running.add_argument(
        "--cluster",
        default=None,
        metavar="NAME_OR_YAML",
        help="run the circuits on the Dask workers of this QBitBridge cluster specification",
    )
    running.add_argument(
        "--runner",
        default="circuit",
        metavar="NAME",
        help="which task runner of the cluster specification to use (default: %(default)s)",
    )
    return parser


# --- pieces of the run command -----------------------------------------------------------------


def _load_params(text: str) -> dict:
    source = "--params"
    if text.startswith("@"):
        source = text[1:]
        try:
            text = Path(source).read_text()
        except OSError as error:
            raise UsageError(f"cannot read the parameters file {source}: {error.strerror or error}") from error
    try:
        params = json.loads(text)
    except json.JSONDecodeError as error:
        raise UsageError(f"{source} is not valid JSON: {error}") from error
    if not isinstance(params, dict):
        raise UsageError(f'{source} must be a JSON object such as {{"secret": "1011"}}')
    return params


def _parse_options(items: Sequence[str]) -> dict[str, Any]:
    options: dict[str, Any] = {}
    for item in items:
        key, separator, raw = item.partition("=")
        if not separator or not key:
            raise UsageError(f"--option takes KEY=VALUE; got {item!r}")
        try:
            options[key] = json.loads(raw)
        except json.JSONDecodeError:
            options[key] = raw
    return options


def parse_noise(text: str) -> tuple[float, float]:
    """``"depolarizing:P1,P2"`` -> ``(P1, P2)``."""
    kind, separator, values = text.partition(":")
    if kind != "depolarizing" or not separator:
        raise UsageError(f"--noise takes depolarizing:P1,P2, for example depolarizing:0.001,0.01; got {text!r}")
    try:
        p1, p2 = (float(value) for value in values.split(","))
    except ValueError:
        raise UsageError(f"--noise needs two probabilities, depolarizing:P1,P2; got {text!r}") from None
    if not (0.0 <= p1 <= 1.0 and 0.0 <= p2 <= 1.0):
        raise UsageError(f"--noise probabilities must be between 0 and 1; got {p1} and {p2}")
    return p1, p2


def depolarizing_noise_model(p1: float, p2: float) -> Any:
    """A noise model with depolarising error ``p1`` after every sx and x gate and ``p2`` after every cx."""
    try:
        from qiskit_aer.noise import NoiseModel, depolarizing_error
    except ImportError as error:
        raise UsageError("--noise needs the qiskit-aer package, which builds the noise model") from error
    model = NoiseModel(basis_gates=list(NOISE_BASIS_GATES))
    if p1 > 0:
        model.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ["sx", "x"])
    if p2 > 0:
        model.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx"])
    return model


def build_backend_spec(args: argparse.Namespace) -> BackendSpec:
    noise_model, basis_gates = None, None
    if args.noise is not None:
        noise_model = depolarizing_noise_model(*parse_noise(args.noise))
        basis_gates = NOISE_BASIS_GATES
    return BackendSpec(
        engine=args.engine,
        device=args.device,
        precision=args.precision,
        noise_model=noise_model,
        basis_gates=basis_gates,
        seed=args.seed,
        options=_parse_options(args.option),
    )


def _cluster_task_runner(cluster: str, runner: str) -> Any:
    """The Dask task runner ``runner`` of a QBitBridge cluster specification."""
    from qbitbridge.clusters import get_dask_runners

    try:
        runners = get_dask_runners(cluster=cluster)
    except Exception as error:
        raise UsageError(f"cannot use the cluster {cluster!r}: {error}") from error
    names = sorted(name for name in runners if name not in ("jobscript", "specs"))
    if runner not in names:
        raise UsageError(f"the cluster {cluster!r} has no task runner {runner!r}; it has: {', '.join(names) or 'none'}")
    return runners[runner]


@contextmanager
def _steps_on_stderr() -> Iterator[None]:
    """Show the steps on standard error for the duration of a run, leaving standard output for the result."""
    log = logging.getLogger("qbitbridge.algorithms")
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(message)s"))
    previous = (log.level, log.propagate)
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False  # or Prefect's console handler prints every step a second time
    try:
        yield
    finally:
        log.removeHandler(handler)
        log.level, log.propagate = previous


@contextmanager
def _prefect_api(needs_shared_api: bool) -> Iterator[None]:
    """Make sure the flow has a Prefect API to talk to.

    With an API configured, use it. Without one, a local run starts Prefect's own temporary server.
    A cluster run cannot do that: its workers on other nodes must reach the same API.
    """
    from prefect.settings import (
        PREFECT_API_URL,
        PREFECT_SERVER_ALLOW_EPHEMERAL_MODE,
        temporary_settings,
    )

    if PREFECT_API_URL.value():
        yield
    elif needs_shared_api:
        raise UsageError(
            "--cluster needs a Prefect server the workers can reach: set PREFECT_API_URL to its address "
            "(see the QBitBridge launcher for starting one)"
        )
    else:
        with temporary_settings(updates={PREFECT_SERVER_ALLOW_EPHEMERAL_MODE: True}):
            yield


def _write_result(result: dict, out: str | None) -> None:
    text = json.dumps(result, indent=2, allow_nan=False)
    if out is None:
        print(text)
        return
    path = Path(out)
    try:
        path.write_text(text + "\n")
    except OSError as error:
        raise UsageError(f"cannot write {out}: {error.strerror or error}") from error
    print(f"result written to {out}", file=sys.stderr)


# --- commands ------------------------------------------------------------------------------------


def _list(args: argparse.Namespace) -> int:
    if args.json:
        print(json.dumps(catalogue(), indent=2))
        return EXIT_OK
    rows = [(spec.id, spec.version, spec.category, spec.title) for spec in list_algorithms()]
    header = ("ID", "VERSION", "CATEGORY", "TITLE")
    widths = [max(len(row[column]) for row in [header, *rows]) for column in range(len(header))]
    for row in [header, *rows]:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())
    return EXIT_OK


def _template(algorithm_id: str) -> Any:
    try:
        return get_algorithm(algorithm_id)
    except KeyError as error:  # the message lists the known ids
        raise UsageError(str(error.args[0]) if error.args else str(error)) from None


def _describe(args: argparse.Namespace) -> int:
    print(json.dumps(_template(args.id).describe(), indent=2))
    return EXIT_OK


def _run(args: argparse.Namespace) -> int:
    _template(args.id)  # an unknown id is reported before anything is set up
    if args.shots < 1:
        raise UsageError(f"--shots must be at least 1; got {args.shots}")
    params = _load_params(args.params)
    ctx = FlowContext(backend=build_backend_spec(args), shots=args.shots, reporter=LoggingReporter())

    from .runner import run_algorithm

    with ExitStack() as stack:
        stack.enter_context(_steps_on_stderr())
        stack.enter_context(_prefect_api(needs_shared_api=args.cluster is not None))
        task_runner = _cluster_task_runner(args.cluster, args.runner) if args.cluster is not None else None
        outputs = run_algorithm(args.id, params, ctx, task_runner=task_runner)

    engine = dict(ctx.engine_info) or {"id": args.engine, "device": args.device}
    _write_result({"outputs": outputs, "usage": dict(ctx.usage), "engine": engine}, args.out)
    return EXIT_OK


_COMMANDS = {"list": _list, "describe": _describe, "run": _run}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; returns the process exit status (0 success, 1 the run failed, 2 bad usage)."""
    args = build_parser().parse_args(argv)
    try:
        return _COMMANDS[args.command](args)
    except (UsageError, ParamError, LimitExceeded) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_USAGE
    except RunCancelled as error:
        print(f"cancelled: {error}", file=sys.stderr)
        return EXIT_FAILED
    except (EngineUnavailable, EngineRunError, OutputError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
