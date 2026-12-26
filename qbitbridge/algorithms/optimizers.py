"""Optimisers for the variational templates: one interface, two methods.

:func:`minimize` drives an objective that is expensive and noisy, such as an expectation value
estimated from the counts of a circuit, towards a minimum:

* ``"cobyla"`` is SciPy's COBYLA, a derivative-free trust-region method. It asks for one point at
  a time.
* ``"spsa"`` is simultaneous perturbation stochastic approximation, implemented here. It asks for
  two points at a time, whatever the number of parameters, and tolerates noise well.

The optimiser works in **iterations**. In each iteration it asks the objective for the values of a
batch of points, all at once, so that a caller can run the circuits of one iteration together. An
iteration's own value, the one that is reported and kept in the history, is the mean of the values
of its batch: for COBYLA that is the value at the one point it asked for, for SPSA the average of
its two points, which estimates the value at the point between them.

``max_iterations`` is never exceeded: the objective is called at most that many times.

The values an optimiser collects on its way are not a fair estimate of the value at the point it
returns: COBYLA returns the point with the lowest value it saw, which under noise is partly luck,
and SPSA only ever looks at pairs of points to either side of where it stands. A caller that reports
a final value therefore measures the returned point once more, with :func:`final_shots` shots.

An exception raised by the objective, for example ``RunCancelled`` from a cancelled run, passes
through :func:`minimize` unchanged.

This module needs NumPy, and SciPy for ``"cobyla"`` only. It imports neither Prefect nor Qiskit.
``"cobyla"`` needs SciPy 1.16 or newer and raises :class:`OptimizerUnavailable` on anything older:
those versions run COBYLA under a lock that is shared by the whole process and held for the length
of an optimisation, so two optimisations in one process would take turns instead of running side
by side, and a process that runs several flows would stall all but one of them without a word.
"""

from __future__ import annotations

import re
import math
from typing import Any
from dataclasses import dataclass
from collections.abc import Mapping, Callable, Sequence

import numpy as np

__all__ = [
    "COBYLA_FINAL_STEP",
    "COBYLA_INITIAL_STEP",
    "EVALUATIONS_PER_ITERATION",
    "FINAL_SHOTS_FACTOR",
    "MAX_FINAL_SHOTS",
    "METHODS",
    "MIN_SCIPY_FOR_COBYLA",
    "SPSA_ALPHA",
    "SPSA_GAMMA",
    "SPSA_LEARNING_RATE",
    "SPSA_PERTURBATION",
    "SPSA_STABILITY_FRACTION",
    "OptimizeResult",
    "OptimizerUnavailable",
    "final_shots",
    "minimize",
    "spsa_gains",
]

METHODS: tuple[str, ...] = ("cobyla", "spsa")

# Points the objective is asked for in one iteration; a caller multiplies its circuits per point by this.
EVALUATIONS_PER_ITERATION: dict[str, int] = {"cobyla": 1, "spsa": 2}

# The oldest SciPy whose COBYLA does not hold a process-wide lock while it runs. The same floor is
# declared for the package in pyproject.toml.
MIN_SCIPY_FOR_COBYLA: tuple[int, int] = (1, 16)

# COBYLA's trust region: the size of its first steps, and the size at which it stops. The parameters
# of the templates are angles in radians, and an objective estimated from counts cannot tell angles
# apart that are much closer than the final step.
COBYLA_INITIAL_STEP = 0.15
COBYLA_FINAL_STEP = 0.01

# SPSA's gain sequences, a_k = a / (k + 1 + A)^alpha and c_k = c / (k + 1)^gamma for k = 0, 1, ...,
# with the exponents and the rule A = one tenth of the iterations recommended by J. C. Spall,
# "Implementation of the simultaneous perturbation algorithm for stochastic optimization",
# IEEE Trans. Aerosp. Electron. Syst. 34, 817 (1998). a and c depend on the scale of the objective.
#
# SPSA moves every parameter at once, along a direction of plus and minus ones, so a step lowers the
# objective on average only while a_k times the SUM of the objective's curvatures over all parameters
# stays below 2. The default a is therefore SPSA_LEARNING_RATE divided by the number of parameters.
# The constant is sized for the fraction of edges a one-layer QAOA circuit cuts on a ring, which
# bends by 4 per radian squared along either angle at its best angles: with n such parameters
# a_0 times the sum of the curvatures is 2.4 / (1 + A)^alpha, below 2 from four iterations on.
SPSA_ALPHA = 0.602
SPSA_GAMMA = 0.101
SPSA_LEARNING_RATE = 0.6
SPSA_PERTURBATION = 0.15
SPSA_STABILITY_FRACTION = 0.1

# The point an optimisation ends at is measured with this many times the shots of one iteration ...
FINAL_SHOTS_FACTOR = 4
# ... but never with more than this: the largest number of shots Qiskit Aer declares for one circuit
# (``max_shots`` in its configuration). The same cap is applied whichever engine runs.
MAX_FINAL_SHOTS = 1_000_000

Objective = Callable[[list[np.ndarray]], Sequence[float]]
Callback = Callable[[int, np.ndarray, float], None]


@dataclass(frozen=True)
class OptimizeResult:
    """What :func:`minimize` found.

    Attributes:
        x: the parameters to use. COBYLA: the point with the lowest value among those it
            evaluated. SPSA: the point it reached after the step of its last iteration.
        fun: the optimiser's own value for its result. COBYLA: the value it measured at ``x``, the
            lowest of the history. SPSA: the value of its last iteration, which belongs to the point
            it stood at before the last step. Either carries the objective's noise.
        iterations: iterations done, which is also the number of calls to the objective.
        evaluations: points the objective was asked for in total.
        history: the value of every iteration, in order.
        converged: True when the method stopped by its own criterion before ``max_iterations``.
            SPSA has no such criterion and always uses every iteration.
        method: ``"cobyla"`` or ``"spsa"``.
    """

    x: tuple[float, ...]
    fun: float
    iterations: int
    evaluations: int
    history: tuple[float, ...]
    converged: bool
    method: str


class OptimizerUnavailable(RuntimeError):
    """The method cannot run in this environment; the message says why and what to do about it."""


class _CapReached(Exception):
    """Raised inside the objective handed to SciPy to stop it at the iteration cap."""


def _release_of(version: str) -> tuple[int, int] | None:
    """``(major, minor)`` of a version string such as ``"1.16.0rc1"``; None when it does not start that way."""
    match = re.match(r"\s*(\d+)\.(\d+)", str(version))
    return (int(match.group(1)), int(match.group(2))) if match else None


def _require_scipy_for_cobyla() -> None:
    """Refuse to start COBYLA on a SciPy that would run it under a process-wide lock.

    Raises:
        ImportError: SciPy is not installed.
        OptimizerUnavailable: SciPy is older than :data:`MIN_SCIPY_FOR_COBYLA`.
    """
    import scipy

    found = _release_of(getattr(scipy, "__version__", ""))
    if found is not None and found < MIN_SCIPY_FOR_COBYLA:
        floor = ".".join(str(part) for part in MIN_SCIPY_FOR_COBYLA)
        raise OptimizerUnavailable(
            f'the "cobyla" optimiser needs SciPy {floor} or newer; SciPy {scipy.__version__} is installed. '
            "Older versions hold one lock for the whole process while COBYLA runs, so every other "
            'optimisation in the process would wait for this one. Upgrade SciPy, or use method "spsa".'
        )


def _values(objective: Objective, points: list[np.ndarray]) -> list[float]:
    """Ask the objective for a batch and insist on one finite number per point."""
    values = [float(value) for value in objective([point.copy() for point in points])]
    if len(values) != len(points):
        raise ValueError(f"the objective returned {len(values)} values for {len(points)} points")
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"the objective returned a value that is not a finite number: {values}")
    return values


def spsa_gains(
    iteration: int, max_iterations: int, num_parameters: int = 1, options: Mapping[str, Any] | None = None
) -> tuple[float, float]:
    """``(a_k, c_k)`` for iteration ``k = iteration`` counted from 0: the step size and the perturbation size.

    ``options`` may set ``"a"``, ``"c"`` and ``"A"``. The defaults are :data:`SPSA_LEARNING_RATE`
    divided by ``num_parameters``, :data:`SPSA_PERTURBATION`, and :data:`SPSA_STABILITY_FRACTION`
    times ``max_iterations``. An ``"a"`` that is given is used as it is: whoever sets it divides by
    the number of parameters themselves.
    """
    options = options or {}
    a = float(options.get("a", SPSA_LEARNING_RATE / max(1, num_parameters)))
    c = float(options.get("c", SPSA_PERTURBATION))
    stability = float(options.get("A", SPSA_STABILITY_FRACTION * max_iterations))
    return a / (iteration + 1 + stability) ** SPSA_ALPHA, c / (iteration + 1) ** SPSA_GAMMA


def final_shots(shots: int) -> int:
    """Shots for measuring the point an optimisation ended at, given the shots of one iteration.

    :data:`FINAL_SHOTS_FACTOR` times ``shots``, capped at :data:`MAX_FINAL_SHOTS`, and never fewer
    than ``shots`` itself.
    """
    return max(int(shots), min(FINAL_SHOTS_FACTOR * int(shots), MAX_FINAL_SHOTS))


def _cobyla(
    objective: Objective, x0: np.ndarray, max_iterations: int, callback: Callback | None, options: Mapping[str, Any]
) -> OptimizeResult:
    _require_scipy_for_cobyla()
    from scipy.optimize import minimize as scipy_minimize

    points: list[np.ndarray] = []
    history: list[float] = []

    def one_point(x: np.ndarray) -> float:
        if len(history) >= max_iterations:
            raise _CapReached
        point = np.array(x, dtype=float)
        (value,) = _values(objective, [point])
        points.append(point)
        history.append(value)
        if callback is not None:
            callback(len(history), point.copy(), value)
        return value

    converged = False
    try:
        result = scipy_minimize(
            one_point,
            x0,
            method="COBYLA",
            options={
                "rhobeg": float(options.get("rhobeg", COBYLA_INITIAL_STEP)),
                "tol": float(options.get("tol", COBYLA_FINAL_STEP)),
                # SciPy counts evaluations here, and raises anything below "parameters + 2" to that
                # with a warning; the cap that holds is the one in one_point
                "maxiter": max(max_iterations, x0.size + 2),
            },
        )
        converged = bool(result.success)
    except _CapReached:
        pass

    best = min(range(len(history)), key=lambda index: history[index])
    return OptimizeResult(
        x=tuple(float(value) for value in points[best]),
        fun=history[best],
        iterations=len(history),
        evaluations=len(history),
        history=tuple(history),
        converged=converged,
        method="cobyla",
    )


def _spsa(
    objective: Objective,
    x0: np.ndarray,
    max_iterations: int,
    seed: int | None,
    callback: Callback | None,
    options: Mapping[str, Any],
) -> OptimizeResult:
    rng = np.random.default_rng(seed)
    x = x0.copy()
    history: list[float] = []
    for iteration in range(max_iterations):
        step_size, perturbation = spsa_gains(iteration, max_iterations, x.size, options)
        # every parameter is moved at once, each up or down with equal probability
        direction = rng.choice((-1.0, 1.0), size=x.size)
        plus, minus = _values(objective, [x + perturbation * direction, x - perturbation * direction])
        value = 0.5 * (plus + minus)
        history.append(value)
        if callback is not None:
            callback(len(history), x.copy(), value)
        # the slope along the direction stands in for the gradient; dividing by a direction of plus
        # and minus ones is multiplying by it
        x = x - step_size * (plus - minus) / (2.0 * perturbation) * direction
    return OptimizeResult(
        x=tuple(float(value) for value in x),
        fun=history[-1],
        iterations=len(history),
        evaluations=2 * len(history),
        history=tuple(history),
        converged=False,
        method="spsa",
    )


def minimize(
    objective: Objective,
    x0: Sequence[float],
    *,
    method: str = "cobyla",
    max_iterations: int,
    seed: int | None = None,
    callback: Callback | None = None,
    options: Mapping[str, Any] | None = None,
) -> OptimizeResult:
    """Minimise ``objective`` starting from ``x0``, in at most ``max_iterations`` iterations.

    Args:
        objective: ``objective(points) -> values``. ``points`` is the list of parameter vectors
            (NumPy arrays) of one iteration: one for ``"cobyla"``, two for ``"spsa"``. It returns one
            finite number per point, in the same order. It is called once per iteration, and it may
            raise to stop the optimisation; the exception is not caught.
        x0: the starting parameters.
        method: ``"cobyla"`` or ``"spsa"``.
        max_iterations: the most iterations to run, at least 1.
        seed: seeds SPSA's random directions, so that a run can be repeated. None draws fresh ones.
            COBYLA makes no random choices.
        callback: ``callback(iteration, x, value)``, called after each iteration with its number
            (from 1), the point its value belongs to, and that value.
        options: method-specific settings. ``"cobyla"``: ``"rhobeg"`` (size of the first steps) and
            ``"tol"`` (step size at which it stops). ``"spsa"``: ``"a"``, ``"c"`` and ``"A"`` of the
            gain sequences (see :func:`spsa_gains`).

    SPSA's iteration ``k`` evaluates the two points ``x_k +- c_k d_k`` for a random direction ``d_k``
    of plus and minus ones, reports their mean as the value at ``x_k``, and then steps to
    ``x_{k+1} = x_k - a_k (f_plus - f_minus) / (2 c_k) d_k``. The result is the point after the last step.

    Raises:
        ValueError: unknown method, ``max_iterations`` below 1, an empty or non-finite ``x0``, or an
            objective that returns the wrong number of values or a value that is not finite.
        OptimizerUnavailable: ``"cobyla"`` was asked for and the installed SciPy is older than 1.16.
            Nothing has been evaluated when this is raised.
        ImportError: ``"cobyla"`` was asked for and SciPy is not installed.
    """
    if method not in METHODS:
        raise ValueError(f"unknown optimiser {method!r}; the methods are: {', '.join(METHODS)}")
    if int(max_iterations) < 1:
        raise ValueError(f"max_iterations must be at least 1; got {max_iterations}")
    start = np.array(x0, dtype=float).reshape(-1)
    if start.size == 0 or not np.all(np.isfinite(start)):
        raise ValueError(f"x0 must be a non-empty list of finite numbers; got {list(x0)!r}")
    if method == "cobyla":
        return _cobyla(objective, start, int(max_iterations), callback, options or {})
    return _spsa(objective, start, int(max_iterations), seed, callback, options or {})
