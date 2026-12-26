"""The optimisers behind the variational templates.

Everything here drives the optimisers with classical test functions: no circuit is built or run.
"""

import sys
import math
import textwrap
import subprocess

import numpy as np
import pytest

from qbitbridge.algorithms import optimizers
from qbitbridge.algorithms.base import RunCancelled
from qbitbridge.algorithms.optimizers import minimize

TARGET = np.array([0.5, -0.3, 0.8, 0.1])


def distance_squared(point) -> float:
    return float(np.sum((np.asarray(point, dtype=float) - TARGET) ** 2))


class NoisyQuadratic:
    """``|x - TARGET|^2`` plus Gaussian noise, as a batch objective that records what it was asked."""

    def __init__(self, noise: float = 0.0, seed: int = 0) -> None:
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.batches: list[list[np.ndarray]] = []

    def __call__(self, points):
        self.batches.append([np.array(point, dtype=float) for point in points])
        return [distance_squared(point) + self.noise * self.rng.normal() for point in points]

    @property
    def points(self) -> list[np.ndarray]:
        return [point for batch in self.batches for point in batch]


# --- both methods find the minimum of a noisy function ------------------------------------------------


@pytest.mark.parametrize("method", optimizers.METHODS)
@pytest.mark.parametrize("noise_seed", [0, 1, 2])
def test_both_methods_reduce_a_noisy_quadratic(method, noise_seed):
    objective = NoisyQuadratic(noise=0.01, seed=noise_seed)
    start = np.zeros(4)
    result = minimize(objective, start, method=method, max_iterations=80, seed=11)

    assert result.method == method
    assert distance_squared(start) == pytest.approx(0.99)
    # the true function at the result, not the noisy value the optimiser saw
    assert distance_squared(result.x) < 0.15
    assert result.iterations == len(objective.batches) == len(result.history) <= 80
    assert result.evaluations == len(objective.points)


@pytest.mark.parametrize("method", optimizers.METHODS)
def test_without_noise_the_minimum_is_found_closely(method):
    objective = NoisyQuadratic()
    result = minimize(objective, np.zeros(4), method=method, max_iterations=120, seed=5)
    # from 0.99 at the start; SPSA's default steps are sized for a steeper function and take longer here
    assert distance_squared(result.x) < (2e-3 if method == "cobyla" else 0.05)
    assert result.history[-1] < result.history[0]


def test_spsa_with_a_step_size_that_suits_the_function_finds_the_minimum_closely():
    # every one of the four parameters has a curvature of 2, so a_k x 8 has to stay below 2
    result = minimize(NoisyQuadratic(), np.zeros(4), method="spsa", max_iterations=120, seed=5, options={"a": 0.5})
    assert distance_squared(result.x) < 1e-4


def test_cobyla_stops_by_itself_once_its_steps_are_small():
    objective = NoisyQuadratic()
    result = minimize(objective, [0.0, 0.0, 0.0, 0.0], method="cobyla", max_iterations=200)
    assert result.converged is True
    assert result.iterations < 200
    assert result.iterations == len(objective.batches)


def test_cobyla_that_runs_out_of_iterations_says_it_did_not_converge():
    result = minimize(NoisyQuadratic(), np.zeros(4), method="cobyla", max_iterations=6)
    assert result.converged is False and result.iterations == 6


def test_spsa_never_claims_convergence_and_uses_every_iteration():
    objective = NoisyQuadratic()
    result = minimize(objective, np.zeros(4), method="spsa", max_iterations=30, seed=1)
    assert result.converged is False
    assert result.iterations == 30 and result.evaluations == 60


# --- what an iteration is ---------------------------------------------------------------------------


def test_cobyla_asks_for_one_point_per_iteration_and_starts_at_x0():
    objective = NoisyQuadratic()
    minimize(objective, [0.1, 0.2, 0.3, 0.4], method="cobyla", max_iterations=10)
    assert [len(batch) for batch in objective.batches] == [1] * 10
    assert objective.batches[0][0] == pytest.approx([0.1, 0.2, 0.3, 0.4])
    assert optimizers.EVALUATIONS_PER_ITERATION["cobyla"] == 1


def test_spsa_asks_for_its_two_points_together():
    objective = NoisyQuadratic()
    start = np.array([0.1, 0.2, 0.3, 0.4])
    minimize(objective, start, method="spsa", max_iterations=10, seed=4)
    assert [len(batch) for batch in objective.batches] == [2] * 10
    assert optimizers.EVALUATIONS_PER_ITERATION["spsa"] == 2

    # the first pair sits to either side of the start, every parameter moved by the same amount c_0
    plus, minus = objective.batches[0]
    _, perturbation = optimizers.spsa_gains(0, 10)
    assert (plus + minus) / 2 == pytest.approx(start)
    assert np.abs(plus - start) == pytest.approx([perturbation] * 4)
    assert perturbation == pytest.approx(optimizers.SPSA_PERTURBATION)


def test_spsa_steps_along_the_measured_slope():
    seen = []

    def objective(points):
        seen.append([np.array(point) for point in points])
        return [float(np.sum(point)) for point in points]  # slope 1 in every direction

    result = minimize(objective, [0.0, 0.0], method="spsa", max_iterations=1, seed=2)
    plus, minus = seen[0]
    step_size, perturbation = optimizers.spsa_gains(0, 1, num_parameters=2)
    direction = (plus - minus) / (2 * perturbation)
    assert sorted(set(np.abs(direction).round(12))) == [1.0]
    slope = (float(np.sum(plus)) - float(np.sum(minus))) / (2 * perturbation)
    assert np.array(result.x) == pytest.approx(-step_size * slope * direction)
    assert result.fun == pytest.approx(0.0) and result.history == (pytest.approx(0.0),)


def test_spsa_gain_sequences():
    for iteration, max_iterations in [(0, 10), (3, 60), (59, 60), (199, 200)]:
        step_size, perturbation = optimizers.spsa_gains(iteration, max_iterations)
        stability = optimizers.SPSA_STABILITY_FRACTION * max_iterations
        assert step_size == pytest.approx(optimizers.SPSA_LEARNING_RATE / (iteration + 1 + stability) ** 0.602)
        assert perturbation == pytest.approx(optimizers.SPSA_PERTURBATION / (iteration + 1) ** 0.101)
    given = {"a": 2.0, "c": 0.5, "A": 3}
    assert optimizers.spsa_gains(4, 50, options=given) == pytest.approx((2.0 / 8**0.602, 0.5 / 5**0.101))
    # the default step size is shared out among the parameters; one that is given is used as it is
    one, _ = optimizers.spsa_gains(0, 60, num_parameters=1)
    sixteen, perturbation = optimizers.spsa_gains(0, 60, num_parameters=16)
    assert sixteen == pytest.approx(one / 16) and perturbation == optimizers.SPSA_PERTURBATION
    assert optimizers.spsa_gains(4, 50, num_parameters=16, options=given) == optimizers.spsa_gains(4, 50, options=given)
    assert (optimizers.SPSA_ALPHA, optimizers.SPSA_GAMMA) == (0.602, 0.101)
    # both sequences fall, and the steps fall faster than the perturbations
    gains = [optimizers.spsa_gains(k, 100) for k in range(100)]
    assert all(later[0] < earlier[0] and later[1] < earlier[1] for earlier, later in zip(gains, gains[1:]))
    assert gains[-1][0] / gains[0][0] < gains[-1][1] / gains[0][1]


@pytest.mark.parametrize("method", optimizers.METHODS)
def test_callback_reports_every_iteration_with_the_mean_of_its_batch(method):
    objective = NoisyQuadratic()
    reports = []
    result = minimize(
        objective,
        np.zeros(4),
        method=method,
        max_iterations=9,
        seed=8,
        callback=lambda iteration, x, value: reports.append((iteration, np.array(x), value)),
    )
    assert [report[0] for report in reports] == list(range(1, 10))
    assert [report[2] for report in reports] == list(result.history)
    for (_, x, value), batch in zip(reports, objective.batches):
        assert value == pytest.approx(np.mean([distance_squared(point) for point in batch]))
        # the point a value belongs to: the one evaluated, or the one between the two evaluated
        assert x == pytest.approx(np.mean(batch, axis=0))


def test_cobyla_returns_the_best_point_it_evaluated():
    objective = NoisyQuadratic(noise=0.05, seed=3)
    result = minimize(objective, np.zeros(4), method="cobyla", max_iterations=40)
    best = int(np.argmin(result.history))
    assert result.fun == min(result.history) == result.history[best]
    assert np.array(result.x) == pytest.approx(objective.points[best])


def test_spsa_returns_where_its_last_step_took_it():
    objective = NoisyQuadratic()
    reports = []
    result = minimize(
        objective,
        np.zeros(4),
        method="spsa",
        max_iterations=12,
        seed=6,
        callback=lambda iteration, x, value: reports.append(np.array(x)),
    )
    assert result.fun == result.history[-1]
    plus, minus = objective.batches[-1]
    step_size, perturbation = optimizers.spsa_gains(11, 12, num_parameters=4)
    slope = (distance_squared(plus) - distance_squared(minus)) / (2 * perturbation)
    direction = (plus - minus) / (2 * perturbation)
    assert np.array(result.x) == pytest.approx(reports[-1] - step_size * slope * direction)


@pytest.mark.parametrize("pairs", [1, 2, 4, 8])
@pytest.mark.parametrize("max_iterations", [3, 7, 20, 60, 200])
def test_spsa_stays_stable_as_parameters_are_added(pairs, max_iterations):
    # A sum of copies of 1/4 sin(4 b) sin(4 g): each of the 2 x pairs parameters has a curvature of 4
    # at the minimum, so their sum grows with the number of parameters while each stays the same. A
    # step size that did not shrink with that number would throw the later cases off the minimum.
    def value(point) -> float:
        return sum(0.25 * math.sin(4 * point[pairs + k]) * math.sin(4 * point[k]) for k in range(pairs))

    start = [0.25] * pairs + [-0.25] * pairs
    gap = value(start) - (-0.25 * pairs)
    closed = []
    for seed in range(20):
        rng = np.random.default_rng(seed)

        def objective(points, rng=rng):
            return [value(point) + 0.005 * rng.normal() for point in points]

        result = minimize(objective, start, method="spsa", max_iterations=max_iterations, seed=seed)
        closed.append((value(start) - value(result.x)) / gap)
    # never worse than the start by more than the noise, and with enough iterations most of the way down
    assert min(closed) > -0.05
    if max_iterations >= 60:
        assert np.median(closed) > 0.5
    if max_iterations == 200:
        assert min(closed) > 0.5


# --- seeds ----------------------------------------------------------------------------------------


def test_spsa_is_repeatable_under_a_seed_and_differs_between_seeds():
    def run(seed):
        objective = NoisyQuadratic(noise=0.02, seed=99)
        return minimize(objective, np.zeros(4), method="spsa", max_iterations=25, seed=seed), objective

    first, first_objective = run(7)
    again, again_objective = run(7)
    other, _ = run(8)
    assert first == again
    assert all(np.array_equal(a, b) for a, b in zip(first_objective.points, again_objective.points))
    assert first.x != other.x and first.history != other.history


def test_spsa_without_a_seed_draws_fresh_directions():
    runs = [minimize(NoisyQuadratic(), np.zeros(4), method="spsa", max_iterations=8).x for _ in range(2)]
    assert runs[0] != runs[1]


def test_cobyla_is_deterministic_and_ignores_the_seed():
    runs = [
        minimize(NoisyQuadratic(noise=0.02, seed=99), np.zeros(4), method="cobyla", max_iterations=25, seed=seed)
        for seed in (None, 1, 2)
    ]
    assert runs[0] == runs[1] == runs[2]


# --- the iteration cap ------------------------------------------------------------------------------


@pytest.mark.parametrize("method", optimizers.METHODS)
@pytest.mark.parametrize("cap", [1, 2, 3, 5, 6, 7, 12])
def test_the_iteration_cap_is_respected_exactly(method, cap):
    # COBYLA is told to stop only at steps too small to reach this early, so both methods use the whole
    # budget; a cap below "parameters + 2" is one SciPy's COBYLA would not keep by itself.
    objective = NoisyQuadratic(noise=0.3, seed=cap)
    result = minimize(objective, np.zeros(4), method=method, max_iterations=cap, seed=3, options={"tol": 1e-12})
    assert len(objective.batches) == cap
    assert result.iterations == cap and len(result.history) == cap
    assert result.evaluations == cap * optimizers.EVALUATIONS_PER_ITERATION[method]


@pytest.mark.parametrize("method", optimizers.METHODS)
def test_the_cap_holds_for_a_single_parameter(method):
    calls = []

    def objective(points):
        calls.append(len(points))
        return [float((point[0] - 1.0) ** 2) for point in points]

    for cap in (1, 2, 3):
        calls.clear()
        result = minimize(objective, [0.0], method=method, max_iterations=cap, seed=0, options={"tol": 1e-12})
        assert len(calls) == cap and result.iterations == cap
        assert len(result.x) == 1


def test_cobyla_raises_no_warning_about_a_small_budget(recwarn):
    minimize(NoisyQuadratic(), np.zeros(4), method="cobyla", max_iterations=2)
    assert [str(warning.message) for warning in recwarn.list] == []


# --- stopping from inside the objective ---------------------------------------------------------------


@pytest.mark.parametrize("method", optimizers.METHODS)
def test_run_cancelled_from_the_objective_propagates(method):
    calls = []

    def objective(points):
        calls.append(len(points))
        if len(calls) == 3:
            raise RunCancelled("the run was cancelled")
        return [distance_squared(point) for point in points]

    with pytest.raises(RunCancelled, match="the run was cancelled"):
        minimize(objective, np.zeros(4), method=method, max_iterations=50, seed=1)
    assert len(calls) == 3  # nothing was asked for after the cancellation


@pytest.mark.parametrize("method", optimizers.METHODS)
def test_any_other_exception_from_the_objective_propagates_unchanged(method):
    class EngineDied(RuntimeError):
        pass

    def objective(points):
        raise EngineDied("no engine")

    with pytest.raises(EngineDied, match="no engine"):
        minimize(objective, [0.0, 0.0], method=method, max_iterations=5)


# --- bad input --------------------------------------------------------------------------------------


def test_bad_arguments_are_refused():
    objective = NoisyQuadratic()
    with pytest.raises(ValueError, match="unknown optimiser 'adam'; the methods are: cobyla, spsa"):
        minimize(objective, [0.0], method="adam", max_iterations=5)
    with pytest.raises(ValueError, match="max_iterations must be at least 1"):
        minimize(objective, [0.0], method="spsa", max_iterations=0)
    with pytest.raises(ValueError, match="non-empty list of finite numbers"):
        minimize(objective, [], method="cobyla", max_iterations=5)
    with pytest.raises(ValueError, match="non-empty list of finite numbers"):
        minimize(objective, [0.0, math.nan], method="cobyla", max_iterations=5)
    assert objective.batches == []


@pytest.mark.parametrize("method", optimizers.METHODS)
def test_an_objective_that_answers_badly_is_refused(method):
    with pytest.raises(ValueError, match="returned 3 values for"):
        minimize(lambda points: [0.0, 0.0, 0.0], [0.0, 0.0], method=method, max_iterations=5)
    with pytest.raises(ValueError, match="not a finite number"):
        minimize(lambda points: [math.nan] * len(points), [0.0, 0.0], method=method, max_iterations=5)


def test_the_objective_cannot_disturb_the_optimiser_by_changing_its_points():
    def objective(points):
        values = [distance_squared(point) for point in points]
        for point in points:
            point[:] = 99.0
        return values

    result = minimize(objective, np.zeros(4), method="spsa", max_iterations=20, seed=2)
    assert max(abs(value) for value in result.x) < 5.0


# --- shots for the final point ------------------------------------------------------------------------


@pytest.mark.parametrize("version", ["1.15.3", "1.14.0", "1.9.3", "0.19.1", "1.15.0rc2"])
def test_cobyla_refuses_to_start_on_a_scipy_that_would_serialise_the_process(monkeypatch, version):
    """Below 1.16 SciPy runs COBYLA under one lock for the whole process: refuse, do not queue up."""
    import scipy

    monkeypatch.setattr(scipy, "__version__", version)
    objective = NoisyQuadratic()
    with pytest.raises(optimizers.OptimizerUnavailable) as raised:
        minimize(objective, [0.0, 0.0, 0.0, 0.0], method="cobyla", max_iterations=5)
    message = str(raised.value)
    assert "1.16" in message and version in message and "spsa" in message
    assert objective.batches == [], "nothing may be evaluated before the refusal"
    assert isinstance(raised.value, RuntimeError)


@pytest.mark.parametrize("version", ["1.16.0", "1.16.0rc1", "1.18.1", "2.0.0", "1.17.0.dev0+git20260101"])
def test_cobyla_starts_on_a_scipy_new_enough(monkeypatch, version):
    import scipy

    monkeypatch.setattr(scipy, "__version__", version)
    result = minimize(NoisyQuadratic(), [0.0, 0.0, 0.0, 0.0], method="cobyla", max_iterations=3)
    assert result.iterations == 3


def test_a_scipy_version_that_cannot_be_read_is_not_refused(monkeypatch):
    """Only a version known to be too old is refused; an unusual version string is given the benefit."""
    import scipy

    monkeypatch.setattr(scipy, "__version__", "unknown")
    assert minimize(NoisyQuadratic(), [0.0, 0.0, 0.0, 0.0], method="cobyla", max_iterations=2).iterations == 2


def test_spsa_does_not_care_which_scipy_is_installed(monkeypatch):
    import scipy

    monkeypatch.setattr(scipy, "__version__", "1.10.0")
    assert minimize(NoisyQuadratic(), [0.0, 0.0, 0.0, 0.0], method="spsa", max_iterations=2).iterations == 2


def test_the_package_declares_the_scipy_floor_the_optimiser_enforces():
    import tomllib
    from pathlib import Path

    pyproject = tomllib.loads((Path(__file__).resolve().parent.parent / "pyproject.toml").read_text())
    floor = ".".join(str(part) for part in optimizers.MIN_SCIPY_FOR_COBYLA)
    assert f"scipy>={floor}" in pyproject["project"]["dependencies"]


def test_final_shots():
    assert optimizers.FINAL_SHOTS_FACTOR == 4
    assert optimizers.final_shots(1) == 4
    assert optimizers.final_shots(1024) == 4096
    assert optimizers.final_shots(250_000) == optimizers.MAX_FINAL_SHOTS == 1_000_000
    assert optimizers.final_shots(300_000) == 1_000_000
    # more shots per iteration than the cap: the final point still gets no fewer than an iteration
    assert optimizers.final_shots(2_000_000) == 2_000_000


# --- what the module needs --------------------------------------------------------------------------


def test_spsa_needs_no_scipy_and_the_module_imports_neither_prefect_nor_qiskit():
    code = """
        import sys
        for blocked in ("scipy", "prefect", "qiskit", "qiskit_aer"):
            sys.modules[blocked] = None      # makes "import <blocked>" raise ImportError
        from qbitbridge.algorithms.optimizers import minimize
        result = minimize(lambda points: [float(p[0] ** 2) for p in points], [1.0], method="spsa",
                          max_iterations=5, seed=1)
        assert result.iterations == 5
        try:
            minimize(lambda points: [0.0], [1.0], method="cobyla", max_iterations=5)
        except ImportError:
            print("ok")
        """
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=300, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().endswith("ok")
