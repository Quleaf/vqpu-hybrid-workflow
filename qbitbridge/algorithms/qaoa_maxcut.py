"""QAOA for Max-Cut: split the nodes of a graph into two sides so that as many edges as possible cross.

The quantum approximate optimisation algorithm uses one qubit per node. Its circuit puts every
qubit in an equal superposition and then applies ``p`` layers; layer ``l`` is

* ``exp(-i gamma_l Z_i Z_j)`` on every edge ``(i, j)``, which gives each assignment of the nodes a
  phase that depends on how many edges it cuts, and
* ``RX(2 beta_l)`` on every qubit, which lets assignments interfere.

Measuring gives one assignment per shot. A classical optimiser adjusts the ``2 p`` angles so that
the average number of cut edges, estimated from the counts, is as large as it can be.

Bit order follows Qiskit throughout: node ``i`` is qubit ``i``, so in a measured bitstring the
rightmost character is node 0. A character says which side of the cut its node is on.

With this circuit, good angles have ``gamma`` and ``beta`` of opposite signs: a positive ``gamma``
lowers the phase of the assignments that cut fewer edges, and a negative ``beta`` then turns that
into a larger probability for the ones that cut more. The starting angles are a fixed linear ramp
of that kind (:func:`initial_angles`).

Everything here except ``optimise`` and ``run`` is pure and needs neither Prefect nor a simulator.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal
from collections.abc import Mapping, Callable, Sequence

import numpy as np
import pydantic

from .base import (
    Limits,
    RunPlan,
    OutputSpec,
    ParamError,
    AlgorithmSpec,
    describe_validation_error,
)
from .outputs import (
    LOGICAL_CIRCUIT,
    text_value,
    table_value,
    counts_value,
    scalar_value,
    series_value,
    circuit_value,
)
from .registry import register
from .optimizers import (
    EVALUATIONS_PER_ITERATION,
    OptimizeResult,
    minimize,
    final_shots,
)

if TYPE_CHECKING:  # pragma: no cover
    from qiskit import QuantumCircuit

    from .context import FlowContext

__all__ = [
    "BRUTE_FORCE_NODES",
    "INITIAL_RAMP",
    "LIMITS",
    "MAX_LAYERS",
    "SPEC",
    "EdgeListGraph",
    "PresetGraph",
    "QaoaMaxcutParams",
    "analyse_counts",
    "build_circuit",
    "cut_value",
    "expected_cut",
    "graph_edges",
    "initial_angles",
    "maximum_cut",
    "optimise",
    "plan",
    "random_guess_ratio",
    "run",
]

LIMITS = Limits(max_qubits=20, max_circuits=2000, max_iterations=200, max_parallel=4, max_run_seconds=3600)

MAX_LAYERS = 8

# Largest graph whose maximum cut is found by trying every assignment: 2^15 of them at 16 nodes.
BRUTE_FORCE_NODES = 16

# The starting angles ramp linearly over this many radians (see initial_angles).
INITIAL_RAMP = 0.5

Edge = tuple[int, int]
# One point of the search: (the gamma of every layer, the beta of every layer).
Angles = tuple[list[float], list[float]]


class PresetGraph(pydantic.BaseModel):
    """A graph chosen by its shape."""

    model_config = pydantic.ConfigDict(extra="forbid", title="Named graph")

    kind: Literal["ring", "path", "complete", "star"] = pydantic.Field(
        title="Shape",
        description=(
            'The shape of the graph. "ring": every node is joined to the next and the last to the first. '
            '"path": every node is joined to the next. "complete": every node is joined to every other. '
            '"star": node 0 is joined to every other node.'
        ),
    )
    nodes: int = pydantic.Field(
        ge=2,
        le=LIMITS.max_qubits,
        title="Nodes",
        description="The number of nodes. The circuit uses one qubit per node. A ring needs at least 3.",
    )

    @pydantic.model_validator(mode="after")
    def _a_ring_closes(self) -> PresetGraph:
        if self.kind == "ring" and self.nodes < 3:
            raise ParamError(
                'a ring needs at least 3 nodes; for 2 nodes use {"kind": "path", "nodes": 2}, which is one edge'
            )
        return self


class EdgeListGraph(pydantic.BaseModel):
    """A graph given by its edges."""

    model_config = pydantic.ConfigDict(extra="forbid", title="Graph given by its edges")

    nodes: int = pydantic.Field(
        ge=2,
        le=LIMITS.max_qubits,
        title="Nodes",
        description="The number of nodes, numbered from 0. The circuit uses one qubit per node.",
    )
    edges: list[tuple[int, int]] = pydantic.Field(
        min_length=1,
        max_length=LIMITS.max_qubits * (LIMITS.max_qubits - 1) // 2,
        title="Edges",
        description=(
            "The edges, each a pair of node numbers such as [0, 1]. Edges have no direction: [0, 1] and "
            "[1, 0] are the same edge. An edge may not join a node to itself, and may be listed only once."
        ),
        examples=[[[0, 1], [1, 2]]],
    )

    @pydantic.field_validator("edges", mode="before")
    @classmethod
    def _explain_bad_edges(cls, value: Any) -> Any:
        # Runs before the schema's own checks, so the user reads a sentence about edges.
        if isinstance(value, (str, Mapping)) or not isinstance(value, Sequence):
            raise ParamError("give the edges as a list of pairs of node numbers, for example [[0, 1], [1, 2]]")
        if not value:
            raise ParamError("the graph has no edges; give at least one, for example [[0, 1]]")
        for edge in value:
            is_pair = isinstance(edge, Sequence) and not isinstance(edge, str) and len(edge) == 2
            if not is_pair or not all(isinstance(node, int) and not isinstance(node, bool) for node in edge):
                raise ParamError(f"an edge is a pair of whole node numbers such as [0, 1]; got {edge!r}")
        return [tuple(edge) for edge in value]

    @pydantic.model_validator(mode="after")
    def _edges_fit_the_graph(self) -> EdgeListGraph:
        seen: set[Edge] = set()
        for first, second in self.edges:
            for node in (first, second):
                if not 0 <= node < self.nodes:
                    raise ParamError(
                        f"edge [{first}, {second}] names node {node}, but with {self.nodes} nodes the "
                        f"node numbers run from 0 to {self.nodes - 1}"
                    )
            if first == second:
                raise ParamError(f"edge [{first}, {second}] joins node {first} to itself; remove it")
            edge = (min(first, second), max(first, second))
            if edge in seen:
                raise ParamError(
                    f"the edge between nodes {edge[0]} and {edge[1]} is listed more than once; list each edge once"
                )
            seen.add(edge)
        return self


def _one_of(schema: dict) -> None:
    # The alternatives exclude each other, so say so: form generators offer a oneOf as a choice.
    if "anyOf" in schema:
        schema["oneOf"] = schema.pop("anyOf")


class QaoaMaxcutParams(pydantic.BaseModel):
    """Parameters of the QAOA Max-Cut template."""

    model_config = pydantic.ConfigDict(extra="forbid", title="QAOA Max-Cut parameters")

    graph: PresetGraph | EdgeListGraph = pydantic.Field(
        title="Graph",
        description=(
            'The graph to cut: either a named shape with a number of nodes, such as {"kind": "ring", '
            '"nodes": 4}, or a number of nodes and a list of edges, such as {"nodes": 3, "edges": '
            "[[0, 1], [1, 2]]}. Node i is qubit i, so in a measured bitstring the rightmost character "
            "is node 0."
        ),
        examples=[{"kind": "ring", "nodes": 4}],
        json_schema_extra=_one_of,
    )
    layers: int = pydantic.Field(
        default=1,
        ge=1,
        le=MAX_LAYERS,
        title="Layers",
        description=(
            "The number p of QAOA layers. Each layer adds two angles to optimise and one gate per edge "
            "and per node; more layers can reach a better cut and take more iterations to tune."
        ),
    )
    optimizer: Literal["cobyla", "spsa"] = pydantic.Field(
        default="cobyla",
        title="Optimiser",
        description=(
            'How the angles are adjusted. "cobyla" runs one circuit per iteration and may stop before '
            'the last iteration once its steps have become small. "spsa" runs two circuits per iteration, '
            "always uses every iteration, and copes better with noisy results."
        ),
    )
    max_iterations: int = pydantic.Field(
        default=60,
        ge=1,
        le=LIMITS.max_iterations,
        title="Iterations",
        description="The most optimiser iterations to run.",
    )
    seed: int | None = pydantic.Field(
        default=None,
        ge=0,
        title="Optimiser seed",
        description=(
            'Seeds the random directions "spsa" tries, so that a run can be repeated; leave it out for '
            'different ones each run. "cobyla" makes no random choices. The starting angles never depend '
            "on it, and the simulator has its own seed."
        ),
    )

    @pydantic.field_validator("graph", mode="before")
    @classmethod
    def _a_named_shape_or_edges(cls, value: Any) -> Any:
        if isinstance(value, (PresetGraph, EdgeListGraph)):
            return value
        if isinstance(value, Mapping) and ("kind" in value or "edges" in value):
            model = PresetGraph if "kind" in value else EdgeListGraph
            try:
                return model.model_validate(dict(value))
            except pydantic.ValidationError as error:
                raise ParamError(describe_validation_error(error)) from None
        raise ParamError(
            'must be a named shape such as {"kind": "ring", "nodes": 4} or a list of edges such as '
            '{"nodes": 3, "edges": [[0, 1], [1, 2]]}'
        )


# --- the graph -------------------------------------------------------------------------------


def graph_edges(graph: PresetGraph | EdgeListGraph) -> list[Edge]:
    """The edges of ``graph`` as sorted pairs ``(i, j)`` with ``i < j``."""
    nodes = graph.nodes
    if isinstance(graph, EdgeListGraph):
        edges = [(min(first, second), max(first, second)) for first, second in graph.edges]
    elif graph.kind == "ring":
        edges = [(min(node, (node + 1) % nodes), max(node, (node + 1) % nodes)) for node in range(nodes)]
    elif graph.kind == "path":
        edges = [(node, node + 1) for node in range(nodes - 1)]
    elif graph.kind == "complete":
        edges = [(first, second) for first in range(nodes) for second in range(first + 1, nodes)]
    else:  # star
        edges = [(0, node) for node in range(1, nodes)]
    return sorted(edges)


def cut_value(bitstring: str, edges: Sequence[Edge]) -> int:
    """The number of edges whose two nodes are on different sides in ``bitstring``.

    The rightmost character is node 0, so node ``i`` is ``bitstring[-1 - i]``.
    """
    sides = bitstring.replace(" ", "")[::-1]
    return sum(1 for first, second in edges if sides[first] != sides[second])


def _cut_values(assignments: np.ndarray, edges: Sequence[Edge]) -> np.ndarray:
    """The cut value of many assignments at once; bit ``i`` of an assignment is node ``i``'s side."""
    cuts = np.zeros(assignments.shape, dtype=np.int64)
    for first, second in edges:
        cuts += ((assignments >> first) ^ (assignments >> second)) & 1
    return cuts


def maximum_cut(num_nodes: int, edges: Sequence[Edge]) -> tuple[int, str]:
    """The largest cut of the graph and one assignment that reaches it, by trying every assignment.

    Swapping the two sides does not change a cut, so the last node is kept on side 0 and
    ``2 ** (num_nodes - 1)`` assignments are tried. Of the best ones the smallest bitstring is returned.

    Raises:
        ValueError: more than :data:`BRUTE_FORCE_NODES` nodes.
    """
    if num_nodes > BRUTE_FORCE_NODES:
        raise ValueError(
            f"the maximum cut is found by trying every assignment, which is limited to {BRUTE_FORCE_NODES} nodes; "
            f"got {num_nodes}"
        )
    assignments = np.arange(2 ** (num_nodes - 1), dtype=np.int64)
    cuts = _cut_values(assignments, edges)
    best = int(np.argmax(cuts))  # the first maximum, so the smallest bitstring
    return int(cuts[best]), format(best, f"0{num_nodes}b")


def random_guess_ratio(num_edges: int, maximum: int) -> float:
    """The approximation ratio of picking every node's side by the toss of a coin.

    An edge is cut when its two nodes land on different sides, which happens half of the time, so
    half of the edges are cut on average.
    """
    return num_edges / 2 / maximum


# --- the angles and the circuit --------------------------------------------------------------


def initial_angles(layers: int) -> Angles:
    """The angles the optimiser starts from: a linear ramp, the same for every graph.

    For layer ``l = 0 .. p-1`` with ``t = (l + 1/2) / p``,

        gamma_l = +INITIAL_RAMP * t          beta_l = -INITIAL_RAMP * (1 - t)

    so the phases of the cut grow from layer to layer while the mixing dies away, as in a slow
    change from the mixing Hamiltonian to the cut Hamiltonian cut into ``p`` steps. For one layer
    this is ``gamma = 0.25``, ``beta = -0.25``.
    """
    fractions = [(layer + 0.5) / layers for layer in range(layers)]
    return [INITIAL_RAMP * t for t in fractions], [-INITIAL_RAMP * (1.0 - t) for t in fractions]


def build_circuit(
    num_nodes: int, edges: Sequence[Edge], gammas: Sequence[float], betas: Sequence[float]
) -> QuantumCircuit:
    """The QAOA circuit: Hadamards, then for each layer the cut phases and the mixing rotations, then measure.

    Layer ``l`` applies ``RZZ(2 gammas[l])``, which is ``exp(-i gammas[l] Z_i Z_j)``, on every edge
    and ``RX(2 betas[l])`` on every qubit. Qubit ``i`` is node ``i`` and is measured into classical
    bit ``i``.
    """
    from qiskit import QuantumCircuit

    if len(gammas) != len(betas):
        raise ValueError(f"every layer needs a gamma and a beta; got {len(gammas)} gammas and {len(betas)} betas")
    circuit = QuantumCircuit(num_nodes, num_nodes, name="qaoa-maxcut")
    circuit.h(range(num_nodes))
    for gamma, beta in zip(gammas, betas):
        for first, second in edges:
            circuit.rzz(2.0 * float(gamma), first, second)
        circuit.rx(2.0 * float(beta), range(num_nodes))
    circuit.measure(range(num_nodes), range(num_nodes))
    return circuit


# --- the analysis ----------------------------------------------------------------------------


def _cuts_and_counts(counts: Mapping[str, int], edges: Sequence[Edge]) -> tuple[list[str], np.ndarray, np.ndarray]:
    bitstrings = [str(key).replace(" ", "") for key in counts]
    assignments = np.array([int(bitstring, 2) for bitstring in bitstrings], dtype=np.int64)
    weights = np.array([int(count) for count in counts.values()], dtype=np.int64)
    return bitstrings, _cut_values(assignments, edges), weights


def expected_cut(counts: Mapping[str, int], edges: Sequence[Edge]) -> float:
    """The average cut value over the shots in ``counts``; 0 when there are none."""
    _, cuts, weights = _cuts_and_counts(counts, edges)
    shots = int(weights.sum())
    return float((cuts * weights).sum() / shots) if shots else 0.0


def analyse_counts(counts: Mapping[str, int], edges: Sequence[Edge]) -> dict[str, Any]:
    """What a sample says about the cut.

    Returns:
        ``{"shots", "expected_cut", "cut_value", "best_bitstring", "best_count"}``: the number of
        shots, the average cut value, the largest cut value that was measured, the most frequent
        bitstring with that cut value (the smallest one on a tie), and how often it was measured.
    """
    bitstrings, cuts, weights = _cuts_and_counts(counts, edges)
    shots = int(weights.sum())
    measured = [index for index in range(len(bitstrings)) if weights[index] > 0]
    if not measured:
        return {"shots": 0, "expected_cut": 0.0, "cut_value": 0, "best_bitstring": "", "best_count": 0}
    largest = max(int(cuts[index]) for index in measured)
    best = min(
        (index for index in measured if int(cuts[index]) == largest),
        key=lambda index: (-int(weights[index]), bitstrings[index]),
    )
    return {
        "shots": shots,
        "expected_cut": float((cuts * weights).sum() / shots),
        "cut_value": largest,
        "best_bitstring": bitstrings[best],
        "best_count": int(weights[best]),
    }


def _cost_curve(curve: Sequence[float], maximum: int | None) -> dict:
    iterations = list(range(1, len(curve) + 1))
    series = [("expected cut", iterations, list(curve))]
    if maximum is not None:
        series.append(("maximum cut", iterations, [maximum] * len(curve)))
    return series_value("Iteration", "Expected cut", series)


# --- the template ----------------------------------------------------------------------------


def plan(params: QaoaMaxcutParams) -> RunPlan:
    """One qubit per node; one circuit per point the optimiser asks for, plus the final sample."""
    per_iteration = EVALUATIONS_PER_ITERATION[params.optimizer]
    return RunPlan(
        num_qubits=params.graph.nodes,
        num_circuits=params.max_iterations * per_iteration + 1,
        iterations=params.max_iterations,
    )


def optimise(
    params: QaoaMaxcutParams,
    ctx: FlowContext,
    evaluate: Callable[[list[Angles]], Sequence[float]],
    num_edges: int,
    maximum: int | None = None,
) -> tuple[OptimizeResult, list[float]]:
    """Tune the angles, one step of the run per optimiser iteration.

    Each iteration opens a step, hands the points the optimiser asks for to ``evaluate`` together,
    reports the iteration's expected cut in the step's detail (``iteration``, ``objective``) and
    publishes the ``cost_curve`` output as it stands. A cancelled run stops at the next iteration,
    or at once when the cancellation arrives while an iteration's circuits are running.

    Args:
        params: the template's parameters.
        ctx: the run's context.
        evaluate: ``evaluate(points) -> expected cuts``, one per point, where a point is
            ``(gammas, betas)``. ``run`` passes a function that executes the circuits; a test may
            pass any function of the angles.
        num_edges: the number of edges. The optimiser is given the fraction of edges that is cut,
            so that its step sizes do not depend on the size of the graph.
        maximum: the maximum cut when it is known, drawn in the curve as a constant.

    Returns:
        The optimiser's result, whose ``x`` holds the gammas followed by the betas, and the expected
        cut of every iteration.
    """
    layers = params.layers
    curve: list[float] = []

    def negative_cut_fractions(points: list[np.ndarray]) -> list[float]:
        iteration = len(curve) + 1
        with ctx.step("iteration", f"Optimiser iteration {iteration}", kind="circuits", iteration=iteration) as step:
            cuts = [float(cut) for cut in evaluate([_split(point, layers) for point in points])]
            # a cancellation that arrived while the circuits ran ends the loop here, not an iteration later
            ctx.check_cancelled()
            # the value of an iteration is the mean over the points it asked for (see optimizers)
            value = sum(cuts) / len(cuts)
            step.update(objective=value)
        curve.append(value)
        ctx.output("cost_curve", _cost_curve(curve, maximum))
        return [-cut / num_edges for cut in cuts]

    gammas, betas = initial_angles(layers)
    result = minimize(
        negative_cut_fractions,
        gammas + betas,
        method=params.optimizer,
        max_iterations=params.max_iterations,
        seed=params.seed,
    )
    return result, curve


def _split(point: Sequence[float] | np.ndarray, layers: int) -> Angles:
    values = [float(value) for value in point]
    return values[:layers], values[layers:]


def run(params: QaoaMaxcutParams, ctx: FlowContext) -> dict[str, Any]:
    """Check that the circuits fit, optimise the angles one iteration per step, then sample at the final angles."""
    num_nodes = params.graph.nodes

    with ctx.step("build", "Build the graph", nodes=num_nodes, layers=params.layers) as step:
        edges = graph_edges(params.graph)
        maximum = maximum_cut(num_nodes, edges)[0] if num_nodes <= BRUTE_FORCE_NODES else None
        step.update(edges=len(edges))
        if maximum is not None:
            step.update(maximum_cut=maximum)

    shots = final_shots(ctx.shots)
    with ctx.step("check", "Check that the circuits fit the back end", shots=shots) as step:
        # Every circuit of the run has the same gates, at other angles, and the last one the most shots.
        circuit = build_circuit(num_nodes, edges, *initial_angles(params.layers))
        step.update(num_qubits=ctx.check_circuit(circuit, shots))

    def evaluate(points: list[Angles]) -> list[float]:
        circuits = [build_circuit(num_nodes, edges, gammas, betas) for gammas, betas in points]
        return [expected_cut(counts, edges) for counts in ctx.execute(circuits)]

    result, curve = optimise(params, ctx, evaluate, len(edges), maximum)
    gammas, betas = _split(result.x, params.layers)

    with ctx.step("sample", "Sample the circuit at the final angles", kind="circuits", shots=shots):
        circuit = build_circuit(num_nodes, edges, gammas, betas)
        (counts,) = ctx.execute([circuit], shots=shots)

    with ctx.step("analyse", "Read the best cut from the sample") as step:
        analysis = analyse_counts(counts, edges)
        step.update(
            expected_cut=analysis["expected_cut"],
            cut_value=analysis["cut_value"],
            best_cut=analysis["best_bitstring"],
        )

    outputs = {
        "cost_curve": _cost_curve(curve, maximum),
        "best_cut": text_value(
            f"{analysis['best_bitstring']} cuts {analysis['cut_value']} of the {len(edges)} edges; it was "
            f"measured in {analysis['best_count']} of {analysis['shots']} shots. The rightmost character is "
            "node 0, and the characters 0 and 1 are the two sides of the cut."
        ),
        "cut_value": scalar_value(analysis["cut_value"], "edges"),
    }
    if maximum is not None:
        # without the maximum there is nothing to divide by, and these two are left out
        outputs["approximation_ratio"] = scalar_value(analysis["expected_cut"] / maximum)
        outputs["random_guess_ratio"] = scalar_value(random_guess_ratio(len(edges), maximum))
    outputs["counts"] = counts_value(counts, analysis["shots"])
    outputs["angles"] = table_value(
        ["layer", "gamma", "beta"],
        [[layer + 1, gamma, beta] for layer, (gamma, beta) in enumerate(zip(gammas, betas))],
    )
    outputs["circuit"] = circuit_value(circuit)
    return outputs


SPEC = register(
    AlgorithmSpec(
        id="qaoa-maxcut",
        version="1.1.0",
        title="QAOA for Max-Cut",
        summary=(
            "Looks for a way to split the nodes of a graph into two sides so that as many edges as possible "
            "cross between them. A layered circuit with one qubit per node is tuned by a classical optimiser, "
            "one iteration at a time, to raise the average number of cut edges; the circuit at the final "
            "angles is then sampled with four times the shots, and the best cut it produced is reported. For graphs "
            "small enough to check every split, the average cut is compared with the true maximum and with what "
            "random guessing gives."
        ),
        category="variational",
        params_model=QaoaMaxcutParams,
        outputs=(
            OutputSpec(
                "cost_curve",
                "Expected cut against iterations",
                "series",
                'The average number of cut edges at each optimiser iteration ("expected cut"), and the largest '
                'cut the graph has ("maximum cut") when the graph is small enough to find it by trying every split. '
                'With the "spsa" optimiser a value is the mean of the two points it measured to either side of its '
                "current angles, not a measurement at those angles.",
            ),
            OutputSpec(
                "best_cut",
                "Best cut found",
                "text",
                "The most frequently measured bitstring among those that cut the most edges in the final "
                "sample, which has four times the shots of an iteration (at most 1 000 000), with the number of "
                "edges it cuts. The rightmost character is node 0. On a small graph that many random guesses "
                "contain a maximum cut as well, so a good best cut does not show that the optimisation worked: "
                "compare the approximation ratio with that of random guessing.",
            ),
            OutputSpec(
                "cut_value",
                "Best cut value",
                "scalar",
                "The largest number of cut edges of any single bitstring in the final sample. Random guessing "
                "finds the same on a small graph (see the best cut).",
            ),
            OutputSpec(
                "approximation_ratio",
                "Approximation ratio",
                "scalar",
                "The average number of cut edges in the final sample divided by the maximum cut. It shows an "
                "effect of the circuit only as far as it is above the ratio of random guessing. Left out "
                "when the graph is too large for the maximum cut to be found by trying every split.",
            ),
            OutputSpec(
                "random_guess_ratio",
                "Approximation ratio of random guessing",
                "scalar",
                "The approximation ratio when every node's side is picked by the toss of a coin: half of the "
                "edges are cut on average, whatever the graph. Worked out, not measured. Left out together with "
                "the approximation ratio.",
            ),
            OutputSpec(
                "counts",
                "Measured bitstrings",
                "counts",
                "How often each bitstring was measured in the final sample, which has four times the shots of an "
                "iteration (at most 1 000 000).",
            ),
            OutputSpec(
                "angles",
                "Final angles",
                "table",
                "The gamma and beta of every layer, in radians, at which the final sample was taken. With the "
                '"cobyla" optimiser these are the ones with the best measured value of all iterations, not those of '
                'the last; with "spsa" they are the ones it reached after its last step.',
            ),
            OutputSpec(
                "circuit", "Circuit", "circuit", f"The circuit at the final angles, as OpenQASM 3. {LOGICAL_CIRCUIT}"
            ),
        ),
        limits=LIMITS,
        run=run,
        plan=plan,
    )
)
