"""The QAOA Max-Cut template.

The graph, the cut arithmetic, the circuit's structure and the flow of a run are tested here with the
stand-in engine or with a classical function in place of the circuits. The tests marked ``sim`` run
the circuits on a real engine and belong on a cluster.
"""

import json
import math
import itertools
import dataclasses

import numpy as np
import pytest

from qbitbridge.sim import BackendSpec
from qbitbridge.algorithms import qaoa_maxcut as qaoa
from qbitbridge.sim.testing import fake_engine
from qbitbridge.algorithms.base import (
    Limits,
    RunPlan,
    ParamError,
    RunCancelled,
    LimitExceeded,
    check_plan,
    validate_output,
    validate_params,
)
from qbitbridge.algorithms.context import FlowContext
from qbitbridge.algorithms.registry import get_algorithm
from qbitbridge.algorithms.optimizers import final_shots

pytest.importorskip("qiskit")

SPEC = qaoa.SPEC

RING_4 = {"kind": "ring", "nodes": 4}
PATH_3 = {"kind": "path", "nodes": 3}
STAR_4 = {"kind": "star", "nodes": 4}  # node 0 in the middle: reads differently backwards
STAR_4_EDGES = [(0, 1), (0, 2), (0, 3)]


def params_of(**values):
    return validate_params(SPEC, values)


def qubit_indices(circuit, instruction) -> list[int]:
    return [circuit.find_bit(qubit).index for qubit in instruction.qubits]


def gate_trace(circuit) -> list[tuple[str, tuple[int, ...]]]:
    return [(instruction.operation.name, tuple(qubit_indices(circuit, instruction))) for instruction in circuit.data]


def assert_outputs_have_their_declared_shapes(spec, outputs, missing=()) -> None:
    declared = {output.key: output for output in spec.outputs}
    assert set(outputs) == set(declared) - set(missing)
    for key, value in outputs.items():
        validate_output(declared[key], value)
    json.dumps(outputs, allow_nan=False)


def one_layer_cut(edges, gamma: float, beta: float) -> float:
    """The expected cut of the one-layer circuit on a graph without triangles, in closed form.

    Moving ``Z_i Z_j`` back through ``RX(2 beta)`` on every qubit and ``exp(-i gamma Z Z)`` on every
    edge, and keeping what survives in the state of all ``|+>``, gives

        <Z_i Z_j> = 1/2 sin(4 beta) sin(2 gamma) (cos(2 gamma)^(d_i - 1) + cos(2 gamma)^(d_j - 1))

    for an edge between nodes of degrees ``d_i`` and ``d_j`` that share no neighbour; an edge is cut
    with probability ``(1 - <Z_i Z_j>) / 2``. On a ring that is ``1/2 - 1/4 sin(4 beta) sin(4 gamma)``
    per edge, largest (3/4) at ``gamma = pi/8, beta = -pi/8``. The ``sim`` tests hold a real engine
    to this formula.
    """
    degree: dict[int, int] = {}
    for first, second in edges:
        degree[first] = degree.get(first, 0) + 1
        degree[second] = degree.get(second, 0) + 1
    cos = math.cos(2 * gamma)
    total = 0.0
    for first, second in edges:
        correlation = (
            0.5 * math.sin(4 * beta) * math.sin(2 * gamma) * (cos ** (degree[first] - 1) + cos ** (degree[second] - 1))
        )
        total += 0.5 * (1.0 - correlation)
    return total


def angles_of(circuit) -> tuple[list[float], list[float]]:
    """The gammas and betas a circuit was built with, read back from its gates."""
    gammas, betas = [], []
    previous = None
    for instruction in circuit.data:
        name = instruction.operation.name
        if name in ("rzz", "rx") and name != previous:
            (gammas if name == "rzz" else betas).append(float(instruction.operation.params[0]) / 2.0)
        previous = name
    return gammas, betas


def one_layer_engine(edges, best: str):
    """Counts for the stand-in engine whose average cut follows :func:`one_layer_cut`, to the nearest shot.

    The shots are shared between ``best``, a bitstring that cuts the most edges, and all zeros,
    which cuts none.
    """
    best_value = qaoa.cut_value(best, edges)

    def counts(circuit, shots, seed):
        (gamma,), (beta,) = angles_of(circuit)
        hits = round(shots * one_layer_cut(edges, gamma, beta) / best_value)
        answer = {best: hits, "0" * len(best): shots - hits}
        return {bitstring: count for bitstring, count in answer.items() if count}

    return counts


# --- the description -------------------------------------------------------------------------------


def test_spec():
    assert get_algorithm("qaoa-maxcut") is SPEC
    assert (SPEC.id, SPEC.version, SPEC.category) == ("qaoa-maxcut", "1.1.0", "variational")
    assert SPEC.limits == Limits(
        max_qubits=20, max_circuits=2000, max_iterations=200, max_parallel=4, max_run_seconds=3600
    )
    assert [(output.key, output.type) for output in SPEC.outputs] == [
        ("cost_curve", "series"),
        ("best_cut", "text"),
        ("cut_value", "scalar"),
        ("approximation_ratio", "scalar"),
        ("random_guess_ratio", "scalar"),
        ("counts", "counts"),
        ("angles", "table"),
        ("circuit", "circuit"),
    ]
    assert SPEC.title and SPEC.summary
    assert all(output.title and output.description for output in SPEC.outputs)


def test_descriptions_say_what_a_good_looking_number_does_not_show():
    described = {output.key: output.description for output in SPEC.outputs}
    assert "random guesses contain a maximum cut" in described["best_cut"]
    assert "four times the shots" in described["best_cut"] and "four times the shots" in described["counts"]
    assert "above the ratio of random guessing" in described["approximation_ratio"]
    assert "mean of the two points" in described["cost_curve"]
    assert "best measured value of all iterations, not those of the last" in described["angles"]
    assert "logical circuit" in described["circuit"]


def test_the_ratio_of_random_guessing_is_the_average_over_every_split():
    for graph in (RING_4, STAR_4, {"kind": "complete", "nodes": 5}):
        parsed = params_of(graph=graph).graph
        edges = qaoa.graph_edges(parsed)
        maximum, _ = qaoa.maximum_cut(parsed.nodes, edges)
        every_split = [qaoa.cut_value(format(index, f"0{parsed.nodes}b"), edges) for index in range(2**parsed.nodes)]
        average = sum(every_split) / len(every_split)
        assert qaoa.random_guess_ratio(len(edges), maximum) == pytest.approx(average / maximum)


def test_parameter_schema_drives_a_form():
    schema = SPEC.describe()["params_schema"]
    assert schema["required"] == ["graph"] and schema["additionalProperties"] is False
    properties = schema["properties"]
    assert list(properties) == ["graph", "layers", "optimizer", "max_iterations", "seed"]
    for prop in properties.values():
        assert prop["title"] and prop["description"]

    graph = properties["graph"]
    assert "anyOf" not in graph
    assert graph["oneOf"] == [{"$ref": "#/$defs/PresetGraph"}, {"$ref": "#/$defs/EdgeListGraph"}]
    assert "rightmost character is node 0" in graph["description"]

    preset = schema["$defs"]["PresetGraph"]
    assert preset["required"] == ["kind", "nodes"] and preset["additionalProperties"] is False
    assert preset["properties"]["kind"]["enum"] == ["ring", "path", "complete", "star"]
    assert (preset["properties"]["nodes"]["minimum"], preset["properties"]["nodes"]["maximum"]) == (2, 20)

    explicit = schema["$defs"]["EdgeListGraph"]
    assert explicit["required"] == ["nodes", "edges"] and explicit["additionalProperties"] is False
    assert (explicit["properties"]["nodes"]["minimum"], explicit["properties"]["nodes"]["maximum"]) == (2, 20)
    edges = explicit["properties"]["edges"]
    assert edges["type"] == "array" and (edges["minItems"], edges["maxItems"]) == (1, 190)
    assert edges["items"]["prefixItems"] == [{"type": "integer"}, {"type": "integer"}]
    assert (edges["items"]["minItems"], edges["items"]["maxItems"]) == (2, 2)
    for model in (preset, explicit):
        for prop in model["properties"].values():
            assert prop["title"] and prop["description"]

    assert (properties["layers"]["default"], properties["layers"]["minimum"], properties["layers"]["maximum"]) == (
        1,
        1,
        8,
    )
    assert properties["optimizer"]["enum"] == ["cobyla", "spsa"] and properties["optimizer"]["default"] == "cobyla"
    iterations = properties["max_iterations"]
    assert (iterations["default"], iterations["minimum"], iterations["maximum"]) == (60, 1, 200)
    assert properties["seed"]["default"] is None


# --- parameters --------------------------------------------------------------------------------------


def test_defaults_and_valid_forms():
    params = params_of(graph=RING_4)
    assert isinstance(params.graph, qaoa.PresetGraph)
    assert (params.layers, params.optimizer, params.max_iterations, params.seed) == (1, "cobyla", 60, None)

    explicit = params_of(graph={"nodes": 3, "edges": [[0, 1], [2, 1]]}, layers=8, optimizer="spsa", seed=0)
    assert isinstance(explicit.graph, qaoa.EdgeListGraph)
    assert explicit.graph.edges == [(0, 1), (2, 1)]
    assert explicit.model_dump(mode="json")["graph"] == {"nodes": 3, "edges": [[0, 1], [2, 1]]}

    params_of(graph={"kind": "path", "nodes": 2})
    params_of(graph={"kind": "complete", "nodes": 20}, max_iterations=200)
    params_of(graph={"nodes": 20, "edges": [[i, j] for i in range(20) for j in range(i + 1, 20)]})
    # validated parameters can be handed over again
    assert validate_params(SPEC, params) is params
    assert params_of(graph=params.graph).graph is params.graph


@pytest.mark.parametrize(
    "values, words",
    [
        ({}, "graph"),
        ({"graph": "ring"}, "must be a named shape such as"),
        ({"graph": [[0, 1]]}, "must be a named shape such as"),
        ({"graph": {"nodes": 4}}, "must be a named shape such as"),
        ({"graph": {"kind": "ring", "nodes": 1}}, "nodes"),
        ({"graph": {"kind": "ring", "nodes": 21}}, "nodes"),
        ({"graph": {"kind": "ring", "nodes": 2}}, "a ring needs at least 3 nodes"),
        ({"graph": {"kind": "ring"}}, "nodes"),
        ({"graph": {"kind": "wheel", "nodes": 5}}, "kind"),
        ({"graph": {"kind": "ring", "nodes": 4, "edges": [[0, 1]]}}, "edges"),
        ({"graph": {"kind": "ring", "nodes": 4, "weights": [1]}}, "weights"),
        ({"graph": {"nodes": 1, "edges": [[0, 0]]}}, "nodes"),
        ({"graph": {"nodes": 21, "edges": [[0, 1]]}}, "nodes"),
        ({"graph": {"edges": [[0, 1]]}}, "nodes"),
        ({"graph": {"nodes": 3, "edges": []}}, "the graph has no edges"),
        ({"graph": {"nodes": 3, "edges": "0-1"}}, "as a list of pairs of node numbers"),
        ({"graph": {"nodes": 3, "edges": {"0": 1}}}, "as a list of pairs of node numbers"),
        ({"graph": {"nodes": 3, "edges": [[0, 1, 2]]}}, r"an edge is a pair of whole node numbers.*\[0, 1, 2\]"),
        ({"graph": {"nodes": 3, "edges": [[0]]}}, "an edge is a pair of whole node numbers"),
        ({"graph": {"nodes": 3, "edges": [0, 1]}}, "an edge is a pair of whole node numbers"),
        ({"graph": {"nodes": 3, "edges": ["01"]}}, "an edge is a pair of whole node numbers"),
        ({"graph": {"nodes": 3, "edges": [[0, 1.5]]}}, "an edge is a pair of whole node numbers"),
        ({"graph": {"nodes": 3, "edges": [[0, True]]}}, "an edge is a pair of whole node numbers"),
        ({"graph": {"nodes": 3, "edges": [[1, 1]]}}, r"edge \[1, 1\] joins node 1 to itself"),
        ({"graph": {"nodes": 3, "edges": [[0, 3]]}}, r"edge \[0, 3\] names node 3.*run from 0 to 2"),
        ({"graph": {"nodes": 3, "edges": [[-1, 2]]}}, r"edge \[-1, 2\] names node -1"),
        ({"graph": {"nodes": 3, "edges": [[0, 1], [1, 2], [0, 1]]}}, "between nodes 0 and 1 is listed more than once"),
        ({"graph": {"nodes": 3, "edges": [[0, 1], [1, 0]]}}, "between nodes 0 and 1 is listed more than once"),
        ({"graph": RING_4, "layers": 0}, "layers"),
        ({"graph": RING_4, "layers": 9}, "layers"),
        ({"graph": RING_4, "optimizer": "adam"}, "optimizer"),
        ({"graph": RING_4, "max_iterations": 0}, "max_iterations"),
        ({"graph": RING_4, "max_iterations": 201}, "max_iterations"),
        ({"graph": RING_4, "seed": -1}, "seed"),
        ({"graph": RING_4, "shots": 100}, "shots"),
    ],
)
def test_invalid_parameters_say_what_to_fix(values, words):
    with pytest.raises(ParamError, match=words):
        validate_params(SPEC, values)


# --- the graph ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "graph, expected",
    [
        (RING_4, [(0, 1), (0, 3), (1, 2), (2, 3)]),
        ({"kind": "ring", "nodes": 3}, [(0, 1), (0, 2), (1, 2)]),
        (PATH_3, [(0, 1), (1, 2)]),
        ({"kind": "path", "nodes": 2}, [(0, 1)]),
        ({"kind": "complete", "nodes": 4}, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]),
        ({"kind": "complete", "nodes": 2}, [(0, 1)]),
        (STAR_4, STAR_4_EDGES),
        ({"kind": "star", "nodes": 2}, [(0, 1)]),
        ({"nodes": 4, "edges": [[3, 1], [0, 2], [2, 1]]}, [(0, 2), (1, 2), (1, 3)]),
    ],
)
def test_graph_edges(graph, expected):
    assert qaoa.graph_edges(params_of(graph=graph).graph) == expected


@pytest.mark.parametrize("nodes", [3, 5, 12, 20])
def test_preset_sizes(nodes):
    def edges(kind):
        return qaoa.graph_edges(params_of(graph={"kind": kind, "nodes": nodes}).graph)

    assert len(edges("ring")) == nodes
    assert len(edges("path")) == nodes - 1
    assert len(edges("complete")) == nodes * (nodes - 1) // 2
    assert len(edges("star")) == nodes - 1
    for kind in ("ring", "path", "complete", "star"):
        listed = edges(kind)
        assert listed == sorted(set(listed)) and all(0 <= i < j < nodes for i, j in listed)
    degrees = np.bincount(np.array(edges("ring")).ravel(), minlength=nodes)
    assert degrees.tolist() == [2] * nodes
    assert np.bincount(np.array(edges("star")).ravel(), minlength=nodes).tolist() == [nodes - 1] + [1] * (nodes - 1)


# --- cuts --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bitstring, expected",
    [
        ("0000", 0),
        ("1111", 0),
        ("0001", 3),  # node 0, the centre, alone on its side: every edge is cut
        ("1110", 3),
        ("1000", 1),  # node 3, a leaf, alone on its side: only its own edge is cut
        ("0111", 1),
        ("0010", 1),
        ("0011", 2),
        ("0101", 2),
        ("1001", 2),
    ],
)
def test_cut_value_on_a_star_reads_node_zero_from_the_right(bitstring, expected):
    assert qaoa.cut_value(bitstring, STAR_4_EDGES) == expected


def test_cut_value_on_other_graphs():
    ring = [(0, 1), (0, 3), (1, 2), (2, 3)]
    assert [qaoa.cut_value(b, ring) for b in ("0101", "1010", "0011", "0001", "0000")] == [4, 4, 2, 2, 0]
    path = [(0, 1), (1, 2)]
    assert [qaoa.cut_value(b, path) for b in ("010", "101", "001", "100", "011", "111")] == [2, 2, 1, 1, 1, 0]
    # an asymmetric graph: a triangle 0-1-2 with a tail 2-3
    tailed = [(0, 1), (0, 2), (1, 2), (2, 3)]
    assert qaoa.cut_value("0100", tailed) == 3  # node 2 against the rest
    assert qaoa.cut_value("0010", tailed) == 2  # node 1 against the rest
    assert qaoa.cut_value("1000", tailed) == 1  # node 3 against the rest
    assert qaoa.cut_value("01 00", tailed) == 3  # spaces between registers are ignored


@pytest.mark.parametrize(
    "graph, value, assignment",
    [
        (RING_4, 4, "0101"),
        ({"kind": "ring", "nodes": 3}, 2, "0001"[1:]),
        ({"kind": "ring", "nodes": 5}, 4, "00101"),
        ({"kind": "ring", "nodes": 6}, 6, "010101"),
        (PATH_3, 2, "010"),
        ({"kind": "path", "nodes": 2}, 1, "01"),
        ({"kind": "path", "nodes": 6}, 5, "010101"),
        ({"kind": "complete", "nodes": 4}, 4, "0011"),
        ({"kind": "complete", "nodes": 5}, 6, "00011"),
        (STAR_4, 3, "0001"),
        ({"kind": "star", "nodes": 7}, 6, "0000001"),
        ({"nodes": 4, "edges": [[0, 1], [0, 2], [1, 2], [2, 3]]}, 3, "0100"),
        ({"nodes": 5, "edges": [[0, 4]]}, 1, "00001"),
    ],
)
def test_maximum_cut_of_small_graphs(graph, value, assignment):
    model = params_of(graph=graph).graph
    edges = qaoa.graph_edges(model)
    assert qaoa.maximum_cut(model.nodes, edges) == (value, assignment)
    assert qaoa.cut_value(assignment, edges) == value


def test_maximum_cut_agrees_with_checking_every_bitstring():
    rng = np.random.default_rng(5)
    for nodes in (2, 3, 5, 7, 9):
        pairs = list(itertools.combinations(range(nodes), 2))
        for _ in range(4):
            chosen = rng.choice(len(pairs), size=int(rng.integers(1, len(pairs) + 1)), replace=False)
            edges = sorted(pairs[index] for index in chosen)
            every = {format(value, f"0{nodes}b"): 0 for value in range(2**nodes)}
            for bitstring in every:
                every[bitstring] = qaoa.cut_value(bitstring, edges)
            best = max(every.values())
            value, assignment = qaoa.maximum_cut(nodes, edges)
            assert value == best
            # the smallest bitstring among the best ones
            assert assignment == min(bitstring for bitstring, cut in every.items() if cut == best)


def test_maximum_cut_is_limited_to_sixteen_nodes():
    ring_16 = qaoa.graph_edges(params_of(graph={"kind": "ring", "nodes": 16}).graph)
    assert qaoa.maximum_cut(16, ring_16) == (16, "01" * 8)
    assert qaoa.BRUTE_FORCE_NODES == 16
    with pytest.raises(ValueError, match="limited to 16 nodes; got 17"):
        qaoa.maximum_cut(17, [(0, 1)])


def test_expected_cut_from_hand_written_counts():
    counts = {"0001": 50, "1000": 30, "0000": 20}  # cuts 3, 1 and 0 edges of the star
    assert qaoa.expected_cut(counts, STAR_4_EDGES) == pytest.approx((50 * 3 + 30 * 1) / 100)
    # read backwards the same counts would give (50 * 1 + 30 * 3) / 100
    assert qaoa.expected_cut(counts, STAR_4_EDGES) != pytest.approx(1.4)
    assert qaoa.expected_cut({"0101": 7}, [(0, 1), (0, 3), (1, 2), (2, 3)]) == 4.0
    assert qaoa.expected_cut({"010": 1, "000": 3}, [(0, 1), (1, 2)]) == pytest.approx(0.5)
    assert qaoa.expected_cut({}, STAR_4_EDGES) == 0.0
    assert isinstance(qaoa.expected_cut(counts, STAR_4_EDGES), float)


def test_expected_cut_on_twenty_nodes():
    edges = qaoa.graph_edges(params_of(graph={"kind": "ring", "nodes": 20}).graph)
    alternating = "01" * 10
    assert qaoa.expected_cut({alternating: 3, "0" * 20: 1}, edges) == pytest.approx(15.0)
    assert qaoa.cut_value("1" + "0" * 19, edges) == 2


def test_analysis_of_hand_written_counts():
    counts = {"0001": 20, "1110": 35, "1000": 40, "0000": 5}
    assert qaoa.analyse_counts(counts, STAR_4_EDGES) == {
        "shots": 100,
        "expected_cut": pytest.approx((20 * 3 + 35 * 3 + 40 * 1) / 100),
        "cut_value": 3,
        "best_bitstring": "1110",  # the more frequent of the two that cut 3 edges, not the most frequent overall
        "best_count": 35,
    }


def test_analysis_picks_the_smallest_bitstring_on_a_tie_and_ignores_unmeasured_ones():
    assert qaoa.analyse_counts({"1110": 10, "0001": 10, "0000": 80}, STAR_4_EDGES)["best_bitstring"] == "0001"
    analysis = qaoa.analyse_counts({"0001": 0, "0011": 4}, STAR_4_EDGES)
    assert (analysis["cut_value"], analysis["best_bitstring"], analysis["best_count"]) == (2, "0011", 4)
    assert qaoa.analyse_counts({}, STAR_4_EDGES) == {
        "shots": 0,
        "expected_cut": 0.0,
        "cut_value": 0,
        "best_bitstring": "",
        "best_count": 0,
    }


def test_the_closed_form_used_by_these_tests():
    ring = [(0, 1), (0, 3), (1, 2), (2, 3)]
    assert one_layer_cut(ring, math.pi / 8, -math.pi / 8) == pytest.approx(3.0)
    assert one_layer_cut(ring, 0.0, 0.3) == pytest.approx(2.0)  # no phases: every edge is cut half the time
    assert one_layer_cut(ring, 0.3, 0.0) == pytest.approx(2.0)  # no mixing: the same
    assert one_layer_cut(ring, 0.25, -0.25) == pytest.approx(2.0 + math.sin(1.0) ** 2)
    assert one_layer_cut(ring, 0.25, 0.25) == pytest.approx(2.0 - math.sin(1.0) ** 2)
    # the same distribution for both signs flipped (the complex conjugate circuit)
    assert one_layer_cut(STAR_4_EDGES, -0.2, 0.3) == pytest.approx(one_layer_cut(STAR_4_EDGES, 0.2, -0.3))


# --- the angles and the circuit --------------------------------------------------------------------


def test_initial_angles_are_a_fixed_linear_ramp():
    assert qaoa.INITIAL_RAMP == 0.5
    assert qaoa.initial_angles(1) == ([0.25], [-0.25])
    gammas, betas = qaoa.initial_angles(2)
    assert gammas == pytest.approx([0.125, 0.375]) and betas == pytest.approx([-0.375, -0.125])
    for layers in range(1, 9):
        gammas, betas = qaoa.initial_angles(layers)
        assert len(gammas) == len(betas) == layers
        assert all(0 < gamma < qaoa.INITIAL_RAMP for gamma in gammas)
        assert all(-qaoa.INITIAL_RAMP < beta < 0 for beta in betas)
        # the phases grow and the mixing dies away, by equal steps, mirror images of each other
        assert np.diff(gammas) == pytest.approx([qaoa.INITIAL_RAMP / layers] * (layers - 1))
        assert betas == pytest.approx([-gamma for gamma in reversed(gammas)])
        assert qaoa.initial_angles(layers) == (gammas, betas)  # the same every time


def test_the_initial_angles_start_on_the_right_side_of_the_landscape():
    # on a ring the starting point already beats a random assignment and has a slope to climb
    ring = [(0, 1), (0, 3), (1, 2), (2, 3)]
    (gamma,), (beta,) = qaoa.initial_angles(1)
    start = one_layer_cut(ring, gamma, beta)
    assert 2.0 < start < 3.0
    assert one_layer_cut(ring, gamma + 0.05, beta - 0.05) > start


@pytest.mark.parametrize("graph", [RING_4, PATH_3, STAR_4, {"kind": "complete", "nodes": 5}])
@pytest.mark.parametrize("layers", [1, 2, 3])
def test_circuit_structure(graph, layers):
    model = params_of(graph=graph).graph
    nodes, edges = model.nodes, qaoa.graph_edges(model)
    gammas = [0.1 * (layer + 1) for layer in range(layers)]
    betas = [-0.07 * (layer + 1) for layer in range(layers)]
    circuit = qaoa.build_circuit(nodes, edges, gammas, betas)

    assert circuit.num_qubits == nodes and circuit.num_clbits == nodes
    assert dict(circuit.count_ops()) == {"h": nodes, "rzz": layers * len(edges), "rx": layers * nodes, "measure": nodes}

    one_layer = [("rzz", edge) for edge in edges] + [("rx", (qubit,)) for qubit in range(nodes)]
    expected = [("h", (q,)) for q in range(nodes)] + one_layer * layers + [("measure", (q,)) for q in range(nodes)]
    assert gate_trace(circuit) == expected

    # RZZ(2 gamma) is exp(-i gamma Z Z), RX(2 beta) is exp(-i beta X)
    rotations = [instruction for instruction in circuit.data if instruction.operation.name in ("rzz", "rx")]
    per_layer = len(edges) + nodes
    for layer in range(layers):
        block = rotations[layer * per_layer : (layer + 1) * per_layer]
        assert [float(i.operation.params[0]) for i in block[: len(edges)]] == pytest.approx(
            [2 * gammas[layer]] * len(edges)
        )
        assert [float(i.operation.params[0]) for i in block[len(edges) :]] == pytest.approx([2 * betas[layer]] * nodes)
    assert angles_of(circuit) == (pytest.approx(gammas), pytest.approx(betas))

    measured = {
        qubit_indices(circuit, instruction)[0]: circuit.find_bit(instruction.clbits[0]).index
        for instruction in circuit.data
        if instruction.operation.name == "measure"
    }
    assert measured == {qubit: qubit for qubit in range(nodes)}


def test_circuit_on_the_star_couples_node_zero_to_every_other_node():
    circuit = qaoa.build_circuit(4, STAR_4_EDGES, [0.2], [-0.1])
    coupled = [tuple(qubit_indices(circuit, i)) for i in circuit.data if i.operation.name == "rzz"]
    assert coupled == [(0, 1), (0, 2), (0, 3)]


def test_circuit_needs_a_gamma_and_a_beta_per_layer():
    with pytest.raises(ValueError, match="2 gammas and 1 betas"):
        qaoa.build_circuit(3, [(0, 1)], [0.1, 0.2], [0.3])


# --- the plan --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "values, expected",
    [
        ({"graph": RING_4}, RunPlan(4, 61, 60)),
        ({"graph": RING_4, "optimizer": "spsa"}, RunPlan(4, 121, 60)),
        ({"graph": PATH_3, "max_iterations": 1}, RunPlan(3, 2, 1)),
        ({"graph": {"kind": "complete", "nodes": 20}, "layers": 8, "max_iterations": 200}, RunPlan(20, 201, 200)),
        ({"graph": {"nodes": 7, "edges": [[0, 6]]}, "optimizer": "spsa", "max_iterations": 200}, RunPlan(7, 401, 200)),
    ],
)
def test_plan_is_exact_about_qubits_and_bounds_the_rest_without_building_anything(monkeypatch, values, expected):
    def forbidden(*args, **kwargs):
        raise AssertionError("plan() must not build a circuit or search for the maximum cut")

    params = params_of(**values)
    for name in ("build_circuit", "maximum_cut"):
        monkeypatch.setattr(qaoa, name, forbidden)
    assert SPEC.plan(params) == expected
    check_plan(SPEC.plan(params), SPEC.limits)


def test_the_largest_run_the_parameters_allow_fits_the_template_limits():
    largest = params_of(graph={"kind": "complete", "nodes": 20}, layers=8, optimizer="spsa", max_iterations=200)
    check_plan(SPEC.plan(largest), SPEC.limits)


# --- the optimisation loop, with a classical function in place of the circuits -------------------------


def ring_cuts(points):
    ring = [(0, 1), (0, 3), (1, 2), (2, 3)]
    return [one_layer_cut(ring, gammas[0], betas[0]) for gammas, betas in points]


@pytest.mark.parametrize("optimizer", ["cobyla", "spsa"])
def test_loop_runs_one_step_per_iteration_and_finds_the_best_angles(recorder, optimizer):
    params = params_of(graph=RING_4, optimizer=optimizer, seed=3)
    ctx = FlowContext(backend=BackendSpec(), shots=100, reporter=recorder)
    asked: list[int] = []

    def evaluate(points):
        asked.append(len(points))
        return ring_cuts(points)

    result, curve = qaoa.optimise(params, ctx, evaluate, num_edges=4, maximum=4)

    assert 1 <= result.iterations <= 60 and len(curve) == result.iterations == len(asked)
    assert set(asked) == {1 if optimizer == "cobyla" else 2}
    assert recorder.steps == [(seq, "iteration", "circuits", "completed") for seq in range(1, result.iterations + 1)]
    for started, finished in zip(recorder.named("step_started"), recorder.named("step_finished")):
        iteration = started[1]
        assert started[3] == f"Optimiser iteration {iteration}"
        assert started[5] == {"iteration": iteration}
        assert finished[3] == {"iteration": iteration, "objective": curve[iteration - 1]}
    gammas, betas = result.x[:1], result.x[1:]
    assert one_layer_cut([(0, 1), (0, 3), (1, 2), (2, 3)], gammas[0], betas[0]) > 2.97
    assert max(curve) > curve[0]


def test_cobyla_loop_starts_from_the_initial_angles(recorder):
    seen = []

    def evaluate(points):
        seen.extend(points)
        return ring_cuts(points)

    ctx = FlowContext(backend=BackendSpec(), shots=100, reporter=recorder)
    _, curve = qaoa.optimise(params_of(graph=RING_4, max_iterations=4), ctx, evaluate, num_edges=4)
    assert seen[0] == qaoa.initial_angles(1)
    assert curve[0] == pytest.approx(2.0 + math.sin(1.0) ** 2)


def test_loop_splits_the_parameters_into_gammas_and_betas(recorder):
    seen = []

    def evaluate(points):
        seen.extend(points)
        return [1.0 for _ in points]

    ctx = FlowContext(backend=BackendSpec(), shots=100, reporter=recorder)
    result, _ = qaoa.optimise(params_of(graph=RING_4, layers=3, max_iterations=2), ctx, evaluate, num_edges=4)
    assert seen[0] == qaoa.initial_angles(3)
    assert all(len(gammas) == 3 and len(betas) == 3 for gammas, betas in seen)
    assert len(result.x) == 6


@pytest.mark.parametrize("optimizer", ["cobyla", "spsa"])
@pytest.mark.parametrize("cap", [1, 2, 5])
def test_loop_stops_at_the_iteration_cap(recorder, optimizer, cap):
    rng = np.random.default_rng(cap)

    def noisy(points):  # too noisy to converge on, so only the cap ends the loop
        return [2.0 + rng.normal() for _ in points]

    ctx = FlowContext(backend=BackendSpec(), shots=100, reporter=recorder)
    params = params_of(graph=RING_4, layers=2, optimizer=optimizer, max_iterations=cap, seed=1)
    result, curve = qaoa.optimise(params, ctx, noisy, num_edges=4)
    assert result.iterations == cap == len(curve)
    assert [step[1] for step in recorder.steps] == ["iteration"] * cap


def test_loop_publishes_the_cost_curve_as_it_grows(recorder):
    ctx = FlowContext(backend=BackendSpec(), shots=100, reporter=recorder)
    _, curve = qaoa.optimise(params_of(graph=RING_4, max_iterations=6), ctx, ring_cuts, num_edges=4, maximum=4)

    published = recorder.named("output")
    assert [event[1] for event in published] == ["cost_curve"] * 6
    for length, (_, _, value) in enumerate(published, start=1):
        validate_output(SPEC.outputs[0], value)
        assert (value["x_label"], value["y_label"]) == ("Iteration", "Expected cut")
        expected_cut, maximum_cut = value["series"]
        assert expected_cut == {"name": "expected cut", "x": list(range(1, length + 1)), "y": curve[:length]}
        assert maximum_cut == {"name": "maximum cut", "x": list(range(1, length + 1)), "y": [4] * length}
    # each value is published once its step has finished, before the next one starts
    kinds = [event[0] for event in recorder.events if event[0] in ("step_started", "step_finished", "output")]
    assert kinds == ["step_started", "step_finished", "output"] * 6


def test_loop_leaves_the_maximum_out_of_the_curve_when_it_is_not_known(recorder):
    ctx = FlowContext(backend=BackendSpec(), shots=100, reporter=recorder)
    qaoa.optimise(params_of(graph=RING_4, max_iterations=3), ctx, ring_cuts, num_edges=4)
    assert [series["name"] for series in recorder.outputs["cost_curve"]["series"]] == ["expected cut"]


@pytest.mark.parametrize("optimizer", ["cobyla", "spsa"])
def test_cancelling_while_an_iteration_runs_stops_the_loop_in_that_iteration(recorder, optimizer):
    cancelled = []
    calls = []

    def evaluate(points):
        calls.append(len(points))
        if len(calls) == 3:
            cancelled.append(True)  # the cancellation arrives while the third iteration is being evaluated
        return ring_cuts(points)

    ctx = FlowContext(backend=BackendSpec(), shots=100, reporter=recorder, is_cancelled=lambda: bool(cancelled))
    with pytest.raises(RunCancelled):
        qaoa.optimise(params_of(graph=RING_4, optimizer=optimizer, seed=1), ctx, evaluate, num_edges=4)

    assert len(calls) == 3
    assert recorder.steps == [
        (1, "iteration", "circuits", "completed"),
        (2, "iteration", "circuits", "completed"),
        (3, "iteration", "circuits", "cancelled"),
    ]
    # the curve holds the two iterations that finished
    assert len(recorder.outputs["cost_curve"]["series"][0]["y"]) == 2


def test_cancelling_between_iterations_starts_no_further_step(recorder):
    calls = []

    def evaluate(points):
        calls.append(len(points))
        return ring_cuts(points)

    # cancelled as soon as the second iteration has been reported as finished
    ctx = FlowContext(
        backend=BackendSpec(),
        shots=100,
        reporter=recorder,
        is_cancelled=lambda: len(recorder.named("step_finished")) >= 2,
    )
    with pytest.raises(RunCancelled):
        qaoa.optimise(params_of(graph=RING_4), ctx, evaluate, num_edges=4)
    assert len(calls) == 2
    assert recorder.steps == [(1, "iteration", "circuits", "completed"), (2, "iteration", "circuits", "completed")]


# --- a whole run, with the stand-in engine -----------------------------------------------------------


def test_run_on_a_ring_produces_every_output(recorder):
    edges = [(0, 1), (0, 3), (1, 2), (2, 3)]
    ctx = FlowContext(backend=BackendSpec(), shots=1000, reporter=recorder)
    with fake_engine(one_layer_engine(edges, "0101")) as engine:
        outputs = SPEC.run(params_of(graph=RING_4), ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    curve, maximum = outputs["cost_curve"]["series"]
    iterations = len(curve["y"])
    assert 3 <= iterations <= 60
    assert curve["x"] == maximum["x"] == list(range(1, iterations + 1))
    assert maximum == {"name": "maximum cut", "x": curve["x"], "y": [4] * iterations}
    assert curve["y"][0] == pytest.approx(2.0 + math.sin(1.0) ** 2, abs=2e-3)  # the starting angles
    assert max(curve["y"]) > 2.95

    # the steps: build, the check of the largest circuit, one per iteration, the final sample, the analysis
    assert recorder.steps == (
        [(1, "build", "classical", "completed"), (2, "check", "classical", "completed")]
        + [(seq, "iteration", "circuits", "completed") for seq in range(3, iterations + 3)]
        + [(iterations + 3, "sample", "circuits", "completed"), (iterations + 4, "analyse", "classical", "completed")]
    )
    build_finished = recorder.named("step_finished")[0]
    assert build_finished[3] == {"nodes": 4, "layers": 1, "edges": 4, "maximum_cut": 4}

    # one circuit per iteration at the run's shots, then one more with four times as many
    assert len(engine.circuits) == iterations + 1
    assert [call.shots for call in engine.calls] == [1000] * iterations + [4000]
    assert ctx.usage["circuits"] == iterations + 1 and ctx.usage["shots"] == 1000 * iterations + 4000
    sample_started = recorder.named("step_started")[-2]
    assert sample_started[5] == {"shots": 4000}

    gammas, betas = angles_of(engine.circuits[-1])
    assert outputs["angles"] == {"columns": ["layer", "gamma", "beta"], "rows": [[1, gammas[0], betas[0]]]}
    final_cut = one_layer_cut(edges, gammas[0], betas[0])
    assert final_cut > 2.95
    assert outputs["counts"]["shots"] == 4000
    assert outputs["counts"]["counts"]["0101"] == round(4000 * final_cut / 4)
    assert outputs["approximation_ratio"] == {"value": pytest.approx(final_cut / 4, abs=1e-3), "unit": None}
    assert outputs["random_guess_ratio"] == {"value": 0.5, "unit": None}  # 2 of the 4 edges on average
    assert outputs["cut_value"] == {"value": 4, "unit": "edges"}
    assert outputs["best_cut"]["text"].startswith("0101 cuts 4 of the 4 edges; it was measured in ")
    assert "rightmost character is node 0" in outputs["best_cut"]["text"]
    assert outputs["circuit"]["num_qubits"] == 4
    assert outputs["circuit"]["depth"] == engine.circuits[-1].depth()
    assert outputs["circuit"]["qasm3"].startswith("OPENQASM 3")
    assert list(outputs) == [output.key for output in SPEC.outputs]


def test_run_with_spsa_sends_both_circuits_of_an_iteration_in_one_call(recorder):
    edges = [(0, 1), (0, 3), (1, 2), (2, 3)]
    ctx = FlowContext(backend=BackendSpec(), shots=500, reporter=recorder)
    with fake_engine(one_layer_engine(edges, "1010")) as engine:
        outputs = SPEC.run(params_of(graph=RING_4, optimizer="spsa", max_iterations=7, seed=2), ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    assert [step[1] for step in recorder.steps] == ["build", "check"] + ["iteration"] * 7 + ["sample", "analyse"]
    assert len(engine.circuits) == 2 * 7 + 1 and ctx.usage["circuits"] == 15
    finished = {event[1]: event[3] for event in recorder.named("step_finished")}
    for seq in range(3, 10):
        detail = finished[seq]
        assert (detail["circuits_total"], detail["circuits_done"]) == (2, 2)  # one execute call, two circuits
        assert detail["iteration"] == seq - 2
        # the iteration's value is the mean of its two circuits
        first, second = engine.circuits[2 * (seq - 3) : 2 * (seq - 2)]
        mean = sum(one_layer_cut(edges, *[a[0] for a in angles_of(c)]) for c in (first, second)) / 2
        assert detail["objective"] == pytest.approx(mean, abs=4 / 500)  # the stand-in rounds to whole shots
    assert outputs["best_cut"]["text"].startswith("1010 ")
    assert len(outputs["cost_curve"]["series"][0]["y"]) == 7


def test_run_reads_the_best_cut_with_node_zero_on_the_right(recorder):
    # the centre of the star alone on its side is "0001"; its mirror image "1000" cuts a single edge
    counts = {"0001": 300, "1000": 500, "0000": 200}
    ctx = FlowContext(backend=BackendSpec(), shots=1000, reporter=recorder)
    with fake_engine(lambda circuit, shots, seed: {key: count * shots // 1000 for key, count in counts.items()}):
        outputs = SPEC.run(params_of(graph=STAR_4, max_iterations=3), ctx)

    assert outputs["best_cut"]["text"].startswith("0001 cuts 3 of the 3 edges; it was measured in 1200 of 4000 shots.")
    assert outputs["cut_value"]["value"] == 3
    assert outputs["approximation_ratio"]["value"] == pytest.approx((0.3 * 3 + 0.5 * 1) / 3)
    assert outputs["cost_curve"]["series"][0]["y"] == pytest.approx([1.4, 1.4, 1.4])
    assert outputs["cost_curve"]["series"][1]["y"] == [3, 3, 3]


def test_run_on_a_graph_too_large_to_check_leaves_the_maximum_out(recorder):
    ctx = FlowContext(backend=BackendSpec(), shots=50, reporter=recorder)
    with fake_engine() as engine:  # every shot on all zeros
        outputs = SPEC.run(params_of(graph={"kind": "ring", "nodes": 17}, layers=2, max_iterations=3), ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs, missing=("approximation_ratio", "random_guess_ratio"))
    assert [series["name"] for series in outputs["cost_curve"]["series"]] == ["expected cut"]
    assert outputs["cut_value"]["value"] == 0
    assert len(outputs["angles"]["rows"]) == 2
    assert engine.circuits[0].num_qubits == 17
    assert "maximum_cut" not in recorder.named("step_finished")[0][3]


def test_run_starts_every_circuit_from_the_same_structure(recorder):
    ctx = FlowContext(backend=BackendSpec(), shots=50, reporter=recorder)
    with fake_engine() as engine:
        SPEC.run(params_of(graph=STAR_4, layers=2, max_iterations=4), ctx)
    assert angles_of(engine.circuits[0]) == (pytest.approx([0.125, 0.375]), pytest.approx([-0.375, -0.125]))
    for circuit in engine.circuits:
        assert dict(circuit.count_ops()) == {"h": 4, "rzz": 6, "rx": 8, "measure": 4}


def test_run_algorithm_with_the_stand_in_engine(prefect_harness, recorder):
    from qbitbridge.algorithms.runner import run_algorithm

    edges = [(0, 1), (0, 3), (1, 2), (2, 3)]
    ctx = FlowContext(backend=BackendSpec(seed=40), shots=800, reporter=recorder)
    with fake_engine(one_layer_engine(edges, "0101")) as engine:
        outputs = run_algorithm("qaoa-maxcut", {"graph": RING_4, "max_iterations": 12}, ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    assert list(outputs) == [output.key for output in SPEC.outputs]
    assert recorder.outputs == outputs
    iterations = len(outputs["cost_curve"]["series"][0]["y"])
    assert [step[1] for step in recorder.steps] == ["build", "check"] + ["iteration"] * iterations + [
        "sample",
        "analyse",
    ]
    # every circuit of the run got its own simulator seed
    assert [seed for call in engine.calls for seed in call.seeds] == list(range(40, 40 + iterations + 1))
    # the curve was published once per iteration and once more at the end
    assert len([event for event in recorder.named("output") if event[1] == "cost_curve"]) == iterations + 1


def test_run_algorithm_reports_a_run_cancelled_mid_loop_as_cancelled(prefect_harness, recorder):
    from qbitbridge.algorithms.runner import run_algorithm

    edges = [(0, 1), (0, 3), (1, 2), (2, 3)]
    answers = one_layer_engine(edges, "0101")
    cancelled = []
    served = []

    def counts(circuit, shots, seed):
        served.append(seed)
        if len(served) == 3:
            cancelled.append(True)  # arrives while the third iteration's circuit is running
        return answers(circuit, shots, seed)

    ctx = FlowContext(backend=BackendSpec(), shots=200, reporter=recorder, is_cancelled=lambda: bool(cancelled))
    with fake_engine(counts) as engine:
        with pytest.raises(RunCancelled):
            run_algorithm("qaoa-maxcut", {"graph": RING_4}, ctx)

    assert len(engine.circuits) == 3
    assert recorder.steps == [
        (1, "build", "classical", "completed"),
        (2, "check", "classical", "completed"),
        (3, "iteration", "circuits", "completed"),
        (4, "iteration", "circuits", "completed"),
        (5, "iteration", "circuits", "cancelled"),
    ]
    assert set(recorder.outputs) == {"cost_curve"}  # what was published before the cancellation, and no result


def test_command_line_runs_the_template_and_shows_each_iteration(prefect_harness, capsys):
    from qbitbridge.algorithms import __main__ as cli

    edges = [(0, 1), (0, 3), (1, 2), (2, 3)]
    arguments = ["run", "qaoa-maxcut", "--params", '{"graph": {"kind": "ring", "nodes": 4}, "max_iterations": 5}']
    with fake_engine(one_layer_engine(edges, "0101")):
        status = cli.main([*arguments, "--shots", "400", "--seed", "3"])
    captured = capsys.readouterr()
    assert status == 0, captured.err

    result = json.loads(captured.out)
    assert set(result) == {"outputs", "usage", "engine"}
    assert_outputs_have_their_declared_shapes(SPEC, result["outputs"])
    iterations = len(result["outputs"]["cost_curve"]["series"][0]["y"])
    assert result["usage"]["circuits"] == iterations + 1
    assert "step 1 [build]" in captured.err and f"step {iterations + 4} [analyse]" in captured.err
    for number in range(1, iterations + 1):
        assert f"step {number + 2} [iteration] Optimiser iteration {number}: started (circuits)" in captured.err
    assert "objective=" in captured.err

    assert cli.main(["run", "qaoa-maxcut", "--params", '{"graph": {"nodes": 3, "edges": [[0, 0]]}}']) == 2
    assert "joins node 0 to itself" in capsys.readouterr().err


def test_effective_limits_are_checked_before_anything_is_built(recorder):
    from qbitbridge.algorithms.runner import run_algorithm

    with fake_engine() as engine:
        few_iterations = dataclasses.replace(SPEC.limits, max_iterations=10)
        ctx = FlowContext(backend=BackendSpec(), shots=10, reporter=recorder, limits=few_iterations)
        with pytest.raises(LimitExceeded, match="up to 60 optimiser iterations; the limit is 10"):
            run_algorithm("qaoa-maxcut", {"graph": RING_4}, ctx)
        few_circuits = dataclasses.replace(SPEC.limits, max_circuits=100)
        ctx = FlowContext(backend=BackendSpec(), shots=10, reporter=recorder, limits=few_circuits)
        with pytest.raises(LimitExceeded, match="up to 121 circuits; the limit is 100"):
            run_algorithm("qaoa-maxcut", {"graph": RING_4, "optimizer": "spsa"}, ctx)
        narrow = dataclasses.replace(SPEC.limits, max_qubits=3)
        ctx = FlowContext(backend=BackendSpec(), shots=10, reporter=recorder, limits=narrow)
        with pytest.raises(LimitExceeded, match="needs 4 qubits; the limit is 3"):
            run_algorithm("qaoa-maxcut", {"graph": RING_4}, ctx)
    assert engine.calls == [] and recorder.events == []


# --- on a real engine (cluster only) ---------------------------------------------------------------

SIM_SHOTS = 8192


def best_bitstring(outputs) -> str:
    return outputs["best_cut"]["text"].split()[0]


@pytest.mark.sim
@pytest.mark.parametrize(
    "graph, gamma, beta",
    [
        (RING_4, 0.25, -0.25),  # the starting angles
        (RING_4, math.pi / 8, -math.pi / 8),  # the best angles for one layer: three of the four edges on average
        (RING_4, 0.25, 0.25),  # the wrong sign of beta: worse than a random assignment
        (STAR_4, 0.25, -0.25),
        (STAR_4, 0.4, -0.3),
        (PATH_3, 0.3, -0.35),
    ],
)
def test_one_layer_on_a_real_engine_follows_the_closed_form(sim_spec, graph, gamma, beta):
    from qbitbridge.sim import run_circuits

    model = params_of(graph=graph).graph
    edges = qaoa.graph_edges(model)
    shots = 20000
    circuit = qaoa.build_circuit(model.nodes, edges, [gamma], [beta])
    (counts,) = run_circuits(dataclasses.replace(sim_spec, seed=23), [circuit], shots).counts

    expected = one_layer_cut(edges, gamma, beta)
    # a cut value lies between 0 and the number of edges, so its standard deviation is at most half of that
    sigma = 0.5 * len(edges) / math.sqrt(shots)
    assert qaoa.expected_cut(counts, edges) == pytest.approx(expected, abs=5 * sigma)
    if graph is STAR_4:
        # read backwards, with node 3 as the centre, the same counts give a different average
        mirrored = {bitstring[::-1]: count for bitstring, count in counts.items()}
        assert abs(qaoa.expected_cut(mirrored, edges) - expected) > 10 * sigma


@pytest.mark.sim
def test_a_single_edge_is_cut_with_certainty_at_its_best_angles(sim_spec):
    from qbitbridge.sim import run_circuits

    # For one edge the state can be written down: at gamma = pi/4, beta = -pi/8 it is |01> + |10>,
    # and with the sign of beta flipped it is |00> + |11>.
    edge = [(0, 1)]
    shots = 4000
    spec = dataclasses.replace(sim_spec, seed=19)
    always, never = run_circuits(
        spec,
        [
            qaoa.build_circuit(2, edge, [math.pi / 4], [-math.pi / 8]),
            qaoa.build_circuit(2, edge, [math.pi / 4], [math.pi / 8]),
        ],
        shots,
    ).counts
    assert set(always) == {"01", "10"} and qaoa.expected_cut(always, edge) == 1.0
    assert set(never) == {"00", "11"} and qaoa.expected_cut(never, edge) == 0.0
    assert one_layer_cut(edge, math.pi / 4, -math.pi / 8) == pytest.approx(1.0)
    assert one_layer_cut(edge, math.pi / 4, math.pi / 8) == pytest.approx(0.0)


@pytest.mark.sim
def test_ring_reaches_the_one_layer_optimum_with_cobyla(prefect_harness, sim_spec, recorder):
    from qbitbridge.algorithms.runner import run_algorithm

    ctx = FlowContext(backend=dataclasses.replace(sim_spec, seed=17), shots=SIM_SHOTS, reporter=recorder)
    outputs = run_algorithm(
        "qaoa-maxcut", {"graph": RING_4, "layers": 1, "optimizer": "cobyla", "max_iterations": 60}, ctx
    )

    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    iterations = len(outputs["cost_curve"]["series"][0]["y"])
    assert 1 <= iterations <= 60
    # the best one layer can do on a ring of even length is 3 of the 4 edges on average
    expected_cut = outputs["approximation_ratio"]["value"] * 4
    assert 2.9 <= expected_cut <= 3.1
    assert outputs["cut_value"]["value"] == 4
    assert best_bitstring(outputs) in ("0101", "1010")
    assert outputs["counts"]["shots"] == final_shots(SIM_SHOTS) == 4 * SIM_SHOTS
    (row,) = outputs["angles"]["rows"]
    assert row[0] == 1 and row[1] * row[2] < 0  # gamma and beta of opposite signs
    assert [step[1] for step in recorder.steps] == ["build", "check"] + ["iteration"] * iterations + [
        "sample",
        "analyse",
    ]
    assert all(step[3] == "completed" for step in recorder.steps)
    assert ctx.usage["circuits"] == iterations + 1
    assert ctx.usage["shots"] == iterations * SIM_SHOTS + 4 * SIM_SHOTS


@pytest.mark.sim
def test_path_is_cut_in_the_middle(prefect_harness, sim_spec):
    from qbitbridge.algorithms.runner import run_algorithm

    ctx = FlowContext(backend=dataclasses.replace(sim_spec, seed=29), shots=SIM_SHOTS)
    outputs = run_algorithm("qaoa-maxcut", {"graph": PATH_3}, ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    assert best_bitstring(outputs) in ("010", "101")
    assert outputs["cut_value"]["value"] == 2
    # the starting angles cut 1.38 of the 2 edges on average, and one layer can reach 1.65
    assert outputs["approximation_ratio"]["value"] > 0.7


@pytest.mark.sim
def test_star_is_cut_around_node_zero_and_not_around_node_three(prefect_harness, sim_spec):
    from qbitbridge.algorithms.runner import run_algorithm

    ctx = FlowContext(backend=dataclasses.replace(sim_spec, seed=31), shots=SIM_SHOTS)
    outputs = run_algorithm("qaoa-maxcut", {"graph": STAR_4}, ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    # node 0 is the rightmost character; with the bit order reversed these would be "1000" and "0111"
    assert best_bitstring(outputs) in ("0001", "1110")
    assert outputs["cut_value"]["value"] == 3
    # the starting angles already cut 2.04 of the 3 edges on average, and one layer can reach 2.32
    assert outputs["approximation_ratio"]["value"] > 0.7
    # An average above 2 leaves no room for the bitstrings that cut one edge to be as common as those
    # that cut all three, so the centre alone on its side must beat a leaf alone on its side.
    counts = outputs["counts"]["counts"]
    assert counts.get("0001", 0) + counts.get("1110", 0) > counts.get("1000", 0) + counts.get("0111", 0)


@pytest.mark.sim
def test_spsa_improves_on_its_starting_value(prefect_harness, sim_spec, recorder):
    from qbitbridge.algorithms.runner import run_algorithm

    ctx = FlowContext(backend=dataclasses.replace(sim_spec, seed=37), shots=4096, reporter=recorder)
    outputs = run_algorithm(
        "qaoa-maxcut", {"graph": RING_4, "optimizer": "spsa", "max_iterations": 60, "seed": 11}, ctx
    )

    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    curve = outputs["cost_curve"]["series"][0]["y"]
    assert len(curve) == 60
    final = outputs["approximation_ratio"]["value"] * 4
    # the first value is the mean of the two circuits to either side of the starting angles
    assert final > curve[0] + 0.1
    assert final > 2.85
    assert np.mean(curve[-10:]) > np.mean(curve[:5])
    assert ctx.usage["circuits"] == 2 * 60 + 1
    assert [step[1] for step in recorder.steps] == ["build", "check"] + ["iteration"] * 60 + ["sample", "analyse"]


@pytest.mark.sim
def test_spsa_with_many_angles_does_not_end_below_where_it_started(prefect_harness, sim_spec):
    from qbitbridge.sim import run_circuits
    from qbitbridge.algorithms.runner import run_algorithm

    layers = 4
    edges = qaoa.graph_edges(params_of(graph=RING_4).graph)
    gammas, betas = qaoa.initial_angles(layers)
    start_circuit = qaoa.build_circuit(4, edges, gammas, betas)
    (start_counts,) = run_circuits(dataclasses.replace(sim_spec, seed=71), [start_circuit], 4 * 4096).counts
    start = qaoa.expected_cut(start_counts, edges)

    ctx = FlowContext(backend=dataclasses.replace(sim_spec, seed=73), shots=4096)
    outputs = run_algorithm(
        "qaoa-maxcut",
        {"graph": RING_4, "layers": layers, "optimizer": "spsa", "max_iterations": 60, "seed": 5},
        ctx,
    )

    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    assert len(outputs["angles"]["rows"]) == layers
    # SPSA moves all eight angles at once. Steps that did not shrink with the number of angles would
    # throw them off course; with steps that do, the cut stays where it was or rises. Both averages
    # come from 16384 shots, and a cut value of this graph has a standard deviation of at most 2, so
    # each is good to 0.016 at worst.
    final = outputs["approximation_ratio"]["value"] * 4
    assert final > start - 0.08
    assert ctx.usage["circuits"] == 2 * 60 + 1
