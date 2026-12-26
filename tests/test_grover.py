"""The Grover search template.

Circuit construction, the mathematics, the analysis and the flow of a run are tested here with the
stand-in engine. The tests marked ``sim`` run the circuits on a real engine and belong on a cluster.
"""

import json
import math
import dataclasses

import pytest

from qbitbridge.sim import BackendSpec
from qbitbridge.algorithms import grover
from qbitbridge.sim.testing import fake_engine
from qbitbridge.algorithms.base import (
    Limits,
    RunPlan,
    ParamError,
    LimitExceeded,
    check_plan,
    validate_output,
    validate_params,
)
from qbitbridge.algorithms.context import FlowContext
from qbitbridge.algorithms.registry import get_algorithm

pytest.importorskip("qiskit")

SPEC = grover.SPEC


def params_of(**values):
    return validate_params(SPEC, values)


def qubit_indices(circuit, instruction) -> list[int]:
    return [circuit.find_bit(qubit).index for qubit in instruction.qubits]


def gate_trace(circuit) -> list[tuple[str, tuple[int, ...]]]:
    return [(instruction.operation.name, tuple(qubit_indices(circuit, instruction))) for instruction in circuit.data]


def assert_outputs_have_their_declared_shapes(spec, outputs) -> None:
    declared = {output.key: output for output in spec.outputs}
    assert set(outputs) == set(declared)
    for key, value in outputs.items():
        validate_output(declared[key], value)
    json.dumps(outputs, allow_nan=False)


def ideal_counts(num_qubits: int, marked: list[str], shots: int):
    """Counts for the stand-in engine that follow the ideal success probability, to the nearest shot.

    The iteration count is read from the circuit's name (``grover-<k>``). Marked shots are shared
    among the marked states; the rest go to one unmarked state.
    """
    unmarked = next(
        format(value, f"0{num_qubits}b")
        for value in range(2**num_qubits)
        if format(value, f"0{num_qubits}b") not in marked
    )

    def counts(circuit, shots_asked, seed):
        iterations = int(circuit.name.rsplit("-", 1)[1])
        hits = round(shots_asked * grover.ideal_success_probability(num_qubits, len(marked), iterations))
        answer = {state: hits // len(marked) for state in marked}
        answer[marked[0]] += hits - sum(answer.values())
        answer[unmarked] = shots_asked - hits
        return {state: count for state, count in answer.items() if count}

    return counts


# --- the description -------------------------------------------------------------------------------


def test_spec():
    assert get_algorithm("grover") is SPEC
    assert (SPEC.id, SPEC.version, SPEC.category) == ("grover", "1.1.0", "search")
    assert SPEC.limits == Limits(max_qubits=14, max_circuits=32, max_iterations=0, max_parallel=8, max_run_seconds=900)
    assert [(output.key, output.type) for output in SPEC.outputs] == [
        ("success_curve", "series"),
        ("counts", "counts"),
        ("best_iterations", "scalar"),
        ("success_probability", "scalar"),
        ("circuit", "circuit"),
    ]


def test_descriptions_say_what_is_theory_and_what_was_picked_after_the_fact():
    described = {output.key: output.description for output in SPEC.outputs}
    assert '"noiseless theory"' in described["success_curve"]
    assert "ideal" not in SPEC.summary + " ".join(described.values())
    assert "highest of the measured values" in described["success_probability"]
    assert "logical circuit" in described["circuit"]


def test_parameter_schema_drives_a_form():
    schema = SPEC.describe()["params_schema"]
    assert schema["required"] == ["num_qubits", "marked"] and schema["additionalProperties"] is False
    properties = schema["properties"]

    assert properties["num_qubits"]["type"] == "integer"
    assert (properties["num_qubits"]["minimum"], properties["num_qubits"]["maximum"]) == (2, 14)

    marked = properties["marked"]
    assert marked["type"] == "array" and marked["items"] == {"type": "string", "pattern": "^[01]+$"}
    assert (marked["minItems"], marked["maxItems"], marked["uniqueItems"]) == (1, 8, True)
    assert "rightmost character is qubit 0" in marked["description"]

    iterations = properties["iterations"]
    assert iterations["default"] == "optimal"
    assert "anyOf" not in iterations
    assert iterations["oneOf"] == [{"const": "optimal", "type": "string"}, {"$ref": "#/$defs/IterationRange"}]
    range_schema = schema["$defs"]["IterationRange"]
    assert range_schema["required"] == ["min", "max"] and range_schema["additionalProperties"] is False
    for name in ("min", "max"):
        assert range_schema["properties"][name]["type"] == "integer"
        assert range_schema["properties"][name]["minimum"] == 1
        assert range_schema["properties"][name]["title"] and range_schema["properties"][name]["description"]
    for prop in properties.values():
        assert prop["title"] and prop["description"]


# --- parameters --------------------------------------------------------------------------------------


def test_defaults_and_valid_forms():
    assert params_of(num_qubits=3, marked=["101"]).iterations == "optimal"
    assert params_of(num_qubits=3, marked=["101"], iterations="optimal").iterations == "optimal"
    ranged = params_of(num_qubits=3, marked=["101", "010", "111"], iterations={"min": 2, "max": 5})
    assert (ranged.iterations.min, ranged.iterations.max) == (2, 5)
    single = params_of(num_qubits=2, marked=["10"], iterations={"min": 1, "max": 1})
    assert grover.iteration_counts(single) == [1]


@pytest.mark.parametrize(
    "values, words",
    [
        ({"num_qubits": 1, "marked": ["1"]}, "num_qubits"),
        ({"num_qubits": 15, "marked": ["1" * 15]}, "num_qubits"),
        ({"num_qubits": 3, "marked": ["0111"]}, 'marked state "0111" has 4 characters but num_qubits is 3'),
        ({"num_qubits": 3, "marked": ["01"]}, "has 2 characters but num_qubits is 3"),
        ({"num_qubits": 3, "marked": ["011", "110", "011"]}, 'marked state "011" is listed more than once'),
        ({"num_qubits": 3, "marked": []}, "at least one marked state"),
        ({"num_qubits": 3, "marked": "011"}, "as a list of bitstrings"),
        ({"num_qubits": 3, "marked": ["01a"]}, "only contain the characters 0 and 1"),
        ({"num_qubits": 3, "marked": [11]}, "only contain the characters 0 and 1"),
        ({"num_qubits": 5, "marked": [format(v, "05b") for v in range(9)]}, "9 marked states were given; at most 8"),
        ({"num_qubits": 2, "marked": ["01", "10"]}, "fewer than half of the 4 bitstrings may be marked"),
        ({"num_qubits": 3, "marked": ["000", "001", "010", "011"]}, "at most 3"),
        ({"num_qubits": 3, "marked": ["011"], "iterations": "best"}, 'must be "optimal" or a range'),
        ({"num_qubits": 3, "marked": ["011"], "iterations": 4}, 'must be "optimal" or a range'),
        (
            {"num_qubits": 3, "marked": ["011"], "iterations": {"min": 5, "max": 2}},
            "max .2. must not be smaller than min .5.",
        ),
        ({"num_qubits": 3, "marked": ["011"], "iterations": {"min": 0, "max": 2}}, "min"),
        ({"num_qubits": 3, "marked": ["011"], "iterations": {"min": 1}}, "max"),
        ({"num_qubits": 3, "marked": ["011"], "iterations": {"min": 1, "max": 257}}, "max"),
        ({"num_qubits": 3, "marked": ["011"], "iterations": {"min": 1, "max": 2, "step": 2}}, "step"),
        ({"num_qubits": 3, "marked": ["011"], "shots": 10}, "shots"),
        ({"marked": ["011"]}, "num_qubits"),
    ],
)
def test_invalid_parameters_say_what_to_fix(values, words):
    with pytest.raises(ParamError, match=words):
        validate_params(SPEC, values)


def test_the_most_marked_states_allowed_is_one_less_than_half():
    params_of(num_qubits=3, marked=["000", "001", "010"])
    params_of(num_qubits=4, marked=[format(value, "04b") for value in range(7)])


# --- the mathematics ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "num_qubits, num_marked, expected",
    [(2, 1, 1), (3, 1, 2), (4, 1, 3), (5, 1, 4), (3, 2, 1), (4, 3, 1), (4, 2, 2), (10, 1, 25), (14, 1, 100)],
)
def test_optimal_iterations(num_qubits, num_marked, expected):
    assert grover.optimal_iterations(num_qubits, num_marked) == expected
    theta = math.asin(math.sqrt(num_marked / 2**num_qubits))
    assert expected == max(1, round(math.pi / (4 * theta) - 0.5))


def test_optimal_iterations_is_a_peak_of_the_ideal_curve():
    for num_qubits, num_marked in [(3, 1), (4, 1), (5, 2), (6, 3), (8, 1)]:
        best = grover.optimal_iterations(num_qubits, num_marked)
        at_best = grover.ideal_success_probability(num_qubits, num_marked, best)
        assert at_best > 0.8
        assert at_best >= grover.ideal_success_probability(num_qubits, num_marked, best - 1)
        assert at_best >= grover.ideal_success_probability(num_qubits, num_marked, best + 1)


def test_ideal_success_probability_known_values():
    assert grover.ideal_success_probability(2, 1, 1) == pytest.approx(1.0)
    assert grover.ideal_success_probability(3, 2, 1) == pytest.approx(1.0)
    assert grover.ideal_success_probability(3, 2, 2) == pytest.approx(0.25)
    assert grover.ideal_success_probability(3, 1, 0) == pytest.approx(1 / 8)
    assert grover.ideal_success_probability(3, 1, 1) == pytest.approx(25 / 32)
    assert grover.ideal_success_probability(3, 1, 2) == pytest.approx(0.9453125)
    assert grover.ideal_success_probability(4, 1, 3) == pytest.approx(0.9613189697265625)


def test_iteration_counts():
    assert grover.iteration_counts(params_of(num_qubits=4, marked=["1011"])) == [3]
    assert grover.iteration_counts(params_of(num_qubits=4, marked=["1011"], iterations={"min": 2, "max": 6})) == [
        2,
        3,
        4,
        5,
        6,
    ]


# --- the plan --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "values, expected",
    [
        ({"num_qubits": 3, "marked": ["011"]}, RunPlan(3, 1, 0)),
        ({"num_qubits": 14, "marked": ["1" * 14]}, RunPlan(14, 1, 0)),
        ({"num_qubits": 4, "marked": ["0110", "1011"], "iterations": {"min": 2, "max": 6}}, RunPlan(4, 5, 0)),
        ({"num_qubits": 5, "marked": ["01101"], "iterations": {"min": 7, "max": 7}}, RunPlan(5, 1, 0)),
        ({"num_qubits": 5, "marked": ["01101"], "iterations": {"min": 1, "max": 256}}, RunPlan(5, 256, 0)),
    ],
)
def test_plan_is_exact_and_builds_nothing(monkeypatch, values, expected):
    def forbidden(*args, **kwargs):
        raise AssertionError("plan() must not build a circuit")

    params = params_of(**values)
    for name in ("build_circuit", "build_oracle", "build_diffuser"):
        monkeypatch.setattr(grover, name, forbidden)
    assert SPEC.plan(params) == expected
    assert SPEC.plan(params).num_circuits == len(grover.iteration_counts(params))


def test_a_range_wider_than_the_limit_is_refused_by_the_plan_check():
    wide = params_of(num_qubits=3, marked=["011"], iterations={"min": 1, "max": 33})
    with pytest.raises(LimitExceeded, match="33 circuits; the limit is 32"):
        check_plan(SPEC.plan(wide), SPEC.limits)
    check_plan(SPEC.plan(params_of(num_qubits=3, marked=["011"], iterations={"min": 1, "max": 32})), SPEC.limits)


# --- the circuits ----------------------------------------------------------------------------------


def test_oracle_for_one_marked_state_on_three_qubits():
    # "011" read from the right: qubit 0 is 1, qubit 1 is 1, qubit 2 is 0 -> only qubit 2 is flipped
    oracle = grover.build_oracle(3, ["011"])
    assert oracle.num_qubits == 3 and oracle.num_clbits == 0
    assert gate_trace(oracle) == [("x", (2,)), ("h", (2,)), ("ccx", (0, 1, 2)), ("h", (2,)), ("x", (2,))]


def test_oracle_on_two_qubits_uses_a_controlled_z():
    assert gate_trace(grover.build_oracle(2, ["10"])) == [("x", (0,)), ("cz", (0, 1)), ("x", (0,))]
    assert gate_trace(grover.build_oracle(2, ["11"])) == [("cz", (0, 1))]


@pytest.mark.parametrize("state", ["0000", "1111", "0001", "1000", "0110", "1011"])
def test_oracle_flips_exactly_the_qubits_where_the_marked_state_has_a_zero(state):
    oracle = grover.build_oracle(4, [state])
    zeros = sorted(index for index, bit in enumerate(reversed(state)) if bit == "0")
    trace = gate_trace(oracle)
    core = [("h", (3,)), ("mcx", (0, 1, 2, 3)), ("h", (3,))]
    flips = [("x", (qubit,)) for qubit in zeros]
    assert trace == flips + core + flips


def test_oracle_has_one_sign_flip_per_marked_state_and_no_ancilla():
    marked = ["0110", "1011", "0001"]
    oracle = grover.build_oracle(4, marked)
    assert oracle.num_qubits == 4
    assert oracle.count_ops()["mcx"] == 3
    assert oracle.count_ops()["x"] == 2 * sum(state.count("0") for state in marked)


def test_oracle_on_many_qubits_controls_on_all_but_the_last():
    oracle = grover.build_oracle(7, ["1111111"])
    assert gate_trace(oracle) == [("h", (6,)), ("mcx", tuple(range(7))), ("h", (6,))]
    assert oracle.num_qubits == 7


def test_diffuser():
    assert gate_trace(grover.build_diffuser(3)) == (
        [("h", (q,)) for q in range(3)]
        + [("x", (q,)) for q in range(3)]
        + [("h", (2,)), ("ccx", (0, 1, 2)), ("h", (2,))]
        + [("x", (q,)) for q in range(3)]
        + [("h", (q,)) for q in range(3)]
    )
    assert dict(grover.build_diffuser(2).count_ops()) == {"h": 4, "x": 4, "cz": 1}


@pytest.mark.parametrize("iterations", [1, 2, 5])
def test_circuit_is_superposition_then_iterations_then_measurement(iterations):
    marked = ["0110", "1011"]
    circuit = grover.build_circuit(4, marked, iterations)
    assert circuit.name == f"grover-{iterations}"
    assert circuit.num_qubits == 4 and circuit.num_clbits == 4

    trace = gate_trace(circuit)
    one_iteration = gate_trace(grover.build_oracle(4, marked)) + gate_trace(grover.build_diffuser(4))
    expected = [("h", (q,)) for q in range(4)] + one_iteration * iterations + [("measure", (q,)) for q in range(4)]
    assert trace == expected

    measured = {
        qubit_indices(circuit, instruction)[0]: circuit.find_bit(instruction.clbits[0]).index
        for instruction in circuit.data
        if instruction.operation.name == "measure"
    }
    assert measured == {0: 0, 1: 1, 2: 2, 3: 3}
    # one multi-controlled flip per marked state in the oracle, one in the diffuser
    assert circuit.count_ops()["mcx"] == iterations * (len(marked) + 1)


def test_circuit_width_never_exceeds_num_qubits():
    for num_qubits in (2, 3, 5, 8):
        assert grover.build_circuit(num_qubits, ["1" * num_qubits], 1).num_qubits == num_qubits


# --- the analysis ----------------------------------------------------------------------------------


def test_success_fraction():
    counts = {"101": 60, "010": 25, "000": 15}
    assert grover.success_fraction(counts, ["101"]) == pytest.approx(0.6)
    assert grover.success_fraction(counts, ["101", "010"]) == pytest.approx(0.85)
    assert grover.success_fraction(counts, ["111"]) == 0.0
    assert grover.success_fraction({}, ["111"]) == 0.0
    assert grover.success_fraction(counts, ["101", "101"]) == pytest.approx(0.6)


def test_analysis_of_hand_written_counts():
    marked = ["101"]
    counts = [
        {"101": 78, "000": 22},  # k = 1
        {"101": 95, "011": 5},  # k = 2
        {"101": 33, "110": 67},  # k = 3
    ]
    analysis = grover.analyse_counts(3, marked, [1, 2, 3], counts)
    assert analysis["iterations"] == [1, 2, 3]
    assert analysis["measured"] == pytest.approx([0.78, 0.95, 0.33])
    assert analysis["ideal"] == pytest.approx([25 / 32, 0.9453125, 0.330078125])
    assert (analysis["best_index"], analysis["best_iterations"]) == (1, 2)
    assert analysis["success_probability"] == pytest.approx(0.95)


def test_analysis_picks_the_smallest_count_on_a_tie():
    counts = [{"11": 5, "00": 5}, {"11": 9, "00": 1}, {"11": 9, "01": 1}]
    analysis = grover.analyse_counts(2, ["11"], [4, 5, 6], counts)
    assert analysis["best_iterations"] == 5


def test_analysis_needs_one_counts_per_iteration_count():
    with pytest.raises(ValueError):
        grover.analyse_counts(2, ["11"], [1, 2], [{"11": 1}])
    with pytest.raises(ValueError):
        grover.analyse_counts(2, ["11"], [], [])


# --- a whole run, with the stand-in engine -----------------------------------------------------------


def test_run_optimal_executes_one_circuit(recorder):
    marked = ["1011"]
    ctx = FlowContext(backend=BackendSpec(), shots=1000, reporter=recorder)
    with fake_engine(ideal_counts(4, marked, 1000)) as engine:
        outputs = SPEC.run(params_of(num_qubits=4, marked=marked), ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    assert [circuit.name for circuit in engine.circuits] == ["grover-3"]
    assert outputs["best_iterations"] == {"value": 3, "unit": "iterations"}
    assert outputs["success_probability"] == {"value": 0.961, "unit": None}
    assert outputs["counts"]["counts"]["1011"] == 961 and outputs["counts"]["shots"] == 1000
    curve = outputs["success_curve"]
    assert (curve["x_label"], curve["y_label"]) == ("Grover iterations", "Success probability")
    assert [series["name"] for series in curve["series"]] == ["measured", "noiseless theory"]
    assert curve["series"][0] == {"name": "measured", "x": [3], "y": [0.961]}
    assert curve["series"][1]["y"] == pytest.approx([0.9613189697265625])
    assert outputs["circuit"]["num_qubits"] == 4
    assert outputs["circuit"]["depth"] == grover.build_circuit(4, marked, 3).depth()
    assert recorder.steps == [
        (1, "build", "classical", "completed"),
        (2, "run", "circuits", "completed"),
        (3, "analyse", "classical", "completed"),
    ]
    assert ctx.usage["circuits"] == 1 and ctx.usage["shots"] == 1000


def test_run_range_executes_one_circuit_per_count_and_reports_the_best(recorder):
    marked = ["011", "110"]  # theta = pi / 6: the ideal curve is 1, 1/4, 1/4, 1 for k = 1..4
    ctx = FlowContext(backend=BackendSpec(), shots=400, reporter=recorder)
    with fake_engine(ideal_counts(3, marked, 400)) as engine:
        outputs = SPEC.run(params_of(num_qubits=3, marked=marked, iterations={"min": 1, "max": 4}), ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    assert [circuit.name for circuit in engine.circuits] == ["grover-1", "grover-2", "grover-3", "grover-4"]
    measured, ideal = outputs["success_curve"]["series"]
    assert measured == {"name": "measured", "x": [1, 2, 3, 4], "y": [1.0, 0.25, 0.25, 1.0]}
    assert ideal["x"] == [1, 2, 3, 4] and ideal["y"] == pytest.approx([1.0, 0.25, 0.25, 1.0])
    # k = 1 and k = 4 tie at certainty; the smaller count wins
    assert outputs["best_iterations"]["value"] == 1
    assert outputs["success_probability"]["value"] == 1.0
    assert outputs["counts"] == {"counts": {"011": 200, "110": 200}, "shots": 400}
    assert outputs["circuit"]["depth"] == grover.build_circuit(3, marked, 1).depth()
    assert ctx.usage["circuits"] == 4 and ctx.usage["shots"] == 1600
    progress = [event[2] for event in recorder.named("step_updated") if event[1] == 2]
    assert progress[-1] == {"circuits_total": 4, "circuits_done": 4}


def test_run_algorithm_runs_a_range_in_parallel(prefect_harness, recorder):
    import time
    import threading

    from qbitbridge.algorithms.runner import run_algorithm

    marked = ["0110", "1011", "0001"]
    answers = ideal_counts(4, marked, 300)
    together = threading.Barrier(3, timeout=5)

    def counts(circuit, shots, seed):
        together.wait()  # passes only while three circuits are being run at the same time
        time.sleep(0.02)
        return answers(circuit, shots, seed)

    ctx = FlowContext(backend=BackendSpec(seed=20), shots=300, reporter=recorder)
    with fake_engine(counts) as engine:
        outputs = run_algorithm("grover", {"num_qubits": 4, "marked": marked, "iterations": {"min": 1, "max": 6}}, ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    assert list(outputs) == ["success_curve", "counts", "best_iterations", "success_probability", "circuit"]
    assert sorted(circuit.name for circuit in engine.circuits) == [f"grover-{k}" for k in range(1, 7)]
    assert 3 <= engine.max_in_flight <= SPEC.limits.max_parallel
    # each circuit got its own seed, whatever order the batches ran in
    assert sorted(seed for call in engine.calls for seed in call.seeds) == [20, 21, 22, 23, 24, 25]
    measured, ideal = outputs["success_curve"]["series"]
    assert measured["x"] == ideal["x"] == [1, 2, 3, 4, 5, 6]
    assert measured["y"] == pytest.approx(ideal["y"], abs=1 / 300)
    # theta = asin(sqrt(3/16)): the curve peaks at k = 1 (0.949) and, a little higher, at k = 5 (0.955)
    assert outputs["best_iterations"]["value"] == 5
    assert outputs["success_probability"]["value"] == pytest.approx(0.955, abs=0.005)
    assert recorder.outputs == outputs


def test_effective_limits_are_checked_before_anything_is_built(recorder):
    from qbitbridge.algorithms.runner import run_algorithm

    small = dataclasses.replace(SPEC.limits, max_qubits=3, max_circuits=4)
    ctx = FlowContext(backend=BackendSpec(), shots=10, reporter=recorder, limits=small)
    with fake_engine() as engine:
        with pytest.raises(LimitExceeded, match="needs 4 qubits; the limit is 3"):
            run_algorithm("grover", {"num_qubits": 4, "marked": ["1011"]}, ctx)
        with pytest.raises(LimitExceeded, match="5 circuits; the limit is 4"):
            run_algorithm("grover", {"num_qubits": 3, "marked": ["101"], "iterations": {"min": 1, "max": 5}}, ctx)
    assert engine.calls == [] and recorder.events == []


# --- on a real engine (cluster only) ---------------------------------------------------------------

SIM_SHOTS = 2000


def assert_matches_ideal_within_sampling_error(outputs, shots: int) -> None:
    measured, ideal = outputs["success_curve"]["series"]
    assert measured["x"] == ideal["x"]
    for iterations, got, expected in zip(measured["x"], measured["y"], ideal["y"]):
        sigma = math.sqrt(expected * (1 - expected) / shots)
        assert (
            abs(got - expected) <= 4 * sigma + 0.02
        ), f"k={iterations}: measured {got:.4f}, ideal {expected:.4f}, 4 sigma = {4 * sigma:.4f}"


@pytest.mark.sim
@pytest.mark.parametrize(
    "num_qubits, marked, last",
    [
        (3, ["101"], 6),
        (3, ["011", "110"], 5),
        (4, ["0001"], 7),
        (4, ["0110", "1011", "0001"], 6),
    ],
)
def test_ideal_simulation_follows_the_ideal_curve_for_every_iteration_count(
    prefect_harness, sim_spec, num_qubits, marked, last
):
    from qbitbridge.algorithms.runner import run_algorithm

    ctx = FlowContext(backend=dataclasses.replace(sim_spec, seed=17), shots=SIM_SHOTS)
    outputs = run_algorithm(
        "grover", {"num_qubits": num_qubits, "marked": marked, "iterations": {"min": 1, "max": last}}, ctx
    )

    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    assert outputs["success_curve"]["series"][0]["x"] == list(range(1, last + 1))
    assert_matches_ideal_within_sampling_error(outputs, SIM_SHOTS)
    # at the best count nearly every shot lands on a marked state, and only marked states are common
    assert outputs["success_probability"]["value"] > 0.9
    counts = outputs["counts"]["counts"]
    assert sum(counts.get(state, 0) for state in marked) / outputs["counts"]["shots"] > 0.9
    assert ctx.usage["circuits"] == last and ctx.usage["shots"] == last * SIM_SHOTS


@pytest.mark.sim
def test_optimal_run_on_a_real_engine_finds_the_marked_state(prefect_harness, sim_spec, recorder):
    from qbitbridge.algorithms.runner import run_algorithm

    ctx = FlowContext(backend=dataclasses.replace(sim_spec, seed=5), shots=SIM_SHOTS, reporter=recorder)
    outputs = run_algorithm("grover", {"num_qubits": 5, "marked": ["10010"]}, ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    assert outputs["best_iterations"]["value"] == 4
    assert_matches_ideal_within_sampling_error(outputs, SIM_SHOTS)
    counts = outputs["counts"]["counts"]
    assert max(counts, key=counts.get) == "10010"  # and not its mirror image "01001"
    assert [step[3] for step in recorder.steps] == ["completed"] * 3


@pytest.mark.sim
def test_two_qubit_search_is_certain_after_one_iteration(sim_spec):
    from qbitbridge.sim import run_circuits

    result = run_circuits(dataclasses.replace(sim_spec, seed=1), [grover.build_circuit(2, ["10"], 1)], 300)
    assert result.counts == [{"10": 300}]
