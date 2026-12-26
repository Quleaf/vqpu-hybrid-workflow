"""The quantum phase estimation template.

Circuit construction, the mathematics, the analysis and the flow of a run are tested here with the
stand-in engine. The tests marked ``sim`` run the circuits on a real engine and belong on a cluster.
"""

import json
import math
import cmath
import dataclasses

import pytest

from qbitbridge.sim import BackendSpec
from qbitbridge.algorithms import qpe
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
from qbitbridge.algorithms.outputs import circuit_value
from qbitbridge.algorithms.registry import get_algorithm

pytest.importorskip("qiskit")

SPEC = qpe.SPEC

# 13/16 is 1101 in binary and 1011 backwards, which would be 11/16: a bit-order mistake cannot hide
ASYMMETRIC_PHASE = 0.8125


def params_of(**values):
    return validate_params(SPEC, values)


def qubit_indices(circuit, instruction) -> list[int]:
    return [circuit.find_bit(qubit).index for qubit in instruction.qubits]


def gate_trace(circuit) -> list[tuple[str, tuple[int, ...]]]:
    return [(instruction.operation.name, tuple(qubit_indices(circuit, instruction))) for instruction in circuit.data]


def phase_gates(circuit) -> list[tuple[tuple[int, ...], float]]:
    """``(qubits, angle)`` of every controlled-phase gate, in circuit order."""
    return [
        (tuple(qubit_indices(circuit, instruction)), float(instruction.operation.params[0]))
        for instruction in circuit.data
        if instruction.operation.name == "cp"
    ]


def measurement_map(circuit) -> dict[int, int]:
    """``{qubit: classical bit}`` of every measurement."""
    return {
        qubit_indices(circuit, instruction)[0]: circuit.find_bit(instruction.clbits[0]).index
        for instruction in circuit.data
        if instruction.operation.name == "measure"
    }


def assert_outputs_have_their_declared_shapes(spec, outputs) -> None:
    declared = {output.key: output for output in spec.outputs}
    assert set(outputs) == set(declared)
    for key, value in outputs.items():
        validate_output(declared[key], value)
    json.dumps(outputs, allow_nan=False)


def ideal_distribution(phase: float, counting_qubits: int) -> list[float]:
    """The probability of each outcome ``m`` of an ideal run, from the closed form.

    With ``N = 2 ** t`` and ``d = phase - m / N`` it is ``(sin(pi * N * d) / (N * sin(pi * d))) ** 2``,
    and 1 where ``d`` is 0. This is the textbook result for phase estimation, not a simulation of the circuit.
    """
    size = 2**counting_qubits
    probabilities = []
    for outcome in range(size):
        offset = phase - outcome / size
        denominator = size * math.sin(math.pi * offset)
        if abs(denominator) < 1e-12:
            probabilities.append(1.0)
        else:
            probabilities.append((math.sin(math.pi * size * offset) / denominator) ** 2)
    return probabilities


def ideal_counts(phase: float):
    """Counts for the stand-in engine that follow the ideal distribution, to the nearest shot.

    The number of counting qubits is read from the circuit's name (``qpe-<t>``).
    """

    def counts(circuit, shots_asked, seed):
        counting_qubits = int(circuit.name.rsplit("-", 1)[1])
        answer = {
            format(outcome, f"0{counting_qubits}b"): round(shots_asked * probability)
            for outcome, probability in enumerate(ideal_distribution(phase, counting_qubits))
        }
        likeliest = max(answer, key=answer.get)
        answer[likeliest] += shots_asked - sum(answer.values())
        return {bitstring: count for bitstring, count in answer.items() if count}

    return counts


# --- the description -------------------------------------------------------------------------------


def test_spec():
    assert get_algorithm("qpe") is SPEC
    assert (SPEC.id, SPEC.version, SPEC.category) == ("qpe", "1.1.0", "phase")
    assert SPEC.limits == Limits(max_qubits=16, max_circuits=16, max_iterations=0, max_parallel=8, max_run_seconds=900)
    assert [(output.key, output.type) for output in SPEC.outputs] == [
        ("counts", "counts"),
        ("estimated_phase", "scalar"),
        ("error", "scalar"),
        ("winning_share", "scalar"),
        ("precision_curve", "series"),
        ("circuit", "circuit"),
    ]
    assert SPEC.title and SPEC.summary
    assert all(output.title and output.description for output in SPEC.outputs)


def test_descriptions_promise_a_smaller_error_only_without_noise():
    assert "halves the bound on the error of a device without noise" in SPEC.summary
    assert "make the error grow" in SPEC.summary
    described = {output.key: output.description for output in SPEC.outputs}
    assert "the measured error need not" in described["precision_curve"]
    assert "logical circuit" in described["circuit"]


def test_parameter_schema_drives_a_form():
    schema = SPEC.describe()["params_schema"]
    assert schema["required"] == ["phase"] and schema["additionalProperties"] is False
    properties = schema["properties"]

    assert properties["phase"]["type"] == "number"
    assert (properties["phase"]["minimum"], properties["phase"]["exclusiveMaximum"]) == (0.0, 1.0)

    counting = properties["counting_qubits"]
    assert counting["default"] == 4
    assert "anyOf" not in counting
    assert counting["oneOf"] == [
        {"type": "integer", "minimum": 1, "maximum": 15},
        {"$ref": "#/$defs/CountingRange"},
    ]
    range_schema = schema["$defs"]["CountingRange"]
    assert range_schema["required"] == ["min", "max"] and range_schema["additionalProperties"] is False
    for name in ("min", "max"):
        assert range_schema["properties"][name]["type"] == "integer"
        assert (range_schema["properties"][name]["minimum"], range_schema["properties"][name]["maximum"]) == (1, 15)
        assert range_schema["properties"][name]["title"] and range_schema["properties"][name]["description"]
    for prop in properties.values():
        assert prop["title"] and prop["description"]


# --- parameters --------------------------------------------------------------------------------------


def test_defaults_and_valid_forms():
    assert params_of(phase=0.3125).counting_qubits == 4
    assert params_of(phase=0).phase == 0.0
    assert params_of(phase=0.999, counting_qubits=1).counting_qubits == 1
    assert params_of(phase=0.5, counting_qubits=15).counting_qubits == 15
    ranged = params_of(phase=1 / 3, counting_qubits={"min": 2, "max": 6})
    assert (ranged.counting_qubits.min, ranged.counting_qubits.max) == (2, 6)
    assert qpe.counting_sizes(params_of(phase=0.5, counting_qubits={"min": 3, "max": 3})) == [3]


@pytest.mark.parametrize(
    "values, words",
    [
        ({"phase": 1}, "phase: must be from 0 up to, but not including, 1"),
        ({"phase": 1.5}, "fraction of a full turn; got 1.5"),
        ({"phase": -0.25}, "got -0.25"),
        ({"phase": float("nan")}, "phase: must be from 0"),
        ({"phase": float("inf")}, "phase: must be from 0"),
        ({"phase": "0.25"}, "phase: must be a number"),
        ({"phase": True}, "phase: must be a number"),
        ({"phase": None}, "phase: must be a number"),
        ({}, "phase"),
        ({"phase": 0.25, "counting_qubits": 0}, "counting_qubits: must be between 1 and 15; got 0"),
        ({"phase": 0.25, "counting_qubits": 16}, "counting_qubits: must be between 1 and 15; got 16"),
        ({"phase": 0.25, "counting_qubits": "4"}, "must be a whole number such as 4, or a range"),
        ({"phase": 0.25, "counting_qubits": 2.5}, "must be a whole number such as 4, or a range"),
        ({"phase": 0.25, "counting_qubits": True}, "must be a whole number such as 4, or a range"),
        ({"phase": 0.25, "counting_qubits": [2, 6]}, "must be a whole number such as 4, or a range"),
        ({"phase": 0.25, "counting_qubits": {"min": 5, "max": 2}}, "max .2. must not be smaller than min .5."),
        ({"phase": 0.25, "counting_qubits": {"min": 0, "max": 2}}, "min"),
        ({"phase": 0.25, "counting_qubits": {"min": 1}}, "max"),
        ({"phase": 0.25, "counting_qubits": {"min": 1, "max": 16}}, "max"),
        ({"phase": 0.25, "counting_qubits": {"min": 1, "max": 2, "step": 2}}, "step"),
        ({"phase": 0.25, "shots": 10}, "shots"),
    ],
)
def test_invalid_parameters_say_what_to_fix(values, words):
    with pytest.raises(ParamError, match=words):
        validate_params(SPEC, values)


# --- the mathematics ---------------------------------------------------------------------------------


def test_counting_sizes():
    assert qpe.counting_sizes(params_of(phase=0.25)) == [4]
    assert qpe.counting_sizes(params_of(phase=0.25, counting_qubits=7)) == [7]
    assert qpe.counting_sizes(params_of(phase=0.25, counting_qubits={"min": 2, "max": 6})) == [2, 3, 4, 5, 6]


@pytest.mark.parametrize(
    "phase, power, turns",
    [
        (0.3125, 0, 0.3125),  # 5/16
        (0.3125, 1, 0.625),
        (0.3125, 2, 0.25),  # 20/16 is one whole turn and a quarter
        (0.3125, 3, 0.5),
        (0.3125, 4, 0.0),  # 5 whole turns
        (ASYMMETRIC_PHASE, 0, 0.8125),
        (ASYMMETRIC_PHASE, 1, 0.625),
        (ASYMMETRIC_PHASE, 2, 0.25),
        (ASYMMETRIC_PHASE, 3, 0.5),
        (0.0, 5, 0.0),
    ],
)
def test_kickback_angle_is_the_phase_times_a_power_of_two_without_whole_turns(phase, power, turns):
    angle = qpe.kickback_angle(phase, power)
    assert angle == pytest.approx(2 * math.pi * turns)
    assert 0 <= angle < 2 * math.pi


@pytest.mark.parametrize("phase", [1 / 3, 0.1, 0.999, 0.7071067811865476])
def test_kickback_angle_is_the_same_rotation_as_the_unreduced_angle(phase):
    for power in range(15):
        reduced = cmath.exp(1j * qpe.kickback_angle(phase, power))
        assert reduced == pytest.approx(cmath.exp(2j * math.pi * phase * 2**power), abs=1e-9)


def test_resolution_halves_with_every_counting_qubit():
    assert [qpe.resolution(size) for size in (1, 2, 3, 4)] == [0.25, 0.125, 0.0625, 0.03125]
    assert qpe.resolution(15) == 2**-16


def test_circular_distance_goes_the_short_way_round():
    assert qpe.circular_distance(0.3125, 0.3125) == 0.0
    assert qpe.circular_distance(0.25, 0.75) == 0.5
    assert qpe.circular_distance(0.0, 0.99) == pytest.approx(0.01)
    assert qpe.circular_distance(0.99, 0.0) == pytest.approx(0.01)
    assert qpe.circular_distance(0.9375, 0.0625) == pytest.approx(0.125)
    assert qpe.circular_distance(0.1, 0.4) == pytest.approx(0.3)


def test_the_ideal_distribution_used_by_these_tests_is_a_distribution():
    for phase, size in [(1 / 3, 2), (1 / 3, 5), (0.1, 4), (ASYMMETRIC_PHASE, 4), (0.999, 3)]:
        probabilities = ideal_distribution(phase, size)
        assert sum(probabilities) == pytest.approx(1.0)
        assert all(probability >= 0 for probability in probabilities)
    assert ideal_distribution(ASYMMETRIC_PHASE, 4)[13] == pytest.approx(1.0)
    # between two grid points the nearer one is the likelier, and holds at least 4 / pi**2 of the shots
    third = ideal_distribution(1 / 3, 4)
    assert max(range(16), key=third.__getitem__) == 5 and third[5] > 4 / math.pi**2


# --- the plan --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "values, expected",
    [
        ({"phase": 0.25}, RunPlan(5, 1, 0)),
        ({"phase": 0.25, "counting_qubits": 1}, RunPlan(2, 1, 0)),
        ({"phase": 0.25, "counting_qubits": 15}, RunPlan(16, 1, 0)),
        ({"phase": 0.25, "counting_qubits": {"min": 2, "max": 6}}, RunPlan(7, 5, 0)),
        ({"phase": 0.25, "counting_qubits": {"min": 9, "max": 9}}, RunPlan(10, 1, 0)),
        ({"phase": 0.25, "counting_qubits": {"min": 1, "max": 15}}, RunPlan(16, 15, 0)),
    ],
)
def test_plan_is_exact_and_builds_nothing(monkeypatch, values, expected):
    def forbidden(*args, **kwargs):
        raise AssertionError("plan() must not build a circuit")

    params = params_of(**values)
    for name in ("build_circuit", "build_inverse_qft"):
        monkeypatch.setattr(qpe, name, forbidden)
    assert SPEC.plan(params) == expected
    monkeypatch.undo()
    sizes = qpe.counting_sizes(params)
    assert expected.num_circuits == len(sizes)
    assert expected.num_qubits == max(qpe.build_circuit(params.phase, size).num_qubits for size in sizes)


def test_the_widest_run_fits_the_template_limits_and_narrower_limits_refuse_it():
    widest = SPEC.plan(params_of(phase=0.25, counting_qubits={"min": 1, "max": 15}))
    check_plan(widest, SPEC.limits)
    with pytest.raises(LimitExceeded, match="needs 16 qubits; the limit is 12"):
        check_plan(widest, dataclasses.replace(SPEC.limits, max_qubits=12))
    with pytest.raises(LimitExceeded, match="15 circuits; the limit is 8"):
        check_plan(widest, dataclasses.replace(SPEC.limits, max_circuits=8))


# --- the circuits ----------------------------------------------------------------------------------


def test_inverse_qft_on_three_qubits():
    # the last qubit is decoded first; every earlier one first has the decoded bits rotated out
    inverse = qpe.build_inverse_qft(3)
    assert inverse.num_qubits == 3 and inverse.num_clbits == 0
    assert gate_trace(inverse) == [
        ("h", (2,)),
        ("cp", (2, 1)),
        ("h", (1,)),
        ("cp", (1, 0)),
        ("cp", (2, 0)),
        ("h", (0,)),
    ]
    assert [angle for _, angle in phase_gates(inverse)] == pytest.approx([-math.pi / 2, -math.pi / 2, -math.pi / 4])


@pytest.mark.parametrize("num_qubits", [1, 2, 3, 4, 6, 9])
def test_inverse_qft_has_no_swaps_and_halves_the_angle_with_every_step_of_distance(num_qubits):
    inverse = qpe.build_inverse_qft(num_qubits)
    operations = dict(inverse.count_ops())
    assert "swap" not in operations
    assert operations["h"] == num_qubits
    assert operations.get("cp", 0) == num_qubits * (num_qubits - 1) // 2

    pairs = set()
    for (decoded, qubit), angle in phase_gates(inverse):
        assert decoded > qubit
        assert angle == pytest.approx(-math.pi / 2 ** (decoded - qubit))
        pairs.add((decoded, qubit))
    assert pairs == {(high, low) for high in range(num_qubits) for low in range(high)}


@pytest.mark.parametrize("num_qubits", [1, 2, 3, 5, 8])
def test_inverse_qft_is_the_library_transform_without_swaps_on_the_register_read_backwards(num_qubits):
    # Qiskit's inverse transform starts with swaps that reverse the register. Leaving them out is the
    # same as renaming qubit j to n-1-j in the rest of it, and that renamed rest is what is built here.
    # Only the gate lists are compared; controlled phases commute, so what matters for each qubit is
    # which of them come before its Hadamard.
    from qiskit.synthesis import synth_qft_full

    def canonical(circuit, rename):
        gates = [
            (instruction.operation.name, sorted(rename(qubit) for qubit in qubit_indices(circuit, instruction)))
            + ((round(float(instruction.operation.params[0]), 12),) if instruction.operation.params else ())
            for instruction in circuit.data
        ]
        before_hadamard = {}
        for qubit in range(num_qubits):
            hadamard = gates.index(("h", [qubit]))
            before_hadamard[qubit] = sorted(gate for gate in gates[:hadamard] if gate[0] == "cp" and qubit in gate[1])
        return sorted(gates), before_hadamard

    library = synth_qft_full(num_qubits, do_swaps=False, inverse=True)
    if set(library.count_ops()) - {"h", "cp"}:
        pytest.skip("this Qiskit builds its transform from other gates; there is nothing to compare gate by gate")
    built = qpe.build_inverse_qft(num_qubits)
    assert canonical(built, lambda qubit: qubit) == canonical(library, lambda qubit: num_qubits - 1 - qubit)
    if num_qubits > 1:
        assert canonical(built, lambda qubit: qubit) != canonical(library, lambda qubit: qubit)


@pytest.mark.parametrize("num_qubits", [2, 5])
def test_inverse_qft_rotates_a_qubit_only_before_its_own_hadamard_and_by_qubits_already_decoded(num_qubits):
    trace = gate_trace(qpe.build_inverse_qft(num_qubits))
    hadamard_at = {qubits[0]: position for position, (name, qubits) in enumerate(trace) if name == "h"}
    assert [qubit for qubit in sorted(hadamard_at, key=hadamard_at.get)] == list(reversed(range(num_qubits)))
    for position, (name, qubits) in enumerate(trace):
        if name == "cp":
            decoded, qubit = qubits
            assert hadamard_at[decoded] < position < hadamard_at[qubit]


@pytest.mark.parametrize("phase, counting_qubits", [(0.3125, 4), (ASYMMETRIC_PHASE, 4), (1 / 3, 1), (1 / 3, 7)])
def test_circuit_is_preparation_then_kickback_then_inverse_qft_then_measurement(phase, counting_qubits):
    circuit = qpe.build_circuit(phase, counting_qubits)
    target = counting_qubits
    assert circuit.name == f"qpe-{counting_qubits}"
    assert circuit.num_qubits == counting_qubits + 1 and circuit.num_clbits == counting_qubits

    counting = range(counting_qubits)
    assert gate_trace(circuit) == (
        [("x", (target,))]
        + [("h", (qubit,)) for qubit in counting]
        + [("cp", (qubit, target)) for qubit in counting]
        + gate_trace(qpe.build_inverse_qft(counting_qubits))
        + [("measure", (qubit,)) for qubit in counting]
    )
    assert dict(circuit.count_ops()) == {
        "x": 1,
        "h": 2 * counting_qubits,
        "cp": counting_qubits + counting_qubits * (counting_qubits - 1) // 2,
        "measure": counting_qubits,
    }


@pytest.mark.parametrize("phase, counting_qubits", [(0.3125, 4), (ASYMMETRIC_PHASE, 4), (1 / 3, 6), (0.999, 9)])
def test_there_is_one_controlled_phase_per_counting_qubit_with_the_angle_doubling(phase, counting_qubits):
    circuit = qpe.build_circuit(phase, counting_qubits)
    target = counting_qubits
    kickbacks = [(qubits, angle) for qubits, angle in phase_gates(circuit) if target in qubits]
    assert len(kickbacks) == counting_qubits
    for power, (qubits, angle) in enumerate(kickbacks):
        assert qubits == (power, target)  # counting qubit j controls U applied 2**j times
        assert angle == pytest.approx(2 * math.pi * ((phase * 2**power) % 1.0))
        assert cmath.exp(1j * angle) == pytest.approx(cmath.exp(2j * math.pi * phase * 2**power), abs=1e-9)


def test_the_angles_of_the_asymmetric_phase_on_four_counting_qubits():
    # 13/16 of a turn, then 26/16, 52/16 and 104/16 with the whole turns dropped
    circuit = qpe.build_circuit(ASYMMETRIC_PHASE, 4)
    kickbacks = [angle for qubits, angle in phase_gates(circuit) if 4 in qubits]
    assert kickbacks == pytest.approx([13 * math.pi / 8, 5 * math.pi / 4, math.pi / 2, math.pi])


@pytest.mark.parametrize("counting_qubits", [1, 2, 4, 7])
def test_counting_qubits_are_measured_in_reverse_and_the_target_is_not(counting_qubits):
    # without swaps counting qubit j holds bit t-1-j of the answer, so that is the bit it is read into
    circuit = qpe.build_circuit(ASYMMETRIC_PHASE, counting_qubits)
    assert measurement_map(circuit) == {qubit: counting_qubits - 1 - qubit for qubit in range(counting_qubits)}
    assert "swap" not in circuit.count_ops()


def test_the_target_is_prepared_in_its_eigenstate_and_only_ever_controlled_on():
    circuit = qpe.build_circuit(ASYMMETRIC_PHASE, 4)
    on_target = [instruction.operation.name for instruction in circuit.data if 4 in qubit_indices(circuit, instruction)]
    assert on_target == ["x", "cp", "cp", "cp", "cp"]


def test_every_counting_qubit_starts_in_superposition_and_ends_measured():
    circuit = qpe.build_circuit(ASYMMETRIC_PHASE, 4)
    for qubit in range(4):
        names = [
            instruction.operation.name for instruction in circuit.data if qubit in qubit_indices(circuit, instruction)
        ]
        # one Hadamard to superpose it, one to decode it, controlled phases in between and after
        assert names[0] == "h" and names[-1] == "measure"
        assert names.count("h") == 2 and names.count("measure") == 1
        assert set(names) == {"h", "cp", "measure"}
    # qubit 0 is decoded last, so nothing comes between its second Hadamard and its measurement
    on_first = [instruction.operation.name for instruction in circuit.data if 0 in qubit_indices(circuit, instruction)]
    assert on_first[-2:] == ["h", "measure"]


def test_a_phase_of_zero_still_has_every_gate():
    circuit = qpe.build_circuit(0.0, 3)
    assert [angle for qubits, angle in phase_gates(circuit) if 3 in qubits] == [0.0, 0.0, 0.0]
    assert circuit.count_ops()["cp"] == 3 + 3


# --- the analysis ----------------------------------------------------------------------------------


def test_most_frequent_outcome_reads_the_rightmost_character_as_the_lowest_bit():
    assert qpe.most_frequent_outcome({"0001": 9, "1000": 1}) == 1
    assert qpe.most_frequent_outcome({"0001": 1, "1000": 9}) == 8
    assert qpe.most_frequent_outcome({"1101": 7, "1011": 3}) == 13
    assert qpe.most_frequent_outcome({"0": 4}) == 0


def test_most_frequent_outcome_takes_the_smallest_on_a_tie():
    assert qpe.most_frequent_outcome({"0110": 50, "0101": 50}) == 5
    assert qpe.most_frequent_outcome({"111": 3, "000": 3, "010": 3, "100": 1}) == 0


def test_most_frequent_outcome_needs_shots():
    with pytest.raises(ValueError, match="no shots"):
        qpe.most_frequent_outcome({})
    with pytest.raises(ValueError, match="no shots"):
        qpe.most_frequent_outcome({"01": 0})


def test_analysis_of_hand_written_counts():
    counts = [
        {"01": 70, "10": 19, "00": 8, "11": 3},  # t = 2: 1/4
        {"011": 68, "010": 18, "100": 9, "001": 5},  # t = 3: 3/8
        {"0101": 69, "0110": 17, "0100": 9, "0111": 5},  # t = 4: 5/16
    ]
    analysis = qpe.analyse_counts(1 / 3, [2, 3, 4], counts)
    assert analysis["counting_qubits"] == [2, 3, 4]
    assert analysis["outcomes"] == [1, 3, 5]
    assert analysis["estimates"] == [0.25, 0.375, 0.3125]
    assert analysis["errors"] == pytest.approx([1 / 12, 1 / 24, 1 / 48])
    assert analysis["resolution"] == [0.125, 0.0625, 0.03125]
    assert analysis["largest_index"] == 2
    assert analysis["estimated_phase"] == 0.3125
    assert analysis["error"] == pytest.approx(1 / 48)
    assert analysis["winning_share"] == 0.69  # of the largest circuit's shots


def test_analysis_of_an_exact_phase_has_no_error():
    analysis = qpe.analyse_counts(ASYMMETRIC_PHASE, [4], [{"1101": 100}])
    assert (analysis["outcomes"], analysis["estimated_phase"], analysis["error"]) == ([13], 0.8125, 0.0)
    # read backwards the same counts would give 11/16
    assert qpe.analyse_counts(ASYMMETRIC_PHASE, [4], [{"1011": 100}])["estimated_phase"] == 0.6875


def test_analysis_takes_the_smallest_outcome_on_a_tie():
    # a phase exactly between two grid points: both neighbours are as likely, and as far away
    analysis = qpe.analyse_counts(0.34375, [4], [{"0110": 40, "0101": 40, "0100": 12, "0111": 8}])
    assert analysis["outcomes"] == [5]
    assert analysis["estimated_phase"] == 0.3125
    assert analysis["error"] == pytest.approx(0.03125) and analysis["error"] <= analysis["resolution"][0]


def test_analysis_measures_the_error_around_the_circle():
    # just under a full turn, the nearest grid point is 0, a hundredth away and not 0.99 away
    analysis = qpe.analyse_counts(0.99, [3], [{"000": 90, "111": 10}])
    assert analysis["estimated_phase"] == 0.0
    assert analysis["error"] == pytest.approx(0.01)
    assert analysis["error"] <= analysis["resolution"][0]
    # and the other way round: a small phase estimated as 7/8
    assert qpe.analyse_counts(0.01, [3], [{"111": 60, "000": 40}])["error"] == pytest.approx(0.135)


def test_analysis_reports_the_circuit_with_the_most_counting_qubits_whatever_the_order():
    analysis = qpe.analyse_counts(0.3125, [4, 2, 3], [{"0101": 10}, {"01": 10}, {"011": 10}])
    assert analysis["largest_index"] == 0
    assert analysis["estimated_phase"] == 0.3125 and analysis["error"] == 0.0
    assert analysis["estimates"] == [0.3125, 0.25, 0.375]


def test_the_winning_share_is_that_of_the_outcome_the_estimate_is_read_from():
    largest = {"0101": 30, "0110": 30, "0000": 40}
    analysis = qpe.analyse_counts(0.3125, [4, 1], [largest, {"0": 99, "1": 1}])
    assert analysis["estimated_phase"] == 0.0 and analysis["winning_share"] == 0.4
    # without noise the likelier neighbour of any phase gets at least 4 / pi^2 of the shots
    for phase in (0.0, 1 / 3, 0.34375, 0.1):
        assert max(ideal_distribution(phase, 4)) >= 4 / math.pi**2 - 1e-12


def test_analysis_needs_one_counts_per_number_of_counting_qubits():
    with pytest.raises(ValueError):
        qpe.analyse_counts(0.25, [2, 3], [{"01": 1}])
    with pytest.raises(ValueError):
        qpe.analyse_counts(0.25, [], [])


# --- a whole run, with the stand-in engine -----------------------------------------------------------


def test_run_with_one_size_executes_one_circuit(recorder):
    ctx = FlowContext(backend=BackendSpec(), shots=1000, reporter=recorder)
    with fake_engine(ideal_counts(ASYMMETRIC_PHASE)) as engine:
        outputs = SPEC.run(params_of(phase=ASYMMETRIC_PHASE), ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    assert [circuit.name for circuit in engine.circuits] == ["qpe-4"]
    assert outputs["counts"] == {"counts": {"1101": 1000}, "shots": 1000}
    assert outputs["estimated_phase"] == {"value": 0.8125, "unit": None}
    assert outputs["error"] == {"value": 0.0, "unit": None}
    assert outputs["winning_share"] == {"value": 1.0, "unit": None}
    curve = outputs["precision_curve"]
    assert (curve["x_label"], curve["y_label"]) == ("Counting qubits", "Phase error")
    assert curve["series"] == [
        {"name": "measured", "x": [4], "y": [0.0]},
        {"name": "resolution", "x": [4], "y": [0.03125]},
    ]
    assert outputs["circuit"]["num_qubits"] == 5
    assert outputs["circuit"] == circuit_value(qpe.build_circuit(ASYMMETRIC_PHASE, 4))
    assert outputs["circuit"] == circuit_value(engine.circuits[0])
    assert recorder.steps == [
        (1, "build", "classical", "completed"),
        (2, "run", "circuits", "completed"),
        (3, "analyse", "classical", "completed"),
    ]
    (call,) = engine.calls
    assert call.shots == 1000 and call.circuits[0].num_qubits == 5 and call.circuits[0].num_clbits == 4
    assert ctx.usage["circuits"] == 1 and ctx.usage["shots"] == 1000


def test_run_range_executes_one_circuit_per_size_and_reports_the_largest(recorder):
    ctx = FlowContext(backend=BackendSpec(), shots=2000, reporter=recorder)
    with fake_engine(ideal_counts(1 / 3)) as engine:
        outputs = SPEC.run(params_of(phase=1 / 3, counting_qubits={"min": 2, "max": 6}), ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    assert [circuit.name for circuit in engine.circuits] == ["qpe-2", "qpe-3", "qpe-4", "qpe-5", "qpe-6"]
    measured, resolution = outputs["precision_curve"]["series"]
    assert (measured["name"], resolution["name"]) == ("measured", "resolution")
    assert measured["x"] == resolution["x"] == [2, 3, 4, 5, 6]
    # 1/3 is rounded to 1/4, 3/8, 5/16, 11/32 and 21/64
    assert measured["y"] == pytest.approx([1 / 12, 1 / 24, 1 / 48, 1 / 96, 1 / 192])
    assert resolution["y"] == [2**-3, 2**-4, 2**-5, 2**-6, 2**-7]
    assert all(error <= bound for error, bound in zip(measured["y"], resolution["y"]))
    # the scalars, the counts and the circuit are those of six counting qubits
    assert outputs["estimated_phase"]["value"] == 21 / 64
    assert outputs["error"]["value"] == pytest.approx(1 / 192)
    assert max(outputs["counts"]["counts"], key=outputs["counts"]["counts"].get) == "010101"
    assert outputs["counts"]["shots"] == 2000
    assert outputs["circuit"]["num_qubits"] == 7
    assert ctx.usage["circuits"] == 5 and ctx.usage["shots"] == 10000
    started = recorder.named("step_started")[0]
    assert started[5] == {"num_qubits": 7, "circuits": 5}
    progress = [event[2] for event in recorder.named("step_updated") if event[1] == 2]
    assert progress[-1] == {"circuits_total": 5, "circuits_done": 5}


def test_run_reports_a_noisy_result_honestly(recorder):
    ctx = FlowContext(backend=BackendSpec(), shots=100, reporter=recorder)
    with fake_engine({"1011": 45, "1101": 40, "0000": 15}):
        outputs = SPEC.run(params_of(phase=ASYMMETRIC_PHASE), ctx)
    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    assert outputs["estimated_phase"]["value"] == 0.6875
    assert outputs["error"]["value"] == pytest.approx(0.125)
    assert outputs["winning_share"]["value"] == 0.45
    assert outputs["precision_curve"]["series"][0]["y"] == pytest.approx([0.125])


def test_run_algorithm_runs_a_range_in_parallel(prefect_harness, recorder):
    import time
    import threading

    from qbitbridge.algorithms.runner import run_algorithm

    answers = ideal_counts(1 / 3)
    together = threading.Barrier(3, timeout=5)

    def counts(circuit, shots, seed):
        together.wait()  # passes only while three circuits are being run at the same time
        time.sleep(0.02)
        return answers(circuit, shots, seed)

    ctx = FlowContext(backend=BackendSpec(seed=40), shots=500, reporter=recorder)
    with fake_engine(counts) as engine:
        outputs = run_algorithm("qpe", {"phase": 1 / 3, "counting_qubits": {"min": 1, "max": 6}}, ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    assert list(outputs) == ["counts", "estimated_phase", "error", "winning_share", "precision_curve", "circuit"]
    assert sorted(circuit.name for circuit in engine.circuits) == [f"qpe-{size}" for size in range(1, 7)]
    assert 3 <= engine.max_in_flight <= SPEC.limits.max_parallel
    # each circuit got its own seed, whatever order the batches ran in
    assert sorted(seed for call in engine.calls for seed in call.seeds) == [40, 41, 42, 43, 44, 45]
    measured, resolution = outputs["precision_curve"]["series"]
    assert measured["x"] == resolution["x"] == [1, 2, 3, 4, 5, 6]
    assert all(error <= bound for error, bound in zip(measured["y"], resolution["y"]))
    assert outputs["estimated_phase"]["value"] == 21 / 64
    assert recorder.outputs == outputs
    assert [step[1] for step in recorder.steps] == ["build", "run", "analyse"]


def test_effective_limits_are_checked_before_anything_is_built(recorder):
    from qbitbridge.algorithms.runner import run_algorithm

    small = dataclasses.replace(SPEC.limits, max_qubits=4, max_circuits=2)
    ctx = FlowContext(backend=BackendSpec(), shots=10, reporter=recorder, limits=small)
    with fake_engine() as engine:
        with pytest.raises(LimitExceeded, match="needs 5 qubits; the limit is 4"):
            run_algorithm("qpe", {"phase": 0.25}, ctx)
        with pytest.raises(LimitExceeded, match="3 circuits; the limit is 2"):
            run_algorithm("qpe", {"phase": 0.25, "counting_qubits": {"min": 1, "max": 3}}, ctx)
        with pytest.raises(ParamError, match="phase"):
            run_algorithm("qpe", {"phase": 1.0}, ctx)
    assert engine.calls == [] and recorder.events == []


def test_the_command_line_runs_a_range(prefect_harness, capsys):
    from qbitbridge.algorithms import __main__ as cli

    arguments = ["run", "qpe", "--params", '{"phase": 0.8125, "counting_qubits": {"min": 2, "max": 4}}']
    with fake_engine(ideal_counts(ASYMMETRIC_PHASE)):
        status = cli.main([*arguments, "--shots", "200"])
    captured = capsys.readouterr()
    assert status == 0, captured.err
    result = json.loads(captured.out)
    assert_outputs_have_their_declared_shapes(SPEC, result["outputs"])
    assert result["outputs"]["estimated_phase"] == {"value": 0.8125, "unit": None}
    assert result["outputs"]["counts"] == {"counts": {"1101": 200}, "shots": 200}
    assert result["usage"]["circuits"] == 3 and result["usage"]["shots"] == 600
    for words in ("step 1 [build]", "step 2 [run]", "step 3 [analyse]"):
        assert words in captured.err


# --- on a real engine (cluster only) ---------------------------------------------------------------

SIM_SHOTS = 4000


@pytest.mark.sim
@pytest.mark.parametrize(
    "phase, counting_qubits, bitstring",
    [
        (0.3125, 4, "0101"),  # 5/16
        (ASYMMETRIC_PHASE, 4, "1101"),  # 13/16; read backwards it would be "1011"
        (ASYMMETRIC_PHASE, 6, "110100"),  # the same phase with two qubits to spare: 52/64
        (0.125, 3, "001"),
        (0.375, 3, "011"),
        (0.5, 1, "1"),
        (0.0, 3, "000"),
    ],
)
def test_ideal_simulation_measures_an_exact_phase_with_certainty(sim_spec, phase, counting_qubits, bitstring):
    from qbitbridge.sim import run_circuits

    shots = 500
    result = run_circuits(dataclasses.replace(sim_spec, seed=3), [qpe.build_circuit(phase, counting_qubits)], shots)
    assert result.counts == [{bitstring: shots}]
    analysis = qpe.analyse_counts(phase, [counting_qubits], result.counts)
    assert analysis["estimated_phase"] == phase and analysis["error"] == 0.0


@pytest.mark.sim
def test_run_algorithm_on_a_real_engine_reads_the_bits_in_the_right_order(prefect_harness, sim_spec, recorder):
    from qbitbridge.algorithms.runner import run_algorithm

    ctx = FlowContext(backend=dataclasses.replace(sim_spec, seed=11), shots=400, reporter=recorder)
    outputs = run_algorithm("qpe", {"phase": ASYMMETRIC_PHASE, "counting_qubits": 4}, ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    assert outputs["counts"] == {"counts": {"1101": 400}, "shots": 400}
    assert outputs["estimated_phase"]["value"] == 0.8125  # and not 0.6875, its mirror image
    assert outputs["error"]["value"] == 0.0
    assert outputs["winning_share"]["value"] == 1.0
    assert outputs["precision_curve"]["series"][0] == {"name": "measured", "x": [4], "y": [0.0]}
    assert [step[3] for step in recorder.steps] == ["completed"] * 3
    assert ctx.usage["circuits"] == 1 and ctx.usage["shots"] == 400 and ctx.usage["engine_seconds"] > 0
    assert ctx.engine_info["id"] == sim_spec.engine and ctx.engine_info["device"] == sim_spec.device


@pytest.mark.sim
def test_a_phase_between_grid_points_is_rounded_within_the_resolution_at_every_size(prefect_harness, sim_spec):
    from qbitbridge.algorithms.runner import run_algorithm

    phase = 1 / 3
    ctx = FlowContext(backend=dataclasses.replace(sim_spec, seed=17), shots=SIM_SHOTS)
    outputs = run_algorithm("qpe", {"phase": phase, "counting_qubits": {"min": 2, "max": 6}}, ctx)

    assert_outputs_have_their_declared_shapes(SPEC, outputs)
    measured, resolution = outputs["precision_curve"]["series"]
    # one point per number of counting qubits
    assert measured["x"] == resolution["x"] == [2, 3, 4, 5, 6]
    assert len(measured["y"]) == len(resolution["y"]) == 5
    assert resolution["y"] == [2**-3, 2**-4, 2**-5, 2**-6, 2**-7]
    # The estimate is the most frequent outcome. On an ideal engine the nearest grid point gets at
    # least 68% of the shots here and no other more than 19%, so with 4000 shots the most frequent
    # outcome is the nearest one, and its error is the rounding error.
    for size, error, bound in zip(measured["x"], measured["y"], resolution["y"]):
        nearest = round(phase * 2**size) / 2**size
        assert error == pytest.approx(abs(nearest - phase)), f"t={size}"
        assert error <= bound + 1e-12, f"t={size}: error {error} is above the resolution {bound}"
    assert outputs["estimated_phase"]["value"] == 21 / 64
    assert outputs["error"]["value"] == pytest.approx(1 / 192)
    assert outputs["winning_share"]["value"] == pytest.approx(max(ideal_distribution(phase, 6)), abs=0.04)
    assert ctx.usage["circuits"] == 5 and ctx.usage["shots"] == 5 * SIM_SHOTS


@pytest.mark.sim
@pytest.mark.parametrize("phase, counting_qubits", [(1 / 3, 3), (0.1, 4), (0.95, 3)])
def test_ideal_simulation_follows_the_whole_ideal_distribution(sim_spec, phase, counting_qubits):
    from qbitbridge.sim import run_circuits

    result = run_circuits(
        dataclasses.replace(sim_spec, seed=23), [qpe.build_circuit(phase, counting_qubits)], SIM_SHOTS
    )
    (counts,) = result.counts
    assert sum(counts.values()) == SIM_SHOTS
    # every outcome, not only the likeliest: within 5 standard errors of the binomial, which is at
    # most 0.04 for 4000 shots, plus two shots where the standard error is next to nothing
    for outcome, expected in enumerate(ideal_distribution(phase, counting_qubits)):
        bitstring = format(outcome, f"0{counting_qubits}b")
        got = counts.get(bitstring, 0) / SIM_SHOTS
        sigma = math.sqrt(expected * (1 - expected) / SIM_SHOTS)
        assert (
            abs(got - expected) <= 5 * sigma + 2 / SIM_SHOTS
        ), f"{bitstring}: measured {got:.4f}, ideal {expected:.4f}, 5 sigma = {5 * sigma:.4f}"
