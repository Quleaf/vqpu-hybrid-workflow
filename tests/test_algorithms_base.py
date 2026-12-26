"""The algorithm contract: specs, limits, parameter validation and the output shapes."""

import json
import math
import dataclasses

import pytest
import pydantic

from qbitbridge.algorithms.base import (
    OUTPUT_TYPES,
    Limits,
    RunPlan,
    OutputSpec,
    ParamError,
    OutputError,
    RunCancelled,
    AlgorithmSpec,
    LimitExceeded,
    check_plan,
    validate_output,
    validate_params,
)

LIMITS = Limits(max_qubits=5, max_circuits=4, max_iterations=0, max_parallel=2, max_run_seconds=60)


class EchoParams(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid")

    width: int = pydantic.Field(default=2, ge=1, le=8, title="Width", description="Number of qubits.")
    label: str = pydantic.Field(default="x", title="Label", description="Any text.")

    @pydantic.model_validator(mode="after")
    def _no_sevens(self):
        if self.width == 7:
            raise ParamError("seven is not available; choose another width")
        return self


def make_spec(**changes) -> AlgorithmSpec:
    values = {
        "id": "echo",
        "version": "1.0.0",
        "title": "Echo",
        "summary": "Returns its parameters.",
        "category": "oracle",
        "params_model": EchoParams,
        "outputs": (OutputSpec("answer", "Answer", "text", "What was asked."),),
        "limits": LIMITS,
        "run": lambda params, ctx: {"answer": {"text": params.label}},
        "plan": lambda params: RunPlan(num_qubits=params.width, num_circuits=1, iterations=0),
    }
    values.update(changes)
    return AlgorithmSpec(**values)


# --- the plain data ------------------------------------------------------------------------------


def test_output_types():
    assert OUTPUT_TYPES == ("counts", "series", "table", "scalar", "text", "circuit")


def test_dataclass_fields_match_the_contract():
    def names(cls):
        return [f.name for f in dataclasses.fields(cls)]

    assert names(OutputSpec) == ["key", "title", "type", "description"]
    assert names(Limits) == ["max_qubits", "max_circuits", "max_iterations", "max_parallel", "max_run_seconds"]
    assert names(RunPlan) == ["num_qubits", "num_circuits", "iterations"]
    assert names(AlgorithmSpec) == [
        "id",
        "version",
        "title",
        "summary",
        "category",
        "params_model",
        "outputs",
        "limits",
        "run",
        "plan",
    ]
    assert OutputSpec("k", "K", "text").description == ""


def test_specs_are_frozen():
    for value in (LIMITS, RunPlan(1, 1, 0), OutputSpec("k", "K", "text"), make_spec()):
        with pytest.raises(dataclasses.FrozenInstanceError):
            value.id = "other"


def test_limits_to_dict():
    assert LIMITS.to_dict() == {
        "max_qubits": 5,
        "max_circuits": 4,
        "max_iterations": 0,
        "max_parallel": 2,
        "max_run_seconds": 60,
    }


def test_exception_hierarchy():
    assert issubclass(ParamError, ValueError)
    assert issubclass(LimitExceeded, ValueError)
    assert issubclass(RunCancelled, Exception) and not issubclass(RunCancelled, ValueError)
    assert issubclass(OutputError, ValueError)


def test_describe_is_the_catalogue_entry():
    entry = make_spec().describe()
    assert list(entry) == ["id", "version", "title", "summary", "category", "params_schema", "outputs", "limits"]
    assert entry["id"] == "echo" and entry["version"] == "1.0.0" and entry["category"] == "oracle"
    assert entry["params_schema"] == EchoParams.model_json_schema()
    assert entry["params_schema"]["properties"]["width"]["title"] == "Width"
    assert entry["outputs"] == [{"key": "answer", "title": "Answer", "type": "text", "description": "What was asked."}]
    assert entry["limits"] == LIMITS.to_dict()
    assert json.loads(json.dumps(entry)) == entry


# --- parameters and plans ------------------------------------------------------------------------


def test_validate_params_returns_the_model():
    params = validate_params(make_spec(), {"width": 3})
    assert isinstance(params, EchoParams) and params.width == 3 and params.label == "x"


def test_validate_params_accepts_an_already_validated_model():
    model = EchoParams(width=4)
    assert validate_params(make_spec(), model) is model


def test_schema_violations_become_param_error_naming_the_field():
    with pytest.raises(ParamError) as caught:
        validate_params(make_spec(), {"width": 99})
    assert "width" in str(caught.value)
    assert not isinstance(caught.value, pydantic.ValidationError)


def test_unknown_parameters_are_rejected_by_name():
    with pytest.raises(ParamError, match="colour"):
        validate_params(make_spec(), {"colour": "red"})


def test_semantic_errors_keep_their_own_message():
    with pytest.raises(ParamError) as caught:
        validate_params(make_spec(), {"width": 7})
    assert "seven is not available; choose another width" in str(caught.value)
    assert "Value error" not in str(caught.value)


def test_parameters_must_be_an_object():
    with pytest.raises(ParamError, match="object"):
        validate_params(make_spec(), ["width", 3])


def test_check_plan_accepts_a_plan_inside_the_limits():
    check_plan(RunPlan(num_qubits=5, num_circuits=4, iterations=0), LIMITS)


@pytest.mark.parametrize(
    "plan, word",
    [
        (RunPlan(num_qubits=6, num_circuits=1, iterations=0), "qubits"),
        (RunPlan(num_qubits=2, num_circuits=5, iterations=0), "circuits"),
        (RunPlan(num_qubits=2, num_circuits=1, iterations=1), "iterations"),
    ],
)
def test_check_plan_names_the_limit_that_is_exceeded(plan, word):
    with pytest.raises(LimitExceeded, match=word):
        check_plan(plan, LIMITS)


# --- output values: exactly the shapes of the contract table ---------------------------------------

VALID = {
    "counts": [
        {"counts": {"00": 3, "11": 5}, "shots": 8},
        {"counts": {}, "shots": 0},
    ],
    "series": [
        {"x_label": "k", "y_label": "p", "series": [{"name": "measured", "x": [1, 2], "y": [0.5, 1.0]}]},
        {"x_label": "", "y_label": "", "series": []},
    ],
    "table": [
        {"columns": ["a", "b", "c", "d"], "rows": [["x", 1, True, None], ["y", 2.5, False, None]]},
        {"columns": [], "rows": []},
    ],
    "scalar": [
        {"value": 0.25, "unit": None},
        {"value": 3, "unit": "iterations"},
        {"value": "1011", "unit": None},
        {"value": True, "unit": None},
    ],
    "text": [{"text": "hello"}],
    "circuit": [{"qasm3": "OPENQASM 3.0;", "num_qubits": 3, "depth": 4}],
}

INVALID = {
    "counts": [
        None,
        {"counts": {"00": 3}},  # shots missing
        {"counts": {"00": 3}, "shots": 3, "extra": 1},
        {"counts": {"00": 3.0}, "shots": 3},
        {"counts": {"00": True}, "shots": 3},
        {"counts": {"0x": 3}, "shots": 3},
        {"counts": {"": 3}, "shots": 3},
        {"counts": {7: 3}, "shots": 3},
        {"counts": {"00": -1}, "shots": 3},
        {"counts": {"00": 3}, "shots": "3"},
        {"counts": [("00", 3)], "shots": 3},
    ],
    "series": [
        {"x_label": "k", "y_label": "p"},
        {"x_label": "k", "y_label": "p", "series": [{"name": "m", "x": [1, 2], "y": [0.5]}]},
        {"x_label": "k", "y_label": "p", "series": [{"name": "m", "x": [1], "y": ["high"]}]},
        {"x_label": "k", "y_label": "p", "series": [{"name": "m", "x": [1], "y": [math.nan]}]},
        {"x_label": "k", "y_label": "p", "series": [{"name": "m", "x": [1], "y": [math.inf]}]},
        {"x_label": "k", "y_label": "p", "series": [{"name": "m", "x": [True], "y": [1]}]},
        {"x_label": "k", "y_label": "p", "series": [{"x": [1], "y": [1]}]},
        {"x_label": 1, "y_label": "p", "series": []},
        {"x_label": "k", "y_label": "p", "series": {"name": "m", "x": [1], "y": [1]}},
    ],
    "table": [
        {"columns": ["a"]},
        {"columns": ["a", "b"], "rows": [[1]]},
        {"columns": ["a"], "rows": [[{"nested": 1}]]},
        {"columns": [1], "rows": []},
        {"columns": ["a"], "rows": [[math.nan]]},
        {"columns": ["a"], "rows": [1]},
    ],
    "scalar": [
        {"value": 1},
        {"value": None, "unit": None},
        {"value": [1], "unit": None},
        {"value": 1, "unit": 2},
        {"value": math.nan, "unit": None},
        {"value": 1, "unit": None, "note": "x"},
    ],
    "text": [{"text": 1}, {}, "hello", {"text": "a", "more": "b"}],
    "circuit": [
        {"qasm3": "OPENQASM 3.0;", "num_qubits": 3},
        {"qasm3": "OPENQASM 3.0;", "num_qubits": 3.0, "depth": 4},
        {"qasm3": "OPENQASM 3.0;", "num_qubits": 3, "depth": -1},
        {"qasm3": None, "num_qubits": 3, "depth": 4},
        {"qasm3": "OPENQASM 3.0;", "num_qubits": True, "depth": 4},
    ],
}


def test_every_output_type_has_examples():
    assert set(VALID) == set(INVALID) == set(OUTPUT_TYPES)


@pytest.mark.parametrize("output_type, value", [(t, v) for t, values in VALID.items() for v in values])
def test_valid_output_values_pass(output_type, value):
    validate_output(OutputSpec("result", "Result", output_type), value)
    json.dumps(value, allow_nan=False)


@pytest.mark.parametrize("output_type, value", [(t, v) for t, values in INVALID.items() for v in values])
def test_malformed_output_values_are_rejected(output_type, value):
    with pytest.raises(OutputError) as caught:
        validate_output(OutputSpec("result", "Result", output_type), value)
    assert "result" in str(caught.value)


def test_numpy_integers_are_rejected_because_json_cannot_carry_them():
    numpy = pytest.importorskip("numpy")
    with pytest.raises(OutputError):
        validate_output(OutputSpec("c", "C", "counts"), {"counts": {"0": numpy.int64(3)}, "shots": 3})


def test_unknown_output_type_is_rejected():
    with pytest.raises(OutputError, match="histogram"):
        validate_output(OutputSpec("c", "C", "histogram"), {})
