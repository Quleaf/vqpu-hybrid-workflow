"""The template registry and the catalogue it produces."""

import json
import dataclasses

import pytest
import pydantic

from qbitbridge.algorithms import registry
from qbitbridge.algorithms.base import (
    OUTPUT_TYPES,
    Limits,
    RunPlan,
    OutputSpec,
    AlgorithmSpec,
)

LIMITS = Limits(max_qubits=4, max_circuits=2, max_iterations=0, max_parallel=1, max_run_seconds=30)


class Inner(pydantic.BaseModel):
    depth: int = pydantic.Field(default=1, title="Depth", description="How deep.")


class Params(pydantic.BaseModel):
    width: int = pydantic.Field(default=2, title="Width", description="Number of qubits.")
    inner: Inner | None = pydantic.Field(default=None, title="Inner", description="Nested settings.")


class UntitledParams(pydantic.BaseModel):
    width: int = pydantic.Field(default=2, description="Number of qubits.")


class UndescribedNestedParams(pydantic.BaseModel):
    class Nested(pydantic.BaseModel):
        depth: int = pydantic.Field(default=1, title="Depth")

    choice: list[Nested] | str = pydantic.Field(default="x", title="Choice", description="A list or a word.")


def make_spec(**changes) -> AlgorithmSpec:
    values = {
        "id": "registry-test",
        "version": "1.0.0",
        "title": "Registry test",
        "summary": "Used by the registry tests.",
        "category": "sweep",
        "params_model": Params,
        "outputs": (OutputSpec("note", "Note", "text"),),
        "limits": LIMITS,
        "run": lambda params, ctx: {"note": {"text": "x"}},
        "plan": lambda params: RunPlan(num_qubits=params.width, num_circuits=1, iterations=0),
    }
    values.update(changes)
    return AlgorithmSpec(**values)


@pytest.fixture
def clean_registry():
    """Remove whatever a test registered."""
    before = set(registry._REGISTRY)
    registry.list_algorithms()  # make sure the built-in templates are loaded before taking stock
    before = set(registry._REGISTRY)
    yield
    for algorithm_id in set(registry._REGISTRY) - before:
        registry.unregister(algorithm_id)


def test_the_built_in_templates_are_registered():
    ids = [spec.id for spec in registry.list_algorithms()]
    assert "bernstein-vazirani" in ids and "grover" in ids


def test_register_returns_the_spec_and_makes_it_findable(clean_registry):
    spec = make_spec()
    assert registry.register(spec) is spec
    assert registry.get_algorithm("registry-test") is spec


def test_registering_the_same_spec_again_is_harmless(clean_registry):
    spec = make_spec()
    registry.register(spec)
    assert registry.register(spec) is spec


def test_a_duplicate_id_is_rejected(clean_registry):
    registry.register(make_spec())
    with pytest.raises(ValueError, match="registry-test.*already registered"):
        registry.register(make_spec(title="Another one"))


def test_a_built_in_id_cannot_be_taken(clean_registry):
    with pytest.raises(ValueError, match="already registered"):
        registry.register(make_spec(id="grover"))
    assert registry.get_algorithm("grover").title == "Grover search"


def test_unknown_id_lists_the_known_ids():
    with pytest.raises(KeyError) as caught:
        registry.get_algorithm("teleportation")
    message = str(caught.value)
    assert "teleportation" in message
    assert "bernstein-vazirani" in message and "grover" in message


def test_list_is_sorted_by_category_then_id(clean_registry):
    registry.register(make_spec(id="zz-oracle", category="oracle"))
    registry.register(make_spec(id="aa-oracle", category="oracle"))
    registry.register(make_spec(id="aa-variational", category="variational"))
    listed = [(spec.category, spec.id) for spec in registry.list_algorithms()]
    assert listed == sorted(listed)
    ids = [spec.id for spec in registry.list_algorithms()]
    assert ids.index("aa-oracle") < ids.index("bernstein-vazirani") < ids.index("zz-oracle") < ids.index("grover")
    assert ids.index("grover") < ids.index("aa-variational")


def test_unregister(clean_registry):
    registry.register(make_spec())
    registry.unregister("registry-test")
    registry.unregister("registry-test")
    with pytest.raises(KeyError):
        registry.get_algorithm("registry-test")


def test_catalogue_entries_are_json_and_complete():
    entries = registry.catalogue()
    assert [entry["id"] for entry in entries] == [spec.id for spec in registry.list_algorithms()]
    assert json.loads(json.dumps(entries)) == entries
    limit_names = [field.name for field in dataclasses.fields(Limits)]
    for entry in entries:
        assert set(entry) == {"id", "version", "title", "summary", "category", "params_schema", "outputs", "limits"}
        assert entry["params_schema"]["type"] == "object" and entry["params_schema"]["properties"]
        assert entry["outputs"], entry["id"]
        for output in entry["outputs"]:
            assert set(output) == {"key", "title", "type", "description"}
            assert output["type"] in OUTPUT_TYPES and output["title"] and output["description"]
        assert list(entry["limits"]) == limit_names
        assert all(isinstance(value, int) for value in entry["limits"].values())


def _fields_of(schema: dict, root: dict):
    """Every property schema in a JSON Schema, following local references."""
    for name, prop in schema.get("properties", {}).items():
        yield name, prop
        for alternative in [prop, *prop.get("oneOf", []), *prop.get("anyOf", []), prop.get("items") or {}]:
            reference = alternative.get("$ref")
            if reference:
                yield from _fields_of(root["$defs"][reference.rsplit("/", 1)[-1]], root)


def test_every_parameter_of_every_template_has_a_title_and_a_description():
    for entry in registry.catalogue():
        fields = list(_fields_of(entry["params_schema"], entry["params_schema"]))
        assert fields
        for name, prop in fields:
            assert prop.get("title"), f"{entry['id']}: parameter {name} has no title"
            assert prop.get("description"), f"{entry['id']}: parameter {name} has no description"


@pytest.mark.parametrize(
    "changes, complaint",
    [
        ({"id": "Not_Kebab"}, "kebab-case"),
        ({"id": "trailing-"}, "kebab-case"),
        ({"version": "1.0"}, "semantic version"),
        ({"category": "games"}, "category"),
        ({"title": " "}, "title"),
        ({"summary": ""}, "summary"),
        ({"outputs": ()}, "outputs"),
        ({"outputs": (OutputSpec("a", "A", "text"), OutputSpec("a", "A again", "text"))}, "unique"),
        ({"outputs": (OutputSpec("a", "A", "histogram"),)}, "histogram"),
        ({"params_model": dict}, "params_model"),
        ({"params_model": UntitledParams}, "UntitledParams.width"),
        ({"params_model": UndescribedNestedParams}, "Nested.depth"),
        ({"limits": {"max_qubits": 4}}, "limits"),
        ({"run": None}, "run"),
        ({"plan": "later"}, "plan"),
    ],
)
def test_a_spec_that_breaks_the_contract_is_refused(clean_registry, changes, complaint):
    with pytest.raises(ValueError, match=complaint):
        registry.register(make_spec(**changes))
    assert "registry-test" not in [spec.id for spec in registry.list_algorithms()]


def test_register_wants_an_algorithm_spec():
    with pytest.raises(TypeError):
        registry.register({"id": "x"})


def test_first_use_from_several_threads_at_once_finds_the_built_in_templates():
    import sys
    import textwrap
    import subprocess

    code = textwrap.dedent("""
        import threading
        from qbitbridge.algorithms import registry

        start = threading.Barrier(8)
        failures = []

        def look_up():
            start.wait()
            try:
                registry.get_algorithm("grover")
                assert len(registry.catalogue()) >= 2
            except BaseException as error:
                failures.append(repr(error))

        threads = [threading.Thread(target=look_up) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not failures, failures
        print("ok")
        """)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().endswith("ok")
