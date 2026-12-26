"""What ``import qbitbridge`` exposes, and what the new sub-packages may import."""

import sys
import types
import textwrap
import subprocess

import pytest

REQUIRED_SUBMODULES = ("clusters", "options", "utils", "launcher", "vqpubase", "vqpuflow")
OPTIONAL_SUBMODULES = {
    "vqpubraket": "HAS_BRAKET",
    "vqpuquera": "HAS_QUERA",
    "vqpuqiskit": "HAS_QISKIT",
    "vqpucudaq": "HAS_CUDAQ",
}


def run_python(code: str) -> subprocess.CompletedProcess:
    """Run ``code`` in a fresh interpreter, so nothing imported by this test session leaks in."""
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=300, check=False
    )


@pytest.mark.parametrize("name", REQUIRED_SUBMODULES)
def test_required_submodules_are_attributes(name):
    import qbitbridge

    module = getattr(qbitbridge, name)
    assert isinstance(module, types.ModuleType)
    assert module.__name__ == f"qbitbridge.{name}"


@pytest.mark.parametrize("name, flag", sorted(OPTIONAL_SUBMODULES.items()))
def test_optional_submodules_and_flags(name, flag):
    import qbitbridge

    available = getattr(qbitbridge, flag)
    module = getattr(qbitbridge, name)
    assert isinstance(available, bool)
    if available:
        assert isinstance(module, types.ModuleType)
        assert module.__name__ == f"qbitbridge.{name}"
    else:
        assert module is None


def test_all_is_unchanged_and_resolvable():
    import qbitbridge

    assert qbitbridge.__all__ == [
        "clusters",
        "options",
        "utils",
        "vqpubase",
        "vqpuflow",
        "vqpubraket",
        "HAS_BRAKET",
        "vqpuquera",
        "HAS_QUERA",
        "vqpuqiskit",
        "HAS_QISKIT",
        "vqpucudaq",
        "HAS_CUDAQ",
    ]
    namespace: dict = {}
    exec("from qbitbridge import *", namespace)
    assert set(qbitbridge.__all__) <= set(namespace)
    assert set(qbitbridge.__all__) | {"launcher"} <= set(dir(qbitbridge))


def test_unknown_attribute_raises_attribute_error():
    import qbitbridge

    with pytest.raises(AttributeError, match="no_such_thing"):
        getattr(qbitbridge, "no_such_thing")


def test_from_import_of_submodule_names_still_works():
    proc = run_python("""
        from qbitbridge import vqpubase, vqpuflow, clusters, utils, options, launcher, HAS_QISKIT
        from qbitbridge.vqpubase import HybridQuantumWorkflowBase
        from qbitbridge.utils import submit_compat, result_from_future_compat
        import qbitbridge
        assert qbitbridge.vqpuflow is vqpuflow
        print("ok")
        """)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().endswith("ok")


def test_importing_qbitbridge_alone_does_not_import_prefect():
    proc = run_python("""
        import sys
        import qbitbridge
        loaded = sorted(m for m in sys.modules if m == "prefect" or m.startswith("prefect."))
        assert not loaded, loaded[:5]
        print("ok")
        """)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(
    "package, needs_prefect",
    [
        ("qbitbridge.sim", []),
        ("qbitbridge.sim.testing", []),
        ("qbitbridge.algorithms", ["run_algorithm"]),  # the one name that runs a flow
    ],
)
def test_subpackage_imports_with_prefect_unimportable(package, needs_prefect):
    proc = run_python(f"""
        import sys
        for blocked in ("prefect", "prefect_dask", "dask", "distributed", "dask_jobqueue"):
            sys.modules[blocked] = None      # makes "import <blocked>" raise ImportError
        import {package} as package
        public = [name for name in package.__all__ if name not in {needs_prefect!r}]
        assert public
        for name in public:
            getattr(package, name)
        assert sys.modules["prefect"] is None
        for name in {needs_prefect!r}:
            try:
                getattr(package, name)
            except ImportError:
                continue
            raise AssertionError(name + " was expected to need Prefect")
        print("ok")
        """)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().endswith("ok")


def test_catalogue_needs_neither_prefect_nor_a_simulator():
    proc = run_python("""
        import sys
        for blocked in ("prefect", "prefect_dask", "dask", "distributed", "qiskit", "qiskit_aer", "qsimadv_aer"):
            sys.modules[blocked] = None
        from qbitbridge.algorithms import catalogue, get_algorithm, validate_params
        entries = catalogue()
        ids = {entry["id"] for entry in entries}
        assert {"bernstein-vazirani", "grover", "qpe", "parameter-sweep", "qaoa-maxcut", "vqe-h2"} <= ids, entries
        spec = get_algorithm("grover")
        params = validate_params(spec, {"num_qubits": 4, "marked": ["1011"], "iterations": {"min": 1, "max": 3}})
        plan = spec.plan(params)
        assert (plan.num_qubits, plan.num_circuits, plan.iterations) == (4, 3, 0)
        print("ok")
        """)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().endswith("ok")


def test_pure_builders_and_a_run_outside_a_flow_work_with_prefect_unimportable():
    pytest.importorskip("qiskit")
    proc = run_python("""
        import sys
        for blocked in ("prefect", "prefect_dask", "dask", "distributed", "dask_jobqueue"):
            sys.modules[blocked] = None
        from qbitbridge.sim import BackendSpec
        from qbitbridge.sim.testing import fake_engine
        from qbitbridge.algorithms import FlowContext, validate_params
        from qbitbridge.algorithms import grover, bernstein_vazirani as bv

        # parameters -> circuits
        assert bv.build_circuit("1011").num_qubits == 5
        assert grover.build_circuit(3, ["101"], 2).num_qubits == 3
        # counts -> results
        assert bv.analyse_counts("1011", {"1011": 9, "0000": 1})["success_probability"] == 0.9
        assert grover.analyse_counts(3, ["101"], [2], [{"101": 19, "000": 1}])["success_probability"] == 0.95

        # a whole template run, outside a flow, on the stand-in engine
        ctx = FlowContext(BackendSpec(), shots=10)
        with fake_engine({"1011": 10}):
            outputs = bv.SPEC.run(validate_params(bv.SPEC, {"secret": "1011"}), ctx)
        assert outputs["recovered"] == {"value": "1011", "unit": None}
        assert ctx.usage["circuits"] == 1

        # run_algorithm is the part that needs Prefect, and says so only when it is asked for
        import qbitbridge.algorithms as algorithms
        try:
            algorithms.run_algorithm
        except ImportError:
            print("ok")
        """)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().endswith("ok")
