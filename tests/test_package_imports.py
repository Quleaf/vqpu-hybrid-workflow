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
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=300)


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
        qbitbridge.no_such_thing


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


@pytest.mark.parametrize("package", ["qbitbridge.sim"])
def test_subpackage_imports_with_prefect_unimportable(package):
    proc = run_python(f"""
        import sys
        for blocked in ("prefect", "prefect_dask", "dask", "distributed", "dask_jobqueue"):
            sys.modules[blocked] = None      # makes "import <blocked>" raise ImportError
        import {package} as package
        public = [name for name in package.__all__]
        assert public
        for name in public:
            getattr(package, name)
        assert sys.modules["prefect"] is None
        print("ok")
        """)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().endswith("ok")
