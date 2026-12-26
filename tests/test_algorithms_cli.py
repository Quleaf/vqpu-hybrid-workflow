"""The command line: ``python -m qbitbridge.algorithms list | describe | run``."""

import os
import sys
import json
import subprocess

import pytest

from qbitbridge.algorithms import __main__ as cli
from qbitbridge.sim.testing import fake_engine
from qbitbridge.algorithms.base import validate_output
from qbitbridge.algorithms.registry import catalogue, get_algorithm

pytest.importorskip("qiskit")


def run_cli(*arguments: str, env: dict | None = None) -> subprocess.CompletedProcess:
    """The command line in a fresh interpreter, as a user would start it."""
    return subprocess.run(
        [sys.executable, "-m", "qbitbridge.algorithms", *arguments],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
        check=False,
    )


def assert_result_file(result: dict, template_id: str) -> None:
    assert set(result) == {"outputs", "usage", "engine"}
    declared = {output.key: output for output in get_algorithm(template_id).outputs}
    assert set(result["outputs"]) == set(declared)
    for key, value in result["outputs"].items():
        validate_output(declared[key], value)
    assert set(result["usage"]) == {"circuits", "shots", "engine_seconds"}


# --- list and describe ---------------------------------------------------------------------------


def test_list_json_is_the_catalogue():
    proc = run_cli("list", "--json")
    assert proc.returncode == 0, proc.stderr
    listed = json.loads(proc.stdout)
    assert listed == catalogue()
    assert {"bernstein-vazirani", "grover", "qpe", "parameter-sweep", "qaoa-maxcut", "vqe-h2"} <= {
        entry["id"] for entry in listed
    }
    for entry in listed:
        assert {"params_schema", "outputs", "limits"} <= set(entry)


def test_list_prints_a_table(capsys):
    assert cli.main(["list"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == ["ID", "VERSION", "CATEGORY", "TITLE"]
    rows = [line.split()[:3] for line in lines[1:]]
    assert ["bernstein-vazirani", "1.0.1", "oracle"] in rows
    assert ["grover", "1.1.0", "search"] in rows
    assert ["qpe", "1.1.0", "phase"] in rows
    assert ["parameter-sweep", "1.0.1", "sweep"] in rows


def test_list_and_describe_do_not_need_prefect():
    code = (
        "import sys; sys.modules['prefect'] = None; sys.modules['prefect_dask'] = None\n"
        "from qbitbridge.algorithms.__main__ import main\n"
        "assert main(['list']) == 0 and main(['describe', 'grover']) == 0"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, check=False)
    assert proc.returncode == 0, proc.stderr


def test_describe_prints_one_catalogue_entry():
    proc = run_cli("describe", "grover")
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == get_algorithm("grover").describe()


def test_describe_unknown_id_fails_and_lists_the_known_ids(capsys):
    assert cli.main(["describe", "teleport"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "teleport" in captured.err and "bernstein-vazirani" in captured.err and "grover" in captured.err


def test_a_command_is_required():
    proc = run_cli()
    assert proc.returncode == 2 and "usage" in proc.stderr.lower()


def test_help_does_not_rank_the_engines():
    proc = run_cli("run", "--help")
    assert proc.returncode == 0
    text = proc.stdout.lower()
    assert "--engine {aer,qsimadv}" in text
    for word in ("recommended", "faster", "fastest", "best", "prefer"):
        assert word not in text


# --- run, in this process with the stand-in engine ---------------------------------------------------


def test_run_writes_outputs_usage_and_engine(prefect_harness, tmp_path, capsys):
    out = tmp_path / "result.json"
    with fake_engine({"1011": 256}, version="9.8.7") as engine:
        status = cli.main(
            [
                "run",
                "bernstein-vazirani",
                "--params",
                '{"secret": "1011"}',
                "--shots",
                "256",
                "--seed",
                "4",
                "--out",
                str(out),
            ]
        )
    captured = capsys.readouterr()
    assert status == 0, captured.err

    result = json.loads(out.read_text())
    assert_result_file(result, "bernstein-vazirani")
    assert result["outputs"]["recovered"] == {"value": "1011", "unit": None}
    assert result["outputs"]["success_probability"]["value"] == 1.0
    assert result["usage"]["circuits"] == 1 and result["usage"]["shots"] == 256
    assert result["engine"]["id"] == "aer" and result["engine"]["version"] == "9.8.7"
    assert result["engine"]["device"] == "CPU"
    assert "hostname" not in result["engine"]

    # the steps are shown as they happen, and not on standard output
    assert captured.out == ""
    for words in ("step 1 [build]", "step 2 [run]", "step 3 [analyse]", "completed", str(out)):
        assert words in captured.err
    (call,) = engine.calls
    assert call.shots == 256 and call.seeds == [4]
    assert call.spec.engine == "aer" and call.spec.device == "CPU"


def test_run_without_out_prints_the_result_on_standard_output(prefect_harness, capsys):
    with fake_engine({"10": 50}):
        status = cli.main(["run", "bernstein-vazirani", "--params", '{"secret": "10"}', "--shots", "50"])
    captured = capsys.readouterr()
    assert status == 0, captured.err
    assert_result_file(json.loads(captured.out), "bernstein-vazirani")


def test_run_passes_engine_device_precision_and_options(prefect_harness, tmp_path, capsys):
    out = tmp_path / "result.json"
    arguments = [
        "run",
        "grover",
        "--params",
        '{"num_qubits": 2, "marked": ["10"]}',
        "--engine",
        "qsimadv",
        "--device",
        "gpu",
        "--precision",
        "double",
        "--option",
        "sampling_mode=per_trajectory",
        "--option",
        "timeout=600",
        "--shots",
        "100",
        "--out",
        str(out),
    ]
    with fake_engine({"10": 100}, engine_id="qsimadv") as engine:
        status = cli.main(arguments)
    assert status == 0, capsys.readouterr().err
    spec = engine.calls[0].spec
    assert (spec.engine, spec.device, spec.precision) == ("qsimadv", "GPU", "double")
    assert spec.options == {"sampling_mode": "per_trajectory", "timeout": 600}
    result = json.loads(out.read_text())
    assert_result_file(result, "grover")
    assert result["engine"]["id"] == "qsimadv" and result["engine"]["device"] == "GPU"
    assert result["engine"]["sampling_mode"] == "per_trajectory"


def test_run_reads_parameters_from_a_file(prefect_harness, tmp_path, capsys):
    params = tmp_path / "params.json"
    params.write_text(json.dumps({"secret": "110"}))
    with fake_engine({"110": 10}):
        status = cli.main(["run", "bernstein-vazirani", "--params", f"@{params}", "--shots", "10"])
    captured = capsys.readouterr()
    assert status == 0, captured.err
    assert json.loads(captured.out)["outputs"]["recovered"]["value"] == "110"


def test_run_with_noise_builds_a_model_and_transpiles_to_its_gates(prefect_harness, capsys):
    pytest.importorskip("qiskit_aer")
    with fake_engine({"11": 20}) as engine:
        status = cli.main(
            [
                "run",
                "bernstein-vazirani",
                "--params",
                '{"secret": "11"}',
                "--shots",
                "20",
                "--noise",
                "depolarizing:0.01,0.05",
            ]
        )
    assert status == 0, capsys.readouterr().err
    spec = engine.calls[0].spec
    assert sorted(spec.noise_model.noise_instructions) == ["cx", "sx", "x"]
    assert spec.basis_gates == ("rz", "sx", "x", "cx")
    used = set(engine.circuits[0].count_ops()) - {"measure", "barrier"}
    assert used <= {"rz", "sx", "x", "cx"}


@pytest.mark.parametrize(
    "arguments, words",
    [
        (["run", "teleport"], "unknown algorithm 'teleport'"),
        (["run", "bernstein-vazirani", "--params", '{"secret": "12"}'], "only contain the characters 0 and 1"),
        (["run", "bernstein-vazirani", "--params", "{not json"], "not valid JSON"),
        (["run", "bernstein-vazirani", "--params", "[1]"], "JSON object"),
        (["run", "bernstein-vazirani", "--params", "@/no/such/file.json"], "cannot read"),
        (["run", "bernstein-vazirani", "--params", '{"secret": "1"}', "--shots", "0"], "--shots must be at least 1"),
        (["run", "bernstein-vazirani", "--params", '{"secret": "1"}', "--noise", "thermal:1"], "depolarizing:P1,P2"),
        (
            ["run", "bernstein-vazirani", "--params", '{"secret": "1"}', "--noise", "depolarizing:0.1"],
            "two probabilities",
        ),
        (
            ["run", "bernstein-vazirani", "--params", '{"secret": "1"}', "--noise", "depolarizing:2,0"],
            "between 0 and 1",
        ),
        (["run", "bernstein-vazirani", "--params", '{"secret": "1"}', "--option", "novalue"], "KEY=VALUE"),
        (
            ["run", "grover", "--params", '{"num_qubits": 3, "marked": ["101"], "iterations": {"min": 1, "max": 40}}'],
            "40 circuits; the limit is 32",
        ),
    ],
)
def test_run_usage_errors_exit_2_with_a_message(capsys, arguments, words):
    with fake_engine() as engine:
        assert cli.main(arguments) == 2
    captured = capsys.readouterr()
    assert words in captured.err and captured.out == ""
    assert engine.calls == []


def test_run_engine_failure_exits_1(prefect_harness, capsys):
    def explode(circuit, shots, seed):
        raise MemoryError("the simulator ran out of memory")

    with fake_engine(explode):
        assert cli.main(["run", "bernstein-vazirani", "--params", '{"secret": "1"}']) == 1
    assert "ran out of memory" in capsys.readouterr().err


def test_run_on_an_unavailable_engine_exits_1(prefect_harness, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "qsimadv_aer", None)
    assert cli.main(["run", "bernstein-vazirani", "--params", '{"secret": "1"}', "--engine", "qsimadv"]) == 1
    assert "qsimadv_aer" in capsys.readouterr().err


def test_unknown_engine_and_device_are_refused_by_the_parser():
    assert run_cli("run", "grover", "--engine", "abacus").returncode == 2
    assert run_cli("run", "grover", "--device", "TPU").returncode == 2


# --- run on a cluster specification ---------------------------------------------------------------


def test_cluster_run_takes_the_named_task_runner(prefect_harness, monkeypatch, capsys):
    from prefect.task_runners import ThreadPoolTaskRunner

    import qbitbridge.clusters

    class ClusterRunner(ThreadPoolTaskRunner):
        pass

    asked = []

    def fake_get_dask_runners(cluster="x", extra_cluster_kwargs=None):
        asked.append(cluster)
        return {"jobscript": {}, "specs": {}, "generic": ThreadPoolTaskRunner(), "circuit": ClusterRunner()}

    seen = {}

    def counts(circuit, shots, seed):
        from prefect.context import FlowRunContext

        seen["task_runner"] = type(FlowRunContext.get().task_runner).__name__
        return {"1": shots}

    monkeypatch.setattr(qbitbridge.clusters, "get_dask_runners", fake_get_dask_runners)
    with fake_engine(counts):
        status = cli.main(["run", "bernstein-vazirani", "--params", '{"secret": "1"}', "--cluster", "my-cluster"])
    assert status == 0, capsys.readouterr().err
    assert asked == ["my-cluster"]
    assert seen["task_runner"] == "ClusterRunner"


def test_cluster_run_with_an_unknown_runner_name_lists_the_runners(prefect_harness, monkeypatch, capsys):
    import qbitbridge.clusters

    monkeypatch.setattr(
        qbitbridge.clusters,
        "get_dask_runners",
        lambda cluster="x", extra_cluster_kwargs=None: {
            "jobscript": {},
            "specs": {},
            "generic": object(),
            "gpu": object(),
        },
    )
    with fake_engine() as engine:
        status = cli.main(
            ["run", "bernstein-vazirani", "--params", '{"secret": "1"}', "--cluster", "c", "--runner", "circuit"]
        )
    assert status == 2
    assert "no task runner 'circuit'; it has: generic, gpu" in capsys.readouterr().err
    assert engine.calls == []


def test_cluster_run_with_an_unknown_cluster_fails_cleanly(prefect_harness, capsys):
    with fake_engine() as engine:
        status = cli.main(["run", "bernstein-vazirani", "--params", '{"secret": "1"}', "--cluster", "no-such-cluster"])
    assert status == 2
    assert "cannot use the cluster 'no-such-cluster'" in capsys.readouterr().err
    assert engine.calls == []


def test_cluster_run_needs_a_prefect_api_the_workers_can_reach(monkeypatch, capsys):
    from prefect.settings import PREFECT_API_URL, temporary_settings

    with temporary_settings(restore_defaults={PREFECT_API_URL}), fake_engine() as engine:
        status = cli.main(["run", "bernstein-vazirani", "--params", '{"secret": "1"}', "--cluster", "anything"])
    assert status == 2
    assert "PREFECT_API_URL" in capsys.readouterr().err
    assert engine.calls == []


# --- on a real engine (cluster only) ---------------------------------------------------------------


def sim_arguments() -> list[str]:
    return [
        "--engine",
        os.environ.get("QBB_TEST_ENGINE", "aer"),
        "--device",
        os.environ.get("QBB_TEST_DEVICE", "CPU"),
    ]


@pytest.mark.sim
def test_cli_run_on_a_real_engine(tmp_path):
    out = tmp_path / "bv.json"
    env = dict(os.environ)
    if not env.get("PREFECT_API_URL"):
        env["PREFECT_HOME"] = str(tmp_path / "prefect-home")  # the temporary server keeps its files here
    proc = run_cli(
        "run",
        "bernstein-vazirani",
        "--params",
        '{"secret": "1011000"}',
        "--shots",
        "500",
        "--seed",
        "7",
        "--out",
        str(out),
        *sim_arguments(),
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(out.read_text())
    assert_result_file(result, "bernstein-vazirani")
    assert result["outputs"]["counts"] == {"counts": {"1011000": 500}, "shots": 500}
    assert result["outputs"]["recovered"]["value"] == "1011000"
    assert result["outputs"]["success_probability"]["value"] == 1.0
    assert result["usage"]["circuits"] == 1 and result["usage"]["shots"] == 500
    assert result["engine"]["id"] == os.environ.get("QBB_TEST_ENGINE", "aer")
    assert result["engine"]["version"][0].isdigit()
    for words in ("step 1 [build]", "step 2 [run]", "step 3 [analyse]"):
        assert words in proc.stderr


@pytest.mark.sim
def test_cli_grover_range_on_a_real_engine(prefect_harness, tmp_path, capsys):
    out = tmp_path / "grover.json"
    status = cli.main(
        [
            "run",
            "grover",
            "--params",
            '{"num_qubits": 3, "marked": ["011", "110"], "iterations": {"min": 1, "max": 4}}',
            "--shots",
            "1000",
            "--seed",
            "9",
            "--out",
            str(out),
            *sim_arguments(),
        ]
    )
    assert status == 0, capsys.readouterr().err
    result = json.loads(out.read_text())
    assert_result_file(result, "grover")
    measured, ideal = result["outputs"]["success_curve"]["series"]
    assert measured["x"] == [1, 2, 3, 4]
    assert measured["y"] == pytest.approx(ideal["y"], abs=0.08)
    assert result["outputs"]["best_iterations"]["value"] in (1, 4)
    assert result["usage"]["circuits"] == 4 and result["usage"]["shots"] == 4000


@pytest.mark.sim
def test_cli_noisy_run_on_a_real_engine(prefect_harness, tmp_path, capsys):
    out = tmp_path / "noisy.json"
    arguments = [
        "run",
        "bernstein-vazirani",
        "--params",
        '{"secret": "1011"}',
        "--shots",
        "2000",
        "--seed",
        "3",
        "--noise",
        "depolarizing:0.01,0.1",
        "--out",
        str(out),
        *sim_arguments(),
    ]
    if os.environ.get("QBB_TEST_ENGINE") == "qsimadv":
        arguments += ["--option", "sampling_mode=per_trajectory"]
    status = cli.main(arguments)
    assert status == 0, capsys.readouterr().err
    result = json.loads(out.read_text())
    assert_result_file(result, "bernstein-vazirani")
    # noise this strong must cost some shots, yet the secret still stands out
    assert result["outputs"]["recovered"]["value"] == "1011"
    assert 0.3 < result["outputs"]["success_probability"]["value"] < 0.98
    assert result["engine"]["noisy"] is True
