"""Exercise the process boundary without starting a model or submitting jobs."""

from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest

from src import run_improved as runner


def test_orchestration_does_not_import_torch():
    # A missing optional dependency would hide an eager import in the test group.
    subprocess.run([sys.executable, "-c", """
import sys
def forbid_torch(event, args):
    if event == "import" and args[0] == "torch":
        raise AssertionError("PyTorch imported in the controller or client")
sys.addaudithook(forbid_torch)
from src import run_improved, llm_mutation, llm_crossover, server
assert "torch" not in sys.modules
"""], check=True, cwd=Path(__file__).resolve().parents[2])


@pytest.fixture
def local(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "LOCAL", True)
    monkeypatch.setattr(runner, "RUN_COMMAND", "bash")
    monkeypatch.setattr(runner, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(runner, "SOTA_ROOT", str(tmp_path))
    monkeypatch.setattr(runner, "GENERATION", 0)
    (tmp_path / "0").mkdir()
    monkeypatch.setattr(runner, "GLOBAL_DATA", {"child": {"status": "subbed file", "fitness": None}})
    monkeypatch.setattr(runner, "load_yaml", lambda: {"python_bash_script": "{}"})
    monkeypatch.setattr(runner, "wait_for_llm_server", lambda: True)
    monkeypatch.setattr(runner, "create_bash_file", Mock())
    launch = Mock()
    monkeypatch.setattr(runner.subprocess, "run", launch)
    return launch


@pytest.mark.parametrize("stage", ["generation", "evaluation"])
@pytest.mark.parametrize("code, stderr, reason", [
    (-6, "", "SIGABRT"),
    (134, "Abort trap: 6", "SIGABRT"),
    (127, "uv: command not found", "command not found"),
    (1, "Traceback (most recent call last):\nRuntimeError: OMP: Error #179: Can't open SHM", "OMP: Error #179"),
    (1, "Traceback (most recent call last):\nRuntimeError: Training failed: code -6", "SIGABRT"),
    (1, "", "exit"),
    (0, "", "completion marker"),
])
def test_launch_failure_never_scores_or_resubmits(local, stage, code, stderr, reason):
    local.return_value = subprocess.CompletedProcess([], code, "", stderr)
    with pytest.raises(runner.LocalJobError) as exc:
        if stage == "generation":
            runner.submit_bash("child.sh")
        else:
            runner.submit_run("child")
    assert all(s in str(exc.value) for s in (stage, "child", str(code), reason))
    local.assert_called_once()
    assert runner.GLOBAL_DATA["child"] == {"status": "subbed file", "fitness": None}


def test_command_could_not_start(local):
    local.side_effect = FileNotFoundError("missing interpreter")
    with pytest.raises(runner.LocalJobError, match="missing interpreter"):
        runner.submit_run("child")


@pytest.mark.parametrize("code, stderr", [
    (1, "Traceback (most recent call last):\nValueError"),
    (92, "RuntimeError: restricted operation in generated source"),
])
def test_candidate_exception_still_gets_invalid_fitness(local, code, stderr):
    local.return_value = subprocess.CompletedProcess([], code, "job done", stderr)
    runner.submit_run("child")
    runner.check4results("child")
    assert runner.GLOBAL_DATA["child"]["fitness"] == runner.INVALID_FITNESS_MAX


def test_failed_generation_returns_no_child(local):
    local.return_value = subprocess.CompletedProcess([], 1, "", "Traceback (most recent call last):\nValueError")
    assert runner.submit_bash("child.sh") == (False, None, None)


def test_local_generation_uses_both_output_streams(local):
    local.return_value = subprocess.CompletedProcess([], 0, "", "Job done")
    ok, job_id, output = runner.submit_bash("child.sh")
    assert ok and runner.check4job_completion(job_id, output)


def test_successful_evaluation_with_warning_reads_scores(local, tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "results/child_results.csv").write_text("fp_count,fn_count\n15,22")
    local.return_value = subprocess.CompletedProcess([], 0, "job done", "OMP: Warning: fallback")
    runner.submit_run("child")
    runner.check4results("child")
    assert runner.GLOBAL_DATA["child"]["fitness"] == (15, 22)


def test_slurm_submission_still_returns_job_id(local, monkeypatch):
    monkeypatch.setattr(runner, "LOCAL", False)
    monkeypatch.setattr(runner, "RUN_COMMAND", "sbatch")
    local.return_value = subprocess.CompletedProcess([], 0, "Submitted batch job 32", "")
    assert runner.submit_bash("child.sh") == (True, "32", None)
    runner.submit_run("child")
    assert runner.GLOBAL_DATA["child"]["results_job"] == "32"
