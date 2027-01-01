"""Exercise the worker boundary without starting inference or submitting jobs."""

from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from unittest.mock import Mock

import pytest

from src import jobs, run_improved as runner


ROOT = Path(__file__).resolve().parents[2]


def test_orchestration_does_not_import_torch():
    # A missing optional dependency would hide an eager import in the test group.
    subprocess.run([sys.executable, "-c", """
from pathlib import Path
import runpy
import sys
def forbid_torch(event, args):
    if event == "import" and args[0] == "torch":
        raise AssertionError("PyTorch imported in the controller or client")
sys.addaudithook(forbid_torch)
from src import run_improved, llm_mutation, llm_crossover, server
for path in Path("src/cfg").glob("constants_*.py"):
    assert runpy.run_path(str(path))["DEVICE"] is None
assert "torch" not in sys.modules
"""], check=True, cwd=ROOT)


@pytest.fixture
def workspace(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(jobs.constants, "LOCAL", True)
    monkeypatch.setattr(jobs.constants, "RUN_COMMAND", "bash")
    monkeypatch.setattr(jobs.constants, "SLURM_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(jobs.constants, "SLURM_OUTPUT_PATH", "run_job_outputs")
    monkeypatch.setattr(runner, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(runner, "SOTA_ROOT", str(tmp_path))
    monkeypatch.setattr(runner, "VARIANT_DIR", str(tmp_path))
    monkeypatch.setattr(runner, "GENERATION", 0)
    monkeypatch.setattr(runner, "GLOBAL_DATA", {"child": {"status": "subbed file", "fitness": None}})
    monkeypatch.setattr(runner, "GLOBAL_DATA_ANCESTRY", {})
    monkeypatch.setattr(runner, "wait_for_llm_server", lambda: True)
    (tmp_path / "results").mkdir()
    return tmp_path


def configure_slurm(monkeypatch, directory, profile):
    """Generate real launcher templates in the test directory, without sbatch."""
    shutil.copy(ROOT / "scripts/slurm" / f"{profile}.txt", directory)
    monkeypatch.setattr(jobs.constants, "LOCAL", False)
    monkeypatch.setattr(jobs.constants, "RUN_COMMAND", "sbatch")
    monkeypatch.setattr(jobs.constants, "ROOT_DIR", str(directory))
    monkeypatch.setattr(jobs.constants, "CLUSTER", profile)
    runpy.run_module("src.slurm", run_name="__main__")


@pytest.mark.parametrize("delayed", [False, True])
@pytest.mark.parametrize("profile", ["bash", "pace-ice", "ice-hammer"])
def test_candidate_lifecycle(workspace, monkeypatch, profile, delayed, capsys):
    """Run the same creation and fitness loop with Bash and queued workers."""
    monkeypatch.setattr(runner, "DELAYED_CHECK", delayed)
    monkeypatch.setattr(runner, "generate_random_string", lambda length: "child")
    monkeypatch.setattr(runner, "generate_template", lambda *args: ("prompt", "mutation"))
    monkeypatch.setattr(jobs.time, "sleep", Mock(side_effect=AssertionError("unexpected wait")))
    (workspace / "model_child.py").touch()
    (workspace / "results/child_results.csv").write_text("fp_count,fn_count\n15,22")
    launch = Mock()
    monkeypatch.setattr(jobs.subprocess, "run", launch)
    response = "ValueError: quoted in prompt\nOMP: Error #179: example\nJob done\n"
    if profile == "bash":
        launch.side_effect = [subprocess.CompletedProcess([], 0, "", response),
                              subprocess.CompletedProcess([], 0, "job done", "OMP: Warning: fallback")]
    else:
        configure_slurm(monkeypatch, workspace, profile)
        launch.side_effect = [subprocess.CompletedProcess([], 0, f"Submitted batch job {n}", "") for n in (32, 33)]
        for stage, number in (("evolution", 32), ("evaluation", 33)):
            (workspace / f"run_job_outputs/{stage}/slurm-{number}.out").write_text(response)

    population = runner.toolbox.population(n=1, llm_model="llama3")
    runner.delayed_creation_check(population)
    runner.check_and_update_fitness(population)
    runner.check_and_update_fitness(population)
    assert launch.call_count == 2
    assert population[0].fitness.values == (15, 22)
    job = runner.GLOBAL_DATA["child"]
    assert job["status"] == "completed"
    assert (job["job_id"], job["results_job"]) == ((None, None) if profile == "bash" else ("32", "33"))
    assert capsys.readouterr().out.count("LLM Job Completed Successfully.") == 2
    for call, stage in zip(launch.call_args_list, ("evolution", "evaluation")):
        command, path = call.args[0]
        script = Path(path).read_text()
        assert command == ("bash" if profile == "bash" else "sbatch")
        assert ("src/llm_mutation.py" if stage == "evolution" else "--model model_child") in script
        assert "{}" not in script
        if profile == "bash":
            assert "#SBATCH" not in script
        else:
            assert f"--output=run_job_outputs/{stage}/slurm-%j.out" in script
            assert "${TMPDIR:-" in script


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
def test_launch_failure_never_scores_or_resubmits(workspace, monkeypatch, stage, code, stderr, reason):
    launch = Mock(return_value=subprocess.CompletedProcess([], code, "", stderr))
    monkeypatch.setattr(jobs.subprocess, "run", launch)
    with pytest.raises(jobs.JobError) as exc:
        if stage == "generation":
            jobs.submit_generation(workspace, "child", "generate")
        else:
            runner.submit_run("child")
    assert all(s in str(exc.value) for s in (stage, "child", str(code), reason))
    launch.assert_called_once()
    assert runner.GLOBAL_DATA["child"] == {"status": "subbed file", "fitness": None}


def test_command_could_not_start(workspace, monkeypatch):
    monkeypatch.setattr(jobs.subprocess, "run", Mock(side_effect=FileNotFoundError("missing interpreter")))
    with pytest.raises(jobs.JobError, match="missing interpreter"):
        runner.submit_run("child")


@pytest.mark.parametrize("code, stderr", [
    (1, "Traceback (most recent call last):\nValueError"),
    (92, "RuntimeError: restricted operation in generated source"),
])
def test_candidate_exception_still_gets_invalid_fitness(workspace, monkeypatch, code, stderr):
    monkeypatch.setattr(jobs.subprocess, "run", Mock(return_value=subprocess.CompletedProcess([], code, "job done", stderr)))
    runner.submit_run("child")
    runner.check4results("child")
    assert runner.GLOBAL_DATA["child"]["fitness"] == runner.INVALID_FITNESS_MAX


def test_bash_generation_failure_does_not_poll(workspace):
    job = jobs.submit_generation(workspace, "child", "echo 'ValueError: invalid candidate' >&2\nexit 1")
    assert not jobs.wait_for_generation(job, timeout=0)


def test_previous_evaluation_records():
    assert jobs.evaluation_status({"local_output": "Job done"})
    assert not jobs.evaluation_status({"local_output": "Traceback (most recent call last):\nValueError"})
    with pytest.raises(jobs.JobError, match="completion marker"):
        jobs.evaluation_status({"local_output": ""})


def test_unavailable_inference_does_not_start_generation(workspace, monkeypatch):
    monkeypatch.setattr(runner, "wait_for_llm_server", lambda: False)
    launch = Mock()
    monkeypatch.setattr(jobs.subprocess, "run", launch)
    with pytest.raises(jobs.JobError, match="Inference unavailable"):
        runner.toolbox.individual(llm_model="llama3")
    launch.assert_not_called()


@pytest.mark.parametrize("code, stdout", [(1, ""), (0, "missing job ID")])
def test_bad_submission_is_not_a_candidate_failure(workspace, monkeypatch, code, stdout):
    configure_slurm(monkeypatch, workspace, "pace-ice")
    launch = Mock(return_value=subprocess.CompletedProcess([], code, stdout, ""))
    monkeypatch.setattr(jobs.subprocess, "run", launch)
    with pytest.raises(jobs.JobError, match="Submission failed"):
        runner.submit_run("child")
    launch.assert_called_once()
    assert runner.GLOBAL_DATA["child"]["fitness"] is None


def test_queued_evaluation_outcomes(workspace, monkeypatch):
    configure_slurm(monkeypatch, workspace, "pace-ice")
    job = dict(results_job="53", local_output=None)
    log = workspace / "run_job_outputs/evaluation/slurm-53.out"
    assert jobs.evaluation_status(job) is None
    log.write_text("Starting evaluation")
    assert jobs.evaluation_status(job) is None
    log.write_text("Traceback (most recent call last):\nValueError: invalid model")
    assert jobs.evaluation_status(job) is False
    for failure in ("slurmstepd: error: cancelled", "Begin Slurm Epilog", "RuntimeError: Training failed: code -6"):
        log.write_text(failure)
        with pytest.raises(jobs.JobError, match="slurm-53"):
            jobs.evaluation_status(job)
    with pytest.raises(jobs.JobError, match="timed out"):
        jobs.wait_for_generation(dict(job_id="54", sub_flag=True), timeout=0)
    cancel = Mock(return_value=subprocess.CompletedProcess([], 0, "", ""))
    monkeypatch.setattr(jobs.subprocess, "run", cancel)
    jobs.cancel_evaluation(job, "timed out")
    cancel.assert_called_once_with(["scancel", "53"], capture_output=True, text=True)
