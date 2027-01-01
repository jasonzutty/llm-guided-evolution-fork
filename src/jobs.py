"""Launch and monitor candidate workers, keeping checkpoint records serializable."""

from pathlib import Path
import re
import signal
import subprocess
import time

import yaml

from src.cfg import constants


class JobError(RuntimeError):
    """Execution failed before the worker could report a candidate outcome."""


def _script(command, evaluation):
    """Fill only the template slots, leaving shell variables and braces intact."""
    if constants.LOCAL:
        return f"#!/bin/bash\nset -eu\n{command}\n"
    path = Path(constants.SLURM_CONFIG_DIR) / "slurm_config.yaml"
    config = yaml.safe_load(path.read_text())
    template = config["python_bash_script" if evaluation else "llm_bash_script"]
    if not evaluation and template.count("{}") == 2:
        template = template.replace("{}", config["gpu_selection"], 1)
    if template.count("{}") != 1:
        raise JobError(f"Expected a worker command slot in {path}")
    return template.replace("{}", command, 1)


def _outcome(output, label, returncode=None):
    """Distinguish unfinished logs, failed candidates and worker failures."""
    text = output.lower()
    status = f"exit code {returncode}" if returncode is not None else "scheduler log"
    detail = output.strip()[-1000:]
    if returncode is None and any(s in text for s in ("slurmstepd: error", "cancelled at", "due to time limit")):
        raise JobError(f"{label} stopped. {detail}")
    # Prompts can quote exceptions. A completed worker's own marker takes
    # precedence over earlier text, but never overrides a nonzero exit.
    if not returncode and re.search(r"^[ \t]*job done[ \t]*$", text, re.M):
        print("\t☑ LLM Job Completed Successfully.", flush=True)
        return True

    # A Python wrapper can relay a child process's exit status in its exception.
    wrapped = re.search(r"^\w+Error: .*?(?:failed: code|exit code|exit status) (-?\d+)\b", output, re.M)
    code = int(wrapped[1]) if wrapped and returncode in (None, 1) else returncode
    if code is not None and (code < 0 or code >= 126):
        # Python returns -N for a signal, while Bash can report 128+N.
        number = -code if code < 0 else code - 128
        try:
            status += f" ({signal.Signals(number).name})"
        except ValueError:
            pass  # No signal name for a plain shell exit code.
        raise JobError(f"{label} failed with {status}. {detail}".rstrip())
    # A native runtime failure can also be embedded in a wrapper traceback.
    if "omp: error #" in text:
        raise JobError(f"{label} stopped ({status}). {detail}")
    if returncode != 0 and ("traceback (most recent call last)" in text or re.search(r"^\w+Error:", output, re.M)):
        return False
    if returncode is not None or "begin slurm epilog" in text:
        raise JobError(f"{label} ended without a completion marker ({status}). {detail}".rstrip())
    return None


def _submit(path, command, evaluation):
    """Return the checkpoint fields for a queued or completed worker."""
    stage = "evaluation" if evaluation else "generation"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_script(command, evaluation))
    print(f"\t‣ Bash script saved to {path}", flush=True)
    label = f"{stage} script {path}"
    try:
        result = subprocess.run([constants.RUN_COMMAND, str(path)], capture_output=True, text=True)
    except OSError as exc:
        raise JobError(f"Could not start {label}: {exc}") from exc
    if constants.LOCAL:
        output = (result.stdout + "\n" + result.stderr).strip()
        print("\t‣ Output:", output, flush=True)
        done = _outcome(output, label, result.returncode)
        if evaluation:
            return dict(results_job=None, local_output=output, local_returncode=result.returncode)
        return dict(job_id=None, sub_flag=done)

    match = re.search(r"Submitted batch job (\d+)\b", result.stdout)
    if result.returncode or not match:
        detail = result.stderr.strip() or result.stdout.strip()
        raise JobError(f"Submission failed for {label} (exit code {result.returncode}). {detail}")
    print("\t‣ Output:", result.stdout.strip(), flush=True)
    if evaluation:
        return dict(results_job=match[1], local_output=None)
    return dict(job_id=match[1], sub_flag=True)


def submit_generation(directory, gene_id, command):
    """Launch one creation, mutation or crossover command.

    Parameters
    ----------
    directory : str or path-like
        Generation directory for the worker script. Created if missing.
    gene_id : str
        ID of the candidate to generate.
    command : str
        Operator command with its input, output and sampling arguments.

    Returns
    -------
    dict
        Checkpoint fields for :func:`wait_for_generation`. A synchronous
        result is recorded immediately, without saving the entire prompt.

    Raises
    ------
    JobError
        If submission fails or a worker terminates abnormally.
    """
    return _submit(Path(directory) / f"{gene_id}.sh", command, evaluation=False)


def submit_evaluation(directory, gene_id, command):
    """Launch one candidate evaluation.

    Parameters
    ----------
    directory : str or path-like
        Generation directory for the worker script. Created if missing.
    gene_id : str
        ID of the candidate being scored.
    command : str
        Evaluation command provided by the problem configuration.

    Returns
    -------
    dict
        Checkpoint fields for :func:`evaluation_status`, including the
        scheduler ID or the captured output and exit status.

    Raises
    ------
    JobError
        If submission fails or a worker terminates abnormally.
    """
    return _submit(Path(directory) / f"{gene_id}_model.sh", command, evaluation=True)


def _poll(job_id, directory):
    """Read the current scheduler log, which may not exist yet."""
    path = Path(constants.SLURM_OUTPUT_PATH) / directory / f"slurm-{job_id}.out"
    try:
        output = path.read_text()
    except FileNotFoundError:
        return None
    return _outcome(output, str(path))


def wait_for_generation(job, check_interval=60, timeout=3600 * 30):
    """Wait for a generated candidate or use its immediate outcome.

    Parameters
    ----------
    job : dict
        Candidate record containing the fields from :func:`submit_generation`.
    check_interval : float, optional
        Seconds between log checks. Defaults to 60.
    timeout : float, optional
        Maximum wait in seconds. Defaults to 30 hours.

    Returns
    -------
    bool
        True for a completed operator and False for a failed candidate.

    Raises
    ------
    JobError
        If the worker aborts or the wait times out.
    """
    if not job["sub_flag"]:
        return False
    job_id = job["job_id"]
    if job_id is None:
        return True
    deadline = time.monotonic() + timeout
    while True:
        done = _poll(job_id, "evolution")
        if done is not None:
            return done
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise JobError(f"Generation job {job_id} timed out after {timeout}s")
        print(f"\t‣ Waiting on check4job_completion LLM job: {job_id}", flush=True)
        time.sleep(min(remaining, check_interval))


def evaluation_status(job):
    """Check an evaluation once without blocking.

    Parameters
    ----------
    job : dict
        Candidate record containing the fields from :func:`submit_evaluation`.

    Returns
    -------
    bool or None
        True if scores are ready, False for a candidate error, or None
        while execution is pending.

    Raises
    ------
    JobError
        If the worker aborts or the record cannot identify an evaluation.
    """
    if job.get("local_returncode") is not None:
        # Submission already checked the worker's completion marker and exit.
        return job["local_returncode"] == 0
    # Older checkpoints store only the raw process output.
    if job.get("local_output") is not None:
        result = _outcome(job["local_output"], "Evaluation")
        if result is None:
            raise JobError("Saved evaluation output has no completion marker")
        return result
    if not job.get("results_job"):
        raise JobError("Missing evaluation job ID and output")
    return _poll(job["results_job"], "evaluation")


def cancel_evaluation(job, reason):
    """Request cancellation of an outstanding evaluation.

    Parameters
    ----------
    job : dict
        Candidate record from :func:`submit_evaluation`.
    reason : str
        Explanation to include in the cancellation log.

    Returns
    -------
    None
        Logs the outcome. Synchronous jobs have nothing to cancel.
    """
    job_id = job.get("results_job")
    if not job_id:
        return
    try:
        result = subprocess.run(["scancel", str(job_id)], capture_output=True, text=True)
    except OSError as exc:
        print(f"Failed to cancel evaluation {job_id}: {exc}", flush=True)
        return
    if result.returncode == 0:
        print(f"Cancelled evaluation {job_id}: {reason}", flush=True)
    else:
        print(f"Failed to cancel evaluation {job_id}: {result.stderr.strip()}", flush=True)
