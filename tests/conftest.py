import json
import os
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
HOSTNAME_FILE = ROOT / "run_job_outputs" / "hostname.log"
PORT = int(os.getenv("LLMGE_PORT", "8137"))
READY_TIMEOUT = int(os.getenv("LLM_SERVER_READY_TIMEOUT", "3600"))
READY_CHECK_INTERVAL = int(os.getenv("LLM_SERVER_READY_CHECK_INTERVAL", "10"))

_local_server_process = None


def _server_url(hostname):
    return f"http://{hostname}:{PORT}/"


def _server_hostname():
    if os.getenv("LLMGE_BACKEND") == "mlx":
        return "127.0.0.1"
    try:
        hostname = HOSTNAME_FILE.read_text().strip()
    except OSError:
        return None
    return hostname or None


def _server_is_ready(hostname):
    if not hostname:
        return False
    try:
        with urllib.request.urlopen(_server_url(hostname), timeout=5) as response:
            if os.getenv("LLMGE_BACKEND") == "mlx":
                return response.status == 200 and json.load(response).get("backend") == "mlx"
            return 200 <= response.status < 300
    except (TimeoutError, urllib.error.URLError, OSError, ValueError):
        return False


def _wait_for_server(timeout=READY_TIMEOUT):
    start_time = time.time()
    last_hostname = None

    while time.time() - start_time <= timeout:
        if _local_server_process is not None and _local_server_process.poll() is not None:
            raise RuntimeError(
                "Local LLM test server exited before becoming ready "
                f"(exit code {_local_server_process.returncode})."
            )

        hostname = _server_hostname()
        if hostname:
            last_hostname = hostname
        if _server_is_ready(hostname):
            print(f"LLM test server is ready at {_server_url(hostname)}", flush=True)
            return True

        elapsed = round(time.time() - start_time)
        print(
            f"Waiting for LLM test server ({elapsed}s/{timeout}s). "
            f"Host file: {HOSTNAME_FILE}",
            flush=True,
        )
        time.sleep(READY_CHECK_INTERVAL)

    if last_hostname:
        print(f"Timed out waiting for LLM test server at {_server_url(last_hostname)}", flush=True)
    else:
        print(f"Timed out waiting for LLM test server; {HOSTNAME_FILE} was not written", flush=True)
    return False


def _start_slurm_server():
    print("Submitting LLM test server job with sbatch run_job_outputs/launchers/server.sh", flush=True)
    result = subprocess.run(
        [
            "sbatch",
            "--parsable",
            "--export=ALL,SUBMIT_ISLAND_CONTROLLER=0",
            "run_job_outputs/launchers/server.sh",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        errorMessage = "Failed to submit LLM server job with sbatch.\n"+\
        f"stdout:\n{result.stdout}\n"+\
        f"stderr:\n{result.stderr}"
        print(errorMessage)
        raise RuntimeError(
            errorMessage
        )
    job_id = result.stdout.strip()
    print(f"Submitted LLM test server job {job_id}", flush=True)


def _start_local_server():
    global _local_server_process

    hostname = socket.gethostname()
    HOSTNAME_FILE.parent.mkdir(parents=True, exist_ok=True)
    HOSTNAME_FILE.write_text(f"{hostname}\n")

    env = os.environ.copy()
    env["SERVER_HOSTNAME"] = hostname
    env.setdefault("CUDA_VISIBLE_DEVICES", "0,1")
    env.setdefault("UV_CACHE_DIR", f"/tmp/uv-cache-llmge-pytest-{os.getpid()}")

    print(f"Starting local LLM test server on {hostname}:{PORT}", flush=True)
    _local_server_process = subprocess.Popen(
        [
            "uv",
            "run",
            "--locked",
            "uvicorn",
            "src.server:app",
            "--host",
            hostname,
            "--port",
            str(PORT),
            "--workers",
            "1",
        ],
        cwd=ROOT,
        env=env,
    )


def _stop_local_server():
    if _local_server_process is None or _local_server_process.poll() is not None:
        return
    _local_server_process.terminate()
    try:
        _local_server_process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        _local_server_process.kill()
        _local_server_process.wait()


# Keep expensive checks selectable independently. Markers combine, so a live
# benchmark needs both generation and evaluation permission.
MODES = ("live", "evaluation", "training", "slurm")


def pytest_addoption(parser):
    for mode in MODES:
        parser.addoption(f"--run-{mode}", action="store_true",
                         help=f"Enable tests marked {mode}")


def pytest_configure(config):
    """Install guards before collection, including imports and session hooks."""
    patch = pytest.MonkeyPatch()
    config.add_cleanup(patch.undo)
    if not config.getoption("--run-live"):
        def deny_network(*args, **kwargs):
            pytest.fail("Network access in an offline test")

        patch.setattr(socket, "getaddrinfo", deny_network)
        patch.setattr(socket.socket, "connect", deny_network)
        patch.setattr(socket.socket, "connect_ex", deny_network)
        patch.setenv("HF_HUB_OFFLINE", "1")
        patch.setenv("UV_OFFLINE", "1")

    if not config.getoption("--run-slurm"):
        # Catch shell scripts and child processes too, even if they ignore exit codes.
        directory = tempfile.TemporaryDirectory(prefix="llmge-pytest-")
        config.add_cleanup(directory.cleanup)
        stub = Path(directory.name) / "sbatch"
        stub.write_text('#!/bin/sh\ntouch "$0.attempted"\nexit 97\n')
        stub.chmod(0o700)
        patch.setenv("PATH", os.pathsep.join((directory.name, os.environ["PATH"])))
        config.sbatch_attempt = Path(str(stub) + ".attempted")


def pytest_sessionfinish(session):
    attempt = getattr(session.config, "sbatch_attempt", None)
    if attempt and attempt.exists():
        pytest.exit("Unexpected sbatch invocation without --run-slurm", returncode=1)


def pytest_collection_modifyitems(config, items):
    selected, excluded = [], []
    for item in items:
        missing = any(item.get_closest_marker(mode) and not config.getoption(f"--run-{mode}")
                      for mode in MODES)
        (excluded if missing else selected).append(item)
    config.hook.pytest_deselected(items=excluded)
    items[:] = selected


@pytest.fixture(autouse=True)
def require_live_server(request):
    if request.node.get_closest_marker("live"):
        request.getfixturevalue("live_server")


@pytest.fixture(scope="session")
def live_server(request):
    """Reuse a prepared server. Launch one only with explicit permission."""
    if not request.config.getoption("--run-live"):
        pytest.fail("Live inference requires --run-live")
    hostname = _server_hostname()
    if _server_is_ready(hostname):
        return
    if os.getenv("LLMGE_BACKEND") == "mlx":
        pytest.fail("Start the MLX server separately as described in tests/Testing.md")
    if os.getenv("LLMGE_AUTO_START_SERVER", "0") != "1":
        pytest.fail("Start the inference server or set LLMGE_AUTO_START_SERVER=1")
    mode = os.getenv("LLMGE_TEST_SERVER_MODE", "local")
    if mode == "slurm":
        if not request.config.getoption("--run-slurm"):
            pytest.fail("Slurm server startup also requires --run-slurm")
        _start_slurm_server()
    elif mode == "local":
        _start_local_server()
        request.addfinalizer(_stop_local_server)
    else:
        pytest.fail("LLMGE_TEST_SERVER_MODE must be local or slurm")
    if not _wait_for_server():
        pytest.fail("LLM test server did not become ready")
