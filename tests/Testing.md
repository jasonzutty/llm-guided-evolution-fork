# Testing LLM-GE

## Offline checks for pull requests

From the repository root with Python 3.12 and uv, run the same lint and test entry point as CI.

```bash
scripts/workflows/python_app.sh
```

The initial sync can fetch locked packages. The `test` group includes pytest, flake8, DEAP, NumPy, PyYAML, Requests, FastAPI and HTTPX with their dependencies. It skips the model, GPU, training and dataset packages. The script runs lint and tests with uv offline after installation. For just the tests, run `uv run --locked --only-group test python -m pytest -q`. Plain `pytest` in that environment runs the same default selection.

The default suite checks migration examples, the frozen fixture inventory, operator behavior, result handling and PR workflow settings. It replaces model responses while exercising prompt construction, response extraction and variant assembly. It needs no API key, GPU, Titanic data, model download, server or scheduler. Deselected cases are listed below.

The [fitness tests](operators/test_fitness.py) use DEAP individuals with simulated jobs. They check that unchanged clones retain their scores, new children are evaluated once, failed variation restores the correct parent, and saved scores survive a checkpoint reload.

The [job tests](operators/test_jobs.py) cover Bash and Slurm execution, including worker failures and candidate exceptions. They also check that importing the runner and MLX clients leaves PyTorch unloaded. With the full dependencies installed, run `uv run --locked python -m pytest -q --run-training tests/sota/test_ExquisiteNetV2.py::test_training_device` to check device selection without a dataset or GPU.

The [selection tests](operators/test_selection.py) check exact tournament counts, verify that Pareto rank takes priority over crowding and updates when the pool changes, and run the generation loop with simulated variation. They reproduce three valid Titanic candidates out of eight, resume with two elites, and cover a sole survivor and the one-batch recovery limit.

[conftest.py](conftest.py) blocks Python socket connections and DNS lookups unless live tests are enabled. It puts a failing `sbatch` command first on the test process's path unless Slurm is enabled. These checks catch accidental calls. Use an isolated environment for untrusted code.

### Transformers inference with a tiny local model

From the repository root with Python 3.12 and the full experiment dependencies installed, run the [Transformers server tests](test_transformers_server.py).

```bash
uv run --locked python -m pytest -q tests/test_transformers_server.py
```

Expect two passes, one for a direct model directory and one for a Hugging Face cache snapshot. Each test builds a temporary one-layer Llama checkpoint and tokenizer, starts the FastAPI app in process and checks two different-length prompts in a single batch. It needs no downloaded weights, credentials or open port. The lightweight test group skips these cases.

On a CUDA node the tests use the server's normal GPU checks. On a machine without CUDA the tests bypass those checks and use CPU inference. A CPU pass verifies loading and generation. Multi-GPU placement and the production model still need a check on an allocated node.

### MLX sampling without a model

The [sampling regression](test_mlx_sampling.py) checks that bfloat16 rounding at `top_p=0.1` leaves a valid choice, including when token ID 0 leads. The default test environment skips this check. PRs run it separately on Ubuntu using the locked MLX and MLX-LM versions with the CPU backend.

On Apple Silicon with macOS 15 or later, run it from the repository root with Metal access. This creates a separate environment and may download packages. It needs no model weights, server or dataset.

```bash
UV_PROJECT_ENVIRONMENT=.cache/mlx-test uv run --locked --only-group test --only-group mlx \
    python -m pytest -q tests/test_mlx_sampling.py
```

Expect one passing test. If no Metal device is visible, the test skips before importing MLX.

### Generated fixtures

Treat [fixtures](fixtures/) as data. Six files intentionally fail to parse, comprising one parent with an unclosed bracket, three mutations and two crossovers. [The inventory check](test_fixture_inventory.py) compares syntax failures with the recorded parent ID and the two baseline tables. A missing method or a runtime type error can occur in otherwise valid Python. The fast lint step excludes the fixture tree.

## Opt-in checks

Install the full experiment environment from the repository root with `uv sync --locked --python 3.12`. This can download large packages. Review the selected tests, compute allocation and generated code before running them. Flags combine. A test with two markers requires both flags.

| Flag | What it enables | Prerequisites and effects |
| --- | --- | --- |
| `--run-evaluation` | Titanic fixture evaluation and known failures | Prepare [Titanic](../sota/Titanic/readme.md) first. The synthetic result check alone uses temporary data. |
| `--run-live` | Real mutation, crossover and creation | A running inference server, matching hostname file and port, and access to the configured model. |
| `--run-training` | ExquisiteNetV2 GPU and training checks | Provide CUDA and the prepared [CIFAR-10 data](../sota/ExquisiteNetV2/README.md). |
| `--run-slurm` | Scheduler access for the live evolution-loop check and optional server startup | Review [the launchers](../scripts/slurm/SETUP.md) and allocation. The evolution-loop check also needs `--run-live`. |

For the synthetic evaluator check, run `uv run --locked python -m pytest -q --run-evaluation tests/test_titanic_results.py`. It generates two tiny classifiers with fixed replies, runs the real evaluator on synthetic rows and checks both scores. It requires pandas and scikit-learn but no live inference.

### Live server and benchmarks

With `LLMGE_BACKEND=mlx`, start the [Apple Silicon server](../docs/source/set_up_testing_env.rst) separately. Live checks probe loopback on `LLMGE_PORT` (default 8137) and skip automatic launch. The [offline server tests](test_server.py) exercise MLX and CUDA routing with simulated model calls.

By default, live tests first probe the existing server using `run_job_outputs/hostname.log` and `LLMGE_PORT` (default 8137). If unavailable, they fail unless `LLMGE_AUTO_START_SERVER=1` is set. Automatic startup defaults to a local server. To submit a server job instead, also set `LLMGE_TEST_SERVER_MODE=slurm` and supply `--run-slurm`. The environment variable alone never starts a server. The [cluster workflow](../docs/source/cicd_slurm_testing_architecture.rst) prepares its own server.

With a prepared service and authorized data, run the following from the root. It sends real requests and executes generated Python.

```bash
uv run --locked python -m pytest --run-live --run-evaluation -s tests/test_benchmarks.py
```

[Benchmarks](test_benchmarks.py) compare each mutation or pair against saved counts. New modules use `model_mutated_<id>` or `model_crossed_<x>_<y>`. Each evaluation gets a fresh temporary output directory. A failed process, invalid model, missing score or malformed result fails the benchmark. A higher error count still produces a measurement. Inspect both objectives before interpreting the total.

[test_llm_inference.py](test_llm_inference.py) is a standalone model-loading example. Running it directly can download weights. Pytest collects no cases from it.

For README, guide or docstring changes, run the [documentation checks](../docs/README.md).
