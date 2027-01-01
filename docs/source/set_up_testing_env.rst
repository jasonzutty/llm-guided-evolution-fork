Set up a local test
===================

Use a checkout that preserves symlinks. The tracked ``src/cfg/constants.py``
selects ``constants_titanic.py``. Start at the repository root with
Python 3.12 and uv. Only the initial install needs package access.

.. code-block:: bash

   uv sync --locked --only-group test --inexact --python 3.12
   uv run --locked --only-group test python -m pytest -q

The default suite uses fixed model replies and temporary outputs.
It checks operator behavior, fixtures, score handling and CI settings.
The summary shows passed and deselected tests. For the PR checks
including lint, run ``scripts/workflows/python_app.sh``.

Use ``--run-evaluation`` for Titanic evaluation, ``--run-live`` for
inference, ``--run-training`` for GPU training checks and
``--run-slurm`` for scheduler access. Markers combine. A benchmark
requires both live inference and evaluation. See ``tests/Testing.md``
for preparation and server startup options.

Score the seed
--------------

Install the full experiment dependencies with ``uv sync --locked --python 3.12``.
This can download large packages. Supply the Titanic competition training file at
``sota/Titanic/data/train.csv``. The download helper in that directory
requires Kaggle credentials and permission to access the competition.

.. code-block:: bash

   cd sota/Titanic
   uv run --locked python preprocess.py
   uv run --locked python eval.py
   cat results/seed_results.csv
   cd ../..

The evaluator fits the seed and writes a header and two counts in the
order ``fp_count,fn_count``. This requires no inference. A missing
``processed_train.csv`` means the preprocessing step needs attention.
The validation split happens after preprocessing. Use this run to verify
the pipeline before interpreting research results.

Choose an experiment environment
--------------------------------

The full experiment environment uses PyTorch 2.7.0, torchvision 0.22.0
and Transformers 5.27.1 on both Apple Silicon and Linux. The optional
``mlx`` group adds MLX and MLX-LM on Apple Silicon. The MuJoCo evaluator
in ``sota/MujocoRL/eval_env`` shares the root ``uv.lock`` and runs with
``uv run --locked --isolated``. The default installation omits MuJoCo.

For live runs, choose :doc:`job execution <api_docs/jobs>` with ``LOCAL``
and inference routing with ``LOCAL_LLM``. The :doc:`defaults <api_docs/constants>`
submit jobs to Slurm and use a separate CUDA server with cluster weights.
With ``LOCAL_LLM=true``, the :func:`client <src.llm_utils.wait_for_llm_server>`
checks the server before generation and caches a successful check. A
health response alone does not verify that the model can generate.

For the PACE-ICE test environment, follow :doc:`github_actions_runner`
to register the runner, configure data access and reconnect with tmux.
See :doc:`cicd_slurm_testing_architecture` for the cluster jobs.

Apple Silicon and MLX (experimental)
------------------------------------

Use macOS 15 or later and native arm64 Python 3.12 in a terminal with Metal
access. The MLX group pins MLX 0.33.0 and MLX-LM 0.32.1. This sampler
retains the leading token even when rounding leaves the probability mass
below one at low top-p values. See the model-free check in
``tests/Testing.md``.

Start both terminals at the repository root. The server uses a separate
uv environment and loads the cached
``mlx-community/Qwen3-Coder-30B-A3B-Instruct-8bit`` model (about 32 GB
of weights, plus runtime memory). Set ``LLMGE_MODEL_PATH`` to an existing
MLX snapshot directory to use a different local chat model. The command
below permits package installation and disables model downloads.

.. code-block:: bash

   UV_PROJECT_ENVIRONMENT=.cache/mlx-env HF_HUB_OFFLINE=1 LLMGE_BACKEND=mlx \
     uv run --locked --only-group mlx python -m uvicorn src.server:app \
     --host 127.0.0.1 --port 8137

Keep this process running. One worker handles requests serially. If it
reports no visible Metal GPU, check access from a regular Mac terminal
before troubleshooting weights. In the second terminal, verify that the
health response reports ``mlx`` and try one real mutation. The test
checks the syntax of a temporary ExquisiteNetV2 variant without training it.

.. code-block:: bash

   export LLMGE_BACKEND=mlx LOCAL=true LOCAL_LLM=true DELAYED_CHECK=false
   curl --fail http://127.0.0.1:8137/
   uv run --locked --only-group test python -m pytest -q --run-live tests/operators/test_mutations.py

To run a full Titanic evolution, first complete the seed steps above.
Use an isolated checkout with limited permissions and no credentials.
The runner executes generated Python. From the second terminal, use fresh
checkpoint directories for a new experiment.

.. code-block:: bash

   uv run --locked python -m src.run_improved --llm_model mlx \
     --prompt_group titanic/focused --checkpoints titanic_test/mlx/pop \
     --global_path titanic_test/mlx/global

The defaults start with 32 individuals and run five generations.
Local MLX jobs run under Bash without a Slurm profile or hostname file.
Inspect the generated scripts and checkpoints under ``titanic_test/``,
variants in ``sota/Titanic/models/llmge_models/`` and scores in
``sota/Titanic/results/``. Reusing the directories resumes from existing
checkpoints. Stop the server with Ctrl-C when finished.

Job failures
------------

If :exc:`src.jobs.JobError` stops the run, check the reported script,
server or Slurm log. A failed readiness check, rejected submission or
detected worker abort leaves the candidate unscored. Keep the scripts,
candidates and scores. A restart uses the last complete checkpoint. If
none exists, starting again can repeat all initial model requests.

On Apple Silicon, an older PyTorch runtime could abort with
``OMP: Error #179`` when reopening shared memory. To update an existing
environment, wait for its jobs to finish and run ``uv sync --locked --python 3.12``
from the repository root. Include ``--group mlx`` if that environment also
hosts the MLX server. The separate MLX-only server above needs no PyTorch.
