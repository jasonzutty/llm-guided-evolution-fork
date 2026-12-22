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

For live runs, see :doc:`api_docs/constants`. The current inference
server requires CUDA and access to the configured weights. A CPU seed
evaluation alone does not exercise that server.

For the PACE-ICE test environment, follow :doc:`github_actions_runner`
to register the runner, configure data access and reconnect with tmux.
See :doc:`cicd_slurm_testing_architecture` for the cluster jobs.
