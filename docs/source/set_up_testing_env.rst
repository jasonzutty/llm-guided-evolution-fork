Set up a local test
===================

Use a checkout that preserves symlinks. The tracked ``src/cfg/constants.py``
selects ``constants_titanic.py``. Install uv and run from the repository root.
The first sync requires access to the Python dependencies.

.. code-block:: bash

   uv sync --locked --python 3.12
   LLMGE_AUTO_START_SERVER=0 uv run --locked python -m pytest -q tests/test_individuals.py::test_individual_is_valid_python

The syntax check parses nine valid fixtures. Running the full suite can
start an inference server or submit jobs. Disabling automatic startup
does not skip tests that call a server. See ``tests/Testing.md`` for details.

Score the seed
--------------

Supply the Titanic competition training file at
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
