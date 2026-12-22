Slurm integration tests
=======================

The ``Submit Slurm Job`` workflow in ``.github/workflows/llmge_slurm.yml``
runs on pushes to ``main`` and manual dispatch. It uses real cluster
resources. For an offline check, see :doc:`set_up_testing_env`.
For the PACE-ICE runner and Kaggle setup, see :doc:`github_actions_runner`.

.. figure:: diagrams/slurm.svg
   :alt: The runner prepares a server, checks its host and port, submits pytest and collects the report.
   :width: 100%

   The server and test run as separate Slurm jobs. The runner coordinates
   them through the scheduler and a shared checkout.

Prepare the checkout
--------------------

From the repository root, inspect ``scripts/workflows/llmge_slurm.sh``.
Running this script can submit both jobs. The first steps explain most
failures that occur before a server job ID appears.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Step
     - What to check in the log
   * - Scheduler
     - The script locates ``sbatch``, runs ``scontrol ping`` and checks
       ``sinfo``. If one fails, check the runner host and environment.
   * - Scratch storage
     - The script links ``.venv`` to ``~/scratch/.venv_runner`` and
       ``.cache`` to ``~/scratch/.cache_runner``. Compare the logged
       resolved paths with the expected locations. These paths are
       shared across runs under the same account.
   * - Titanic
     - The script checks for raw and processed training files, then
       uses Kaggle and preprocessing as needed. Check competition
       access if the download fails.
   * - Launchers
     - ``uv run python -m src.slurm`` regenerates the profile YAML and
       launchers. Inspect ``run_job_outputs/launchers/server.sh`` for
       model, account, GPU and wall time settings before using the workflow.

Start or reuse the inference server
------------------------------------

The workflow exports ``SUBMIT_ISLAND_CONTROLLER=0`` so a newly submitted
server does not also launch evolution. It searches the runner account's
jobs by ``SERVER_JOB_NAME`` (default ``LLMGE01_Server``).

#. For a running job, it prefers ``.cache/hostname.log`` and otherwise
   uses ``run_job_outputs/hostname.log``. A missing record stops the
   workflow. Check the recorded host against the job's allocated node.
#. If no running server passes the probe, the script looks for a pending
   or configuring job before submitting a new one. A new submission
   clears the previous checkout hostname file.
#. The launcher writes its hostname before starting the server. The
   runner tries the full and short hostnames with ``GET /``. It uses
   ``SERVER_PORT``, then ``LLMGE_PORT``, then 8137. A successful probe
   caches the hostname. It establishes HTTP liveness only. Confirm model
   identity and a successful generation separately.

Run and diagnose the tests
--------------------------

The runner submits ``scripts/slurm/slurm-submit-test.sh``. The job requests
one H100 or H200 and installs the full locked environment. It enables
``--run-live --run-evaluation`` for pytest. It leaves the separate
CIFAR training and nested scheduler checks disabled. Automatic server
startup is disabled inside the test job. If its probe fails, compare
the compute node's hostname file and port with the runner's log.

For an existing job, run these read-only checks on the runner host.
Replace the example number with the server or test job ID from the log.

.. code-block:: bash

   job_id=12345
   squeue -j "$job_id"
   sacct -j "$job_id" --format=JobID,JobName,State,ExitCode,Elapsed

A job leaving the queue can have failed. The workflow checks for
``COMPLETED`` in accounting before printing its test summary.

* **Server failure.** Inspect ``run_job_outputs/server/slurm-<job>.out``
  with the PACE-ICE profile. Check model access and the allocated GPUs.
* **Test failure.** Inspect ``slurm-<job>.out`` and ``slurm-<job>.err``
  in the submission directory. Look for individual cases and captured
  output in ``tests/results/report.xml``. The benchmark prints the
  baseline and new counts and discards each temporary result directory
  after reading the score. Missing or malformed scores fail the test.
* **Missing artifact.** The summary step runs ``src/doc_checker.py``
  after a successful test job. The workflow attempts both uploads even
  on failure, so check which files were actually produced. Follow
  :doc:`github_page_cicd` to trace a report into the history.

References
----------

* `Slurm submission <https://slurm.schedmd.com/sbatch.html>`_,
  `queue <https://slurm.schedmd.com/squeue.html>`_ and
  `accounting <https://slurm.schedmd.com/sacct.html>`_
* `Kaggle CLI <https://github.com/Kaggle/kaggle-api>`_,
  `uv <https://docs.astral.sh/uv/>`_ and `pytest <https://docs.pytest.org/>`_
