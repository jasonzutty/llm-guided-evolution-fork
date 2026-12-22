Connect a PACE-ICE runner to GitHub Actions
===========================================

Use this guide to set up the machine that coordinates Slurm tests.
For local development, start with :doc:`set_up_testing_env`. A local
checkout does not need a registered runner.

Which runner handles a job?
---------------------------

* The GitHub-hosted documentation job uses Ubuntu and Python 3.12.
  The separate ``python-app.yml`` job runs on pull requests and pushes
  to ``main``. It provisions Python 3.13, then calls
  ``scripts/workflows/python_app_no_lint.sh``. The project requires
  Python 3.12. This script prepares CIFAR-10 and invokes pytest with
  automatic server startup enabled. It does not prepare Titanic data.
* Both ``llmge_slurm.yml`` and ``upload_test_report.yml`` request
  ``self-hosted``. The first needs scheduler access. The second needs
  access to workflow artifacts and permission to write report history.
  Neither selects a specific cluster by label.

.. warning::

   A workflow can execute code with the runner account's access.
   GitHub recommends private repositories for self-hosted runners.
   Use an approved host and restrict access to trusted workflows
   before connecting a runner. Keep fork PRs on hosted infrastructure.

1. Check the runner host
------------------------

Sign in with your Georgia Tech account on a PACE host approved for
runner processes. The runner needs Bash, Git, uv, Python 3.12, curl,
unzip and Slurm tools. The checkout, problem data and model files
must be accessible to the compute jobs. Check scheduler access from
the runner account in the environment that will start the runner.

.. code-block:: bash

   command -v uv python3 sbatch scontrol sinfo squeue sacct
   scontrol ping
   sinfo

These checks submit no jobs. Expect a path for each command, a
responding controller and a partition listing. Resolve missing
modules or scheduler access before registering.

2. Register the runner
----------------------

#. In the target repository, open **Settings → Actions → Runners**.
   Choose **New self-hosted runner**. Select Linux and the architecture
   of the runner host. The original PACE setup used x64.
#. Create a dedicated runner directory outside the LLM-GE checkout.
   For example, from your home directory with writable scratch space,
   run the following once for a new installation.

   .. code-block:: bash

      mkdir -p ~/scratch/actions-runner
      cd ~/scratch/actions-runner

#. Follow the repository's generated download, verification and
   extraction steps in that directory. Run the supplied ``./config.sh``
   command for this repository. Keep the registration token private.
#. Choose the runner group, name, labels and work directory. Check that
   the runner is eligible for the intended jobs before starting it.

See GitHub's `runner registration guide <https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/add-runners>`_
for the platform-specific steps.

3. Prepare Titanic data access
------------------------------

The Slurm workflow checks the **job checkout** for both
``sota/Titanic/data/train.csv`` and ``sota/Titanic/data/processed_train.csv``.
When both exist, the script skips Kaggle. A copy in a separate working
directory will not satisfy this check.

If either is missing, the current script requires ``KAGGLE_KEY`` even
when only preprocessing remains. Use an account with competition
access. In **Settings → Secrets and variables → Actions**, add
``KAGGLE_USERNAME`` and ``KAGGLE_KEY`` as repository secrets.
The workflow passes both to the shell script, which also exports
the key as ``KAGGLE_API_TOKEN``. See GitHub's
`Actions secrets guide <https://docs.github.com/en/actions/how-tos/write-workflows/choose-what-workflows-do/use-secrets>`_.
Keep values out of source, screenshots and logs.

4. Start and reconnect
----------------------

If your host permits interactive runners, use ``tmux`` to keep the
session available after disconnecting. From the runner host, start a
session and run the following commands inside it.

.. code-block:: bash

   tmux new -s runner
   cd ~/scratch/actions-runner
   ./run.sh

Starting the listener makes it eligible to take queued jobs immediately.
Look for ``Listening for Jobs`` and **Idle** in the repository's runner
list when no job is assigned. Press **Ctrl+b**, then **d** to detach.
From a later shell on the same host, use ``tmux ls`` and
``tmux attach -t runner`` to reconnect. Check the existing session before
starting another listener.

Troubleshooting
---------------

* **Offline or queued.** Check the listener session, runner group and
  labels. Inspect the runner's ``_diag/`` logs. A job waiting in GitHub
  has no Slurm job ID yet.
* **Disk quota exceeded during update.** From the runner directory,
  inspect ``du -sh _diag _work _temp`` for directories that exist.
  Check the host quota and scratch allocation. Stop the listener when
  idle and preserve needed logs and results before removing any
  disposable files. The work directory may contain active checkouts.
* **Works interactively but fails in Actions.** Compare the runner's
  environment and scheduler checks with the workflow log. Check the
  scratch links in :doc:`cicd_slurm_testing_architecture` and confirm
  the compute node sees the same paths.

See `GitHub runner diagnostics <https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/monitor-and-troubleshoot>`_
and :doc:`github_page_cicd` for report publication failures.
