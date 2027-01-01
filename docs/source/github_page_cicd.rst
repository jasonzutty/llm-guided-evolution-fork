Documentation and report publishing
===================================

Two workflows write to ``gh-pages``. To review a documentation change
before deployment, download the ``downloadable-site-build`` artifact
from the **GitHub Pages** workflow, extract it and open ``index.html``.
For a local build, see :doc:`github_page_cicd_setup`.

.. figure:: diagrams/publication.svg
   :alt: An eligible push deploys the Sphinx site. A separate publisher writes Slurm reports and an index to the same branch.
   :width: 100%

   Pull requests stop after artifact upload. The report publisher uses
   the triggering Slurm run to identify the test artifacts.

Sphinx site
-----------

``.github/workflows/sphinx-deploy.yml`` runs on pull requests and pushes
to ``new_main``. It calls ``scripts/workflows/sphinx_deploy.sh`` to check
Markdown links and build ``docs/build/html/``. Only a push in
``jasonzutty/llm-guided-evolution-fork`` passes the deploy condition.
Check the Pages source and existing ``runs/`` history before deployment.
Replacing the site contents can remove files maintained by the publisher.

Report history
--------------

#. **Trigger.** Completion of ``Submit Slurm Job`` triggers
   ``.github/workflows/upload_test_report.yml`` even if testing failed.
   A self-hosted runner checks out the repository and attempts a
   separate checkout of ``gh-pages``.
#. **Download.** ``scripts/workflows/upload_test_report.sh`` uses the
   GitHub API and the triggering run ID to find ``junit-report``.
   The extracted archive must contain ``report.xml``. The separate
   ``doc-suggestions`` artifact is optional.
#. **Record.** The script creates a directory named
   ``runs/<UTC timestamp>_run-<run number>/`` on the Pages branch.
   The timestamp records publication time. Use the run ID and commit
   SHA to match a report to the experiment.
#. **Index and publish.** The script writes ``.nojekyll``, rebuilds
   ``runs/runs_list.json`` from directory names in reverse order and
   commits the files. The workflow then attempts a rebase and push
   to ``gh-pages``.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - File in each run
     - What it records
   * - ``report.xml``
     - Pytest outcomes and captured output from the Slurm job.
   * - ``doc_suggestions.json``
     - Documentation suggestions. An empty list can also mean the
       optional artifact was unavailable.
   * - ``metadata.json``
     - Publication time, actor, run identifiers, commit SHA, title,
       message, report path and links to the workflow run and commit.

Trace a missing report
----------------------

Start in the original :doc:`Slurm run <cicd_slurm_testing_architecture>`.
Check for the XML artifact, then match its run ID to the publisher log.
If the download succeeded, check the Pages checkout, commit and push.
A newly initialized local branch after a failed checkout may lack the
existing history. If the files reached the branch, check the index and
whether a later site deployment replaced them.

Review captured output and commit metadata for sensitive content before
enabling publication. See GitHub's
`workflow artifact reference <https://docs.github.com/en/actions/using-workflows/storing-workflow-data-as-artifacts>`_.
