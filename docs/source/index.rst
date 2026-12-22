LLM Guided Evolution
====================

LLM-GE uses language models to propose variations on candidate solutions.
A problem-specific evaluator scores the candidates, and selection uses
those results to shape the next generation.

What evolves depends on the experiment. In Titanic, a prompt guides changes
to a classifier. In the jailbreaking team's fork, the prompt itself
evolves and judges assess the responses it elicits.

Start with :doc:`set_up_testing_env` to score the Titanic seed locally.
For a new experiment, begin with :doc:`seed_algorithms`. For a comparison
across populations, see :doc:`island_migration`.

.. toctree::
   :maxdepth: 2
   :caption: Experiment guides

   set_up_testing_env
   seed_algorithms
   island_migration
   point_cloud
   api

.. toctree::
   :maxdepth: 1
   :caption: Maintainer guides

   github_page_cicd_setup
   github_page_cicd
   github_actions_runner
   cicd_slurm_testing_architecture

.. toctree::
   :maxdepth: 1
   :caption: Research archive

   point_cloud_history
