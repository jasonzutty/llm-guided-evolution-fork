Run islands and migration
=========================

An island evolves a population with a model identifier and prompt group.
The controller in ``src/islands_wrapper.py`` launches runs, waits for jobs
and coordinates migration using a fully connected topology.

Choose the experiments
----------------------

The wrapper takes a positional ``checkpoints`` directory. It accepts
comma-separated ``--llms`` and ``--prompt_groups``. Equal-length lists
are paired by position. A single item is reused across the other list.
Unequal lists with multiple entries produce all combinations, model first.
``--num_islands`` takes the first N pairs and rejects N above the list size.

The generated Titanic controller requests one island with ``llama3``
and three prompt groups, so only ``titanic/focused`` is selected. A
single island cannot exchange candidates with another island. A model
identifier alone does not switch the weights loaded by a shared server.

Review before submission
------------------------

#. From the root, run ``uv run --locked python -m src.slurm`` to regenerate
   the launchers. This overwrites local scripts without submitting jobs.
#. Inspect ``run_job_outputs/launchers/island_controller.sbatch`` and
   ``scripts/slurm/slurm_config.yaml``. Check the checkpoint directory,
   prompt groups, shared paths and resource requests. See ``scripts/slurm/SETUP.md``.
#. The server launcher normally submits the controller. Avoid starting
   it twice. The underlying ``src.run_improved`` runner takes a named
   ``--checkpoints`` option and ``--global_path`` for shared state.

The controller stores per-island checkpoints under the supplied directory
and shared state in ``global_data``. Use a fresh directory for a new
experiment. With the Titanic defaults, ``num_generations`` and
``migration_gen`` are both five, giving one five-generation interval.
Setting ``migration_gen`` to zero disables the migration step.
