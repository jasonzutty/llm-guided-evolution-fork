Generation and evaluation jobs
==============================

The :doc:`evolution loop <run_improved>` supplies commands and uses the
outcomes to update candidates. This module runs the commands in Bash or
submits them to Slurm, checks completion and handles cancellation.
The :doc:`inference client <llm_utils>` checks server readiness separately.

.. automodule:: src.jobs
   :members:
   :show-inheritance:
