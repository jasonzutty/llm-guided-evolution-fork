Active configuration
====================

``src/cfg/constants.py`` is a symlink to the Titanic configuration.
The configuration reads environment variables at import time. Set them
before starting the relevant processes.

.. list-table::
   :header-rows: 1

   * - Variable
     - Default
     - Effect
   * - ``LOCAL``
     - ``false``
     - Submit jobs with Slurm. True selects Bash.
   * - ``LOCAL_LLM``
     - ``true``
     - Send generation requests to the separate inference service.
   * - ``LLMGE_BACKEND``
     - ``cuda``
     - Select ``mlx`` on both server and client for local Apple Silicon inference.
   * - ``LLMGE_MODEL_PATH``
     - Qwen3-Coder 30B A3B Instruct 8-bit
     - Override the MLX model ID or point to a local snapshot directory.
   * - ``LLMGE_PORT``
     - ``8137``
     - Set the launcher and client port. Match the port passed to Uvicorn.
   * - ``LLMGE_CLUSTER``
     - ``pace-ice``
     - Select the profile when generating launchers.
   * - ``LLMGE_EVAL_NO_PROGRESS_TIMEOUT_SECONDS``
     - ``2400``
     - Limit the wait for an evaluation result.

The DeepSeek client defaults to port 8000 unless passed a URL directly.
Check the selected client before changing backends.

For problem-specific settings, see :doc:`../seed_algorithms`.
