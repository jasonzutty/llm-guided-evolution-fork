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
     - Submit generation and evaluation jobs to Slurm. True runs both directly with Bash.
   * - ``LOCAL_LLM``
     - ``true``
     - Check the separate inference service and send model requests to it. False selects model-specific clients.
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

For MLX, set both ``LOCAL`` and ``LOCAL_LLM`` to ``true``. The client checks
that the server on ``127.0.0.1`` reports the MLX backend.

The DeepSeek client defaults to port 8000 unless passed a URL directly.
Check the selected client before changing backends.

Device selection
----------------

The Titanic, island migration, MuJoCo and point cloud configurations all
set ``DEVICE = None`` in Python by default. Importing a configuration
leaves PyTorch unloaded. The trainer chooses a device where the job runs,
which may be a different machine from the controller.

ExquisiteNetV2 honors an explicit ``DEVICE`` and otherwise checks MPS, CUDA
and CPU in that order. Titanic uses scikit-learn on the CPU. MuJoCo
delegates to Stable Baselines3, and the point cloud classifier selects
CUDA or CPU itself.

For problem-specific settings, see :doc:`../seed_algorithms`.
