# Analyze a completed run

Follow the [pipeline](PIPELINE.md) from the repository root. Choose `--problem titanic` or `--problem cifar10` to apply the experiment’s objectives consistently. The [scripts](scripts/) read Slurm logs, checkpoints and metrics. Most reports go under `analysis/results/analysis/`. The fitness diversity script writes a CSV in the run directory unless `--dry-run` is selected.

Use the [dashboard guide](dashboard/README.md) to choose a static report or a local Streamlit session. Only load pickle files from trusted runs. Keep raw artifacts unchanged so results can be reproduced.
