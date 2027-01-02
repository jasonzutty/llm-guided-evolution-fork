# Analysis pipeline

Run these commands from the repository root with Python 3.12 and the full experiment environment. Use one trusted experiment per input directory. Loading a pickle can execute code. For a running experiment, use a copy of its completed checkpoints and matching logs.

## Build reports locally

Set `RUN_DIR` to a run directory containing `global_gen_*.pkl` files, possibly in a subdirectory. Choose the problem explicitly.

```bash
export RUN_DIR=titanic_test/mlx
uv run --locked python analysis/scripts/run_analysis.py --input "$RUN_DIR" --problem titanic
```

This runs the analysis tools locally and writes the reports, CSVs, plots and `dashboard.html` under `analysis/results/analysis/`. It does not launch training or inference. Use `--output-dir` to keep snapshots separate. Reusing a destination replaces generated reports and clears optional charts that no longer apply. Use `--logs` if Slurm logs live elsewhere. Local experiments leave the Slurm panels empty.

| Option | First objective | Second objective |
| --- | --- | --- |
| `--problem titanic` | Minimize false positives | Minimize false negatives |
| `--problem cifar10` | Maximize validation accuracy | Minimize parameters |
| `--directions min max` | Minimize fitness_1 | Maximize fitness_2 |

For a custom pair, supply either `min` or `max` for each direction. Standalone scripts default to generic max/min. The leaderboard inherits the entity summary's labels and directions unless overridden. It orders finite pairs by the first objective, then the second, then ascending entity ID. The Pareto front includes every nondominated ID, including different IDs with identical scores.

The highest numbered global checkpoint supplies the cumulative IDs. This can exceed the number of individuals in the saved population. The two-objective reports distinguish finite pairs, infinite penalties, unscored IDs and malformed values such as partial pairs and NaNs. Ancestry-only references, including the seed when it appears only in ancestry, are counted separately. The evaluator's seed CSV stays separate. With `--include-hist`, history contributes only IDs absent from the active map. An active unscored record still takes precedence.

## Batch run on Slurm

This submits a job. Check the resource requests in [the batch script](scripts/build_analysis_dashboard.sh) first. Pass the output directory, log directory and experiment directory explicitly. The script uses the Titanic preset for its historical default input. When you supply a directory, choose the problem or directions as above. Omitting both options uses generic max/min.

```bash
mkdir -p analysis/results/analysis
sbatch analysis/scripts/build_analysis_dashboard.sh analysis/results/analysis run_job_outputs "$RUN_DIR" --problem titanic
```

Open `analysis/results/analysis/dashboard.html` after the job finishes. The following sections show the individual steps.

## Confirm run outputs exist

```bash
find run_job_outputs -name "*.out" | head
find "$RUN_DIR/global_data" -name "global_gen_*.pkl" | head
```

The log analysis can run with only `run_job_outputs/`. Pareto/global-data analysis needs at least one `global_gen_*.pkl` file.

## Prepare Analysis Output Directory

```bash
mkdir -p analysis/results/analysis
```

The dashboard expects reports under `analysis/results/analysis/`.

## Summarize Slurm Logs

```bash
uv run --locked python analysis/scripts/summarize_slurm.py \
  --input run_job_outputs \
  --output analysis/results/analysis/slurm_summary.csv
```

This creates a table of Slurm jobs, statuses, errors, and controller/server activity.

## Inventory Run Artifacts

```bash
uv run --locked python analysis/scripts/inventory_runs.py \
  --input "$RUN_DIR" \
  --output analysis/results/analysis/run_inventory.csv
```

This records available logs, result files, pickle files, and other run artifacts.

## Extract Metrics

```bash
uv run --locked python analysis/scripts/extract_metrics.py \
  --input "$RUN_DIR" \
  --output analysis/results/analysis/run_metrics.csv
```

This scans logs and pickle artifacts for generation, fitness, entity, and run-level metrics.

## Build Entity Summary

```bash
uv run --locked python analysis/scripts/entity_metrics_summary.py \
  --input analysis/results/analysis/run_metrics.csv \
  --output analysis/results/analysis/entity_metrics_summary.csv \
  --report-output analysis/results/analysis/entity_metrics_report.md --problem titanic
```

This converts raw extracted metrics into a cleaner entity-level table and Markdown report.

## Build Failure Report

```bash
uv run --locked python analysis/scripts/build_failure_report.py \
  --input analysis/results/analysis/slurm_summary.csv \
  --counts-output analysis/results/analysis/failure_counts.csv \
  --report-output analysis/results/analysis/failure_report.md
```

Use this to quickly see common failure modes from Slurm logs.

## Compare Runs

```bash
uv run --locked python analysis/scripts/compare_runs.py \
  --slurm-input analysis/results/analysis/slurm_summary.csv \
  --inventory-input analysis/results/analysis/run_inventory.csv \
  --metrics-input analysis/results/analysis/run_metrics.csv \
  --output analysis/results/analysis/run_comparison.csv
```

This joins the Slurm, inventory and metrics for one run.

## Export Dashboard Tables

```bash
uv run --locked python analysis/scripts/export_dashboard_data.py \
  --slurm-input analysis/results/analysis/slurm_summary.csv \
  --comparison-input analysis/results/analysis/run_comparison.csv \
  --failure-input analysis/results/analysis/failure_counts.csv \
  --metrics-input analysis/results/analysis/run_metrics.csv \
  --output-dir analysis/results/analysis
```

This produces dashboard-ready CSV files such as `dashboard_runs.csv`, `dashboard_metrics.csv`, and `dashboard_failures.csv`.

## Generate Charts And Leaderboard

```bash
uv run --locked python analysis/scripts/plot_controller_activity.py \
  --input analysis/results/analysis/slurm_summary.csv \
  --output analysis/results/analysis/controller_activity_summary.png

uv run --locked python analysis/scripts/plot_entity_status.py \
  --input analysis/results/analysis/entity_metrics_summary.csv \
  --output analysis/results/analysis/entity_status_summary.png

uv run --locked python analysis/scripts/plot_fitness_quality.py \
  --input analysis/results/analysis/entity_metrics_summary.csv \
  --output analysis/results/analysis/fitness_quality_summary.png

uv run --locked python analysis/scripts/generate_leaderboard.py \
  --input analysis/results/analysis/entity_metrics_summary.csv \
  --output analysis/results/analysis/top_10_leaderboard.csv --problem titanic
```

These create visual summaries and the top-10 entity leaderboard.

## Generate Timeline Report

```bash
uv run --locked python analysis/scripts/generation_timeline.py
```

This reads the standard files in `analysis/results/analysis/` and writes:

- `analysis/results/analysis/generation_timeline_report.md`
- `analysis/results/analysis/generation_timeline_graphs/`

## Optional: Pareto Report From Global Data

If you have a generation pickle, point this command at it:

```bash
GLOBAL_PKL="$RUN_DIR/global_data/global_gen_1.pkl"  # Choose an existing generation.

uv run --locked python analysis/scripts/global_data_fitness_report.py \
  --input "$GLOBAL_PKL" \
  --output analysis/results/analysis/global_data_pareto_report.md --problem titanic

uv run --locked python analysis/scripts/pareto_summary_card.py
```

This produces:

- `analysis/results/analysis/global_data_pareto_report.md`
- `analysis/results/analysis/pareto_kpi_summary.md`
- `analysis/results/analysis/pareto_kpi_graphs/pareto_kpi_bar.png`

## Optional: Per-Generation Fitness Diversity

For a run with generation checkpoints under `global_data/`, run the following command.

```bash
uv run --locked python analysis/scripts/fitness_diversity_quantifier.py "$RUN_DIR" \
  --problem titanic --include-hist \
  --csv-name fitness_diversity_summary.csv
```

This writes a CSV inside the run directory. Add `--dry-run` to print results without writing a file. The diversity tool expects a `global_data/` subdirectory and reports each generation separately. Only `--problem cifar10` enables the accuracy and cost areas, and only for normalized accuracy between 0 and 1 and nonnegative cost. Other runs leave those cells blank. The dominated area uses zero accuracy and the largest parameter count on the generation's front as its reference. Compare areas only when their reference points match.

## Other Pareto plots

[create_pareto_graphs_by_generation.py](scripts/create_pareto_graphs_by_generation.py) targets Surrogate results with Kendall tau, MSE and runtime metrics. It does not implement a Titanic checkpoint or `--output-dir` interface.

## Build Static Dashboard

Recommended on the cluster, because it does not require a web server, SSH tunnel, or Streamlit websocket connection:

```bash
uv run --locked python analysis/scripts/build_static_dashboard.py \
  --input-dir analysis/results/analysis \
  --output analysis/results/analysis/dashboard.html
```

Open `analysis/results/analysis/dashboard.html` in a browser. Check the CSV, Markdown and PNG inputs if a panel is empty.

## Optional interactive dashboard

Follow the [Streamlit instructions](dashboard/README.md) to view the same output directory locally.
