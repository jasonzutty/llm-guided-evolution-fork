"""Build one set of analysis outputs for both the batch job and Streamlit."""

import argparse
from pathlib import Path
import subprocess
import sys

if __package__:
    from .objectives import add_objective_arguments, latest_global
else:
    from objectives import add_objective_arguments, latest_global


def _latest_global(inputs):
    latest = latest_global(inputs.rglob("global_gen_*.pkl"))
    if latest:
        return latest
    # A single uploaded snapshot may have been renamed by the user.
    pickles = list(inputs.glob("*.pkl"))
    if len(pickles) == 1 and not pickles[0].name.startswith("checkpoint_gen_"):
        return pickles[0]
    return None


def _clear_optional_reports(results):
    # A fresh run may have no Slurm logs, generation events, or global checkpoint.
    for name in (
        "controller_activity_summary.png",
        "generation_timeline_report.md",
        "generation_timeline_graphs/generation_completed_count_bar.png",
        "generation_timeline_graphs/generation_cumulative_timeline.png",
        "generation_timeline_graphs/generation_duration_proxy.png",
        "global_data_pareto_report.md",
        "pareto_kpi_summary.md",
        "pareto_kpi_graphs/pareto_kpi_bar.png",
    ):
        path = results / name
        if path.parent.resolve().is_relative_to(results.resolve()):
            path.unlink(missing_ok=True)


def main():
    """Run the standalone tools in order, stopping on the first failed step."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="One trusted experiment directory")
    parser.add_argument("--logs", type=Path, help="Slurm log directory (defaults to --input)")
    parser.add_argument("--output-dir", type=Path, default=Path("analysis/results/analysis"))
    parser.add_argument("--include-hist", action="store_true", help="Include history-only IDs")
    add_objective_arguments(parser)
    args = parser.parse_args()
    inputs = args.input
    if not inputs.is_dir():
        parser.error(f"Missing experiment directory {inputs}")
    logs = args.logs or inputs
    results = args.output_dir
    results.mkdir(parents=True, exist_ok=True)
    objective_args = []
    if args.problem:
        objective_args = ["--problem", args.problem]
    elif args.directions:
        objective_args = ["--directions", *args.directions]
    history = ["--include-hist"] if args.include_hist else []

    def run(script, *params):
        subprocess.run([sys.executable, Path(__file__).with_name(script), *params], check=True)

    metrics = results / "run_metrics.csv"
    entities = results / "entity_metrics_summary.csv"
    slurm = results / "slurm_summary.csv"
    inventory = results / "run_inventory.csv"
    failures = results / "failure_counts.csv"
    comparison = results / "run_comparison.csv"
    run("summarize_slurm.py", "--input", logs, "--output", slurm)
    run("inventory_runs.py", "--input", inputs, "--output", inventory)
    run("extract_metrics.py", "--input", inputs, "--output", metrics, *history)
    run("entity_metrics_summary.py", "--input", metrics, "--output", entities,
        "--report-output", results / "entity_metrics_report.md", *objective_args)
    run("build_failure_report.py", "--input", slurm, "--counts-output", failures,
        "--report-output", results / "failure_report.md")
    run("compare_runs.py", "--slurm-input", slurm, "--inventory-input", inventory,
        "--metrics-input", metrics, "--output", comparison)
    run("export_dashboard_data.py", "--slurm-input", slurm, "--comparison-input", comparison,
        "--failure-input", failures, "--metrics-input", metrics, "--output-dir", results)
    _clear_optional_reports(results)
    run("plot_controller_activity.py", "--input", slurm, "--output", results / "controller_activity_summary.png")
    run("plot_entity_status.py", "--input", entities, "--output", results / "entity_status_summary.png")
    run("plot_fitness_quality.py", "--input", entities, "--output", results / "fitness_quality_summary.png")
    run("generate_leaderboard.py", "--input", entities, "--output", results / "top_10_leaderboard.csv")
    run("generation_timeline.py", "--input", metrics, "--output-dir", results)

    latest = _latest_global(inputs)
    if latest:
        report = results / "global_data_pareto_report.md"
        run("global_data_fitness_report.py", "--input", latest, "--output", report, *objective_args, *history)
        run("pareto_summary_card.py", "--input", report, "--output-dir", results)
    run("build_static_dashboard.py", "--input-dir", results, "--output", results / "dashboard.html")


if __name__ == "__main__":
    main()
