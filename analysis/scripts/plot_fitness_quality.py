"""Plot disjoint fitness counts for the cumulative entity summary."""

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "analysis/results/analysis/matplotlib-cache")
import matplotlib.pyplot as plt

if __package__:
    from .objectives import fitness_counts
else:
    from objectives import fitness_counts


def generate_fitness_quality_chart(csv_path, output_path="results/analysis/fitness_quality_summary.png"):
    """Plot one count per entity, including unscored and ancestry-only IDs.

    Parameters
    ----------
    csv_path : str or Path
        Path to the entity summary CSV.
    output_path : str or Path, optional
        PNG destination. Defaults to results/analysis/fitness_quality_summary.png.
        Missing parent directories are created.
    """
    with Path(csv_path).open(newline="") as stream:
        counts = fitness_counts(csv.DictReader(stream))
    labels = ["Finite", "Infinite", "Unscored", "Malformed", "Ancestry only"]
    values = [counts[key] for key in ("finite", "invalid", "unscored", "malformed", "ancestry")]
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    bars = ax.barh(labels, values, color=["#55A868", "#C44E52", "#4C72B0", "#DD8452", "#78909C"])
    ax.bar_label(bars, padding=4)
    ax.set_xlim(0, max(1, max(values) * 1.18))
    ax.invert_yaxis()
    ax.set_title("Fitness quality across checkpoints")
    ax.set_xlabel("Unique IDs")
    ax.xaxis.get_major_locator().set_params(integer=True)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"Saved visualization to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="analysis/results/analysis/entity_metrics_summary.csv")
    parser.add_argument("--output", default="analysis/results/analysis/fitness_quality_summary.png")
    args = parser.parse_args()
    generate_fitness_quality_chart(args.input, args.output)
