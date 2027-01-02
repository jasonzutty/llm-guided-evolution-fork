"""Rank scored entities by the two configured objectives, then by ID."""

import argparse
import csv
from pathlib import Path

if __package__:
    from .objectives import add_objective_arguments, csv_fitness_state, rank_key, resolve_objectives
else:
    from objectives import add_objective_arguments, csv_fitness_state, rank_key, resolve_objectives


def generate_leaderboard(csv_path, output_path="results/analysis/top_10_leaderboard.csv",
                         directions=None, labels=None):
    """Write a deterministic top ten of complete, finite fitness pairs.

    Parameters
    ----------
    csv_path : str or Path
        Entity metrics summary CSV with one row per ID.
    output_path : str or Path, optional
        Destination CSV. Defaults to results/analysis/top_10_leaderboard.csv.
    directions : sequence of str, optional
        Overrides the summary's directions. Legacy CSVs default to max/min.
    labels : sequence of str, optional
        Overrides the summary's labels. Legacy CSVs default to fitness_1
        and fitness_2. Machine-readable fitness column names stay unchanged.
    """
    with Path(csv_path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    metadata = rows[0] if rows else {}
    if directions is None:
        directions = (metadata.get("direction_1", "max"), metadata.get("direction_2", "min"))
    if labels is None:
        labels = (metadata.get("objective_1", "fitness_1"), metadata.get("objective_2", "fitness_2"))

    finite = [row for row in rows if csv_fitness_state(row) == "finite"]
    finite.sort(key=lambda r: rank_key((r["fitness_1"], r["fitness_2"]), r["entity_id"], directions))

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["entity_id", "fitness_1", "fitness_2", "status"])
        for row in finite[:10]:
            writer.writerow([row["entity_id"], row["fitness_1"], row["fitness_2"], row.get("entity_status", "")])
    print(f"Saved {output} ranked by {labels[0]} ({directions[0]}), then {labels[1]} ({directions[1]})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="analysis/results/analysis/entity_metrics_summary.csv")
    parser.add_argument("--output", default="analysis/results/analysis/top_10_leaderboard.csv")
    add_objective_arguments(parser)
    args = parser.parse_args()
    labels, directions = None, None
    if args.problem or args.directions:
        labels, directions = resolve_objectives(args.problem, args.directions)
    generate_leaderboard(args.input, args.output, directions, labels)
