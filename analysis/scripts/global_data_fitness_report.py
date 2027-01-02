"""Report the top ten and the nondominated IDs in a trusted global checkpoint."""

import argparse
import pickle
from collections import Counter
from pathlib import Path

if __package__:
    from .objectives import add_objective_arguments, classify_fitness, rank_key, resolve_objectives
else:
    from objectives import add_objective_arguments, classify_fitness, rank_key, resolve_objectives


def _order(row, directions):
    return rank_key((row["fitness_1"], row["fitness_2"]), row.get("entity_id", ""), directions)


def dominates(a, b, directions=("max", "min")):
    """Check whether a is at least as good as b on both objectives and better on one.

    Parameters
    ----------
    a, b : dict
        Entities with finite fitness_1 and fitness_2.
    directions : sequence of str, optional
        Optimization directions, defaulting to max then min.

    Returns
    -------
    bool
        Whether a dominates b.
    """
    # IDs provide a stable display order, but never break a dominance tie.
    a1, a2 = _order(a, directions)[:2]
    b1, b2 = _order(b, directions)[:2]
    return a1 <= b1 and a2 <= b2 and (a1 < b1 or a2 < b2)


def pareto_front(rows, directions=("max", "min")):
    """Find all nondominated entities, preserving separate IDs for ties.

    Parameters
    ----------
    rows : list of dict
        Entities with finite objective pairs.
    directions : sequence of str, optional
        Optimization directions, defaulting to max then min.

    Returns
    -------
    list of dict
        Nondominated rows in input order.
    """
    front = []
    for i, row_i in enumerate(rows):
        dominated = False
        for j, row_j in enumerate(rows):
            if i == j:
                continue
            if dominates(row_j, row_i, directions):
                dominated = True
                break
        if not dominated:
            front.append(row_i)
    return front


def main():
    """Read a trusted checkpoint and write the requested Markdown report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default="analysis/test_data/slurm/global_gen_1.pkl",
        help="Path to pickle file containing GLOBAL_DATA",
    )
    parser.add_argument(
        "--output",
        default="analysis/results/analysis/global_data_pareto_report.md",
        help="Output Markdown report path",
    )
    parser.add_argument("--include-hist", action="store_true",
                        help="Also consider IDs present only in GLOBAL_DATA_HIST.")
    add_objective_arguments(parser)
    args = parser.parse_args()
    labels, directions = resolve_objectives(args.problem, args.directions)

    input_file = Path(args.input)
    output_file = Path(args.output)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with input_file.open("rb") as f:
        data = pickle.load(f)

    global_data = data.get("GLOBAL_DATA") or {}
    if args.include_hist:
        global_data = {**(data.get("GLOBAL_DATA_HIST") or {}), **global_data}

    total_entities = len(global_data)
    completed_entities = 0
    finite_rows = []
    counts = Counter()

    for entity_id, payload in global_data.items():
        if not isinstance(payload, dict):
            counts["malformed"] += 1
            continue
        status = payload.get("status")
        fitness = payload.get("fitness")

        if status == "completed":
            completed_entities += 1

        state = classify_fitness(fitness)
        counts[state] += 1
        if state == "finite":
            finite_rows.append({
                "entity_id": entity_id,
                "job_id": str(payload.get("job_id", "")),
                "results_job": str(payload.get("results_job", "")),
                "status": str(status or ""),
                "fitness_1": float(fitness[0]),
                "fitness_2": float(fitness[1]),
            })

    ordered = sorted(finite_rows, key=lambda row: _order(row, directions))
    front_sorted = pareto_front(ordered, directions)
    objective_text = ", then ".join(f"{name} ({direction})" for name, direction in zip(labels, directions))

    with output_file.open("w") as f:
        f.write("# Global Data Pareto Report\n\n")
        scope = "`GLOBAL_DATA` and history-only IDs" if args.include_hist else "`GLOBAL_DATA`"
        f.write(f"Counts cover cumulative IDs in {scope} from `{input_file.name}`. "
                "The saved population can be smaller.\n\n")
        f.write(f"Objectives in order: {objective_text}.\n\n")
        f.write("## Overall Summary\n\n")
        f.write(f"- Total entities: {total_entities}\n")
        f.write(f"- Completed entities: {completed_entities}\n")
        f.write(f"- Finite fitness tuples: {len(finite_rows)}\n")
        f.write(f"- Infinite fitness tuples: {counts['invalid']}\n")
        f.write(f"- Missing or malformed fitness: {counts['unscored'] + counts['malformed']}\n")
        f.write(f"  - Unscored entities: {counts['unscored']}\n")
        f.write(f"  - Malformed fitness: {counts['malformed']}\n")
        f.write(f"- Pareto front size: {len(front_sorted)}\n\n")

        for heading, rows in (
            (f"Top 10 Individuals by {objective_text}", ordered[:10]),
            ("Pareto Front Individuals", front_sorted),
        ):
            f.write(f"## {heading}\n\n")
            if not rows:
                f.write("No finite fitness rows found.\n")
            for i, row in enumerate(rows, start=1):
                f.write(
                    f"{i}. entity_id: `{row['entity_id']}`, "
                    f"job_id: `{row['job_id']}`, "
                    f"results_job: `{row['results_job']}`, "
                    f"status: `{row['status']}`, "
                    f"{labels[0]}: `{row['fitness_1']}`, "
                    f"{labels[1]}: `{row['fitness_2']}`\n"
                )
            f.write("\n")

        f.write("## Interpretation\n\n")
        f.write("- The top ten use the second objective to break ties on the first, then the entity ID.\n")
        f.write("- Pareto front individuals include every nondominated ID, including those with identical scores.\n")
        f.write("- Only finite-fitness entities are included in the Pareto analysis.\n")

    print(f"Wrote Pareto report to {output_file}")


if __name__ == "__main__":
    main()
