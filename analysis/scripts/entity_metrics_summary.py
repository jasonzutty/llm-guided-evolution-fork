# entity_metrics_summary.py
# Read-only analysis script that converts extracted metric rows into a clean
# per-entity summary table and a readable Markdown report, mainly for
# pickle-derived experiment-state data.

from pathlib import Path
import argparse
import csv
from collections import Counter

if __package__:
    from .objectives import add_objective_arguments, csv_fitness_state, fitness_counts, latest_global, rank_key, resolve_objectives
else:
    from objectives import add_objective_arguments, csv_fitness_state, fitness_counts, latest_global, rank_key, resolve_objectives


def read_csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def normalize(value: str) -> str:
    return (value or "").strip()


def build_entities(rows: list[dict]) -> list[dict]:
    """Summarize the latest cumulative snapshot without mixing generations.

    Parameters
    ----------
    rows : list of dict
        Long-form metrics from one run, in any checkpoint order.

    Returns
    -------
    list of dict
        Records sorted by ID. Only the highest numbered global checkpoint
        contributes entities, even if older generations have additional IDs.
        Unnumbered input is supported for a single uploaded checkpoint.
    """
    latest = latest_global({row["source_file"] for row in rows})
    records = {}
    for row in rows:
        if latest and Path(row["source_file"]) != latest:
            continue
        key = normalize(row.get("entity_id"))
        if not key:
            continue
        source = row["source_file"]
        entity = records.setdefault(key, {
            "source_file": source, "entity_id": key, "mutations": Counter(),
        })
        name = row["metric_name"]
        value = row["metric_value"]
        if row["job_id"]:
            entity["job_id"] = row["job_id"]
        if name == "mutate_type":
            entity["mutations"][value] += 1
        elif name in {"entity_source", "fitness_state", "entity_status", "results_job",
                      "sub_flag", "start_time", "fitness_1", "fitness_2"}:
            entity[name] = value

    for entity in records.values():
        entity.setdefault("entity_source", "active")
        mutations = entity.pop("mutations")
        top = mutations.most_common(1)
        entity["most_common_mutate_type"], entity["mutate_type_count"] = top[0] if top else ("", 0)
        entity["fitness_state"] = csv_fitness_state(entity)
    return [records[key] for key in sorted(records)]


def write_csv_output(path: Path, rows: list[dict], labels, directions) -> None:
    """Write entity records with the objective definitions used for ranking.

    Parameters
    ----------
    path : Path
        Destination CSV. Its parent directories are created if needed.
    rows : list of dict
        One record per ID.
    labels : sequence of str
        Names for the two fitness columns.
    directions : sequence of str
        Optimization direction for each objective.
    """
    fieldnames = [
        "source_file",
        "entity_id",
        "job_id",
        "entity_status",
        "results_job",
        "sub_flag",
        "start_time",
        "fitness_1",
        "fitness_2",
        "mutate_type_count",
        "most_common_mutate_type",
        "entity_source",
        "fitness_state",
        "objective_1",
        "objective_2",
        "direction_1",
        "direction_2",
    ]

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "objective_1": labels[0], "objective_2": labels[1],
                             "direction_1": directions[0], "direction_2": directions[1]})


def write_markdown_report(path: Path, rows: list[dict], labels, directions) -> None:
    """Write an entity report ranked by complete finite pairs.

    Parameters
    ----------
    path : Path
        Markdown destination.
    rows : list of dict
        One summary row per entity.
    labels : sequence of str
        Names for the two fitness columns.
    directions : sequence of str
        Optimization direction for each objective.
    """
    total_entities = len(rows)
    completed_entities = sum(1 for r in rows if normalize(r.get("entity_status", "")) == "completed")
    missing_status_entities = sum(1 for r in rows if normalize(r.get("entity_status", "")) == "")
    counts = fitness_counts(rows)

    mutate_counter = Counter(
        normalize(r.get("most_common_mutate_type", ""))
        for r in rows
        if normalize(r.get("most_common_mutate_type", ""))
    )

    top_finite = [r for r in rows if r["fitness_state"] == "finite"]
    top_finite.sort(key=lambda r: rank_key((r["fitness_1"], r["fitness_2"]), r["entity_id"], directions))

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.write("# Entity Metrics Report\n\n")
        f.write("Counts cover cumulative IDs from the latest checkpoint, including ancestors.\n\n")

        f.write("## Overall Summary\n\n")
        f.write(f"- Total entities reviewed: {total_entities}\n")
        f.write(f"- Completed entities: {completed_entities}\n")
        f.write(f"- Entities with missing status: {missing_status_entities}\n")
        f.write(f"- Entities with finite fitness pairs: {len(top_finite)}\n")
        f.write(f"- Entities with infinite fitness values: {counts['invalid']}\n")
        f.write(f"- Unscored: {counts['unscored']}\n- Malformed: {counts['malformed']}\n")
        f.write(f"- Ancestry only: {counts['ancestry']}\n\n")

        ancestry_ids = [r["entity_id"] for r in rows if r["entity_source"] == "ancestry"]
        if ancestry_ids:
            f.write("Ancestry-only IDs (including seed references): " + ", ".join(ancestry_ids) + "\n\n")
        f.write("## Mutation Type Summary\n\n")
        if mutate_counter:
            for mutate_type, count in mutate_counter.most_common():
                f.write(f"- {mutate_type}: {count}\n")
        else:
            f.write("- No mutation types found.\n")
        f.write("\n")

        f.write(f"## Top Entities by {labels[0]} ({directions[0]}), then {labels[1]} ({directions[1]})\n\n")
        if top_finite:
            for row in top_finite[:10]:
                f.write(
                    f"- entity_id: `{normalize(row.get('entity_id', ''))}`, "
                    f"job_id: `{normalize(row.get('job_id', ''))}`, "
                    f"status: `{normalize(row.get('entity_status', ''))}`, "
                    f"fitness_1: `{normalize(row.get('fitness_1', ''))}`, "
                    f"fitness_2: `{normalize(row.get('fitness_2', ''))}`, "
                    f"results_job: `{normalize(row.get('results_job', ''))}`\n"
                )
        else:
            f.write("- No finite fitness values found.\n")


def main():
    parser = argparse.ArgumentParser(description="Build an entity-level summary and Markdown report from run_metrics.csv")
    parser.add_argument("--input", default="analysis/results/analysis/run_metrics.csv")
    parser.add_argument("--output", default="analysis/results/analysis/entity_metrics_summary.csv")
    parser.add_argument("--report-output", default="analysis/results/analysis/entity_metrics_report.md")
    add_objective_arguments(parser)
    args = parser.parse_args()
    labels, directions = resolve_objectives(args.problem, args.directions)

    input_file = Path(args.input)
    output_file = Path(args.output)
    report_output = Path(args.report_output)

    rows = read_csv_rows(input_file)
    entity_rows = build_entities(rows)

    write_csv_output(output_file, entity_rows, labels, directions)
    write_markdown_report(report_output, entity_rows, labels, directions)

    print(f"Wrote {len(entity_rows)} rows to {output_file}")
    print(f"Wrote entity report to {report_output}")


if __name__ == "__main__":
    main()
