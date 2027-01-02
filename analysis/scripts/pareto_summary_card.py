"""Generate a Markdown card and a PNG from a global Pareto report."""

import argparse
from pathlib import Path
import re
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parents[1] / "results" / "analysis"


def read_text(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Could not find input Pareto report: {path}")
    return path.read_text(errors="ignore")


def extract_int_metric(text: str, label: str) -> int:
    """
    Extracts Markdown lines like:
        - Total entities: 93
    """
    pattern = rf"[-*]\s*{re.escape(label)}\s*:\s*(\d+)"
    match = re.search(pattern, text, re.IGNORECASE)

    if not match:
        raise ValueError(f"Could not find metric '{label}' in Pareto report.")

    return int(match.group(1))


def extract_pareto_metrics(text: str) -> dict:
    """Read summary counts, including separate unscored and malformed totals when available.

    Parameters
    ----------
    text : str
        Markdown produced by the global fitness report.

    Returns
    -------
    dict
        Counts by label. Older reports only include a combined missing count.

    Raises
    ------
    ValueError
        If a required count is missing.
    """
    metrics = {
        "Total entities": extract_int_metric(text, "Total entities"),
        "Completed entities": extract_int_metric(text, "Completed entities"),
        "Finite fitness tuples": extract_int_metric(text, "Finite fitness tuples"),
        "Infinite fitness tuples": extract_int_metric(text, "Infinite fitness tuples"),
        "Missing or malformed fitness": extract_int_metric(text, "Missing or malformed fitness"),
        "Pareto front size": extract_int_metric(text, "Pareto front size"),
    }
    if "Unscored entities" in text:
        for label in ("Unscored entities", "Malformed fitness"):
            metrics[label] = extract_int_metric(text, label)
    return metrics


def safe_percent(part: int, whole: int) -> float:
    if whole == 0:
        return 0.0
    return (part / whole) * 100.0


def build_interpretation(metrics: dict) -> list[str]:
    """Describe the fractions of checkpoint IDs scored and on the front.

    Parameters
    ----------
    metrics : dict
        Counts from the global Pareto report.

    Returns
    -------
    list of str
        Markdown bullets using the cumulative ID count as the denominator.
    """
    total = metrics["Total entities"]
    completed = metrics["Completed entities"]
    finite = metrics["Finite fitness tuples"]
    pareto = metrics["Pareto front size"]

    completed_rate = safe_percent(completed, total)
    finite_rate = safe_percent(finite, total)
    pareto_total_rate = safe_percent(pareto, total)
    pareto_finite_rate = safe_percent(pareto, finite)

    lines = [
        f"- {completed_rate:.1f}% of all entities reached completed status.",
        f"- {finite_rate:.1f}% of all entities had finite fitness values and were usable for Pareto analysis.",
        f"- {pareto_total_rate:.1f}% of all entities were non-dominated Pareto-front solutions.",
        f"- Among finite-fitness entities, {pareto_finite_rate:.1f}% were on the Pareto front.",
    ]

    return lines


def make_pareto_kpi_graph(metrics: dict, output_path: Path) -> None:
    """Save a bar chart of cumulative checkpoint counts.

    Parameters
    ----------
    metrics : dict
        Counts from the global Pareto report.
    output_path : Path
        Output PNG to create or replace, creating parent directories as needed.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    labels = [
        "Total entities",
        "Finite fitness",
        "Pareto front",
    ]

    values = [
        metrics["Total entities"],
        metrics["Finite fitness tuples"],
        metrics["Pareto front size"],
    ]

    plt.figure(figsize=(8, 5))
    plt.bar(labels, values)
    plt.title("Pareto front across the global checkpoint")
    plt.ylabel("Cumulative entity count")

    for index, value in enumerate(values):
        plt.text(index, value, str(value), ha="center", va="bottom")

    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def write_markdown_report(metrics: dict, graph_path: Path, output_path: Path) -> None:
    """Write checkpoint counts with a relative link to the generated plot.

    Parameters
    ----------
    metrics : dict
        Counts from the global Pareto report.
    graph_path : Path
        PNG within the directory containing the summary.
    output_path : Path
        Markdown file to create or overwrite. Creates missing parent directories.

    Raises
    ------
    ValueError
        If the graph is outside the report directory.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total = metrics["Total entities"]
    finite = metrics["Finite fitness tuples"]
    pareto = metrics["Pareto front size"]

    finite_rate = safe_percent(finite, total)
    pareto_total_rate = safe_percent(pareto, total)
    pareto_finite_rate = safe_percent(pareto, finite)

    graph_relative_path = graph_path.relative_to(output_path.parent).as_posix()

    with output_path.open("w") as f:
        f.write("# Pareto KPI Summary\n\n")
        f.write("Counts cover cumulative IDs in the global Pareto report. "
                "The saved population can be smaller.\n\n")

        f.write("## KPI Card\n\n")
        f.write("| Metric | Value |\n")
        f.write("|---|---:|\n")
        f.write(f"| Total entities | {metrics['Total entities']} |\n")
        f.write(f"| Completed entities | {metrics['Completed entities']} |\n")
        f.write(f"| Finite fitness entities | {metrics['Finite fitness tuples']} |\n")
        f.write(f"| Infinite fitness entities | {metrics['Infinite fitness tuples']} |\n")
        if "Unscored entities" in metrics:
            f.write(f"| Unscored entities | {metrics['Unscored entities']} |\n")
            f.write(f"| Malformed fitness | {metrics['Malformed fitness']} |\n")
        else:
            f.write(f"| Missing or malformed fitness | {metrics['Missing or malformed fitness']} |\n")
        f.write(f"| Pareto front size | {metrics['Pareto front size']} |\n")
        f.write(f"| Finite fitness rate | {finite_rate:.1f}% |\n")
        f.write(f"| Pareto front as % of total entities | {pareto_total_rate:.1f}% |\n")
        f.write(f"| Pareto front as % of finite entities | {pareto_finite_rate:.1f}% |\n\n")

        f.write("## Visualization\n\n")
        f.write(f"![Pareto KPI Summary]({graph_relative_path})\n\n")

        f.write("## Interpretation\n\n")
        for line in build_interpretation(metrics):
            f.write(line + "\n")

        f.write("- The front counts every nondominated ID, including separate IDs with identical scores.\n")


def main():
    """Read the requested Pareto report and write its summary and chart."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Global Pareto report, by default in the output directory.")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR, help="Directory for the summary and PNG.")
    args = parser.parse_args()
    report = args.input or args.output_dir / "global_data_pareto_report.md"
    graph = args.output_dir / "pareto_kpi_graphs" / "pareto_kpi_bar.png"
    output = args.output_dir / "pareto_kpi_summary.md"
    metrics = extract_pareto_metrics(read_text(report))
    make_pareto_kpi_graph(metrics, graph)
    write_markdown_report(metrics, graph, output)
    print(f"Wrote {output} and {graph}")


if __name__ == "__main__":
    main()
