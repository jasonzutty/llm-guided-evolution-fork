"""Regression tests for cumulative fitness reports and their chart."""

import csv
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

from analysis.scripts.fitness_diversity_quantifier import summarize_generation


SCRIPTS = Path(__file__).resolve().parents[1] / "analysis" / "scripts"


def test_active_fitness_wins_over_history_and_tied_ids_are_stable(tmp_path):
    active = {
        "z": (3, 5), "a": (3, 5), "failed": (float("inf"), 2), "pending": None,
        "partial": (3,), "extra": (1, 1, 1), "nan": (1, float("nan")),
    }
    checkpoint = {
        "GLOBAL_DATA": {key: {"fitness": pair} for key, pair in active.items()},
        "GLOBAL_DATA_HIST": {"pending": {"fitness": (0, 0)}, "older": {"fitness": (2, 6)}},
    }
    folder = tmp_path / "global_data"
    folder.mkdir()
    source = folder / "global_gen_1.pkl"
    source.write_bytes(pickle.dumps(checkpoint))
    report = tmp_path / "front.md"
    flags = ["--include-hist", "--problem", "titanic"]
    subprocess.run([sys.executable, SCRIPTS / "global_data_fitness_report.py",
                    "--input", source, "--output", report, *flags], check=True)
    text = report.read_text()
    assert "False positives (min)" in text and "False negatives (min)" in text
    front = text.split("## Pareto Front Individuals")[1]
    assert [row.split("`")[0] for row in front.split("entity_id: `")[1:]] == ["older", "a", "z"]
    assert "Unscored entities: 1" in text and "Malformed fitness: 3" in text

    subprocess.run([sys.executable, SCRIPTS / "fitness_diversity_quantifier.py", tmp_path, *flags], check=True)
    with (tmp_path / "fitness_diversity_summary.csv").open() as stream:
        row = next(csv.DictReader(stream))
    assert [row[key + "_entries"] for key in ("total", "valid", "invalid", "unscored", "malformed")] == [
        "8", "3", "1", "1", "3"
    ]
    assert row["objective_1"] == "False positives" and row["direction_1"] == "min"
    assert row["pareto_front_area"] == row["dominated_pareto_area"] == ""


def test_only_normalized_cifar_fitness_has_area(tmp_path):
    data = {"GLOBAL_DATA": {key: {"fitness": pair}
                            for key, pair in enumerate([(0.3, 1), (0.5, 3), (0.8, 6)])}}
    args = (1, tmp_path / "global_gen_1.pkl", data, False)
    assert summarize_generation(*args, directions=("max", "min")).dominated_pareto_area is None
    summary = summarize_generation(*args, problem="cifar10")
    # Reference cost 6. The two cheaper points contribute 0.3 * 5 + 0.2 * 3.
    assert summary.dominated_pareto_area == pytest.approx(2.1)
    data["GLOBAL_DATA"][1]["fitness"] = (1.1, 3)
    assert summarize_generation(*args, problem="cifar10").pareto_front_area is None


def test_empty_pareto_card_has_a_relative_chart(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    source = tmp_path / "global_gen_1.pkl"
    source.write_bytes(pickle.dumps({"GLOBAL_DATA": {}}))
    report = tmp_path / "report.md"
    out = tmp_path / "reports"
    subprocess.run([sys.executable, SCRIPTS / "global_data_fitness_report.py",
                    "--input", source, "--output", report, "--problem", "cifar10"], check=True)
    subprocess.run([sys.executable, SCRIPTS / "pareto_summary_card.py",
                    "--input", report, "--output-dir", out], check=True)
    text = (out / "pareto_kpi_summary.md").read_text()
    assert "| Pareto front size | 0 |" in text
    assert "![Pareto KPI Summary](pareto_kpi_graphs/pareto_kpi_bar.png)" in text
    assert (out / "pareto_kpi_graphs/pareto_kpi_bar.png").read_bytes().startswith(b"\x89PNG")
