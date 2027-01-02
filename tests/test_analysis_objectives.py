"""Check the analysis CLIs against small, hand-computed objective pairs."""

import csv
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "analysis" / "scripts"


def run_script(name, *args):
    subprocess.run([sys.executable, SCRIPTS / name, *args], check=True)


@pytest.fixture
def checkpoint(tmp_path):
    # A and B trade off under min/min. With max/min, only B is nondominated.
    pairs = {"a": (0.6, 3), "b": (0.8, 1), "c": (0.8, 2),
             "failed": (float("inf"), float("inf")), "partial": (0.9, None)}
    state = {key: {"fitness": score} for key, score in pairs.items()}
    path = tmp_path / "global_data" / "global_gen_1.pkl"
    path.parent.mkdir()
    path.write_bytes(pickle.dumps({"GLOBAL_DATA": state, "GLOBAL_DATA_HIST": state}))
    return path


@pytest.mark.parametrize("direction, expected", [("min", ["a", "b"]), ("max", ["b"])])
def test_reports_use_pareto_directions(tmp_path, checkpoint, direction, expected):
    flags = ["--directions", direction, "min"]
    runs = tmp_path / "run_metrics.csv"
    summary = tmp_path / "entity_metrics_summary.csv"
    entities = tmp_path / "entities.md"
    global_report = tmp_path / "global.md"
    run_script("extract_metrics.py", "--input", checkpoint.parent, "--output", runs)
    run_script("entity_metrics_summary.py", "--input", runs, "--output", summary,
               "--report-output", entities, *flags)
    run_script("global_data_fitness_report.py", "--input", checkpoint, "--output", global_report, *flags)
    assert entities.read_text().split("entity_id: `")[1].startswith(expected[0] + "`")
    assert "entity_id: `partial`" not in entities.read_text()
    front = global_report.read_text().split("## Pareto Front Individuals")[1]
    assert [row.split("`")[0] for row in front.split("entity_id: `")[1:]] == expected
    assert "Infinite fitness tuples: 1" in global_report.read_text()
    assert "Missing or malformed fitness: 1" in global_report.read_text()


@pytest.mark.parametrize("direction, expected", [("min", ["a", "b", "c"]), ("max", ["b", "c", "a"])])
def test_dashboard_counts_and_leaderboard(tmp_path, checkpoint, direction, expected):
    pytest.importorskip("pandas")
    runs = tmp_path / "run_metrics.csv"
    summary = tmp_path / "entity_metrics_summary.csv"
    leaders = tmp_path / "top_10_leaderboard.csv"
    dashboard = tmp_path / "dashboard.html"
    run_script("extract_metrics.py", "--input", checkpoint.parent, "--output", runs)
    run_script("entity_metrics_summary.py", "--input", runs, "--output", summary,
               "--report-output", tmp_path / "report.md", "--directions", direction, "min")
    run_script("generate_leaderboard.py", "--input", summary, "--output", leaders,
               "--directions", direction, "min")
    with leaders.open() as stream:
        assert [row["entity_id"] for row in csv.DictReader(stream)] == expected
    run_script("build_static_dashboard.py", "--input-dir", tmp_path, "--output", dashboard)
    html = dashboard.read_text()
    for label, value in [("Finite Fitness", 3), ("Infinite Fitness", 1)]:
        assert html.split(f">{label}</div>")[1].split('class="metric-value">')[1].startswith(f"{value}</div>")


def test_diversity_counts_distinct_ids_and_omits_accuracy_area_for_counts(tmp_path, checkpoint):
    run_script("fitness_diversity_quantifier.py", tmp_path, "--include-hist", "--directions", "min", "min")
    with (tmp_path / "fitness_diversity_summary.csv").open() as stream:
        row = next(csv.DictReader(stream))
    assert (row["total_entries"], row["valid_entries"]) == ("5", "3")
    assert row["pareto_front_area"] == row["dominated_pareto_area"] == ""


def test_no_flag_pareto_keeps_max_min_and_identical_ids(tmp_path, checkpoint):
    data = pickle.loads(checkpoint.read_bytes())
    data["GLOBAL_DATA"]["tied"] = {"fitness": (0.8, 1)}
    checkpoint.write_bytes(pickle.dumps(data))
    report = tmp_path / "ties.md"
    run_script("global_data_fitness_report.py", "--input", checkpoint, "--output", report)
    front = report.read_text().split("## Pareto Front Individuals")[1]
    assert [row.split("`")[0] for row in front.split("entity_id: `")[1:]] == ["b", "tied"]


def test_latest_snapshot_does_not_inherit_scores_or_rank_history_by_default(tmp_path):
    older = {"a": {"fitness": (0, 0)}, "only_old": {"fitness": (1, 1)}}
    active = {"a": {"fitness": None}, "b": {"fitness": (8, 2)},
              "z": {"fitness": (8, 2)}, "c": {"fitness": (8, 1)}}
    latest = {"GLOBAL_DATA": active, "GLOBAL_DATA_HIST": older,
              "GLOBAL_DATA_ANCESTRY": {"model": {"GENES": ["model"]}}}
    (tmp_path / "global_gen_9.pkl").write_bytes(pickle.dumps({"GLOBAL_DATA": older}))
    (tmp_path / "global_gen_10.pkl").write_bytes(pickle.dumps(latest))
    for include_history in (False, True):
        metrics = tmp_path / "metrics.csv"
        summary = tmp_path / "summary.csv"
        leaders = tmp_path / "top.csv"
        flags = ["--include-hist"] if include_history else []
        run_script("extract_metrics.py", "--input", tmp_path, "--output", metrics, *flags)
        run_script("entity_metrics_summary.py", "--input", metrics, "--output", summary,
                   "--report-output", tmp_path / "report.md", "--problem", "titanic")
        run_script("generate_leaderboard.py", "--input", summary, "--output", leaders)
        with summary.open() as stream:
            by_id = {row["entity_id"]: row for row in csv.DictReader(stream)}
        assert by_id["a"]["fitness_state"] == "unscored"
        assert by_id["model"]["entity_source"] == "ancestry"
        assert by_id["b"]["objective_1"] == "False positives"
        assert by_id["b"]["direction_1"] == "min"
        if include_history:
            assert by_id["only_old"]["entity_source"] == "history"
        else:
            assert "only_old" not in by_id
        with leaders.open() as stream:
            top = [row["entity_id"] for row in csv.DictReader(stream)]
        assert top == (["only_old"] if include_history else []) + ["c", "b", "z"]


def test_counts_are_disjoint_in_quality_chart(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    from analysis.scripts.plot_fitness_quality import generate_fitness_quality_chart
    from matplotlib.axes import Axes

    csv_path = tmp_path / "entities.csv"
    csv_path.write_text("fitness_1,fitness_2,entity_source\n"
                        "1,2,active\n-inf,inf,active\n,3,active\n,,active\n,,ancestry\n")
    counts = {}
    barh = Axes.barh

    def capture(self, y, width, **kwargs):
        counts.update(zip(y, width))
        return barh(self, y, width, **kwargs)

    monkeypatch.setattr(Axes, "barh", capture)
    generate_fitness_quality_chart(csv_path, tmp_path / "quality.png")
    assert counts == {"Finite": 1, "Infinite": 1, "Unscored": 1, "Malformed": 1, "Ancestry only": 1}
    assert (tmp_path / "quality.png").stat().st_size > 0


def test_rerun_drops_only_optional_generated_files(tmp_path):
    from analysis.scripts.run_analysis import _clear_optional_reports

    stale = [tmp_path / "controller_activity_summary.png", tmp_path / "global_data_pareto_report.md",
             tmp_path / "generation_timeline_graphs/generation_duration_proxy.png"]
    keep = tmp_path / "notes.md"
    for path in [*stale, keep]:
        path.parent.mkdir(exist_ok=True)
        path.write_text("old")
    _clear_optional_reports(tmp_path)
    assert not any(path.exists() for path in stale)
    assert keep.read_text() == "old"
