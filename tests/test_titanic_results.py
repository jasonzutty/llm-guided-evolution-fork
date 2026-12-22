"""Exercise the benchmark and evaluator boundaries without data or training."""

from pathlib import Path
import subprocess

import pytest

from sota.Titanic import eval as evaluator
from tests import test_benchmarks as benchmarks
from tests.titanic_checks import evaluate_variant


@pytest.mark.parametrize("name", ["mutated_probe", "model_", "model_seed", "model_SEED", "model_a/b"])
def test_invalid_variant_cannot_overwrite_seed(tmp_path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    seed = tmp_path / "results" / "seed_results.csv"
    seed.parent.mkdir()
    seed.write_bytes(b"original")
    with pytest.raises(ValueError, match="non-seed"):
        evaluator.main(["--model", name])
    assert seed.read_bytes() == b"original"


def test_only_bare_seed_uses_seed_id():
    assert evaluator.candidate_id("model") == "seed"
    assert evaluator.candidate_id("model_a_model_b") == "a_model_b"


def test_benchmarks_read_only_their_own_fresh_scores(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    results = tmp_path / "results"
    results.mkdir()
    seed = results / "seed_results.csv"
    seed.write_bytes(b"fp_count,fn_count\n17,21")
    expected = {"model_mutated_probe": (2, 3), "model_crossed_probe_other": (5, 7)}
    for module in expected:
        (results / f"{module.removeprefix('model_')}_results.csv").write_text("fp_count,fn_count\n99,80")

    # Run the actual benchmark commands and evaluator argument parsing. Replace
    # only the process boundary, model generation and training in this check.
    def run(command, **kwargs):
        if command[1] == "src/llm_mutation.py":
            output = Path(command[3])
        elif command[1] == "src/llm_crossover.py":
            output = Path(command[4])
        else:
            assert Path(command[1]).name == "eval.py"
            evaluator.main(command[2:])
            return subprocess.CompletedProcess(command, 0, stdout="job done")
        output.write_text("class Model:\n    def fit(self, x, y): pass\n    def predict(self, x): pass\n")
        return subprocess.CompletedProcess(command, 0)

    def score(name, variant_dir, random_seed):
        assert (Path(variant_dir) / f"{name}.py").exists()
        return expected[name]

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(evaluator, "evaluate", score)
    baseline = {"valid_syntax": "PASS", "FP": "10", "FN": "20"}
    benchmarks.test_mutation_benchmark(dict(baseline, input_model="model_probe"), tmp_path)
    assert "new=(2,3)" in capsys.readouterr().out
    benchmarks.test_crossover_benchmark(dict(baseline, gene_id_x="probe", gene_id_y="other"), tmp_path)
    assert "new=(5,7)" in capsys.readouterr().out
    assert seed.read_bytes() == b"fp_count,fn_count\n17,21"


@pytest.mark.parametrize("contents", [None, "fn_count,fp_count\n2,3", "fp_count,fn_count\n1,179"])
def test_success_message_cannot_hide_missing_or_invalid_results(tmp_path, monkeypatch, contents):
    stale = tmp_path / "results" / "probe_results.csv"
    stale.parent.mkdir()
    stale.write_text("fp_count,fn_count\n1,2")
    child = tmp_path / "model_probe.py"
    child.touch()

    def run(command, **kwargs):
        folder = Path(command[command.index("--results_dir") + 1])
        if contents is not None:
            folder.mkdir()
            (folder / stale.name).write_text(contents)
        return subprocess.CompletedProcess(command, 0, stdout="job done")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(AssertionError):
        evaluate_variant(child, tmp_path)


@pytest.mark.evaluation
def test_synthetic_operator_scores(tmp_path, monkeypatch):
    """Run both operators and the real CLI with no dataset or trained weights."""
    import shutil
    from unittest.mock import Mock

    from src import llm_crossover, llm_mutation, llm_utils
    from tests import titanic_checks

    script = tmp_path / "eval.py"
    shutil.copy(titanic_checks.EVALUATOR, script)
    monkeypatch.setattr(titanic_checks, "EVALUATOR", script)
    data = tmp_path / "data"
    data.mkdir()
    (data / "processed_train.csv").write_text(
        "id,Survived\n" + "".join(f"{i},{i % 2}\n" for i in range(50))
    )
    scores = tmp_path / "results"
    scores.mkdir()
    seed = scores / "seed_results.csv"
    seed.write_bytes(b"original seed")
    for gene_id in ("mutated_probe", "crossed_probe_other"):
        (scores / f"{gene_id}_results.csv").write_text("fp_count,fn_count\n88,88")

    def program(value):
        return ("class Model:\n    def fit(self, X, y): pass\n"
                f"    def predict(self, X): return [{value}] * len(X)")

    x, y = tmp_path / "x.py", tmp_path / "y.py"
    x.write_text("# --OPTION--\n" + program(0))
    y.write_text("# --OPTION--\n" + program(1))
    template = tmp_path / "prompt.txt"
    template.write_text("Change {}")
    replies = Mock(side_effect=[f"```python\n{program(i)}\n```" for i in (1, 0)])
    monkeypatch.setattr(llm_utils, "get_llm_code_generator", lambda model: (replies, None))
    mutated = tmp_path / "model_mutated_probe.py"
    crossed = tmp_path / "model_crossed_probe_other.py"
    llm_mutation.augment_network(x, mutated, template)
    llm_crossover.augment_network(y, x, crossed)
    assert evaluate_variant(mutated, tmp_path) == (6, 0)
    assert evaluate_variant(crossed, tmp_path) == (0, 4)
    assert seed.read_bytes() == b"original seed"
