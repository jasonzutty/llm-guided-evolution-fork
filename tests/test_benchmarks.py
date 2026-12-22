"""Live comparisons against frozen scores. Pipeline failures fail the test.

A worse score still records a valid measurement. Use -s for the
per-objective counts and the difference in total errors.
"""
import ast
import csv
from pathlib import Path
import subprocess
import sys

import pytest

from tests.titanic_checks import ROOT, evaluate_variant

pytestmark = [pytest.mark.live, pytest.mark.evaluation]
FIXTURES = ROOT / "tests" / "fixtures"
PARENTS = FIXTURES / "individuals"


def _baselines(filename):
    with (FIXTURES / filename).open(newline="") as stream:
        return list(csv.DictReader(stream))


def _check_syntax(filepath):
    """Check if file is valid Python with Model(fit, predict)."""
    try:
        with open(filepath) as f:
            tree = ast.parse(f.read())
    except SyntaxError:
        return False, 'invalid Python'

    classes = [n for n in ast.walk(tree)
               if isinstance(n, ast.ClassDef) and n.name == 'Model']
    if not classes:
        return False, 'no Model class'

    methods = {n.name for n in ast.walk(classes[0])
               if isinstance(n, ast.FunctionDef)}
    missing = []
    if 'fit' not in methods:
        missing.append('fit()')
    if 'predict' not in methods:
        missing.append('predict()')
    if missing:
        return False, f"missing {', '.join(missing)}"

    return True, 'valid'


def _benchmark(command, child, baseline, workdir):
    proc = subprocess.run([sys.executable, *command], cwd=ROOT, capture_output=True,
                          text=True, timeout=10000)
    assert proc.returncode == 0, proc.stderr[-1000:]
    assert child.is_file(), f"Missing output {child.name}"
    valid, detail = _check_syntax(child)
    print(f"{child.stem} SYNTAX: baseline={baseline['valid_syntax']} new={detail}")
    assert valid, detail
    fp, fn = evaluate_variant(child, workdir)
    if baseline["FP"] == "ERR":
        print(f"{child.stem} EVAL: baseline failed, new FP={fp}, FN={fn}")
    else:
        old_fp, old_fn = float(baseline["FP"]), float(baseline["FN"])
        delta = fp + fn - old_fp - old_fn
        print(f"{child.stem} EVAL: baseline=({old_fp},{old_fn}) new=({fp},{fn}) "
              f"change in FP+FN={delta:+g}")
    return fp, fn


@pytest.mark.parametrize("baseline", _baselines("mutated_baselines.csv"),
                         ids=lambda row: row["input_model"])
def test_mutation_benchmark(baseline, tmp_path):
    parent = PARENTS / (baseline["input_model"] + ".py")
    child = tmp_path / f"model_mutated_{parent.stem.removeprefix('model_')}.py"
    prompt = ROOT / "tests" / "operators" / "test_prompt_1.txt"
    _benchmark(["src/llm_mutation.py", parent, child, prompt,
                "--top_p", "0.1", "--temperature", "0.17",
                "--apply_quality_control", "False"], child, baseline, tmp_path)


@pytest.mark.parametrize("baseline", _baselines("crossover_baselines.csv"),
                         ids=lambda row: f"{row['gene_id_x']}_{row['gene_id_y']}")
def test_crossover_benchmark(baseline, tmp_path):
    x, y = baseline["gene_id_x"], baseline["gene_id_y"]
    child = tmp_path / f"model_crossed_{x}_{y}.py"
    _benchmark(["src/llm_crossover.py", PARENTS / f"model_{x}.py",
                PARENTS / f"model_{y}.py", child], child, baseline, tmp_path)
