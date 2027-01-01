"""Treat generated examples as data. Never import them during collection."""

import ast
import csv
from pathlib import Path


FIXTURES = Path(__file__).parent / "fixtures"


def inventory():
    expected = {"individuals/model_xXx061oJQctwH2mBMMPeIwd7sCk.py"}
    for group in ("mutated", "crossover"):
        with (FIXTURES / f"{group}_baselines.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                if "SyntaxError" not in row["valid_syntax"]:
                    continue
                if group == "mutated":
                    expected.add(f"mutated/{row['mutated_model']}.py")
                else:
                    expected.add(f"crossed/model_crossed_{row['gene_id_x']}_{row['gene_id_y']}.py")
    return expected


def test_generated_syntax_failures_match_recorded_negatives():
    invalid = set()
    for path in FIXTURES.rglob("*.py"):
        try:
            ast.parse(path.read_text())
        except SyntaxError:
            invalid.add(path.relative_to(FIXTURES).as_posix())
    assert invalid == inventory()
