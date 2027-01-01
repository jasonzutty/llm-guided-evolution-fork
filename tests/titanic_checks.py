"""Score trusted variants without touching shared training or result directories."""

import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from sota.Titanic.eval import candidate_id

ROOT = Path(__file__).resolve().parents[1]
EVALUATOR = ROOT / "sota" / "Titanic" / "eval.py"


def evaluate_variant(path, workdir):
    """Run in a fresh output directory so an older score can never satisfy a test."""
    gene_id = candidate_id(path.stem)
    if gene_id == "seed":
        raise ValueError("A benchmark must evaluate a variant")
    with TemporaryDirectory(dir=workdir) as directory:
        results = Path(directory) / "results"
        proc = subprocess.run(
            [sys.executable, str(EVALUATOR), "--model", path.stem,
             "--variant_dir", str(path.resolve().parent), "--results_dir", str(results),
             "--save_dir", str(Path(directory) / "trained")],
            cwd=ROOT, capture_output=True, text=True, check=True, timeout=10000,
        )
        assert "job done" in proc.stdout.lower(), proc.stdout[-500:]
        score = results / f"{gene_id}_results.csv"
        assert score.is_file(), f"Missing fresh score for {gene_id}"
        with score.open(newline="") as stream:
            header, row = csv.reader(stream)
        assert header == ["fp_count", "fn_count"], header
        fp, fn = map(int, row)
        # The competition dataset has 891 rows, with 179 in validation.
        assert fp >= 0 and fn >= 0 and fp + fn <= 179, (fp, fn)
        return fp, fn
