import ast
import subprocess
import sys

import pytest


@pytest.mark.live
def test_mutation(tmp_path):
    child = tmp_path / "network_output.py"
    subprocess.run(
        [sys.executable, "src/llm_mutation.py", "sota/ExquisiteNetV2/network.py",
         str(child), "tests/operators/test_prompt_1.txt", "--top_p", "0.1",
         "--temperature", "0.17", "--apply_quality_control", "False"],
        check=True, timeout=600,
    )
    ast.parse(child.read_text())
