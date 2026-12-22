import os

import pytest


@pytest.mark.slurm
@pytest.mark.live
def test_individual():
    from src import run_improved

    individual = run_improved.toolbox.individual(llm_model=run_improved.DEFAULT_LLM_MODEL)
    assert os.path.exists(os.path.join(run_improved.OUTPUT_DIR, str(run_improved.GENERATION), f'{individual[0]}.sh'))
