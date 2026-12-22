"""Exercise both real operators with deterministic replies at the inference boundary."""

import ast
from unittest.mock import Mock

import pytest

from src import llm_crossover, llm_mutation, llm_utils


@pytest.fixture
def generate(monkeypatch):
    generator = Mock(return_value="```python\nvalue = 3\n```")
    monkeypatch.setattr(llm_utils, "get_llm_code_generator", lambda model: (generator, None))
    return generator


def test_mutation_replaces_only_option(tmp_path, generate):
    parent = tmp_path / "model.py"
    parent.write_text("PREFIX = True\n# --OPTION--\nvalue = 1\n")
    template = tmp_path / "prompt.txt"
    template.write_text('Preserve {"key": 1} and change {}')
    child = tmp_path / "new" / "model_mutated_probe.py"
    llm_mutation.augment_network(parent, child, template, top_p=0.2, temperature=0.3)
    generate.assert_called_once_with('Preserve {"key": 1} and change value = 1',
                                     top_p=0.2, temperature=0.3)
    assert child.read_text() == "PREFIX = True\n# --OPTION--\nvalue = 3\n"
    assert "value = 1" in parent.read_text()


def test_missing_template_slot_fails_before_inference(tmp_path, generate):
    parent = tmp_path / "model.py"
    parent.write_text("# --OPTION--\nvalue = 1\n")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("No replacement marker")
    with pytest.raises(ValueError, match="placeholder"):
        llm_mutation.augment_network(parent, tmp_path / "out.py", prompt)
    generate.assert_not_called()


@pytest.mark.parametrize("index", [0, 1])
def test_crossover_replaces_the_prompted_option(tmp_path, index, generate, monkeypatch):
    x, y = tmp_path / "x.py", tmp_path / "y.py"
    prefix = "PREFIX = 'x'\n"
    note = "# -- NOTE --\n# preserve this note\n# -- NOTE --\n"
    options = ["\nkeep = 42\n"] * 2
    options[index] = "\n" + note + "value = 1\n"
    x.write_text("# --OPTION--".join([prefix, *options]))
    y.write_text(x.read_text().replace("'x'", "'y'").replace("value = 1", "value = 2"))
    child = tmp_path / "model_crossed_x_y.py"
    spy = Mock(wraps=llm_utils.generate_augmented_code)
    monkeypatch.setattr(llm_utils, "generate_augmented_code", spy)
    llm_crossover.augment_network(x, y, child)
    generate.assert_called_once()
    prompt = generate.call_args.args[0]
    assert "value = 1" in prompt and "value = 2" in prompt
    assert spy.call_args.args[1] == index
    header, *segments = llm_utils.split_file(child)
    assert header == prefix
    assert segments[1 - index] == options[1 - index]
    assert segments[index] == "\n" + note + "value = 3\n"
    ast.parse(child.read_text())


def test_crossover_requires_two_editable_parents(tmp_path, generate):
    x, y = tmp_path / "x.py", tmp_path / "y.py"
    x.write_text("fixed = 1\n")
    y.write_text("# --OPTION--\nvalue = 2\n")
    with pytest.raises(ValueError, match="OPTION"):
        llm_crossover.augment_network(x, y, tmp_path / "out.py")
    generate.assert_not_called()


def test_crossover_copies_only_marked_history(tmp_path):
    child = tmp_path / "child.py"
    llm_crossover.write_augmented_code(
        child, ["PREFIX = 1\n", "\nvalue = 2\n"],
        ["# previous change\n# --PROMPT LOG--\nPREFIX = 99\n"],
    )
    assert "# previous change" in child.read_text()
    assert "PREFIX = 99" not in child.read_text()
    assert child.read_text().endswith("PREFIX = 1\n# --OPTION--\nvalue = 2\n")
