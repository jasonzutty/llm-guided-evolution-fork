"""Exercise the runner with real DEAP individuals and no external jobs."""

from unittest.mock import Mock

import pytest

from src import run_improved as runner


@pytest.fixture(autouse=True)
def isolated_runner(monkeypatch):
    for name in ("GLOBAL_DATA", "GLOBAL_DATA_HIST", "LINKED_GENES"):
        monkeypatch.setattr(runner, name, {})
    monkeypatch.setattr(runner, "_generation_command", Mock(return_value="generate"))
    monkeypatch.setattr(runner, "wait_for_llm_server", Mock(return_value=True))
    monkeypatch.setattr(runner.jobs, "submit_generation", Mock(side_effect=lambda *_: dict(job_id=None, sub_flag=True)))
    monkeypatch.setattr(runner.jobs, "wait_for_generation", Mock(wraps=runner.jobs.wait_for_generation))
    monkeypatch.setattr(runner.jobs, "_poll", Mock(side_effect=AssertionError("unexpected scheduler poll")))
    monkeypatch.setattr(runner, "submit_run", Mock(side_effect=AssertionError("unexpected evaluation")))


def parent(gene_id="parent"):
    ind = runner.creator.Individual([gene_id])
    ind.fitness.values = (3, 7)
    runner.GLOBAL_DATA[gene_id] = dict(status="completed", sub_flag=True, fitness=(3, 7))
    return ind


@pytest.mark.parametrize("delayed", [False, True])
def test_only_changed_clone_is_scored(monkeypatch, delayed, tmp_path):
    monkeypatch.setattr(runner, "DELAYED_CHECK", delayed)
    original = parent()
    unchanged, child = (runner.toolbox.clone(original) for _ in range(2))
    runner.toolbox.mutate(child, llm_model="llama3")
    runner.delayed_mutate_check([child, unchanged])
    assert child[0] != original[0]
    assert not child.fitness.valid
    assert unchanged.fitness.values == (3, 7)
    assert runner.GLOBAL_DATA["parent"]["fitness"] == (3, 7)

    def score(gene_id):
        runner.GLOBAL_DATA[gene_id].update(status="completed", fitness=(1, 5))

    evaluate = Mock(side_effect=score)
    monkeypatch.setattr(runner, "check4model2run", evaluate)
    population = [unchanged, child]
    runner.check_and_update_fitness(population)
    runner.check_and_update_fitness(population)
    evaluate.assert_called_once_with(child[0])
    assert [ind.fitness.values for ind in population] == [(3, 7), (1, 5)]

    runner.save_checkpoint(1, tmp_path, tmp_path, {"population": population})
    saved, next_gen, data = runner.load_checkpoint(tmp_path, global_path=tmp_path)
    assert next_gen == 2
    assert data["GLOBAL_DATA"]["parent"]["fitness"] == (3, 7)
    runner.check_and_update_fitness(saved["population"])
    assert [ind.fitness.values for ind in saved["population"]] == [(3, 7), (1, 5)]
    evaluate.assert_called_once_with(child[0])


def test_valid_clone_without_active_job_keeps_its_score():
    unchanged = parent()
    runner.GLOBAL_DATA.clear()
    runner.check_and_update_fitness([unchanged])
    assert unchanged.fitness.values == (3, 7)
    assert "parent" not in runner.GLOBAL_DATA


@pytest.mark.parametrize("delayed", [False, True])
def test_crossover_resolves_each_parent_independently(monkeypatch, delayed):
    monkeypatch.setattr(runner, "DELAYED_CHECK", delayed)
    left, right = parent(), parent("other")
    right.fitness.values = runner.GLOBAL_DATA["other"]["fitness"] = (7, 3)
    runner.jobs.wait_for_generation.side_effect = [True, False]
    children = runner.toolbox.mate(left, right, llm_model="llama3")
    runner.delayed_mate_check(children)
    assert left[0] not in {"parent", "other"}
    assert not left.fitness.valid
    assert runner.GLOBAL_DATA["parent"]["fitness"] == (3, 7)
    runner.check_and_update_fitness([right])
    assert right[0] == "other"
    assert right.fitness.values == (7, 3)
    assert set(runner.GLOBAL_DATA) == {"parent", "other", left[0]}


@pytest.mark.parametrize("operation", ["mutation", "crossover"])
@pytest.mark.parametrize("failure", ["submission", "completion"])
def test_delayed_failure_recovers_history(monkeypatch, operation, failure):
    monkeypatch.setattr(runner, "DELAYED_CHECK", True)
    if failure == "submission":
        runner.jobs.submit_generation.side_effect = lambda *_: dict(job_id=None, sub_flag=False)
    else:
        runner.jobs.wait_for_generation.return_value = False
    first, second = parent(), parent("other")
    runner.GLOBAL_DATA_HIST.update(runner.GLOBAL_DATA)
    runner.GLOBAL_DATA.clear()
    if operation == "mutation":
        runner.toolbox.mutate(first, llm_model="llama3")
        runner.delayed_mutate_check([first])
    else:
        runner.toolbox.mate(first, second, llm_model="llama3")
        runner.delayed_mate_check([first, second])
    if failure == "submission":
        runner.jobs._poll.assert_not_called()
    assert [first[0], second[0]] == ["parent", "other"]
    runner.check_and_update_fitness([first, second])
    assert first.fitness.values == second.fitness.values == (3, 7)
    assert runner.GLOBAL_DATA_HIST["parent"]["fitness"] == (3, 7)
    assert set(runner.GLOBAL_DATA) <= {"parent", "other"}


def test_missing_job_and_completed_history_are_distinct():
    known = parent()
    runner.GLOBAL_DATA_HIST["parent"] = runner.GLOBAL_DATA.pop("parent")
    known.fitness.values = runner.PLACEHOLDER_FITNESS
    unknown = runner.creator.Individual(["unknown"])
    runner.check_and_update_fitness([known, unknown])
    assert known.fitness.values == (3, 7)
    assert unknown.fitness.values == runner.INVALID_FITNESS_MAX


def test_timeout_only_penalizes_pending_child(monkeypatch):
    unchanged = parent()
    child = runner.creator.Individual(["child"])
    runner.GLOBAL_DATA["child"] = dict(status="running eval", sub_flag=True, results_job="123",
                                       start_time=0, fitness=None)
    cancel = Mock()
    monkeypatch.setattr(runner, "check4results", Mock())
    monkeypatch.setattr(runner.jobs, "cancel_evaluation", cancel)
    runner.check_and_update_fitness([unchanged, child], timeout=1)
    cancel.assert_called_once()
    assert cancel.call_args.args[0] is runner.GLOBAL_DATA["child"]
    assert child.fitness.values == runner.INVALID_FITNESS_MAX
    assert unchanged.fitness.values == (3, 7)
