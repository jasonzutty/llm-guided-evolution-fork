"""Exercise tournament selection and the generation loop without external jobs."""

import sys
from unittest.mock import Mock

import pytest

from src import run_improved as runner
from src import selection


def candidate(gene_id, scores):
    ind = runner.creator.Individual([gene_id])
    ind.fitness.values = scores
    return ind


@pytest.mark.parametrize("size", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("count", [0, 1, 3, 5, 8])
def test_selection_returns_exactly_requested_parent_references(size, count):
    pool = [candidate(i, (i, size - i)) for i in range(size)]
    selected = runner.toolbox.select(pool, count)
    assert len(selected) == count
    assert all(ind is pool[ind[0]] for ind in selected)


def test_empty_pool_requires_recovery():
    assert runner.toolbox.select([], 0) == []
    with pytest.raises(ValueError):
        runner.toolbox.select([], 1)
    with pytest.raises(ValueError):
        runner.toolbox.select([candidate(0, (1, 2))], -1)


def test_rank_then_crowding_then_random_tie(monkeypatch):
    left, middle, right, dominated = [
        candidate(i, scores) for i, scores in enumerate([(0, 2), (1, 1), (2, 0), (3, 3)])
    ]
    draws = Mock(side_effect=[(dominated, middle), (middle, left), (left, right)])
    monkeypatch.setattr(selection.random, "sample", draws)
    monkeypatch.setattr(selection.random, "choice", lambda pair: pair[1])
    assert runner.toolbox.select([left, middle, right, dominated], 3) == [middle, left, right]
    assert all(call.args[1] == 2 for call in draws.call_args_list)


def test_better_front_wins_even_when_candidates_are_incomparable(monkeypatch):
    # Minimize both objectives. Only (0, 4) dominates (1, 5), so (1, 5)
    # sits alone on the second front and has infinite crowding distance.
    left, middle, right, isolated = [
        candidate(i, scores) for i, scores in enumerate([(0, 4), (2, 2), (4, 0), (1, 5)])
    ]
    pool = [left, middle, right, isolated]
    draws = Mock(side_effect=[(middle, isolated), (isolated, middle)])
    monkeypatch.setattr(selection.random, "sample", draws)

    assert runner.toolbox.select(pool, 2) == [middle, middle]
    assert middle.fitness.crowding_dist < isolated.fitness.crowding_dist


def test_rank_is_recomputed_when_the_pool_changes(monkeypatch):
    left, middle, right, isolated = [
        candidate(i, scores) for i, scores in enumerate([(0, 4), (2, 2), (4, 0), (1, 5)])
    ]
    monkeypatch.setattr(selection.random, "sample", lambda pool, k: [middle, isolated])

    assert runner.toolbox.select([left, middle, right, isolated], 1) == [middle]
    # Removing the only candidate that dominates isolated puts both
    # contestants on the first front. Now crowding decides the contest.
    assert runner.toolbox.select([middle, right, isolated], 1) == [isolated]


def test_true_nsga2_is_registered_and_available_from_both_modules():
    assert runner.true_nsga2 is selection.true_nsga2
    assert runner.toolbox.select.func is selection.true_nsga2


@pytest.fixture
def experiment(monkeypatch, tmp_path):
    """Run one generation per invocation with local checkpoints and simulated jobs."""
    monkeypatch.setattr(sys, "argv", ["run", "--checkpoints", str(tmp_path), "--global_path", str(tmp_path)])
    monkeypatch.setattr(runner, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(runner, "migration_gen", 1)
    monkeypatch.setattr(runner, "start_population_size", 8)
    monkeypatch.setattr(runner, "population_size", 8)
    monkeypatch.setattr(runner, "num_elites", 2)
    monkeypatch.setattr(runner, "mutation_probability", 1.0)
    monkeypatch.setattr(runner, "crossover_probability", 1.0)
    for name in ("GLOBAL_DATA", "GLOBAL_DATA_HIST", "GLOBAL_DATA_ANCESTRY", "LINKED_GENES"):
        monkeypatch.setattr(runner, name, {})
    for name in ("GEN_COUNT", "GENERATION", "TOP_N_GENES", "PROMPT_GLOB", "population", "hof"):
        monkeypatch.setattr(runner, name, getattr(runner, name, None), raising=False)

    def mate(left, right, llm_model):
        assert left[0] != right[0]

    def mutate(individual, llm_model):
        # Failed children in generation one leave just the two elites on restart.
        individual[0] = f"child-{runner.GENERATION}-{mutate_job.call_count}"
        individual.fitness.values = runner.INVALID_FITNESS_MAX if runner.GENERATION == 1 else (10, 20)

    mutate_job = Mock(side_effect=mutate)
    monkeypatch.setattr(runner.toolbox, "population", Mock())
    monkeypatch.setattr(runner.toolbox, "mate", Mock(side_effect=mate))
    monkeypatch.setattr(runner.toolbox, "mutate", mutate_job)
    return runner.toolbox


def test_three_valid_parents_then_restart_with_two(experiment, tmp_path, capsys):
    # Scores from the eight-candidate Titanic run that originally stalled.
    scores = [(15, 22), (15, 22), (12, 23)] + [runner.INVALID_FITNESS_MAX] * 5
    experiment.population.return_value = [candidate(i, pair) for i, pair in enumerate(scores)]
    runner.main()
    assert "Selected 8 parents from 3 valid candidates" in capsys.readouterr().out
    assert experiment.mutate.call_count == 8
    assert len(runner.TOP_N_GENES) == 3
    runner.main()
    assert "Selected 8 parents from 2 valid candidates" in capsys.readouterr().out
    assert experiment.mutate.call_count == 16
    experiment.population.assert_called_once()
    saved, next_gen, _ = runner.load_checkpoint(tmp_path, global_path=tmp_path)
    assert next_gen == 3
    assert len(saved["population"]) == 10
    for ind in saved["population"]:
        assert ind.fitness.values == (scores[ind[0]] if isinstance(ind[0], int) else (10, 20))


def test_single_survivor_can_mutate_without_self_crossover(experiment):
    experiment.population.return_value = [candidate("only", (12, 23))]
    runner.main()
    experiment.population.assert_called_once()
    experiment.mate.assert_not_called()
    assert experiment.mutate.call_count == 8
    assert len(runner.TOP_N_GENES) == 1


def test_all_invalid_stops_after_one_replacement_batch(experiment, tmp_path):
    experiment.population.return_value = [candidate("failed", runner.INVALID_FITNESS_MAX)]
    with pytest.raises(RuntimeError, match="no valid parents"):
        runner.main()
    assert experiment.population.call_count == 2
    experiment.mutate.assert_not_called()
    assert not list(tmp_path.glob("*.pkl"))


def test_replacement_preserves_history_and_mutation_setting(experiment, monkeypatch, capsys):
    monkeypatch.setattr(runner, "mutation_probability", 0.0)
    runner.GLOBAL_DATA_HIST["old"] = {"fitness": (15, 22)}
    experiment.population.side_effect = [
        [candidate("failed", runner.INVALID_FITNESS_MAX)],
        [candidate("replacement", (12, 23))],
    ]
    runner.main()
    assert runner.GLOBAL_DATA_HIST["old"]["fitness"] == (15, 22)
    assert runner.GEN_COUNT == 1
    assert "Variation produced no new gene IDs" in capsys.readouterr().out
    experiment.mutate.assert_not_called()
    experiment.mate.assert_not_called()
