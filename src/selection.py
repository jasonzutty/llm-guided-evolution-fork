"""Parent selection for multiobjective evolution."""

import random

from deap import tools


def select_by_dominance_and_crowding(pop, k):
    """Select parents by dominance and NSGA-II crowding distance.

    Parameters
    ----------
    pop : sequence of DEAP individuals
        Evaluated candidates. NSGA-II assigns crowding distances in place.
    k : int
        Number of parents to draw, which may exceed the pool size.

    Returns
    -------
    list
        Exactly ``k`` references to candidates. Each tournament draws two
        distinct contestants from the full pool. A sole candidate wins
        every draw. Clone winners before applying variation.

    Raises
    ------
    ValueError
        If ``k`` is negative or a positive draw has no candidates.

    Notes
    -----
    This adapts DEAP's ``selTournamentDCD`` to independent binary tournaments.
    Direct Pareto dominance decides each contest. If neither candidate
    dominates the other, the larger crowding distance wins. Exact ties
    are broken at random.

    In the NSGA-II crowded comparison described by
    `Deb et al. (2002) <https://doi.org/10.1109/4235.996017>`_, the better
    Pareto front wins and crowding breaks ties within a front. Here,
    ``selNSGA2`` assigns crowding distances within fronts, but the tournament
    can favor a candidate from a worse front when the two candidates are
    incomparable.

    NSGA-II also chooses survivors from parents and offspring together.
    LLM-GE preserves SPEA2 elites from the parent pool and adds them to
    the offspring after variation.
    """
    if k < 0 or (k and not pop):
        raise ValueError(f"Cannot select {k} parents from {len(pop)} candidates")
    if k == 0:
        return []

    ranked = tools.selNSGA2(pop, len(pop))
    if len(ranked) == 1:
        return ranked * k

    # Reimplement DEAP's selTournamentDCD comparison one winner at a time.
    # DEAP emits groups of four from two shuffled copies of the population.
    # Independent draws let us fill exactly k slots even when k is not a
    # multiple of four or exceeds the pool size. With unique inputs, DEAP
    # caps each candidate at two wins and keeps mating partners distinct.
    # We lose both guarantees, so a parent can fill many slots and the
    # evolutionary loop skips crossover when both winners share a gene ID.
    winners = []
    for _ in range(k):
        left, right = random.sample(ranked, 2)
        if left.fitness.dominates(right.fitness):
            winner = left
        elif right.fitness.dominates(left.fitness):
            winner = right
        elif left.fitness.crowding_dist > right.fitness.crowding_dist:
            winner = left
        elif right.fitness.crowding_dist > left.fitness.crowding_dist:
            winner = right
        else:
            winner = random.choice((left, right))
        winners.append(winner)
    return winners
