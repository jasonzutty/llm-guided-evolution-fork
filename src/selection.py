"""Parent selection for multiobjective evolution."""

import random

from deap import tools
from deap.tools.emo import assignCrowdingDist


def select_by_rank_and_crowding(pop, k):
    """Select parents by NSGA-II Pareto rank and crowding distance.

    Parameters
    ----------
    pop : sequence of DEAP individuals
        Evaluated candidates. Each call recomputes Pareto fronts and
        updates each candidate's crowding distance in place for positive
        ``k``. Fitness scores are unchanged.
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
    Each binary tournament uses the NSGA-II crowded comparison from
    `Deb et al. (2002) <https://doi.org/10.1109/4235.996017>`_. The lower
    nondomination rank wins. Within the same front, the larger crowding
    distance wins. This implementation breaks exact ties at random.

    DEAP's ``selNSGA2`` returns a list without explicit front ranks.
    We use its sorting and crowding routines directly to retain the
    front boundaries. DEAP's ``selTournamentDCD`` compares the contestants
    by direct dominance, which can miss differences in population rank.

    NSGA-II also chooses survivors from parents and offspring together.
    LLM-GE preserves SPEA2 elites from the parent pool and adds them to
    the offspring after variation.
    """
    if k < 0 or (k and not pop):
        raise ValueError(f"Cannot select {k} parents from {len(pop)} candidates")
    if k == 0:
        return []

    # Rank the full pool once, even when we need only one winner.
    ranks = {}
    fronts = tools.sortNondominated(pop, len(pop))
    for rank, front in enumerate(fronts, start=1):
        assignCrowdingDist(front)
        for ind in front:
            ranks[ind.fitness] = rank
    # Match selNSGA2(pop, len(pop)) ordering so seeded draws stay reproducible.
    fronts[-1].sort(key=lambda ind: ind.fitness.crowding_dist, reverse=True)
    ranked = [ind for front in fronts for ind in front]
    if len(ranked) == 1:
        return ranked * k

    # DEAP's selTournamentDCD draws four winners from two shuffled lists.
    # Independent draws let us fill exactly k slots even when k is not a
    # multiple of four or exceeds the pool size. With unique inputs, DEAP
    # caps each candidate at two wins and keeps mating partners distinct.
    # We lose both guarantees, so a parent can fill many slots and the
    # evolutionary loop skips crossover when both winners share a gene ID.
    winners = []
    for _ in range(k):
        left, right = random.sample(ranked, 2)
        if ranks[left.fitness] < ranks[right.fitness]:
            winner = left
        elif ranks[right.fitness] < ranks[left.fitness]:
            winner = right
        elif left.fitness.crowding_dist > right.fitness.crowding_dist:
            winner = left
        elif right.fitness.crowding_dist > left.fitness.crowding_dist:
            winner = right
        else:
            winner = random.choice((left, right))
        winners.append(winner)
    return winners
