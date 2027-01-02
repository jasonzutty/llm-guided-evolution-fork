"""Objective definitions shared by the two-fitness analysis tools."""

import math
import re
from pathlib import Path
from collections import Counter
from numbers import Real


PROBLEMS = {
    "titanic": (("False positives", "False negatives"), ("min", "min")),
    "cifar10": (("Validation accuracy", "Parameters"), ("max", "min")),
}


def latest_global(paths):
    """Find the last numbered global checkpoint in a single run.

    Parameters
    ----------
    paths : iterable of path-like
        Sources in arbitrary order, possibly including logs and population files.

    Returns
    -------
    Path or None
        Checkpoint with the highest numeric generation, or None if absent.
    """
    checkpoints = []
    for source in paths:
        path = Path(source)
        match = re.fullmatch(r"global_gen_([0-9]+)\.pkl", path.name)
        if match:
            checkpoints.append((int(match[1]), path))
    return max(checkpoints)[1] if checkpoints else None


def add_objective_arguments(parser):
    """Add mutually exclusive problem and direction flags to a CLI.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser to update in place. Without either option the first objective
        is maximized and the second minimized.
    """
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--problem", choices=PROBLEMS, help="Use this problem's labels and directions.")
    group.add_argument("--directions", nargs=2, choices=("min", "max"),
                       help="Directions for fitness_1 and fitness_2 (default max min).")


def resolve_objectives(problem=None, directions=None):
    """Return the labels and directions for one two-objective experiment.

    Parameters
    ----------
    problem : str, optional
        Preset name, or None for generic fitness labels.
    directions : sequence of str, optional
        Two generic directions. Defaults to maximizing the first objective
        and minimizing the second. Presets supply their own directions.

    Returns
    -------
    tuple
        Two labels followed by their directions, each stored as a pair.
    """
    if problem is not None:
        return PROBLEMS[problem]
    return ("fitness_1", "fitness_2"), tuple(directions or ("max", "min"))


def classify_fitness(pair):
    """Classify a complete checkpoint fitness value exactly once.

    Parameters
    ----------
    pair : object
        The original fitness value, or None for an unscored candidate.

    Returns
    -------
    str
        A pair of finite numbers is 'finite'. A numeric pair containing
        infinity is 'invalid'. Missing fitness is 'unscored'. Other values,
        including partial pairs and NaNs, are 'malformed'.
    """
    if pair is None:
        return "unscored"
    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
        return "malformed"
    if any(isinstance(x, bool) or not isinstance(x, Real) or math.isnan(x) for x in pair):
        return "malformed"
    return "finite" if all(map(math.isfinite, pair)) else "invalid"


def csv_fitness_state(row):
    """Read the checkpoint classification or classify a legacy CSV row.

    Parameters
    ----------
    row : mapping
        Entity summary with fitness columns stored as strings or numbers.
        Empty CSV fields should be read as empty strings.

    Returns
    -------
    str
        The recorded fitness state, or the state inferred from the two fields.
    """
    if row.get("fitness_state"):
        return row["fitness_state"]
    fields = (row.get("fitness_1", ""), row.get("fitness_2", ""))
    if fields == ("", ""):
        return "unscored"
    try:
        return classify_fitness(tuple(map(float, fields)))
    except (ValueError, TypeError):
        return "malformed"


def fitness_counts(rows):
    """Count cumulative candidates by fitness, separating ancestry references.

    Parameters
    ----------
    rows : iterable of mappings
        Entity summary rows with one record per ID.

    Returns
    -------
    collections.Counter
        Disjoint fitness counts and an additional 'ancestry' count.
    """
    return Counter(
        "ancestry" if row.get("entity_source") == "ancestry" else csv_fitness_state(row)
        for row in rows
    )


def rank_key(pair, entity_id, directions):
    """Build a lexicographic leaderboard key for a finite pair.

    Parameters
    ----------
    pair : sequence of numbers
        The two finite objective values.
    entity_id : str
        Stable final tie-breaker.
    directions : sequence of str
        One 'min' or 'max' per objective.

    Returns
    -------
    tuple
        Values ordered by preference, then the entity ID in ascending order.
        This total order is independent of Pareto membership.
    """
    values = tuple(float(x) if d == "min" else -float(x) for x, d in zip(pair, directions, strict=True))
    return *values, str(entity_id)
