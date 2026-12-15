"""Thin DEAP integration layer.

Generic evolutionary computation belongs to DEAP. This project deliberately
*does not* reimplement tournament selection, crossover, mutation, Hall-of-Fame
tracking, or DEAP fitness containers. The only custom pieces are those that are
specific to Bayesian-network structure learning: initialization, repair,
constraint handling, pgmpy scoring, and evaluation.

What is in this file, in reading order:

- ``get_individual_class``  the class of one individual (a list of loci with a
  fitness attached)
- ``make_toolbox``          the three DEAP operators: mate, mutate, select
"""
from __future__ import annotations

from deap import base, creator, tools

# DEAP keeps the classes it creates in the module ``deap.creator``, under these
# names. The names are specific to this package so they cannot collide with
# classes that the caller's own code creates there.
_FITNESS_NAME = "BNStructureFitnessMax"
_INDIVIDUAL_NAME = "BNStructureIndividual"


def get_individual_class():
    """Create (once) and return the DEAP individual class used by the package."""
    # weights=(1.0,) means one objective that is maximized: the structure score.
    if not hasattr(creator, _FITNESS_NAME):
        creator.create(_FITNESS_NAME, base.Fitness, weights=(1.0,))
    fitness_cls = getattr(creator, _FITNESS_NAME)

    # An individual is a plain list of loci that also has a fitness attribute.
    if not hasattr(creator, _INDIVIDUAL_NAME):
        creator.create(_INDIVIDUAL_NAME, list, fitness=fitness_cls)
    return getattr(creator, _INDIVIDUAL_NAME)


def make_toolbox(*, tournament_size: int, gene_mutation_prob: float):
    """Return a DEAP toolbox containing only generic evolutionary operators.

    The toolbox has three operators:

    - ``mate``: two-point crossover of two chromosomes, in place;
    - ``mutate``: each locus is redrawn from {0, 1, 2} with probability
      ``gene_mutation_prob`` (DEAP calls this argument ``indpb``). The three
      values have the same chance, so one redraw in three gives the old value
      back and leaves the locus unchanged;
    - ``select``: tournament selection with ``tournament_size`` candidates.

    Returns ``(toolbox, individual_cls)``.
    """
    individual_cls = get_individual_class()
    toolbox = base.Toolbox()
    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register(
        "mutate",
        tools.mutUniformInt,
        low=0,
        up=2,
        indpb=gene_mutation_prob,
    )
    toolbox.register("select", tools.selTournament, tournsize=tournament_size)
    return toolbox, individual_cls
