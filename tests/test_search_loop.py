"""Tests for the statements of the paper about the evolutionary loop.

Each test names the section of the paper that makes the statement. These tests
run whole fits, so they need pgmpy and DEAP.
"""

import numpy as np
import pandas as pd
import pytest

pgmpy = pytest.importorskip("pgmpy")
deap = pytest.importorskip("deap")

from bn_genetic_search import GeneticSearch

POPULATION_SIZE = 20
ELITE_SIZE = 2


def synthetic_data(n=400, seed=11):
    """Five binary variables: the chain A - B - C, and E that depends on C and D."""
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 2, size=n)
    b = np.bitwise_xor(a, rng.binomial(1, 0.10, size=n))
    c = np.bitwise_xor(b, rng.binomial(1, 0.10, size=n))
    d = rng.integers(0, 2, size=n)
    e = np.bitwise_xor(np.bitwise_and(c, d), rng.binomial(1, 0.10, size=n))
    return pd.DataFrame({"A": a, "B": b, "C": c, "D": d, "E": e}).astype("category")


def fit(**settings):
    """Fit on the synthetic data; ``settings`` replace the settings below."""
    defaults = {
        "scoring_method": "bdeu",
        "population_size": POPULATION_SIZE,
        "elite_size": ELITE_SIZE,
        "max_iter": 40,
        "patience": 40,  # as long as max_iter: no early stopping
        "random_state": 3,
        "show_progress": False,
    }
    return GeneticSearch(**{**defaults, **settings}).fit(synthetic_data())


def best_scores(search):
    """Return the best score of every generation, generation zero first."""
    return [record.best_score for record in search.history_]


def test_the_defaults_are_the_budget_of_the_paper():
    # Section 5.1: "population size 100, at most 200 generations, and early
    # stopping after 20 generations without a BDeu improvement greater than 1e-4."
    search = GeneticSearch()
    assert search.population_size == 100
    assert search.max_iter == 200
    assert search.patience == 20
    assert search.epsilon == 1e-4


def test_the_search_stops_patience_generations_after_the_last_improvement():
    # Section 5.1. With epsilon 0, every rise of the best score is an improvement.
    search = fit(patience=4, epsilon=0.0, max_iter=60)
    best = best_scores(search)
    improvements = [g for g in range(1, len(best)) if best[g] > best[g - 1]]

    assert improvements, "the test needs a search that improves at least once"
    assert search.n_iter_ == improvements[-1] + 4
    assert search.n_iter_ < 60


def test_an_improvement_that_is_not_greater_than_epsilon_does_not_count():
    # Section 5.1. No improvement can exceed this epsilon, so the search stops
    # after exactly ``patience`` generations, although the best score rose.
    search = fit(patience=4, epsilon=1e9, max_iter=60)
    best = best_scores(search)

    assert search.n_iter_ == 4
    assert best[-1] > best[0]


def test_elites_keep_the_best_score_from_decreasing():
    # Section 3.4: "Elites are copied directly." Every offspring is crossed
    # over and heavily mutated here, so only the elites can keep the best score.
    search = fit(crossover_prob=1.0, mutation_prob=1.0, gene_mutation_prob=0.5)
    best = best_scores(search)

    assert all(later >= earlier for earlier, later in zip(best, best[1:]))


def test_a_chromosome_is_scored_only_once():
    # Section 3.4: "whole-chromosome scores are memoized so that duplicate
    # candidates are not recomputed."
    search = fit()
    offspring_per_generation = POPULATION_SIZE - ELITE_SIZE
    individuals_created = POPULATION_SIZE + offspring_per_generation * search.n_iter_

    assert search.n_score_evaluations_ == len(search.score_cache_)
    # Duplicates did occur, so the line above is a real check.
    assert search.n_score_evaluations_ < individuals_created


def test_without_crossover_and_mutation_no_offspring_changes():
    # Section 3.4: only "modified offspring are repaired before scoring".
    # Without variation there is nothing to repair and nothing new to score.
    search = fit(crossover_prob=0.0, mutation_prob=0.0, max_iter=5, patience=5)

    assert search.evolution_repair_stats_["calls"] == 0
    assert search.n_score_evaluations_ == search.initial_population_summary_["unique_structures"]


def test_the_default_mutation_redraws_one_locus_on_average():
    # The documented default: a per-locus probability of 1 / chromosome length.
    # Five variables have 10 pairs, so the chromosome has 10 loci.
    search = fit(max_iter=1, patience=1)

    assert search.toolbox_.mutate.keywords["indpb"] == pytest.approx(1 / 10)


def test_the_repair_rule_does_not_shift_crossover_and_mutation():
    # Section 3.4: "A random-repair arm therefore cannot alter later crossover
    # or mutation merely by consuming random numbers."
    #
    # DEAP's draws do not depend on the content of the chromosomes. With a
    # separate stream for repair, both arms therefore cross over and mutate
    # the same positions of the population, and repair is called equally often.
    guided = fit(repair_edge_selection="mutual_info")
    random_choice = fit(repair_edge_selection="random")

    # The random arm did draw random numbers for repair.
    assert random_choice.evolution_repair_stats_["cycles_found"] > 0
    assert (
        guided.evolution_repair_stats_["calls"]
        == random_choice.evolution_repair_stats_["calls"]
    )
