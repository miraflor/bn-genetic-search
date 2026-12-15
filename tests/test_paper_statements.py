"""Tests for statements of the paper that no other test checks.

Each test names the section of the paper that makes the statement. These tests
need neither pgmpy nor DEAP. The statements about the evolutionary loop are in
``tests/test_search_loop.py``.
"""

import random
from itertools import permutations

import networkx as nx
import pytest

from bn_genetic_search._initialization import sample_feasible_code
from bn_genetic_search._repair import repair_graph
from bn_genetic_search._rng import make_random_streams
from bn_genetic_search.metrics import cpdag_pairwise_distance, skeleton_precision_recall_f1

# One directed cycle. A -> B has the lowest mutual information, so the
# "mutual_info" rule chooses it. Reversing it gives B -> A.
CYCLE = [("A", "B"), ("B", "C"), ("C", "A")]
WEIGHTS = {("A", "B"): 0.1, ("B", "C"): 0.5, ("C", "A"): 0.9}


def test_reversal_keeps_the_adjacency_when_nothing_excludes_it():
    # Section 3.3: the selected edge is reversed when the reversal is allowed.
    repaired, stats = repair_graph(nx.DiGraph(CYCLE), WEIGHTS)
    assert repaired.has_edge("B", "A")
    assert (stats.reversals, stats.cycle_deletions) == (1, 0)


@pytest.mark.parametrize(
    "constraint",
    [
        pytest.param({"forbidden_edges": [("B", "A")]}, id="reverse-edge-is-forbidden"),
        pytest.param(
            {"search_space": [edge for edge in permutations("ABC", 2) if edge != ("B", "A")]},
            id="reverse-edge-is-outside-the-whitelist",
        ),
        # After A -> B is removed, A still has the parent C. B would be a second parent.
        pytest.param({"max_indegree": 1}, id="new-child-already-has-max-indegree-parents"),
    ],
)
def test_reversal_is_refused_when_a_hard_constraint_excludes_it(constraint):
    # Section 3.3: "The reverse is inserted only if the hard constraints permit
    # it, it respects d_max, and it is cycle-safe; otherwise the adjacency is
    # deleted."
    repaired, stats = repair_graph(nx.DiGraph(CYCLE), WEIGHTS, **constraint)
    assert not repaired.has_edge("B", "A")
    assert not repaired.has_edge("A", "B")
    assert (stats.reversals, stats.cycle_deletions) == (0, 1)
    assert stats.indegree_deletions == 0


def test_the_initializer_draws_a_new_node_order_for_every_graph():
    # Section 3.2: "A randomized Kahn topological sort then draws an order."
    # With edge_prob 1 and no constraints, the sample is the complete DAG of
    # the drawn order. Three nodes have 3! = 6 orders, so 6 different DAGs.
    rng = random.Random(0)
    dags = {
        tuple(sample_feasible_code(["A", "B", "C"], edge_prob=1.0, rng=rng)) for _ in range(60)
    }
    assert len(dags) == 6


def test_the_four_random_streams_of_one_seed_are_different():
    # Section 3.4: "a single master seed is split into independent
    # pseudo-random streams". Two streams with the same seed would repeat each
    # other's numbers.
    streams = make_random_streams(2026)
    first_draws = {
        streams.initialization.random(),
        streams.initialization_repair.random(),
        streams.repair.random(),
        random.Random(streams.deap_random_seed).random(),
    }
    assert len(first_draws) == 4


def test_precision_recall_and_f1_each_use_their_own_denominator():
    # Section 5.5. There are three true adjacencies. The estimate has one of
    # them and no other.
    true = nx.DiGraph([("A", "B"), ("B", "C"), ("C", "D")])
    estimated = nx.DiGraph([("A", "B")])
    estimated.add_nodes_from("ABCD")

    report = skeleton_precision_recall_f1(true, estimated)
    assert report.precision == 1.0  # 1 of the 1 estimated adjacencies is true
    assert report.recall == pytest.approx(1 / 3)  # 1 of the 3 true adjacencies was found
    assert report.f1 == pytest.approx(0.5)  # the harmonic mean of 1 and 1/3


def test_the_cpdag_distance_counts_every_kind_of_disagreement_once():
    # Section 5.5: a pair of variables is not adjacent, X -> Y, X <- Y, or
    # undirected X - Y, and "the distance counts the pairs whose state in the
    # learned CPDAG disagrees with the true one".
    #
    # An undirected edge is written in both directions, as in a networkx graph.
    nodes = "ABCDEFG"
    true = nx.DiGraph(
        [("A", "B"), ("B", "C"), ("C", "D"), ("D", "E"), ("E", "D"), ("F", "G"), ("G", "F")]
    )
    estimated = nx.DiGraph(
        [
            ("A", "B"),  # the same state: no disagreement
            ("C", "B"),  # 1. reversed
            # 2. C -> D is missing
            ("D", "E"),  # 3. directed here, undirected D - E in the true graph
            ("E", "F"),  # 4. an extra edge
            # 5. the undirected F - G is missing
        ]
    )
    true.add_nodes_from(nodes)
    estimated.add_nodes_from(nodes)

    assert cpdag_pairwise_distance(true, estimated) == 5
    assert cpdag_pairwise_distance(estimated, true) == 5
    assert cpdag_pairwise_distance(true, true) == 0
