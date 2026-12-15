"""Tests for the primary metric of the paper on pgmpy's own graph objects.

``tests/test_metrics.py`` uses networkx graphs. pgmpy does not store a
partially directed graph in the same way in every version, so the metric is
also tested here on the objects that the benchmark passes to it. These tests
need pgmpy.
"""

import pytest

pgmpy = pytest.importorskip("pgmpy")

from pgmpy.base import DAG

from bn_genetic_search.metrics import cpdag_pairwise_distance

# The CPDAG of the collider keeps both directions: A -> C <- B.
COLLIDER = [("A", "C"), ("B", "C")]
# The CPDAG of the chain has two undirected edges: A - C - B.
CHAIN = [("A", "C"), ("C", "B")]


def _dag(edges):
    dag = DAG()
    dag.add_nodes_from(["A", "B", "C"])
    dag.add_edges_from(edges)
    return dag


def test_the_distance_between_two_pgmpy_cpdags_counts_orientation_differences():
    # Section 5.5. The two CPDAGs have the same adjacencies. They differ in
    # the state of both: directed in one graph, undirected in the other.
    collider = _dag(COLLIDER).to_pdag()
    chain = _dag(CHAIN).to_pdag()

    assert cpdag_pairwise_distance(collider, chain) == 2
    assert cpdag_pairwise_distance(chain, collider) == 2
    assert cpdag_pairwise_distance(collider, collider) == 0
    assert cpdag_pairwise_distance(chain, chain) == 0


def test_a_pgmpy_cpdag_can_be_compared_with_a_pgmpy_dag():
    # A directed edge of a CPDAG has the same state as that edge in a DAG.
    # An undirected edge of a CPDAG does not.
    assert cpdag_pairwise_distance(_dag(COLLIDER).to_pdag(), _dag(COLLIDER)) == 0
    assert cpdag_pairwise_distance(_dag(CHAIN).to_pdag(), _dag(CHAIN)) == 2
