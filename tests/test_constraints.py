"""Tests for the hard constraints: what "feasible" means, and which inputs are rejected.

One set of constraints is used throughout, on the nodes A, B, C, D:

    required     A -> B
    forbidden    D -> A
    whitelist    every edge except D -> C
    indegree     at most 2 parents
"""

from itertools import permutations

import networkx as nx
import pytest

from bn_genetic_search._constraints import Constraints

NODES = ["A", "B", "C", "D"]


def _constraints() -> Constraints:
    whitelist = [edge for edge in permutations(NODES, 2) if edge != ("D", "C")]
    return Constraints(
        required_edges=[("A", "B")],
        forbidden_edges=[("D", "A")],
        search_space=whitelist,
        max_indegree=2,
    )


def _graph(edges) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_nodes_from(NODES)
    graph.add_edges_from(edges)
    return graph


def test_a_graph_that_meets_all_five_conditions_is_feasible():
    constraints = _constraints()
    constraints.check(NODES)
    assert constraints.is_feasible(_graph([("A", "B"), ("B", "C")]))


# Each graph breaks exactly one of the five conditions and meets the other four.
@pytest.mark.parametrize(
    "edges",
    [
        pytest.param([("A", "B"), ("B", "C"), ("C", "A")], id="1-has-a-directed-cycle"),
        pytest.param([("B", "C")], id="2-lacks-a-required-edge"),
        pytest.param([("A", "B"), ("D", "A")], id="3-has-a-forbidden-edge"),
        pytest.param([("A", "B"), ("D", "C")], id="4-has-an-edge-outside-the-whitelist"),
        pytest.param([("A", "B"), ("C", "B"), ("D", "B")], id="5-has-too-many-parents"),
    ],
)
def test_a_graph_that_breaks_one_condition_is_not_feasible(edges):
    assert not _constraints().is_feasible(_graph(edges))


# Each set of constraints is one that no graph can satisfy, or that is invalid.
@pytest.mark.parametrize(
    "arguments, message",
    [
        pytest.param({"max_indegree": -1}, "non-negative", id="negative-limit"),
        pytest.param({"forbidden_edges": [("A", "Z")]}, "unknown node", id="unknown-node"),
        pytest.param({"required_edges": [("A", "A")]}, "self-loops", id="self-loop"),
        pytest.param(
            {"required_edges": [("A", "B")], "forbidden_edges": [("A", "B")]},
            "both required and forbidden",
            id="required-and-forbidden",
        ),
        pytest.param(
            {"required_edges": [("A", "B")], "search_space": [("B", "C")]},
            "search space",
            id="required-outside-the-whitelist",
        ),
        pytest.param(
            {"required_edges": [("A", "B"), ("B", "C"), ("C", "A")]},
            "directed cycle",
            id="required-edges-form-a-cycle",
        ),
        pytest.param(
            {"required_edges": [("A", "C"), ("B", "C")], "max_indegree": 1},
            "max_indegree",
            id="more-required-parents-than-the-limit",
        ),
    ],
)
def test_check_rejects_constraints_that_no_graph_can_satisfy(arguments, message):
    with pytest.raises(ValueError, match=message):
        Constraints(**arguments).check(NODES)


def test_allows_follows_the_forbidden_edges_and_the_whitelist():
    constraints = _constraints()
    assert constraints.allows(("B", "C"))
    assert not constraints.allows(("D", "A"))  # forbidden
    assert not constraints.allows(("D", "C"))  # outside the whitelist

    # Without a whitelist, every edge that is not forbidden is allowed.
    no_whitelist = Constraints(forbidden_edges=[("D", "A")])
    assert no_whitelist.allows(("D", "C"))
    assert not no_whitelist.allows(("D", "A"))


def test_has_room_follows_the_indegree_limit():
    graph = _graph([("A", "B"), ("C", "B")])
    assert not _constraints().has_room(graph, "B")  # B already has 2 parents
    assert _constraints().has_room(graph, "C")
    assert Constraints().has_room(graph, "B")  # no limit
