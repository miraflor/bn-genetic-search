"""Everything that exists only because two versions of pgmpy differ.

The package runs on pgmpy 1.1.2 (the release) and on pgmpy's development
branch. The two name a few things differently. Each difference is handled in
one function of this file, so the other files contain no version checks.

To understand the algorithm, this file can be skipped.

What is in this file
--------------------
- ``BaseCausalDiscovery``  the base class of the estimator, under either name
- ``data_types_of``        the kinds of data that a score says it supports
- ``private_copy``         a copy of the caller's expert knowledge
- ``edge_sets``            the required, forbidden and whitelisted edges
- ``to_pgmpy_dag``         a pgmpy ``DAG`` with a fixed node order
- ``adjacency_matrix``     the 0/1 matrix of a graph
"""
from __future__ import annotations

import copy
from collections.abc import Hashable

import networkx as nx
import pandas as pd
from pgmpy.base import DAG
from pgmpy.causal_discovery import ExpertKnowledge
from sklearn.base import clone

# pgmpy 1.1.2 has the private name _BaseCausalDiscovery. The development branch
# has the public name BaseCausalDiscovery. An eventual upstream pull request
# should target the development branch only.
try:  # pragma: no cover - which branch runs depends on the installed pgmpy
    from pgmpy.causal_discovery._base import BaseCausalDiscovery
except ImportError:  # pgmpy 1.1.2
    from pgmpy.causal_discovery._base import _BaseCausalDiscovery as BaseCausalDiscovery

Edge = tuple[Hashable, Hashable]

__all__ = [
    "BaseCausalDiscovery",
    "adjacency_matrix",
    "data_types_of",
    "edge_sets",
    "private_copy",
    "to_pgmpy_dag",
]


def data_types_of(score) -> set[str]:
    """Return the kinds of data that a pgmpy score says it supports.

    The kinds are ``"discrete"``, ``"continuous"`` and ``"mixed"``. pgmpy keeps
    them in a tag of the score class, and the tag differs between versions:

    - pgmpy 1.1.2: the tag ``supported_datatype`` holds one kind;
    - development branch: the tag ``data_types`` holds a list of kinds.

    A score without either tag gives an empty set. On the development branch,
    a score class that does not declare its kinds inherits all three from
    pgmpy's base class.
    """
    tags = getattr(score, "_tags", {})
    if "data_types" in tags:  # development branch
        return set(tags["data_types"])
    if tags.get("supported_datatype") is not None:  # pgmpy 1.1.2
        return {tags["supported_datatype"]}
    return set()


def private_copy(expert_knowledge: ExpertKnowledge | None) -> ExpertKnowledge:
    """Return a copy of the expert knowledge that the search may modify.

    The caller's own object is never changed. ``None`` gives empty knowledge.
    """
    if expert_knowledge is None:
        return ExpertKnowledge()
    if hasattr(expert_knowledge, "get_params"):
        # Development branch: ExpertKnowledge is a scikit-learn estimator, and
        # ``clone`` is the standard way to copy one.
        return clone(expert_knowledge)
    # pgmpy 1.1.2: a plain object.
    return copy.deepcopy(expert_knowledge)


def edge_sets(
    expert: ExpertKnowledge, X: pd.DataFrame
) -> tuple[set[Edge], set[Edge], set[Edge]]:
    """Return ``(required, forbidden, search_space)`` as sets of directed edges.

    ``expert`` must be a private copy, because pgmpy stores its results on the
    object. An empty ``search_space`` means "no whitelist".
    """
    if hasattr(expert, "fit"):
        # Development branch: ``fit`` resolves everything, and the results are
        # in the attributes that end with an underscore.
        expert.fit(X)
        return (
            set(expert.required_edges_),
            set(expert.forbidden_edges_),
            set(expert.search_space_),
        )
    return _edge_sets_pgmpy_1_1(expert, X)


def _edge_sets_pgmpy_1_1(
    expert: ExpertKnowledge, X: pd.DataFrame
) -> tuple[set[Edge], set[Edge], set[Edge]]:
    """The same for pgmpy 1.1.2, with the calls that pgmpy 1.1.2 itself makes.

    pgmpy 1.1.2 expresses a whitelist and a temporal order as forbidden edges:

    - an edge outside the whitelist becomes a forbidden edge;
    - with a temporal order, an edge from a later tier to an earlier tier
      becomes a forbidden edge.
    """
    variables = list(X.columns)
    if expert.search_space:
        expert.limit_search_space(X.columns)

    expert._validate_temporal_order(variables)
    # The method takes a graph as its first argument. With only_edges=False it
    # does not use the graph, so an empty DAG on the variables is passed.
    empty_dag = DAG()
    empty_dag.add_nodes_from(variables)
    expert._orient_temporal_forbidden_edges(empty_dag, only_edges=False)

    return (
        set(expert.required_edges),
        set(expert.forbidden_edges),
        set(expert.search_space),
    )


def to_pgmpy_dag(graph: nx.DiGraph, nodes=None) -> DAG:
    """Copy a graph into a new pgmpy ``DAG`` with a fixed node order.

    ``DAG.copy()`` of pgmpy 1.1.2 rebuilds the graph from its list of edges,
    and this changes the order of the nodes. Building the DAG here keeps the
    order: the order of ``nodes`` when it is given, otherwise the order of the
    input graph.
    """
    dag = DAG()
    dag.add_nodes_from(graph.nodes() if nodes is None else nodes)
    dag.add_edges_from(graph.edges())
    return dag


def adjacency_matrix(graph, nodes) -> pd.DataFrame:
    """Return the adjacency matrix of ``graph`` with rows and columns in ``nodes`` order.

    Entry (row u, column v) is 1 when the graph has the edge ``u -> v``.
    """
    if hasattr(graph, "to_adjacency"):
        # Development branch.
        return graph.to_adjacency(encoding="binary", nodelist=list(nodes))
    # pgmpy 1.1.2. ``weight=1`` names an edge attribute that no edge has, and
    # networkx then counts every edge as 1.
    return nx.to_pandas_adjacency(graph, nodelist=list(nodes), weight=1, dtype="int")
