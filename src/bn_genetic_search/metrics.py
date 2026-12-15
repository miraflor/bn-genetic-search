"""Recovery metrics for Bayesian-network structure experiments.

These helpers are intentionally small. They accept a ``networkx.DiGraph``, a
pgmpy ``DAG``, and, where a partially directed graph is expected, a pgmpy
``PDAG``. pgmpy has changed how a ``PDAG`` stores its edges;
``cpdag_pairwise_distance`` reads both forms (see ``_pair_states``).

The paper measures the recovery of the Markov equivalence class, not of the
exact DAG orientation alone (Section 5.5). Accordingly, this module provides
skeleton and v-structure metrics plus a pair-state distance for CPDAG/PDAG
objects.

The pair-state distance is *defined here explicitly* rather than silently being
called ``SHD``. For each unordered pair, it counts one disagreement when the
two graphs differ among the states: absent, undirected, u->v, or v->u. This is
easy to audit and avoids depending on version-specific metric semantics. It is
the primary metric of the paper.

In every function the first argument is the true graph and the second is the
estimated one. Both must have exactly the same nodes.

What is in this file, in reading order:

- ``PrecisionRecallF1``             the result type of the two set comparisons
- ``skeleton_precision_recall_f1``  compare adjacencies, ignoring direction
- ``v_structure_precision_recall_f1``  compare unshielded colliders
- ``cpdag_pairwise_distance``       count the pairs whose edge state differs
"""
from __future__ import annotations

from collections.abc import Hashable
from itertools import combinations
from typing import NamedTuple

import networkx as nx

Node = Hashable
Edge = tuple[Node, Node]
UnorderedEdge = frozenset[Node]
VStructure = tuple[Node, Node, Node]

# The state of a pair of nodes that are joined by an undirected edge. The state
# of a pair joined by a directed edge is the child node of that edge.
_UNDIRECTED = object()


class PrecisionRecallF1(NamedTuple):
    """Precision, recall, and F1 with the corresponding set counts."""

    precision: float
    recall: float
    f1: float
    true_positives: int
    false_positives: int
    false_negatives: int


def _check_same_nodes(true_graph, estimated_graph) -> None:
    """Raise ``ValueError`` unless the two graphs have exactly the same nodes."""
    if set(true_graph.nodes()) != set(estimated_graph.nodes()):
        raise ValueError("true_graph and estimated_graph must contain exactly the same nodes")


def _prf(true_items: set, estimated_items: set) -> PrecisionRecallF1:
    """Compare two sets of items (edges or v-structures).

    precision: the share of estimated items that are true.
    recall:    the share of true items that were estimated.
    f1:        the harmonic mean of the two.
    """
    # Two empty sets agree perfectly.
    if not true_items and not estimated_items:
        return PrecisionRecallF1(1.0, 1.0, 1.0, 0, 0, 0)

    # tp: in both sets.  fp: estimated but not true.  fn: true but not estimated.
    tp = len(true_items & estimated_items)
    fp = len(estimated_items - true_items)
    fn = len(true_items - estimated_items)

    # When only one of the two sets is empty, the share that cannot be
    # computed (a division by zero) is set to 0 by convention.
    precision = tp / len(estimated_items) if estimated_items else 0.0
    recall = tp / len(true_items) if true_items else 0.0
    # Without any true positive, precision and recall are both 0, and so is F1.
    f1 = 2.0 * precision * recall / (precision + recall) if tp else 0.0
    return PrecisionRecallF1(precision, recall, f1, tp, fp, fn)


def skeleton_edges(graph) -> set[UnorderedEdge]:
    """Return adjacencies while ignoring edge orientation.

    A two-node ``frozenset`` is used so the result behaves naturally as a set
    even when a PDAG stores an undirected edge as both u->v and v->u.
    """
    result: set[UnorderedEdge] = set()
    for u, v in graph.edges():
        if u == v:
            raise ValueError("self-loops are not valid BN adjacencies")
        result.add(frozenset((u, v)))
    return result


def skeleton_precision_recall_f1(true_graph, estimated_graph) -> PrecisionRecallF1:
    """Compare the undirected skeletons of two graphs."""
    _check_same_nodes(true_graph, estimated_graph)
    return _prf(skeleton_edges(true_graph), skeleton_edges(estimated_graph))


def v_structures(graph) -> set[VStructure]:
    """Return the unshielded colliders ``X -> Z <- Y`` in a DAG.

    Parent order is canonicalized by ``repr`` so ``(X, Z, Y)`` and
    ``(Y, Z, X)`` represent the same v-structure.
    """
    nx_graph = nx.DiGraph(graph)
    if not nx.is_directed_acyclic_graph(nx_graph):
        raise ValueError("v_structures expects a DAG")

    result: set[VStructure] = set()
    for collider in nx_graph.nodes():
        parents = list(nx_graph.predecessors(collider))
        for left, right in combinations(parents, 2):
            # Shielded colliders are not v-structures.
            if nx_graph.has_edge(left, right) or nx_graph.has_edge(right, left):
                continue
            a, b = sorted((left, right), key=repr)
            result.add((a, collider, b))
    return result


def v_structure_precision_recall_f1(true_dag, estimated_dag) -> PrecisionRecallF1:
    """Compare the unshielded colliders of two DAGs."""
    _check_same_nodes(true_dag, estimated_dag)
    return _prf(v_structures(true_dag), v_structures(estimated_dag))


def _pair_states(graph) -> dict[UnorderedEdge, object]:
    """Return the state of every adjacent pair of nodes of a DAG, PDAG or CPDAG.

    The key is the pair. The value is ``_UNDIRECTED`` for an undirected edge and
    the child node for a directed edge. A pair that is not adjacent has no
    entry.

    Two ways of storing a graph are understood:

    - A pgmpy ``PDAG`` names its two kinds of edges itself, in the attributes
      ``directed_edges`` and ``undirected_edges``. They must be used: in
      pgmpy's development branch a ``PDAG`` is an undirected multigraph, and
      its ``has_edge(u, v)`` is true in both directions for every edge, also
      for a directed one.
    - Any other graph (a ``networkx.DiGraph``, a pgmpy ``DAG``) stores an
      undirected edge as the two directed edges ``u -> v`` and ``v -> u``.
    """
    if hasattr(graph, "directed_edges") and hasattr(graph, "undirected_edges"):
        directed = {tuple(edge) for edge in graph.directed_edges}
        undirected = {tuple(edge) for edge in graph.undirected_edges}
    else:
        edges = set(graph.edges())
        undirected = {(u, v) for u, v in edges if (v, u) in edges}
        directed = edges - undirected

    states: dict[UnorderedEdge, object] = {frozenset(edge): _UNDIRECTED for edge in undirected}
    for parent, child in directed:
        states[frozenset((parent, child))] = child
    return states


def cpdag_pairwise_distance(true_cpdag, estimated_cpdag) -> int:
    """Count unordered node pairs whose CPDAG/PDAG edge state disagrees.

    A pair has one of four states: not adjacent, ``u -> v``, ``v -> u``, or
    undirected. The function also works for ordinary DAGs, which never have
    the undirected state.

    Example with three nodes. The true CPDAG is the collider A -> C <- B. The
    estimated CPDAG is the chain A - C - B, with both edges undirected. The
    pairs (A, C) and (B, C) are directed in one graph and undirected in the
    other, and the pair (A, B) is not adjacent in either graph. The distance
    is 2. The largest possible value is the number of unordered pairs,
    ``n * (n - 1) / 2``.
    """
    _check_same_nodes(true_cpdag, estimated_cpdag)
    true_states = _pair_states(true_cpdag)
    estimated_states = _pair_states(estimated_cpdag)

    # Only a pair that is adjacent in at least one graph can disagree.
    # ``get`` returns None for a pair that is not adjacent in that graph.
    adjacent_somewhere = set(true_states) | set(estimated_states)
    return sum(true_states.get(pair) != estimated_states.get(pair) for pair in adjacent_somewhere)
