"""Cycle repair: turn any directed graph into a feasible DAG.

This is Section 3.3 of the paper. Crossover and mutation can produce a graph
that has directed cycles or that breaks a hard constraint. Repair changes such
a graph until it is feasible. ("Feasible" is defined in ``_constraints.py``.)

The research contribution is not "repair a cycle" in general. It is this
specific design:

1. repair works only on the edges of a cycle that it has actually detected;
2. it chooses the edge to change either by low mutual information or at random
   (the random choice is the control of the ablation);
3. it can first try a *cycle-safe reversal*, which keeps the adjacency;
4. it deletes the edge only when the reversal is not possible.

The design modernizes the author's earlier code. Repair by low mutual
information first appears in the Java prototype (2016-2017); the Python
implementation (2018-2019, revisited in 2022) added the reversal.

The two switches
----------------
edge_selection
    Which edge of the detected cycle is changed: ``"mutual_info"`` (the edge
    whose two variables share the least mutual information) or ``"random"``.
repair_operation
    What happens to that edge: ``"delete"``, or ``"reverse_then_delete"``
    (reverse it when that is allowed and creates no cycle, otherwise delete it).

The switches are independent, so the paper can test the 2 x 2 design without
changing any other part of the genetic search.

What is in this file, in reading order
--------------------------------------
- ``RepairStats``                  counters of what repair did
- ``pairwise_mutual_information``  the edge weights for ``"mutual_info"``
- ``repair_graph``                 the repair itself; **start reading here**
- ``repair_code``                  the same, for a chromosome
- the steps of ``repair_graph``, one small function for each step
"""
from __future__ import annotations

import random
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import networkx as nx
from sklearn.metrics import mutual_info_score

from ._constraints import Constraints
from ._encoding import decode_code, encode_dag

Node = Hashable
Edge = tuple[Node, Node]
EdgeSelection = Literal["mutual_info", "random"]
RepairOperation = Literal["delete", "reverse_then_delete"]


@dataclass
class RepairStats:
    """Mutable counters describing what the repair operator actually did.

    The counters are diagnostics for the DAG-recovery experiments. They are not
    used to make search decisions.

    Every detected cycle is broken by exactly one reversal or one deletion, so
    ``cycles_found == reversals + cycle_deletions``.
    """

    # Graphs passed through repair, whether or not they needed a change.
    calls: int = 0
    # Iterations of the cycle loop: one detected cycle per iteration.
    cycles_found: int = 0
    # Cycles broken by reversing the chosen edge.
    reversals: int = 0
    # Cycles broken by deleting the chosen edge.
    cycle_deletions: int = 0
    # Edges removed because they are forbidden or outside the whitelist.
    forbidden_deletions: int = 0
    # Edges removed because a node had more parents than ``max_indegree``.
    indegree_deletions: int = 0

    def __iadd__(self, other: RepairStats) -> RepairStats:
        """Add the counters of ``other`` to this object (``total += stats``)."""
        self.calls += other.calls
        self.cycles_found += other.cycles_found
        self.reversals += other.reversals
        self.cycle_deletions += other.cycle_deletions
        self.forbidden_deletions += other.forbidden_deletions
        self.indegree_deletions += other.indegree_deletions
        return self


def pairwise_mutual_information(data) -> dict[Edge, float]:
    """Compute the mutual information of every pair of data columns.

    ``mutual_info_score`` is the categorical mutual-information measure that
    pgmpy's tree-search code also uses. MI-guided repair is intended for
    discrete variables; :class:`GeneticSearch` rejects pgmpy scores that
    explicitly target continuous or mixed data when this heuristic is selected.

    The table is computed once per fit. Mutual information is symmetric, so the
    table has the same value under ``(u, v)`` and under ``(v, u)``: a lookup
    works whichever way an edge points.
    """
    columns = list(data.columns)
    weights: dict[Edge, float] = {}
    for i, u in enumerate(columns):
        for v in columns[i + 1 :]:
            value = float(mutual_info_score(data[u], data[v]))
            weights[(u, v)] = value
            weights[(v, u)] = value
    return weights


# ----------------------------------------------------------------------
# The repair itself
# ----------------------------------------------------------------------
def repair_graph(
    graph: nx.DiGraph,
    edge_weights: Mapping[Edge, float],
    *,
    required_edges: Iterable[Edge] = (),
    forbidden_edges: Iterable[Edge] = (),
    search_space: Iterable[Edge] = (),
    max_indegree: int | None = None,
    edge_selection: EdgeSelection = "mutual_info",
    repair_operation: RepairOperation = "reverse_then_delete",
    rng: random.Random | None = None,
) -> tuple[nx.DiGraph, RepairStats]:
    """Repair a directed graph into a feasible DAG.

    Steps
    -----
    1. Remove every edge that is forbidden or outside the whitelist.
    2. Insert every required edge.
    3. While a directed cycle exists: choose one of its edges that is not
       required, then reverse it or delete it.
    4. While a node has more than ``max_indegree`` parents: remove one parent
       edge that is not required.
    5. Confirm that the result is feasible.

    Why the loop of step 3 ends (Theorem 1 of the paper)
    ----------------------------------------------------
    Every iteration changes one edge of a detected cycle, so that cycle is
    broken. A deletion cannot create a cycle. A reversal is made only when it
    creates no cycle (Lemma 1). So no new cycle ever appears, and every
    iteration removes one edge from the set of edges that lie on a cycle. The
    number of iterations is therefore at most the number of edges that the
    graph has when step 3 starts.

    The input ``graph`` is not modified. Returns ``(repaired_graph, stats)``.
    """
    _check_switches(edge_selection, repair_operation)
    constraints = Constraints(required_edges, forbidden_edges, search_space, max_indegree)
    constraints.check(graph.nodes())
    rng = rng or random.Random()

    def choose(edges: Sequence[Edge]) -> Edge:
        """Return the edge to change, by the rule of this call."""
        return _pick_edge(edges, edge_selection, edge_weights, rng)

    # The working state of this call:
    #   work   a copy of the input graph; every step changes only this copy
    #   stats  the counters that are returned at the end
    work = nx.DiGraph(graph)
    stats = RepairStats(calls=1)

    _remove_excluded_edges(work, constraints, stats)  # Step 1
    _insert_required_edges(work, constraints)  # Step 2
    reverse_first = repair_operation == "reverse_then_delete"
    _break_cycles(work, constraints, choose, reverse_first, stats)  # Step 3
    _limit_indegree(work, constraints, choose, stats)  # Step 4

    # Step 5. This cannot fail if the steps above are correct. It is checked
    # because every later part of the search relies on it.
    if not constraints.is_feasible(work):
        raise RuntimeError("repair_graph postcondition failed: the result is not feasible")
    return work, stats


def repair_code(
    code: Sequence[int],
    nodes: Sequence[Node],
    edge_weights: Mapping[Edge, float],
    **kwargs,
) -> tuple[list[int], RepairStats]:
    """Decode a chromosome, repair it, and encode the resulting DAG again.

    ``kwargs`` are the keyword arguments of :func:`repair_graph`.
    Returns ``(code, stats)``.
    """
    graph, stats = repair_graph(decode_code(code, nodes), edge_weights, **kwargs)
    return encode_dag(graph, nodes), stats


# ----------------------------------------------------------------------
# The steps of repair_graph
# ----------------------------------------------------------------------
def _remove_excluded_edges(work: nx.DiGraph, constraints: Constraints, stats: RepairStats) -> None:
    """Step 1: remove every edge that is forbidden or outside the whitelist."""
    for edge in list(work.edges()):
        if not constraints.allows(edge):
            work.remove_edge(*edge)
            stats.forbidden_deletions += 1


def _insert_required_edges(work: nx.DiGraph, constraints: Constraints) -> None:
    """Step 2: insert every required edge.

    A required edge ``u -> v`` can meet an existing edge ``v -> u``. The two
    form a cycle of length two, and step 3 removes ``v -> u``, because it never
    changes a required edge.

    The edges are inserted in sorted order. The iteration order of a set
    differs between Python processes, and the order of insertion decides which
    cycle the cycle search finds first. Sorting keeps repair reproducible.
    """
    work.add_edges_from(sorted(constraints.required, key=repr))


def _break_cycles(
    work: nx.DiGraph,
    constraints: Constraints,
    choose: Callable[[Sequence[Edge]], Edge],
    reverse_first: bool,
    stats: RepairStats,
) -> None:
    """Step 3: change one edge of a directed cycle until no cycle is left."""
    while True:
        # 3a. Find one directed cycle. When there is none, the step is done.
        cycle = _find_cycle(work)
        if cycle is None:
            return
        stats.cycles_found += 1

        # 3b. Only the edges of this cycle that are not required may change.
        # At least one such edge exists: the required edges alone have no
        # cycle (``Constraints.check`` has confirmed this).
        changeable = [edge for edge in cycle if edge not in constraints.required]

        # 3c. Choose the edge u -> v and remove it. The cycle is now broken.
        u, v = choose(changeable)
        work.remove_edge(u, v)

        # 3d. Insert the edge in the other direction when that is allowed and
        # creates no cycle. Otherwise the edge remains deleted.
        if reverse_first and _reversal_is_allowed(work, u, v, constraints):
            work.add_edge(v, u)
            stats.reversals += 1
        else:
            stats.cycle_deletions += 1


def _limit_indegree(
    work: nx.DiGraph,
    constraints: Constraints,
    choose: Callable[[Sequence[Edge]], Edge],
    stats: RepairStats,
) -> None:
    """Step 4: remove parent edges until no node has too many parents.

    This step comes after step 3 on purpose. Removing an edge cannot create a
    cycle, so the graph stays acyclic.
    """
    if constraints.max_indegree is None:
        return
    for child in list(work.nodes()):
        while work.in_degree(child) > constraints.max_indegree:
            # The parent edges of ``child`` that may be removed. The list is
            # not empty: the required parents alone are within the limit
            # (``Constraints.check`` has confirmed this).
            removable = [
                (parent, child)
                for parent in work.predecessors(child)
                if (parent, child) not in constraints.required
            ]
            work.remove_edge(*choose(removable))
            stats.indegree_deletions += 1


# ----------------------------------------------------------------------
# Small helpers of the steps
# ----------------------------------------------------------------------
def _check_switches(edge_selection: str, repair_operation: str) -> None:
    """Raise ``ValueError`` when one of the two switches has an unknown value."""
    if edge_selection not in {"mutual_info", "random"}:
        raise ValueError("edge_selection must be 'mutual_info' or 'random'")
    if repair_operation not in {"delete", "reverse_then_delete"}:
        raise ValueError("repair_operation must be 'delete' or 'reverse_then_delete'")


def _find_cycle(work: nx.DiGraph) -> list[Edge] | None:
    """Return the edges of one directed cycle, or None when there is no cycle."""
    try:
        cycle = nx.find_cycle(work, orientation="original")
    except nx.NetworkXNoCycle:
        return None
    return [(u, v) for u, v, _direction in cycle]


def _pick_edge(
    candidates: Sequence[Edge],
    edge_selection: EdgeSelection,
    edge_weights: Mapping[Edge, float],
    rng: random.Random,
) -> Edge:
    """Choose one of the candidate edges under the requested ablation arm.

    ``"random"``: every candidate has the same chance.
    ``"mutual_info"``: the candidate whose two variables share the least
    mutual information.
    """
    # Sorting first makes the choice independent of the order in which the
    # candidates were listed. A tie in mutual information is broken by the
    # same order.
    ordered = sorted(candidates, key=lambda edge: (repr(edge[0]), repr(edge[1])))
    if edge_selection == "random":
        return rng.choice(ordered)
    return min(ordered, key=lambda edge: (_edge_weight(edge, edge_weights), repr(edge)))


def _edge_weight(edge: Edge, weights: Mapping[Edge, float]) -> float:
    """Return the weight of an edge; 0.0 when the table does not have it."""
    # MI is symmetric, but accepting either orientation makes the helper robust
    # to user-supplied weight tables.
    return float(weights.get(edge, weights.get((edge[1], edge[0]), 0.0)))


def _reversal_is_allowed(work: nx.DiGraph, u: Node, v: Node, constraints: Constraints) -> bool:
    """Return True when ``u -> v`` may be replaced by ``v -> u``.

    The caller has already removed ``u -> v`` from ``work``.

    Lemma 1 of the paper: adding ``v -> u`` creates a directed cycle if and
    only if a directed path from ``u`` to ``v`` still exists. This is the exact
    test for cycle safety, and it needs one path search, not a check of the
    whole graph.

    Example: the graph is A -> B, A -> C, C -> B and the edge to reverse is
    A -> B. After removing it, A still reaches B through C. Adding B -> A would
    create the cycle B -> A -> C -> B, so the reversal is not allowed.

    The checks are ordered from the least costly to the most costly; the path
    search is the last one.
    """
    # The other direction is already present (for example as a required edge).
    # Then removing u -> v was the deletion of a conflicting edge, not a
    # reversal, and it is counted as a deletion.
    if work.has_edge(v, u):
        return False
    # The hard constraints must permit the edge v -> u.
    if not constraints.allows((v, u)):
        return False
    # u would get v as one more parent.
    if not constraints.has_room(work, u):
        return False
    # Lemma 1: no path from u to v may remain.
    return not nx.has_path(work, u, v)
