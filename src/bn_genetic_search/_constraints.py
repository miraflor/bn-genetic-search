"""The hard constraints of a search, kept together in one small object.

The paper (Section 3.2) calls a graph *feasible* when all of these hold:

    1. it is a DAG: it has no directed cycle;
    2. it contains every required edge;
    3. it contains no forbidden edge;
    4. when a whitelist is given, it contains only edges of the whitelist;
    5. no node has more than ``max_indegree`` parents.

``Constraints`` stores the inputs of that definition: the required edges, the
forbidden edges, the whitelist, and the indegree limit. Its methods answer the
questions that initialization and repair ask about them:

    check(nodes)             Can a graph on these nodes be feasible at all?
    allows(edge)             May a graph contain this edge?    (conditions 3, 4)
    has_room(graph, child)   May this node get one more parent?   (condition 5)
    is_feasible(graph)       Is this graph feasible?         (conditions 1 to 5)

An edge is always a pair ``(parent, child)``: the edge ``parent -> child``.
"""
from __future__ import annotations

from collections.abc import Hashable, Iterable

import networkx as nx

Node = Hashable
Edge = tuple[Node, Node]


class Constraints:
    """Required edges, forbidden edges, an optional whitelist, an indegree limit."""

    def __init__(
        self,
        required_edges: Iterable[Edge] = (),
        forbidden_edges: Iterable[Edge] = (),
        search_space: Iterable[Edge] = (),
        max_indegree: int | None = None,
    ):
        # required: the edges that every graph must contain.
        self.required = frozenset(required_edges)
        # forbidden: the edges that no graph may contain.
        self.forbidden = frozenset(forbidden_edges)
        # search_space: the whitelist. An empty whitelist means "no whitelist":
        # then every edge that is not forbidden is allowed.
        self.search_space = frozenset(search_space)
        # max_indegree: the largest number of parents that a node may have.
        # None means "no limit".
        self.max_indegree = max_indegree

    # ------------------------------------------------------------------
    # Question 1: can a graph on these nodes be feasible at all?
    # ------------------------------------------------------------------
    def check(self, nodes: Iterable[Node]) -> None:
        """Raise ``ValueError`` when no graph on ``nodes`` can be feasible.

        This happens when a constraint is invalid by itself (an unknown node, a
        self-loop, a negative limit) or when two constraints contradict each
        other (an edge that is required and also excluded, required edges that
        form a cycle, more required parents than the limit allows).
        """
        nodes = list(nodes)
        if self.max_indegree is not None and self.max_indegree < 0:
            raise ValueError("max_indegree must be non-negative or None")
        self._check_each_edge(set(nodes))
        self._check_required_edges(nodes)

    def _check_each_edge(self, known_nodes: set[Node]) -> None:
        """Every edge of every constraint must join two different known nodes."""
        for edge in self.required | self.forbidden | self.search_space:
            parent, child = edge
            if parent not in known_nodes or child not in known_nodes:
                raise ValueError(f"constraint edge {edge!r} contains an unknown node")
            if parent == child:
                raise ValueError("self-loops are not valid structural constraints")

    def _check_required_edges(self, nodes: list[Node]) -> None:
        """The required edges alone must already form a feasible graph."""
        if self.required & self.forbidden:
            raise ValueError("an edge cannot be both required and forbidden")
        if self.search_space and not self.required <= self.search_space:
            raise ValueError("all required edges must lie in the search space")

        required_graph = nx.DiGraph()
        required_graph.add_nodes_from(nodes)
        required_graph.add_edges_from(self.required)
        if not nx.is_directed_acyclic_graph(required_graph):
            raise ValueError("required_edges create a directed cycle")
        if not self._respects_indegree_limit(required_graph):
            raise ValueError("required_edges violate max_indegree")

    # ------------------------------------------------------------------
    # Questions 2 and 3: about one edge, and about one node
    # ------------------------------------------------------------------
    def allows(self, edge: Edge) -> bool:
        """Return True when a graph may contain ``edge``.

        The edge must not be forbidden, and it must be in the whitelist when a
        whitelist is given. The indegree limit is a separate question; see
        :meth:`has_room`.
        """
        if edge in self.forbidden:
            return False
        return not self.search_space or edge in self.search_space

    def has_room(self, graph: nx.DiGraph, child: Node) -> bool:
        """Return True when ``child`` may get one more parent in ``graph``."""
        return self.max_indegree is None or graph.in_degree(child) < self.max_indegree

    # ------------------------------------------------------------------
    # Question 4: is this graph feasible?
    # ------------------------------------------------------------------
    def is_feasible(self, graph: nx.DiGraph) -> bool:
        """Return True when ``graph`` meets the five conditions listed above."""
        edges = set(graph.edges())
        return (
            nx.is_directed_acyclic_graph(graph)  # condition 1
            and self.required <= edges  # condition 2
            and not (edges & self.forbidden)  # condition 3
            and (not self.search_space or edges <= self.search_space)  # condition 4
            and self._respects_indegree_limit(graph)  # condition 5
        )

    def _respects_indegree_limit(self, graph: nx.DiGraph) -> bool:
        """Return True when no node of ``graph`` has too many parents."""
        if self.max_indegree is None:
            return True
        return all(degree <= self.max_indegree for _node, degree in graph.in_degree())
