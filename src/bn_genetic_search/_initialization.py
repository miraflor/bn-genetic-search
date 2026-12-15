"""Initialization: how the first population is sampled.

This is Section 3.2 of the paper.

The default strategy samples each graph of the first population directly from
the feasible DAGs. This is not only a convenience: it avoids letting the
repair operator determine the distribution of generation zero. A second,
deliberately less disciplined strategy generates raw ternary chromosomes and
repairs them; it is kept only as the control of the initialization experiment.

The hard constraints
--------------------
Every function here takes the hard constraints as four keyword arguments:

required_edges
    Directed edges that every graph must contain.
forbidden_edges
    Directed edges that no graph may contain.
search_space
    An optional whitelist of directed edges. When it is not empty, a graph may
    contain only edges from it. An empty whitelist means "no restriction".
max_indegree
    The largest number of parents that a node may have, or ``None``.

A graph is *feasible* when it is a DAG and satisfies all four. The class
``Constraints`` in ``_constraints.py`` holds them and answers questions about
them.

What is in this file, in reading order
--------------------------------------
- ``sample_feasible_dag``           the default initializer; **start reading here**
- ``randomized_topological_order``  its first step: a random node order
- ``sample_feasible_code``          the default initializer, as a chromosome
- ``sample_raw_repaired_code``      the control: raw chromosome, then repair
"""
from __future__ import annotations

import random
from collections.abc import Hashable, Iterable, Mapping, Sequence
from itertools import combinations

import networkx as nx

from ._constraints import Constraints
from ._encoding import code_length, encode_dag
from ._repair import RepairStats, repair_code

Edge = tuple[Hashable, Hashable]


# ----------------------------------------------------------------------
# The default initializer: sample a feasible DAG directly
# ----------------------------------------------------------------------
def sample_feasible_dag(
    nodes: Sequence[Hashable],
    *,
    edge_prob: float,
    required_edges: Iterable[Edge] = (),
    forbidden_edges: Iterable[Edge] = (),
    search_space: Iterable[Edge] = (),
    max_indegree: int | None = None,
    rng: random.Random,
) -> nx.DiGraph:
    """Sample a feasible DAG without any repair.

    Steps
    -----
    1. Draw a random order of the nodes in which every required edge points
       forward (from an earlier node to a later node).
    2. Start the graph from the required edges.
    3. Visit every pair of nodes once, as (earlier node, later node).
    4. Add the edge of that pair with probability ``edge_prob``, but only when
       the hard constraints permit it.

    Why the result is feasible (Proposition 1 of the paper)
    -------------------------------------------------------
    Every edge points forward in one order of the nodes, so no directed cycle
    can exist. The required edges are present from step 2. Step 4 skips every
    edge that a constraint excludes.

    The sample is not claimed to be uniform over all feasible DAGs.
    """
    _check_probability(edge_prob)
    nodes = list(nodes)
    constraints = Constraints(required_edges, forbidden_edges, search_space, max_indegree)
    constraints.check(nodes)

    # Step 1: a random order in which every required edge points forward.
    order = randomized_topological_order(nodes, constraints.required, rng)

    # Step 2: start from the required edges.
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(sorted(constraints.required, key=repr))

    # Steps 3 and 4. ``combinations(order, 2)`` gives every pair exactly once,
    # with the earlier node first. So ``parent`` comes before ``child`` in the
    # order, and the edge parent -> child points forward.
    for parent, child in combinations(order, 2):
        if _may_add(graph, (parent, child), constraints) and rng.random() < edge_prob:
            graph.add_edge(parent, child)

    # Proposition 1, as a statement that Python checks.
    assert constraints.is_feasible(graph)
    return graph


def _may_add(graph: nx.DiGraph, edge: Edge, constraints: Constraints) -> bool:
    """Return True when step 4 may add ``edge`` to ``graph``."""
    _parent, child = edge
    if edge in constraints.required:
        return False  # already in the graph since step 2
    return constraints.allows(edge) and constraints.has_room(graph, child)


def randomized_topological_order(
    nodes: Sequence[Hashable],
    required_edges: Iterable[Edge],
    rng: random.Random,
) -> list[Hashable]:
    """Return a random order of the nodes in which required edges point forward.

    This is a randomized Kahn sort. A node is *available* when all its
    required parents are already in the order. At each step one available node
    is chosen with equal chance and appended to the order.

    The result is not claimed to be uniform over all valid orders. The only
    property that is needed is that every required edge points forward.
    """
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(required_edges)
    if graph.number_of_nodes() != len(nodes):
        raise ValueError("nodes must be unique, and required_edges may use only these nodes")
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("required_edges create a directed cycle")

    # waiting[node]: how many required parents of the node are not yet placed.
    # available: the nodes with no parent left to wait for. The list is kept
    # sorted so that the same seed gives the same order in every Python process.
    waiting = dict(graph.in_degree())
    available = sorted((node for node in nodes if waiting[node] == 0), key=repr)
    order: list[Hashable] = []

    while available:
        # Place one available node, chosen with equal chance.
        node = available.pop(rng.randrange(len(available)))
        order.append(node)
        # Its children wait for one parent fewer. A child that waits for no
        # parent becomes available.
        for child in graph.successors(node):
            waiting[child] -= 1
            if waiting[child] == 0:
                available.append(child)
        available.sort(key=repr)

    return order


def sample_feasible_code(nodes: Sequence[Hashable], **kwargs) -> list[int]:
    """Sample a feasible DAG and return it as a chromosome.

    ``kwargs`` are the keyword arguments of :func:`sample_feasible_dag`.
    """
    return encode_dag(sample_feasible_dag(nodes, **kwargs), nodes)


# ----------------------------------------------------------------------
# The control of the initialization experiment: raw chromosome, then repair
# ----------------------------------------------------------------------
def sample_raw_repaired_code(
    nodes: Sequence[Hashable],
    *,
    edge_weights: Mapping[Edge, float],
    required_edges: Iterable[Edge] = (),
    forbidden_edges: Iterable[Edge] = (),
    search_space: Iterable[Edge] = (),
    max_indegree: int | None = None,
    edge_selection: str = "mutual_info",
    repair_operation: str = "reverse_then_delete",
    edge_prob: float = 0.2,
    rng: random.Random,
    repair_rng: random.Random,
) -> tuple[list[int], RepairStats]:
    """Sample a chromosome without regard to feasibility, then repair it.

    This function exists for the initialization experiment of the paper. It
    should not be the default, because repair then shapes the first population.

    Two random streams are used: ``rng`` draws the raw chromosome, and
    ``repair_rng`` is used by repair. Returns ``(code, repair_stats)``.

    Density
    -------
    Each pair of nodes is adjacent with probability ``edge_prob``, the same
    probability that :func:`sample_feasible_dag` uses. So the raw chromosome
    has the same expected number of edges as a feasible sample. This match
    holds *before* repair. Repair deletes an edge when it cannot reverse it,
    so the repaired chromosome can have fewer edges. The estimator reports the
    number of edges of the first population (``initial_population_summary_``)
    so that the two arms can be compared on this point.
    """
    _check_probability(edge_prob)
    raw = _sample_raw_code(code_length(len(nodes)), edge_prob, rng)
    # The raw chromosome may contain cycles and may violate the constraints.
    # Repair converts it into a feasible DAG.
    return repair_code(
        raw,
        nodes,
        edge_weights,
        required_edges=required_edges,
        forbidden_edges=forbidden_edges,
        search_space=search_space,
        max_indegree=max_indegree,
        edge_selection=edge_selection,
        repair_operation=repair_operation,
        rng=repair_rng,
    )


def _sample_raw_code(length: int, edge_prob: float, rng: random.Random) -> list[int]:
    """Return ``length`` loci: 0 with probability ``1 - edge_prob``, else 1 or 2.

    A locus drawn with equal chance from {0, 1, 2} would make two thirds of the
    pairs adjacent. Drawing the adjacency first keeps the density at
    ``edge_prob``.
    """
    raw = []
    for _ in range(length):
        if rng.random() >= edge_prob:
            raw.append(0)  # no adjacency for this pair
        else:
            raw.append(1 if rng.random() < 0.5 else 2)  # either direction
    return raw


def _check_probability(edge_prob: float) -> None:
    """Raise ``ValueError`` when ``edge_prob`` is not a probability."""
    if not 0 <= edge_prob <= 1:
        raise ValueError("edge_prob must lie in [0, 1]")
