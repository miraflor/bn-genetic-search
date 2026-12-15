"""Compact chromosome representation used by :class:`GeneticSearch`.

The representation was first used in the author's Java prototype (2016-2017)
and kept in the Python implementation (2018-2019, revisited in 2022).
For each unordered pair of variables {X_i, X_j}, i < j, one ternary locus is
stored:

    0  -> no adjacency
    1  -> X_i -> X_j
    2  -> X_j -> X_i

This representation is not claimed as novel by itself. Its practical value is
that self-loops and directed 2-cycles are impossible by construction while a
candidate structure needs only n(n-1)/2 loci.

Words used throughout the package
---------------------------------
nodes
    The variables in one fixed order (the column order of the data). The
    positions ``i`` and ``j`` below always refer to this order.
locus
    One position of the chromosome. It belongs to one unordered pair of nodes.
code, chromosome
    The list of all loci. For ``n`` nodes it has ``n * (n - 1) / 2`` entries.
encode, decode
    Graph to code, and code to graph.

Order of the loci
-----------------
The pairs are listed row by row: first every pair that starts at node 0, then
every pair that starts at node 1, and so on. This is the order in which
``itertools.combinations(nodes, 2)`` lists the pairs. For four nodes A, B, C, D:

    position   0     1     2     3     4     5
    pair       A B   A C   A D   B C   B D   C D

    code [1, 0, 2, 0, 0, 1]  is the graph  A -> B,  D -> A,  C -> D

A code cannot hold a self-loop or a 2-cycle, but it can hold a longer cycle:
``[1, 0, 2, 0, 1, 0]`` is A -> B, D -> A, B -> D. Removing such cycles is the
job of ``_repair.py``.

What is in this file, in reading order: ``code_length``, ``locus_index``,
``encode_dag``, ``decode_code``.
"""
from __future__ import annotations

from collections.abc import Hashable, Sequence
from itertools import combinations

import networkx as nx

Node = Hashable


def code_length(n_nodes: int) -> int:
    """Return the number of ternary loci required for ``n_nodes`` variables."""
    if n_nodes < 0:
        raise ValueError("n_nodes must be non-negative")
    return n_nodes * (n_nodes - 1) // 2


def locus_index(i: int, j: int, n_nodes: int) -> int:
    """Return the chromosome position for unordered pair ``(i, j)``.

    ``i`` and ``j`` are positions in the fixed node ordering and must satisfy
    ``0 <= i < j < n_nodes``. Keeping this calculation in one helper makes the
    encoding auditable and avoids subtly different triangular-index formulas in
    mutation, constraint, and repair code.

    How the formula is built: row ``r`` (the pairs that start at node ``r``)
    holds ``n_nodes - 1 - r`` loci. The rows before row ``i`` therefore hold
    ``i * n_nodes - i * (i + 1) / 2`` loci in total. Inside row ``i``, the pair
    ``(i, j)`` is at offset ``j - i - 1``.
    """
    if not 0 <= i < j < n_nodes:
        raise ValueError("expected 0 <= i < j < n_nodes")
    return i * n_nodes - i * (i + 1) // 2 + (j - i - 1)


def encode_dag(graph: nx.DiGraph, nodes: Sequence[Node]) -> list[int]:
    """Encode a directed graph using the triangular ternary representation.

    The function accepts any ``networkx``-compatible directed graph, but rejects
    self-loops, unknown nodes, and opposite edges between the same pair because
    those states cannot be represented by a single ternary locus.
    """
    if len(set(nodes)) != len(nodes):
        raise ValueError("nodes must be unique")

    # index: node -> its position in the fixed order.  code: all loci, 0 so far.
    index = {node: i for i, node in enumerate(nodes)}
    code = [0] * code_length(len(nodes))

    for u, v in graph.edges():
        if u == v:
            raise ValueError("self-loops cannot be represented")
        if u not in index or v not in index:
            raise ValueError(f"edge ({u!r}, {v!r}) contains a node outside nodes")

        # The locus belongs to the pair (i, j) with i < j. The value says
        # which way the edge u -> v runs relative to that pair:
        # 1 when u comes first in the node order, 2 when v comes first.
        iu, iv = index[u], index[v]
        if iu < iv:
            i, j, value = iu, iv, 1
        else:
            i, j, value = iv, iu, 2

        # A locus that is already set means the graph has both u -> v and
        # v -> u, which one locus cannot hold.
        pos = locus_index(i, j, len(nodes))
        if code[pos] != 0:
            raise ValueError(f"both edge directions are present between {u!r} and {v!r}")
        code[pos] = value

    return code


def decode_code(code: Sequence[int], nodes: Sequence[Node]) -> nx.DiGraph:
    """Decode a ternary chromosome into a ``networkx.DiGraph``."""
    expected = code_length(len(nodes))
    if len(code) != expected:
        raise ValueError(f"expected chromosome length {expected}; got {len(code)}")
    if any(value not in (0, 1, 2) for value in code):
        raise ValueError("chromosome values must be 0, 1, or 2")

    # Every node is added first, so a node without edges is still in the graph.
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)

    # ``combinations(nodes, 2)`` lists the pairs in the order of the loci, with
    # the earlier node first. So each locus is read together with its pair.
    for value, (first, second) in zip(code, combinations(nodes, 2)):
        if value == 1:
            graph.add_edge(first, second)
        elif value == 2:
            graph.add_edge(second, first)
    return graph
