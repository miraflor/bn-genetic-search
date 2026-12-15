"""Tests for the check that a learned graph respects the hard knowledge.

The check is in ``benchmarks/_protocol.py``. That file imports neither pgmpy
nor DEAP, so these tests run in a minimal environment.
"""

import importlib.util
from pathlib import Path

import pytest

PROTOCOL_PATH = Path(__file__).resolve().parents[1] / "benchmarks" / "_protocol.py"
SPEC = importlib.util.spec_from_file_location("benchmark_hard_knowledge", PROTOCOL_PATH)
protocol = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(protocol)

LEARNED = [("A", "B"), ("B", "C")]


def test_a_graph_that_respects_the_knowledge_passes():
    protocol.check_hard_knowledge(LEARNED, required={("A", "B")}, forbidden={("C", "A")})
    # Without hard knowledge nothing can fail.
    protocol.check_hard_knowledge(LEARNED, required=set(), forbidden=set())


def test_a_missing_required_edge_stops_the_run():
    with pytest.raises(RuntimeError, match=r"missing: \[\('A', 'C'\)\]"):
        protocol.check_hard_knowledge(LEARNED, required={("A", "C")}, forbidden=set())


def test_a_forbidden_edge_that_is_present_stops_the_run():
    with pytest.raises(RuntimeError, match=r"present: \[\('B', 'C'\)\]"):
        protocol.check_hard_knowledge(LEARNED, required=set(), forbidden={("B", "C")})
