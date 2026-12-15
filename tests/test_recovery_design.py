"""Tests for the experimental design, independent of benchmark outcomes.

The arms are defined in ``benchmarks/_protocol.py``. That file imports neither
pgmpy nor DEAP, so these tests run in a minimal environment.
"""

import importlib.util
from pathlib import Path

PROTOCOL_PATH = Path(__file__).resolve().parents[1] / "benchmarks" / "_protocol.py"
SPEC = importlib.util.spec_from_file_location("benchmark_design", PROTOCOL_PATH)
protocol = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(protocol)


def _settings(arm):
    """Return the three settings that define an arm, as one comparable tuple."""
    return (arm["initialization"], arm["edge_selection"], arm["operation"])


def test_repair_factorial_has_four_distinct_arms_without_importing_pgmpy():
    arms = protocol.experiment_arms("repair")

    # Initialization is held fixed at feasible-DAG sampling.
    assert {arm["initialization"] for arm in arms} == {"feasible_dag"}

    # The two repair factors are fully crossed: 2 x 2 = 4 arms, each once.
    expected = sorted(
        (edge_selection, operation)
        for edge_selection in ("random", "mutual_info")
        for operation in ("delete", "reverse_then_delete")
    )
    assert sorted((arm["edge_selection"], arm["operation"]) for arm in arms) == expected


def test_initialization_ablation_has_two_arms():
    arms = protocol.experiment_arms("initialization")

    # Only the construction of generation zero differs between the two arms.
    assert sorted(arm["initialization"] for arm in arms) == [
        "feasible_dag",
        "random_chromosome_repair",
    ]
    # Repair is held fixed at the proposed operator.
    assert {(arm["edge_selection"], arm["operation"]) for arm in arms} == {
        ("mutual_info", "reverse_then_delete")
    }

    # The proposed arm belongs to both experiments and is run once, so
    # ``--experiment all`` has five distinct configurations, not six.
    every = protocol.experiment_arms("all")
    assert len(every) == 5
    assert len({_settings(arm) for arm in every}) == 5
    shared = [arm for arm in every if arm["analysis_roles"] == {"initialization", "repair"}]
    assert [_settings(arm) for arm in shared] == [
        ("feasible_dag", "mutual_info", "reverse_then_delete")
    ]
