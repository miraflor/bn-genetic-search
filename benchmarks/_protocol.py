"""Dependency-light reproducibility helpers for the DAG-recovery benchmark.

Nothing in this file imports pgmpy or DEAP, so the test suite can check the
benchmark protocol in a minimal environment.

What is in this file, in reading order:

- ``BENCHMARK_PROTOCOL``    the identifier written into every result row
- ``ARMS``                  the five algorithm configurations of the paper
- ``experiment_arms``       the arms that belong to one experiment
- ``block_seed``            the seed of one block (model, sample size, replicate)
- ``check_hard_knowledge``  a learned graph must respect the hard knowledge
- ``row_key``               the fields that identify one finished condition
- ``read_done``             the conditions already present in a results file
- ``append_row``            add one result row to a results file
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

# The identifier is hashed into every block seed (see ``block_seed``). Changing
# it therefore changes every simulated dataset, and results written before and
# after such a change must not be mixed in one analysis.
BENCHMARK_PROTOCOL = "wctp2026-v1"

# Five unique algorithm configurations support two overlapping contrasts.
# The proposed feasible+MI+safe-reversal arm belongs to *both* experiments,
# so ``--experiment all`` runs it once rather than duplicating an identical fit.
#
#   initialization experiment (paper, Experiment A): arm 1 against arm 2.
#       Only the construction of generation zero differs.
#   repair experiment (paper, Experiment B): arms 2 to 5.
#       Edge selection (random or lowest MI) x operation (delete or reverse).
#
# The names in the paper: arm 1 is I0, arm 2 is I1 and also MI-R, arm 3 is R-D,
# arm 4 is R-R, arm 5 is MI-D.
ARMS = [
    # Arm 1: the control of the initialization experiment.
    {
        "analysis_roles": {"initialization"},
        "initialization": "random_chromosome_repair",
        "edge_selection": "mutual_info",
        "operation": "reverse_then_delete",
    },
    # Arm 2: the proposed method, shared by both experiments.
    {
        "analysis_roles": {"initialization", "repair"},
        "initialization": "feasible_dag",
        "edge_selection": "mutual_info",
        "operation": "reverse_then_delete",
    },
    # Arms 3 to 5: the other three cells of the 2 x 2 repair design.
    {
        "analysis_roles": {"repair"},
        "initialization": "feasible_dag",
        "edge_selection": "random",
        "operation": "delete",
    },
    {
        "analysis_roles": {"repair"},
        "initialization": "feasible_dag",
        "edge_selection": "random",
        "operation": "reverse_then_delete",
    },
    {
        "analysis_roles": {"repair"},
        "initialization": "feasible_dag",
        "edge_selection": "mutual_info",
        "operation": "delete",
    },
]


def experiment_arms(experiment: str):
    """Return the arms of ``"initialization"``, of ``"repair"``, or of ``"all"``."""
    if experiment == "all":
        return list(ARMS)
    if experiment in {"initialization", "repair"}:
        return [arm for arm in ARMS if experiment in arm["analysis_roles"]]
    raise ValueError(experiment)


def block_seed(model_name: str, n_samples: int, replicate: int) -> int:
    """Return a stable 32-bit seed independent of CLI model ordering.

    Python's built-in ``hash`` is randomized between interpreter processes, so
    it is unsuitable for a resumable benchmark. Deriving the seed from the
    semantic block identity makes ``child`` generate the same dataset whether it
    is run alone or inside a longer ``--models`` list.
    """
    key = f"{BENCHMARK_PROTOCOL}|{model_name}|{n_samples}|{replicate}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big")


def check_hard_knowledge(learned_edges, required, forbidden) -> None:
    """Stop the run when a learned graph does not respect the hard knowledge.

    The paper (Section 5.4) states that every learned result must contain the
    required edges and none of the forbidden edges. ``learned_edges`` are the
    directed edges of the learned DAG. Without hard knowledge both sets are
    empty, and nothing can fail.
    """
    learned = set(learned_edges)
    missing = set(required) - learned
    present = set(forbidden) & learned
    if missing or present:
        raise RuntimeError(
            "the learned graph does not respect the hard knowledge: "
            f"required edges that are missing: {sorted(missing, key=repr)}; "
            f"forbidden edges that are present: {sorted(present, key=repr)}"
        )


def row_key(row):
    """Normalize the fields that uniquely identify one benchmark condition."""
    return (
        str(row.get("benchmark_protocol", "unknown")),
        str(row.get("software_version", "unknown")),
        str(row.get("pgmpy_version", "unknown")),
        str(row.get("deap_version", "unknown")),
        str(row["analysis_roles"]),
        str(row["model"]),
        int(row["n_samples"]),
        int(row["replicate"]),
        str(row["initialization"]),
        str(row["edge_selection"]),
        str(row["operation"]),
        str(row.get("knowledge_fraction", "0.0")),
        str(row.get("edge_prob", "0.2")),
        str(row.get("population_size", "100")),
        str(row.get("max_iter", "200")),
        str(row.get("patience", "20")),
        str(row.get("equivalent_sample_size", "10.0")),
    )


def read_done(path: Path):
    """Read completed condition keys, rejecting incompatible legacy schemas."""
    if not path.exists() or path.stat().st_size == 0:
        return set()
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or "analysis_roles" not in reader.fieldnames:
            raise ValueError(
                "Existing benchmark CSV uses an older/incompatible schema. "
                "Use a new --output path for this benchmark protocol."
            )
        return {row_key(row) for row in reader}


def append_row(path: Path, row: dict):
    """Append one result row without silently corrupting an older CSV schema."""
    fieldnames = list(row)
    first = not path.exists() or path.stat().st_size == 0

    if not first:
        with path.open(newline="", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            existing_header = next(reader, [])
        if existing_header != fieldnames:
            raise ValueError(
                "Existing benchmark CSV has a different schema. "
                "Use a new --output path (recommended after protocol/code changes) "
                "instead of mixing incompatible result rows."
            )

    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if first:
            writer.writeheader()
        writer.writerow(row)
