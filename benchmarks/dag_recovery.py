"""Resumable DAG-recovery experiments for the paper (Section 5).

The runner intentionally separates two scientific questions:

A. Initialization: does feasible-DAG initialization outperform generating raw
   ternary chromosomes and repairing generation zero?
B. Repair: with feasible initialization fixed, what are the main and interaction
   effects of information-guided edge selection and safe reversal?

Examples
--------
Run a small smoke benchmark:

    python benchmarks/dag_recovery.py --experiment all --models asia --samples 500 --replicates 2

Run the design proposed in the paper:

    python benchmarks/dag_recovery.py --experiment all \
        --models asia child insurance alarm \
        --samples 500 2000 10000 --replicates 20

Rows are appended as soon as a condition finishes. Re-running the same command
skips completed conditions, making long experiments resumable.

pgmpy 1.1.2 fetches its example networks from the Hugging Face Hub, so loading
a network needs internet access, at least the first time on a machine.

How this file is organized
--------------------------
One *block* is one model, one sample size and one replicate. Every arm of a
block sees the same dataset and the same seed. The functions appear in this
order:

    main               one block per model, sample size and replicate
    run_block          one dataset, then one fit per arm
    fit_arm            one fit of GeneticSearch
    condition_fields   the columns that identify one fit
    recovery_fields    the columns that compare the graph with the truth
    search_fields      the columns that describe the search

After them come the helpers that prepare a block, and the command line.

The parts of the protocol that need neither pgmpy nor DEAP are in
``_protocol.py``: the arms, the seed of a block, the check of the hard
knowledge, and the reading and writing of the results file.
"""
from __future__ import annotations

import argparse
import random
import time
from importlib.metadata import PackageNotFoundError, version
from itertools import permutations
from pathlib import Path
from typing import NamedTuple

from _protocol import (  # direct-script sibling import
    BENCHMARK_PROTOCOL,
    append_row,
    block_seed,
    check_hard_knowledge,
    experiment_arms,
    read_done,
    row_key,
)
from pgmpy.causal_discovery import ExpertKnowledge
from pgmpy.example_models import load_model
from pgmpy.metrics import SHD
from pgmpy.structure_score import BDeu

from bn_genetic_search import GeneticSearch
from bn_genetic_search import __version__ as SOFTWARE_VERSION
from bn_genetic_search.metrics import (
    cpdag_pairwise_distance,
    skeleton_precision_recall_f1,
    v_structure_precision_recall_f1,
)


class Truth(NamedTuple):
    """The network that generates the data of one model."""

    name: str
    # The pgmpy network with its probability tables. It simulates the data.
    model: object
    # Its graph, and the CPDAG of the Markov equivalence class of that graph.
    dag: object
    cpdag: object


# ----------------------------------------------------------------------
# The experiment
# ----------------------------------------------------------------------
def main():
    """Run the requested experiment and append one CSV row per finished fit."""
    args = parse_arguments()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # done: the conditions already in the results file. They are skipped.
    done = read_done(args.output)

    for model_name in args.models:
        truth = load_truth(model_name)
        for n_samples in args.samples:
            for replicate in range(args.replicates):
                run_block(truth, n_samples, replicate, args, done)


def run_block(truth: Truth, n_samples: int, replicate: int, args, done: set) -> None:
    """Run every arm of one block that is not finished yet.

    Everything that could differ between arms by accident is fixed here, once
    per block: the seed, the dataset and the hard knowledge. An arm changes
    only its own settings.
    """
    seed = block_seed(truth.name, n_samples, replicate)
    data = simulate_data(truth.model, n_samples, seed)
    expert, required, forbidden = constraint_sample(
        truth.dag, args.knowledge_fraction, seed ^ 0xA5A5A5A5
    )

    for arm in arms_in_run_order(args.experiment, seed ^ 0x6C8E9CF5):
        # The fields that identify this condition. They are also the first
        # columns of its result row.
        identity = condition_fields(args, truth.name, n_samples, replicate, arm)
        if row_key(identity) in done:
            continue  # finished in an earlier run of this command

        search, elapsed = fit_arm(data, expert, arm, seed, args)
        # The paper states that every learned graph respects the hard
        # knowledge (Section 5.4). A graph that does not stops the run here.
        check_hard_knowledge(search.dag_.edges(), required, forbidden)

        row = {
            **identity,
            "seed": seed,
            **recovery_fields(truth, search.dag_),
            "required_edges": len(required),
            "forbidden_edges": len(forbidden),
            **search_fields(search),
            "runtime_seconds": elapsed,
        }
        append_row(args.output, row)
        done.add(row_key(row))
        print(
            row_key(row),
            f"CPDAG-distance={row['cpdag_pairwise_distance']}",
            f"skeleton-F1={row['skeleton_f1']:.3f}",
            f"{elapsed:.2f}s",
        )


def fit_arm(data, expert, arm: dict, seed: int, args):
    """Fit one arm on the data of its block. Returns ``(search, seconds)``.

    The time includes building the score. A new score object is built for
    every arm, so that the cache inside pgmpy's score is empty at the start
    and an earlier arm cannot make a later arm faster.
    """
    start = time.perf_counter()
    score = BDeu(data, equivalent_sample_size=args.equivalent_sample_size)
    search = GeneticSearch(
        scoring_method=score,
        expert_knowledge=expert,
        return_type="dag",
        initialization=arm["initialization"],
        population_size=args.population_size,
        max_iter=args.max_iter,
        patience=args.patience,
        edge_prob=args.edge_prob,
        repair_edge_selection=arm["edge_selection"],
        repair_operation=arm["operation"],
        random_state=seed,
        show_progress=False,
    ).fit(data)
    return search, time.perf_counter() - start


# ----------------------------------------------------------------------
# The columns of a result row
# ----------------------------------------------------------------------
def condition_fields(args, model_name: str, n_samples: int, replicate: int, arm: dict) -> dict:
    """Return the columns that identify one condition (one fit)."""
    return {
        "benchmark_protocol": BENCHMARK_PROTOCOL,
        "software_version": SOFTWARE_VERSION,
        "pgmpy_version": _installed_version("pgmpy"),
        "deap_version": _installed_version("deap"),
        "analysis_roles": "+".join(sorted(arm["analysis_roles"])),
        "model": model_name,
        "n_samples": n_samples,
        "replicate": replicate,
        "initialization": arm["initialization"],
        "edge_selection": arm["edge_selection"],
        "operation": arm["operation"],
        "knowledge_fraction": args.knowledge_fraction,
        "edge_prob": args.edge_prob,
        "population_size": args.population_size,
        "max_iter": args.max_iter,
        "patience": args.patience,
        "equivalent_sample_size": args.equivalent_sample_size,
    }


def recovery_fields(truth: Truth, learned_dag) -> dict:
    """Return the columns that compare the learned graph with the true one.

    The primary outcome of the paper is the CPDAG pair-state distance: the
    number of pairs of variables whose state differs between the two CPDAGs.
    """
    distance = cpdag_pairwise_distance(truth.cpdag, learned_dag.to_pdag())
    n_nodes = len(truth.dag.nodes())
    n_pairs = n_nodes * (n_nodes - 1) // 2
    skeleton = skeleton_precision_recall_f1(truth.dag, learned_dag)
    vstructures = v_structure_precision_recall_f1(truth.dag, learned_dag)
    return {
        "dag_shd": SHD()(true_causal_graph=truth.dag, est_causal_graph=learned_dag),
        "cpdag_pairwise_distance": distance,
        "cpdag_pairwise_distance_normalized": distance / n_pairs if n_pairs else 0.0,
        "skeleton_precision": skeleton.precision,
        "skeleton_recall": skeleton.recall,
        "skeleton_f1": skeleton.f1,
        "vstructure_precision": vstructures.precision,
        "vstructure_recall": vstructures.recall,
        "vstructure_f1": vstructures.f1,
        "true_edges": truth.dag.number_of_edges(),
        "estimated_edges": learned_dag.number_of_edges(),
    }


def search_fields(search: GeneticSearch) -> dict:
    """Return the columns that describe the search itself.

    The groups, in order: the score and the budget, generation zero, repair in
    generation zero, repair in the later generations, repair in total.
    """
    first = search.initial_population_summary_
    initial = search.initialization_repair_stats_
    evolution = search.evolution_repair_stats_
    total = search.repair_stats_
    return {
        "best_score": search.best_score_,
        "generations": search.n_iter_,
        "score_evaluations": search.n_score_evaluations_,
        "initial_best_score": first["best_score"],
        "initial_mean_score": first["mean_score"],
        "initial_mean_edges": first["mean_edges"],
        "initial_min_edges": first["min_edges"],
        "initial_max_edges": first["max_edges"],
        "initial_unique_structures": first["unique_structures"],
        "initial_repair_calls": initial["calls"],
        "initial_cycles_found": initial["cycles_found"],
        "initial_reversals": initial["reversals"],
        "initial_cycle_deletions": initial["cycle_deletions"],
        "evolution_repair_calls": evolution["calls"],
        "evolution_cycles_found": evolution["cycles_found"],
        "evolution_reversals": evolution["reversals"],
        "evolution_cycle_deletions": evolution["cycle_deletions"],
        "repair_calls": total["calls"],
        "cycles_found": total["cycles_found"],
        "reversals": total["reversals"],
        "cycle_deletions": total["cycle_deletions"],
        "forbidden_deletions": total["forbidden_deletions"],
        "indegree_deletions": total["indegree_deletions"],
    }


# ----------------------------------------------------------------------
# What a block needs: the truth, the data, the arms, the hard knowledge
# ----------------------------------------------------------------------
def load_truth(model_name: str) -> Truth:
    """Load one benchmark network and compute the CPDAG of its graph."""
    model = load_model(f"bnlearn/{model_name}")
    true_dag = model.copy()
    return Truth(model_name, model, true_dag, true_dag.to_pdag())


def simulate_data(model, n_samples: int, seed: int):
    """Sample one dataset from the true network, with its columns sorted.

    pgmpy's ``simulate`` returns the columns in an order that differs between
    Python processes. The loci of a chromosome follow the column order, so the
    order must be the same in every run. Otherwise a run that is resumed
    would search a permuted space, and the arms of a block would not be
    comparable.
    """
    data = model.simulate(n_samples=n_samples, seed=seed, show_progress=False)
    return data[sorted(data.columns, key=str)]


def arms_in_run_order(experiment: str, seed: int) -> list[dict]:
    """Return the arms of the experiment in a random order fixed by the seed.

    The order changes from block to block, so that no arm always runs first.
    This matters for the comparison of runtimes.
    """
    arms = experiment_arms(experiment)
    random.Random(seed).shuffle(arms)
    return arms


def constraint_sample(true_dag, fraction: float, seed: int):
    """Create correct required/forbidden knowledge for mechanism validation.

    This is not a primary experiment of the paper. It exists to verify that the
    implementation preserves pgmpy-style hard knowledge and to support a later
    journal extension.

    Returns ``(expert_knowledge, required, forbidden)``. With ``fraction <= 0``
    there is no knowledge: the result is ``(None, set(), set())``.
    """
    if fraction <= 0:
        return None, set(), set()

    rng = random.Random(seed)

    # Required edges: a random subset of the true edges, at least one.
    true_edges = sorted(true_dag.edges(), key=repr)
    n_required = min(len(true_edges), max(1, round(fraction * len(true_edges))))
    required = set(rng.sample(true_edges, n_required))

    # Forbidden edges: the same number of directed edges that the true graph
    # does not have. The reverse of a true edge counts as absent.
    nodes = list(true_dag.nodes())
    true_edge_set = set(true_edges)
    absent_directions = [
        edge for edge in permutations(nodes, 2) if edge not in true_edge_set
    ]
    n_forbidden = min(len(absent_directions), n_required)
    forbidden = set(rng.sample(absent_directions, n_forbidden))

    expert = ExpertKnowledge(required_edges=required, forbidden_edges=forbidden)
    return expert, required, forbidden


def _installed_version(distribution: str) -> str:
    """Return the installed version of a distribution, for the result rows."""
    try:
        return version(distribution)
    except PackageNotFoundError:
        return "source-tree"


# ----------------------------------------------------------------------
# The command line
# ----------------------------------------------------------------------
def parse_arguments():
    """Read the command line, check it, and return the arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment",
        choices=["initialization", "repair", "all"],
        default="all",
    )
    parser.add_argument(
        "--models", nargs="+", default=["asia", "child", "insurance", "alarm"]
    )
    parser.add_argument(
        "--samples", nargs="+", type=int, default=[500, 2000, 10000]
    )
    parser.add_argument("--replicates", type=int, default=20)
    parser.add_argument(
        "--output", type=Path, default=Path("results/dag_recovery.csv")
    )
    parser.add_argument("--population-size", type=int, default=100)
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--edge-prob", type=float, default=0.2)
    parser.add_argument(
        "--equivalent-sample-size",
        type=float,
        default=10.0,
        help="BDeu equivalent sample size; fixed across all benchmark arms.",
    )
    parser.add_argument(
        "--knowledge-fraction",
        type=float,
        default=0.0,
        help="Optional correct hard knowledge for validation/journal extensions.",
    )
    args = parser.parse_args()

    if args.replicates < 1:
        parser.error("--replicates must be at least 1")
    if any(value < 1 for value in args.samples):
        parser.error("all --samples values must be positive")
    if not 0.0 <= args.knowledge_fraction <= 1.0:
        parser.error("--knowledge-fraction must lie in [0, 1]")
    if args.equivalent_sample_size <= 0:
        parser.error("--equivalent-sample-size must be positive")
    return args


if __name__ == "__main__":
    main()
