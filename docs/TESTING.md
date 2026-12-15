# Testing layers

The repository distinguishes tests that can run without pgmpy and DEAP from true integration
tests. Items 1 to 9 need neither package.

1. **Encoding tests** (`tests/test_encoding.py`) verify the triangular index and exact DAG round
   trips.
2. **Constraint tests** (`tests/test_constraints.py`) verify the definition of a feasible graph:
   one graph that meets the five conditions, one graph for each condition that it breaks, and the
   constraints that are rejected because no graph can satisfy them.
3. **Initialization tests** (`tests/test_initialization.py`) verify the randomized topological
   order, the hard constraints in feasible-DAG sampling, reproducibility for a fixed seed, and the
   edge density of the raw-chromosome control before repair.
4. **Repair tests** (`tests/test_repair.py`) exercise delete, safe reversal, reversal fallback,
   required/forbidden edges, search-space restrictions, maximum indegree, fixed-seed random repair,
   and the bound on the number of cycle-breaking iterations.
5. **Random-stream tests** (`tests/test_rng.py`) verify that the child streams do not advance one
   another and that Python's global random state is restored after the evolutionary loop.
6. **Recovery-metric tests** (`tests/test_metrics.py`) verify skeleton, v-structure, and CPDAG
   pair-state comparisons without relying on a particular pgmpy metric implementation.
7. **Benchmark tests** (`tests/test_benchmark_protocol.py`, `tests/test_recovery_design.py`) verify
   block seeds, row keys, CSV schema guards, and the arms of the two paper experiments.
8. **Hard-knowledge tests** (`tests/test_hard_knowledge.py`) verify that the benchmark stops when a
   learned graph lacks a required edge or contains a forbidden edge.
9. **Paper-statement tests** (`tests/test_paper_statements.py`) verify statements of the paper that
   the files above do not check: a reversal is refused when a hard constraint excludes it, the
   initializer draws a new node order for every graph, the four random streams of one seed differ,
   precision, recall and F1 each use their own denominator, and the CPDAG distance counts every
   kind of disagreement once. Each test names the section of the paper that makes the statement.
10. **DEAP-layer tests** (`tests/test_deap_layer.py`) verify the toolbox and the individual class.
    These require DEAP to be installed.
11. **pgmpy integration tests** (`tests/test_pgmpy_integration.py`) instantiate `GeneticSearch`,
    use pgmpy `BDeu` and `ExpertKnowledge`, and verify pgmpy-style fitted attributes. These require
    pgmpy and DEAP to be installed.
12. **Search-loop tests** (`tests/test_search_loop.py`) run whole fits and verify the statements of
    the paper about the evolutionary loop: the default budget, early stopping, elitism, the score
    cache, repair of modified offspring only, the default mutation rate, and the separation of the
    repair stream from the stream of crossover and mutation. These require pgmpy and DEAP to be
    installed.
13. **Metric tests on pgmpy objects** (`tests/test_metrics_with_pgmpy.py`) verify the CPDAG
    pair-state distance on the `DAG` and `PDAG` objects of the installed pgmpy. pgmpy does not
    store a `PDAG` in the same way in every version, and the tests of item 6 use networkx graphs
    only. These require pgmpy to be installed.
14. **GitHub Actions** installs the declared package dependencies and runs all tests on supported
    Python versions. A second job runs them against pgmpy's development branch.

The DAG-recovery benchmark is intentionally separate from unit tests because a recovery result is an
empirical research output, not a deterministic software invariant.
