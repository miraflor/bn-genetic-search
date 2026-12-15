# Validation record

This file records what has actually been executed: for v0.4.0 in August 2026, and for v0.5.0 in
December 2026.

## v0.4.0: executed in the build environment

- `PYTHONPATH=src pytest -q`: **33 passed, 2 skipped**.
- The two skipped modules are the DEAP-specific integration test and the true pgmpy+DEAP estimator
  integration suite because those external packages are not installed in the build runtime.
- Repair stress test: **5,000** random directed graphs; every result was acyclic and the observed
  number of cycle-breaking iterations never exceeded the input edge count.
- Feasible-initialization stress test: **1,000** constrained random DAGs; every result was acyclic,
  retained all required edges, excluded all forbidden edges, and respected `max_indegree`.
- All Python sources compile with `compileall` as part of the release checks.
- The project builds successfully as a wheel with the locally available build toolchain.
- Benchmark protocol now uses model-name-derived stable seeds, density-matched initialization arms,
  deterministic within-block arm shuffling, fresh per-arm BDeu score objects, and CSV schema guards.

## v0.4.0: CI validation after push

GitHub Actions completed successfully on 21 August 2026. The full test suite passed
against the released pgmpy dependency on Python 3.10, 3.11, 3.12, 3.13, and 3.14.
The separate compatibility job against pgmpy's current `dev` branch also passed.

## v0.4.0: interpretation

The dependency-light local suite validates the algorithmic helpers and invariants,
while the successful GitHub Actions matrix validates the pgmpy+DEAP estimator
integration across the supported Python versions and against pgmpy's development
branch at the time of testing. These software checks do not establish superiority
in DAG recovery; that remains the purpose of the pre-specified benchmark study.

## v0.5.0: review on 15 December 2026

Executed after the changes listed under 0.5.0 in `CHANGELOG.md`, with Python 3.13.18,
pgmpy 1.1.2, DEAP 1.4.4, NumPy 2.5.3, pandas 3.0.5, NetworkX 3.7, and scikit-learn 1.9.1.

### Tests and build

- `PYTHONPATH=src pytest -q`: **79 passed** with pgmpy 1.1.2, and **79 passed** with pgmpy's
  development branch (see below). With pgmpy and DEAP hidden from the interpreter:
  **59 passed, 4 modules skipped**.
- `python -m compileall -q src benchmarks tests` and `python -m build` both succeeded, and the
  build printed no deprecation warning.

### The restructured code returns the same results

The source was restructured into short functions. The following comparisons were made between the
code of v0.4.0 and the restructured code.

- 42 `GeneticSearch` configurations returned identical fitted results, under two values of
  `PYTHONHASHSEED`. The comparison covers the learned graph with its node and edge order, the
  scores, the history of every generation, the repair counts, the order of the score cache, and
  the names and types of the fitted attributes. The same 42 configurations were also identical
  under pgmpy's development branch.
- The benchmark runner wrote identical rows, in the same order and with the same header, for 80
  fits (two local networks, two sample sizes, two replicates, five arms, without and with hard
  knowledge). Only the column `runtime_seconds` differs.
- Repair stress test: **5,000** random directed graphs, half of them with random required edges,
  forbidden edges, search-space whitelists, and indegree limits, across the four combinations of
  edge selection and repair operation. Every result was acyclic and satisfied its constraints, and
  the number of cycle-breaking iterations never exceeded the number of edges entering the cycle
  loop. The results were identical to those of v0.4.0.
- Initialization stress test: **1,000** constrained draws from each initializer; every result was
  feasible, and the results were identical to those of v0.4.0.
- Running time: 1,500 repairs and one whole fit, each on 20 and on 37 variables, were timed three
  times for both versions. The differences between the versions were not larger than the
  differences between repeated measurements of one version.

Not identical by intention: the messages of the errors for contradictory constraints now have one
wording in initialization and in repair, and invalid settings that are `NaN` are now rejected.

### Do the tests detect conceptual errors?

40 deliberate errors were inserted into the source, one at a time, and the test suite was run on
each. Examples: no elitism, no score cache, repair drawing from the random stream of crossover and
mutation, a reversal that ignores forbidden edges, precision divided by the wrong count, a
distance that does not count extra edges.

- With only the 43 tests that existed before this review, 24 of the 40 errors passed unnoticed.
  Seven of the 24 are in defensive checks: the confirmation that a result is feasible, the
  rejection of an unknown node in a constraint, and the hard-knowledge check of the benchmark. The
  other 17 are in behaviour that the paper describes: 9 in the evolutionary loop and its random
  streams, 3 in the CPDAG pair-state distance, 2 in the conditions for a reversal, 2 in the
  precision and F1 formulas, and 1 in the initializer.
- With the tests of this review, every one of the 40 errors makes at least one test fail.
- The 16 tests of `tests/test_paper_statements.py` and `tests/test_search_loop.py` also pass on
  the unmodified code of v0.4.0. The statements of the paper that they check were therefore true of
  v0.4.0 as well; no test had checked them.

### pgmpy's development branch

The compatibility job of GitHub Actions installs pgmpy's development branch. The branch was
installed for this review at commit `3db42f44ba3c` (fetched on 15 December 2026). It reports the
same version number, 1.1.2, as the release.

- v0.4.0 against this commit: **42 passed, 1 failed**. pgmpy renamed the tag that tells which kinds
  of data a score supports (`supported_datatype` became `data_types`). The check that refuses
  mutual-information repair for a continuous score read the old name only, and so it did nothing.
  The check now reads both names (`data_types_of` in `_pgmpy_compat.py`).
- The CPDAG pair-state distance, the primary metric of the paper, was wrong on this commit, and no
  test failed. pgmpy's `PDAG` is now an undirected multigraph: its `has_edge(u, v)` is true in both
  directions for every edge, also for a directed one. The metric read the direction of an edge
  through `has_edge`, so it saw every edge of a `PDAG` as undirected. On 1,500 random pairs of
  DAGs with 3 to 6 nodes, the distance between the two CPDAGs was wrong for 743 pairs and always
  too small (mean 4.21, correct mean 5.33). The metric tests used networkx graphs, never a pgmpy
  `PDAG`, and so they passed.
- The metric now reads `directed_edges` and `undirected_edges` of a pgmpy `PDAG`, which both
  versions provide. With pgmpy 1.1.2 and with the development branch, it equals a brute-force
  CPDAG distance in 3,000 of 3,000 comparisons. With pgmpy 1.1.2, the functions of `metrics.py`
  return the same values as in v0.4.0 in 7,500 of 7,500 comparisons.
  `tests/test_metrics_with_pgmpy.py` now tests the metric on pgmpy's own objects.
- A results file of the benchmark cannot show which of the two pgmpy builds produced it, because
  both report version 1.1.2 in the column `pgmpy_version`.

### Starting density of the two initialization arms

Mean number of edges in a graph of generation zero at `edge_prob = 0.2`, 200 graphs for each arm.
The control is the raw chromosome after repair with the lowest-MI edge and reverse-then-delete.

| variables | feasible-DAG arm | raw-chromosome control | the control has |
|---:|---:|---:|---:|
| 8 | 5.8 | 5.7 | 1.5% fewer edges |
| 20 | 38.2 | 37.0 | 3.2% fewer edges |
| 27 | 71.0 | 63.7 | 10.3% fewer edges |
| 37 | 132.8 | 110.2 | 17.1% fewer edges |

The two arms have the same expected number of edges before repair. They differ after repair,
because repair deletes the cycle edges that it cannot reverse. The row for 8 variables uses a local
copy of the Asia network. The other rows use random networks of these sizes, not the benchmark
networks of the paper; the number of deletions depends mainly on the number of variables and on
`edge_prob`.

### GitHub Actions after push

Run 49514256962, for commit `3c16db5` on 15 December 2026, passed in every job: 79 tests on
Python 3.10, 3.11, 3.12, 3.13 and 3.14 with pgmpy 1.1.2, and 79 tests in the job against pgmpy's
development branch at commit `3db42f44ba3c`. The Python 3.13 job also built the wheel and the
source distribution. Version 0.5.0 differs from that commit only in its version number and in its
documentation.

For version 0.5.0 itself (commit `8043cd0`, tag `v0.5.0`), runs 49525250731 (the push to `main`) and
49525519373 (the push of the tag) passed in every job on 15 December 2026, with the same test counts
and the same commit of pgmpy's development branch.

### Limits of this review

- The benchmark runner was exercised only on local copies of small networks, because pgmpy's
  example networks could not be downloaded in the review environment.
