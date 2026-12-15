# Changelog

## 0.5.0 - 2026-12-15

- Version: 0.5.0. The benchmark writes the version into every result row and uses it to recognise
  finished conditions. Given a results file written by 0.4.0, the runner therefore runs every
  condition again and adds the new rows to the same file; the column `software_version` tells the
  two sets of rows apart.
- Documentation: the history of the ternary encoding and of the mutual-information repair now
  starts with the Java prototype of 2016-2017 (`reference/deap_2022_lineage.py`, `_encoding.py`,
  `_repair.py`), as in the paper and in the README. The development note in `README.md` includes
  the restructuring of December 2026. `docs/VALIDATION.md` records the GitHub Actions run of
  15 December 2026. The table of files in `README.md` uses the section titles of the paper.
- Readability: the source is restructured into short functions with one task each, and every file
  begins with a list of its contents in reading order. `GeneticSearch._fit` lists the steps of one
  search. Fitted results are unchanged: 42 estimator configurations and 80 benchmark fits were
  compared with v0.4.0 (see `docs/VALIDATION.md`).
- New module `_constraints.py`. Its class `Constraints` holds the four hard constraints and is the
  one definition of a feasible graph. Initialization and repair both use it; before, each had its
  own validation code.
- New module `_pgmpy_compat.py`. It holds the differences between pgmpy 1.1.2 and pgmpy's
  development branch, which were spread over the estimator before.
- Fixed for pgmpy's development branch: the CPDAG pair-state distance (`metrics.py`) saw every
  edge of a pgmpy `PDAG` as undirected, because that class is now an undirected multigraph. The
  distance was too small whenever two graphs differed in orientation only. The metric now reads
  the attributes `directed_edges` and `undirected_edges`, which pgmpy 1.1.2 also provides. Values
  under pgmpy 1.1.2 are unchanged.
- Fixed for pgmpy's development branch: mutual-information repair is refused again for a score
  that supports continuous or mixed data. pgmpy renamed the tag that the check reads.
- Repair now confirms that its result meets every hard constraint, not only that it is acyclic.
- Benchmark: in the hard-knowledge validation mode (`--knowledge-fraction`), the runner now stops
  when a learned graph lacks a required edge or contains a forbidden edge. The columns and the
  values of the output file are unchanged.
- Changed error messages. Contradictory constraints give the same message from initialization and
  from repair (for example, "an edge cannot be both required and forbidden"). A setting whose
  value is `NaN` is rejected at the start of `fit` with the message of that setting; before, `NaN`
  was accepted for `epsilon` and `patience`.
- Tests: 36 new tests in five new files (`tests/test_constraints.py`,
  `tests/test_hard_knowledge.py`, `tests/test_paper_statements.py`, `tests/test_search_loop.py`,
  `tests/test_metrics_with_pgmpy.py`). The third and the fourth check statements of the paper that
  no test checked before; the fifth tests the primary metric on pgmpy's own graph objects. Of the
  existing test files, only `tests/test_recovery_design.py` changed: it now checks the arms that
  the benchmark runs. For this, the arm definitions moved from `benchmarks/dag_recovery.py` to
  `benchmarks/_protocol.py`, which needs neither pgmpy nor DEAP.
- Documentation: the raw-chromosome control matches the feasible-DAG initializer in edge density
  before repair only. `README.md`, `docs/ALGORITHM.md` and the docstrings now say so, and
  `docs/VALIDATION.md` reports the measured difference after repair.
- Documentation: corrected the prior-art references for the ternary encoding and for cycle repair
  (`README.md`, `docs/ALGORITHM.md`), brought `docs/TESTING.md` in line with the test files, added
  a table of the source files to `README.md`, and removed the venue name from the benchmark
  documentation.
- Packaging: the license is declared as an SPDX expression (`license = "MIT"`), the license
  classifier is removed, and the build requires setuptools 77 or later. setuptools has announced
  that it stops supporting the previous form on 18 February 2027.
- Removed the leftover file `README_colab.patch`.

## 0.4.0 - 2026-08-21

- Restored **DEAP as a required dependency** for generic evolutionary computation.
- Added constraint-aware **feasible-DAG initialization** as the production default.
- Added `initialization="random_chromosome_repair"` as a controlled ablation arm.
- Preserved cycle-localized mutual-information repair and safe reverse-then-delete logic.
- Enforced required/forbidden/search-space/max-indegree constraints during initialization and repair.
- Split random streams for initialization, initialization repair, DEAP variation, and evolutionary repair.
- Added DEAP Hall-of-Fame and Logbook diagnostics.
- Expanded the DAG-recovery benchmark to separate initialization and repair experiments.
- Made benchmark seeds independent of CLI model ordering, deterministically shuffled arm order, and deduplicated the shared proposed arm across the two paper contrasts.
- Added benchmark protocol/dependency metadata, explicit BDeu equivalent sample size, normalized CPDAG distance, and CSV schema protection.
- Rejected MI-guided repair when pgmpy explicitly identifies a continuous or mixed structure score.
- Added SCL/DCS affiliation metadata and public-repository release hygiene.
- Kept pgmpy-compatible estimator naming and current-release/dev compatibility shims.
- Local validation: 33 tests passed; two external integration modules skipped because pgmpy and DEAP
  are unavailable in the build runtime; 5,000 repair and 1,000 initialization stress cases passed.

## 0.3.0

- Introduced pgmpy-shaped causal-discovery API and DAG-recovery metrics.
- Temporarily replaced DEAP with local evolutionary primitives; reversed in 0.4.0 after design review.
