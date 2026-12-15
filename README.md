# BN Genetic Search

> **Status:** independent research implementation accompanying a work-in-progress paper, under evaluation by Prof. Adrian Roy Valdez; not an official pgmpy package.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/miraflor/bn-genetic-search/blob/main/notebooks/bn_genetic_search_quickstart.ipynb)

An experimental Bayesian-network structure learner built with **pgmpy** for graphical-model
semantics and scoring and **DEAP** for generic evolutionary computation. The code modernizes a
2022 pgmpy+DEAP research implementation while keeping the public estimator deliberately close to
pgmpy's current causal-discovery nomenclature.

The research question is not whether genetic algorithms can learn Bayesian networks; that has a
long literature. The package isolates two feasibility mechanisms that can be tested directly:

1. **constraint-aware feasible-DAG initialization**: generation zero is sampled directly from the
   admissible DAG space instead of generating arbitrary chromosomes and repairing them; and
2. **cycle-localized information-guided safe repair**: when variation creates a directed cycle,
   choose a cycle edge (lowest pairwise mutual information or random), try a cycle-safe legal
   reversal, and fall back to deletion.

Required and forbidden edges, search-space restrictions, and maximum indegree are hard constraints
throughout initialization and repair.

Neither mechanism is claimed as new. A gene with three states per edge appears in van Dijk,
Thierens & van der Gaag (2003), and one ternary locus for every pair of variables in Auliac et al.
(2008) and in Orphanou, Thierens & Bosman (2018). Repair of cyclic offspring goes back at least to
Larrañaga et al. (1996), who remove edges of a cycle at random. Delaplace, Brouard & Cardot (2007)
and Brouard, Delaplace & Cardot (2008) remove the cycle edge with the lowest mutual information,
and van Dijk et al. (2003) and Auliac et al. (2008) reverse an edge inside repair. What has not
been reported is a controlled measurement of how much each mechanism contributes. That measurement
is the purpose of this package. The full references are at the [end of this file](#references).



## Paper and presentation

- [Work-in-progress paper (PDF)](https://miraflor.github.io/bn-genetic-search/bn-genetic-search-paper.pdf)
- [Interactive presentation](https://miraflor.github.io/bn-genetic-search/)
- [Paper source and bibliography](bn-genetic-search-paper/)
- [Validated software v0.5.0](https://github.com/miraflor/bn-genetic-search/tree/v0.5.0)

## Author and affiliation

**James Matthew Miraflor**  
Scientific Computing Laboratory (SCL)  
Department of Computer Science (DCS)  
University of the Philippines Diliman  
Email: `jbmiraflor@up.edu.ph`

The affiliation identifies the author and does not imply that this repository is an official release
of SCL, DCS, the University of the Philippines, pgmpy, or DEAP.

## Lineage

The feasibility mechanisms studied here were developed across two earlier implementations by the
same author:

- [`bn-structure-learning-java`](https://github.com/miraflor/bn-structure-learning-java) —
  a from-scratch Java prototype (2016–2017) covering graph structures, discrete sufficient
  statistics, BDe-style scoring, and a first genetic search with mutual-information-guided cycle
  repair.
- [`bn-dbn-sl`](https://github.com/miraflor/bn-dbn-sl) —
  a pgmpy/DEAP research implementation (2018–2019, revisited in 2022) that added feasible-population handling,
  temporal constraints for dynamic Bayesian networks, score caching, and equivalence-class-aware
  model comparison.

Both repositories are archived and read-only. Their code is preserved as it was left rather than
modernized; parts of it do not run against current dependency versions.

Neither earlier implementation produced a completed evaluation. This package exists to run the
comparison those implementations set up but did not perform, on a narrower question and with an
experimental design built for it. `reference/deap_2022_lineage.py` records the specific
correspondence with the 2022 implementation.

## Division of labour

- **pgmpy:** `DAG`/`PDAG`, structure scores, `ExpertKnowledge`, optional hill-climb refinement,
  example Bayesian networks, and compatible estimator conventions.
- **DEAP:** fitness containers, tournament selection, two-point crossover, uniform-integer
  mutation, cloning, elitist helpers, Hall of Fame, and logging primitives.
- **This package:** BN chromosome interpretation, feasible initialization, constraint handling,
  cycle repair, score caching, experimental diagnostics, and DAG-recovery benchmarks.

Generic evolutionary operators are intentionally *not* reimplemented.

## Reading the code

Start with `GeneticSearch._fit` in `src/bn_genetic_search/GeneticSearch.py`. It lists the steps of
one search, one call for each step, and the method of each step follows it in the same order.
Every file begins with a list of what it contains, in reading order. The section numbers are those
of the accompanying paper.

| File | What it holds | Paper |
|---|---|---|
| `src/bn_genetic_search/GeneticSearch.py` | the estimator and the evolutionary loop | 3.4 Evolutionary loop and scoring |
| `src/bn_genetic_search/_encoding.py` | chromosome to graph, and graph to chromosome | 3.1 Representation and software division of labour |
| `src/bn_genetic_search/_constraints.py` | the hard constraints; what a feasible graph is | 3.2 Constraint-aware feasible-DAG initialization |
| `src/bn_genetic_search/_initialization.py` | how generation zero is sampled | 3.2 Constraint-aware feasible-DAG initialization |
| `src/bn_genetic_search/_repair.py` | cycle repair | 3.3 Cycle-localized repair |
| `src/bn_genetic_search/_rng.py` | one random stream for each stochastic role | 3.4 Evolutionary loop and scoring |
| `src/bn_genetic_search/_deap.py` | the DEAP operators: select, mate, mutate | 3.1 Representation and software division of labour |
| `src/bn_genetic_search/_pgmpy_compat.py` | differences between pgmpy versions | not in the paper |
| `src/bn_genetic_search/metrics.py` | recovery metrics | 5.5 Metrics |
| `benchmarks/_protocol.py` | arms, block seeds, the results file | 5 DAG-recovery evaluation protocol |
| `benchmarks/dag_recovery.py` | the benchmark runner | 5 DAG-recovery evaluation protocol |

## Development note

This implementation was written in August 2026 and restructured in December 2026 (version 0.5.0),
both times with AI assistance.

The research design is the author's: the selection of the two mechanisms to isolate, the ablation
structure and its control conditions, the separation of the random-number streams by stochastic
role, the density-matched raw-chromosome control, and the decision to exclude the dynamic-network
extension from this study. Those choices originate in the earlier implementations listed under
[Lineage](#lineage), which predate any AI assistance.

AI assistance was used for implementation, test scaffolding, packaging, documentation, and
alignment with scikit-learn and pgmpy estimator conventions. The author reviewed the code.

This disclosure does not qualify the validation claims. `docs/VALIDATION.md` reports checks that
were executed, not checks that were assumed; the test suite, the stress tests, and the CI matrix
either pass or do not, independently of how the code was produced.

## Install

```bash
python -m pip install -e .
```

For development:

```bash
python -m pip install -e ".[dev]"
pytest -q
```

## Basic use

```python
from bn_genetic_search import GeneticSearch

search = GeneticSearch(
    scoring_method="bdeu",
    return_type="pdag",
    initialization="feasible_dag",
    population_size=100,
    max_iter=200,
    repair_edge_selection="mutual_info",
    repair_operation="reverse_then_delete",
    random_state=42,
)
search.fit(data)

print(search.causal_graph_)
print(search.best_score_)
print(search.repair_stats_)
```

For a non-default BDeu equivalent sample size, use pgmpy's score object:

```python
from pgmpy.structure_score import BDeu

score = BDeu(data, equivalent_sample_size=5)
search = GeneticSearch(scoring_method=score, random_state=42).fit(data)
```


## Data scope

The paper and the default `repair_edge_selection="mutual_info"` configuration target **discrete**
Bayesian networks. Pairwise mutual information is used only as a repair heuristic; it treats
observed values as categorical states. For genuinely continuous or mixed data, use a non-MI repair
rule or a future data-type-appropriate edge-weight heuristic.

## Expert knowledge

```python
from pgmpy.causal_discovery import ExpertKnowledge

expert = ExpertKnowledge(
    required_edges=[("A", "B")],
    forbidden_edges=[("C", "A")],
)

search = GeneticSearch(
    scoring_method="bdeu",
    expert_knowledge=expert,
    max_indegree=4,
    random_state=42,
).fit(data)
```

The feasible initializer begins with all required edges, draws a randomized topological order
consistent with them, and adds only forward admissible edges. During repair, required edges are
never candidates for deletion; a reversal is rejected if it would be cyclic, forbidden, outside
the search-space whitelist, or inconsistent with `max_indegree`.

## Paper experiments

### Initialization ablation

The raw-chromosome control uses the same marginal `edge_prob` as feasible-DAG
initialization and assigns either orientation with equal probability. A uniform draw over
{0, 1, 2} would make two thirds of the pairs adjacent; this choice removes that difference.

The match holds **before** repair. Repair deletes a cycle edge when it cannot reverse it, so the
control starts with fewer edges than the feasible-DAG arm, and the difference grows with the
number of variables (`docs/VALIDATION.md` reports measurements). The edge counts of generation
zero are recorded so that the two arms can be compared on this point: `initial_population_summary_`
on the estimator, and the columns `initial_mean_edges`, `initial_min_edges` and `initial_max_edges`
in the benchmark output.

```python
for initialization in ["random_chromosome_repair", "feasible_dag"]:
    search = GeneticSearch(
        scoring_method="bdeu",
        initialization=initialization,
        repair_edge_selection="mutual_info",
        repair_operation="reverse_then_delete",
        random_state=42,
    ).fit(data)
```

### Repair 2 x 2 ablation

```python
for edge_selection in ["random", "mutual_info"]:
    for operation in ["delete", "reverse_then_delete"]:
        search = GeneticSearch(
            scoring_method="bdeu",
            initialization="feasible_dag",
            repair_edge_selection=edge_selection,
            repair_operation=operation,
            random_state=42,
        ).fit(data)
```

`benchmarks/dag_recovery.py` runs both experiments resumably on pgmpy's standard benchmark
networks. The proposed feasible+MI+safe-reversal configuration is shared by both contrasts and is
executed only once per model/sample/replicate block when `--experiment all` is used. When analyzing
results, filter rows whose `analysis_roles` value **contains** the experiment name — the shared arm
is stored once with `analysis_roles=initialization+repair`, so an equality filter on `repair` would
silently drop the proposed MI+reversal arm. The runner records equivalence-class-aware recovery metrics, skeleton/v-structure recovery,
runtime, score evaluations, generation-zero score/edge summaries, and repair diagnostics separated into
initialization and evolutionary phases.

## Reproducible ablations

The master `random_state` is split into independent streams for:

- initial population sampling,
- repair used only during the raw-chromosome initialization arm,
- DEAP selection/crossover/mutation, and
- repair after evolutionary variation.

This prevents one treatment from changing another treatment's later random draws simply because it
consumes a different number of random numbers.

## Validation status

See `docs/VALIDATION.md`. In the present build environment the dependency-light test suite passes,
and stress tests cover repair termination/acyclicity and constraint-aware initialization. The
full pgmpy+DEAP estimator integration suite is included in CI and runs when those external packages
are installed.

## Scope

This repository intentionally excludes the earlier DBN extension. Dynamic Bayesian networks,
large hyperparameter sweeps, and additional evolutionary frameworks are better treated as later
extensions after the static DAG-recovery study is complete.

## References

- Auliac, C., Frouin, V., Gidrol, X. & d'Alché-Buc, F. (2008). Evolutionary approaches for the
  reverse-engineering of gene regulatory networks: a study on a biologically realistic dataset.
  *BMC Bioinformatics* 9, 91.
- Brouard, T., Delaplace, A. & Cardot, H. (2008). Evolutionary methods for learning Bayesian
  network structures. In W. Kosinski (ed.), *Advances in Evolutionary Algorithms*. IntechOpen.
- Delaplace, A., Brouard, T. & Cardot, H. (2007). Two evolutionary methods for learning Bayesian
  network structures. *Computational Intelligence and Security (CIS 2006)*, Lecture Notes in
  Computer Science 4456. Springer.
- Larrañaga, P., Poza, M., Yurramendi, Y., Murga, R. H. & Kuijpers, C. M. H. (1996). Structure
  learning of Bayesian networks by genetic algorithms: a performance analysis of control
  parameters. *IEEE Transactions on Pattern Analysis and Machine Intelligence* 18(9), 912–926.
- Orphanou, K., Thierens, D. & Bosman, P. A. N. (2018). Learning Bayesian network structures with
  GOMEA. *Proceedings of the Genetic and Evolutionary Computation Conference*, 1007–1014. ACM.
- van Dijk, S., Thierens, D. & van der Gaag, L. C. (2003). Building a GA from design principles
  for learning Bayesian networks. *Genetic and Evolutionary Computation – GECCO 2003*, Lecture
  Notes in Computer Science 2723, 886–897. Springer.
